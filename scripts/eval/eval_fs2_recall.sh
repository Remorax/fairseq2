#!/bin/bash
set -euo pipefail

# Usage: bash eval_fs2_recall.sh PREFIX [STEPS]
# Evaluates recall and EM only; writes to a dedicated recall results file.
# Examples:
#   bash eval_fs2_recall.sh opd_llama32_3bs_8bt_mhotpotqa4
#   bash eval_fs2_recall.sh opd_llama32_3bs_8bt_mhotpotqa4 1000
#   bash eval_fs2_recall.sh opd_llama32_3bs_8bt_mhotpotqa4 "1000 2000 3000"

PREFIX=$1
CKPT_STEPS=${2:-1000}  # default to 1000 if not provided; can be space-separated list

# Convert space-separated string to array
read -ra STEPS_ARRAY <<< "$CKPT_STEPS"

FS2_CKPT_DIR="/fs/alvis0/viyer/spectrum/fs2/checkpoints/${PREFIX}/checkpoints"
TEST_DIR="/fs/alvis0/viyer/spectrum/fs2/data/hotpotqa_multilingual/test"
FS2_DIR="/fs/alvis0/viyer/spectrum/fs2/fairseq2"
PYTHON="/home/viyer/miniconda3/envs/fs2/bin/python3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

TSV_PATH="/fs/alvis0/viyer/spectrum/fs2/results/results_recall.tsv"

IN_DOMAIN_LANGS=("in" "th" "ko" "vi")
OUT_DOMAIN_LANGS=("en" "ja")
LANGS=("${IN_DOMAIN_LANGS[@]}" "${OUT_DOMAIN_LANGS[@]}")

# ── Write TSV headers (overwrites existing file) ────────────────────────────
# 9 groups × 2 sub-cols (Recall, EM) = 18 data cols
HDR1="model\tOverall\t\tIn-domain\t\t\t\t\t\t\t\t\t\tOut of domain\t\t\t\t\t"

HDR2="\tAvg\t\tAvg\t\t"
for lang in "${IN_DOMAIN_LANGS[@]}"; do HDR2+="\t${lang^}\t"; done
HDR2+="\tAvg\t"
for lang in "${OUT_DOMAIN_LANGS[@]}"; do HDR2+="\t${lang^}\t"; done

HDR3=""
for i in $(seq 1 9); do HDR3+="\tRecall\tEM"; done

printf "%b\n" "$HDR1" >  "$TSV_PATH"
printf "%b\n" "$HDR2" >> "$TSV_PATH"
printf "%b\n" "$HDR3" >> "$TSV_PATH"

# Main evaluation loop over all checkpoint steps
for CKPT_STEP in "${STEPS_ARRAY[@]}"; do
    OUTPUT_BASE="/fs/alvis0/viyer/spectrum/TR-RAG/results_fs2/step_${CKPT_STEP}"
    MODEL_NAME="${PREFIX}_step_${CKPT_STEP}"

    echo "========== Evaluating ${PREFIX} step ${CKPT_STEP} (recall+EM) =========="
    mkdir -p "$OUTPUT_BASE"

    while IFS= read -r TEST_PATH; do
        base=$(basename "$TEST_PATH")
        lang=$(echo "$base" | sed 's/hotpotQA_\(.*\)_test\.jsonl/\1/')
        LANG_DIR="${OUTPUT_BASE}/${lang}"
        GEN_OUT_DIR="${LANG_DIR}/gen_output"
        mkdir -p "$LANG_DIR"

        echo "=== ${lang}: generate (step ${CKPT_STEP}) ==="
        cat > "${LANG_DIR}/generate_cfg.yaml" <<YAML
model:
  name: ${MODEL_NAME}
  dtype: bfloat16
tokenizer:
  name: llama3_2_3b_instruct
dataset:
  family: lm_generate
  batch_size: 4
  config_overrides:
    paths:
      - ${TEST_PATH}
seq_generator:
  name: sampling
  config:
    temperature: 0.001
    max_gen_len: 512
    echo_prompt: false
    sampler:
      name: top_k
      _set_:
        config:
          k: 50
common:
  no_sweep_dir: true
  torch:
    default_sdpa: torch_flash
  assets:
    prev_checkpoint_dir: ${FS2_CKPT_DIR}
YAML
        (cd "$FS2_DIR" && torchrun --nproc_per_node=8 -m recipes.lm.generate \
            --config-file "${LANG_DIR}/generate_cfg.yaml" -- "${GEN_OUT_DIR}/")

        echo "=== ${lang}: score (step ${CKPT_STEP}) ==="
        "$PYTHON" "${SCRIPT_DIR}/postprocess_fs2.py" \
            --gen_output_dir "$GEN_OUT_DIR" \
            --output_dir "$LANG_DIR" \
            --input_file "$TEST_PATH" \
            --metrics recall em
    done < <(find "$TEST_DIR" -name "hotpotQA_*_test.jsonl" | sort)

    # Collect per-language scores
    declare -A ACC EM
    for lang in "${LANGS[@]}"; do
        S="${OUTPUT_BASE}/${lang}/summary_hotpotQA_${lang}_test.json"
        if [ -f "$S" ]; then
            ACC[$lang]=$(python3 -c "import json; d=json.load(open('$S')); print(f\"{d['metrics'].get('acc_score',0)*100:.2f}\")")
            EM[$lang]=$(python3 -c "import json; d=json.load(open('$S')); print(f\"{d['metrics'].get('em_score',0)*100:.2f}\")")
        else
            ACC[$lang]="N/A"; EM[$lang]="N/A"
        fi
    done

    _avg() { python3 -c "v=[x for x in '$*'.split() if x!='N/A']; print(f'{sum(float(x) for x in v)/len(v):.2f}' if v else 'N/A')"; }

    AVG_OVERALL_ACC=$(_avg ${ACC[in]} ${ACC[th]} ${ACC[ko]} ${ACC[vi]} ${ACC[en]} ${ACC[ja]})
    AVG_OVERALL_EM=$(_avg  ${EM[in]}  ${EM[th]}  ${EM[ko]}  ${EM[vi]}  ${EM[en]}  ${EM[ja]})
    AVG_IN_ACC=$(_avg ${ACC[in]} ${ACC[th]} ${ACC[ko]} ${ACC[vi]})
    AVG_IN_EM=$(_avg  ${EM[in]}  ${EM[th]}  ${EM[ko]}  ${EM[vi]})
    AVG_OOD_ACC=$(_avg ${ACC[en]} ${ACC[ja]})
    AVG_OOD_EM=$(_avg  ${EM[en]}  ${EM[ja]})

    # Build row: model | overall | in-domain avg | in th ko vi | ood avg | en ja
    ROW="${MODEL_NAME}\t${AVG_OVERALL_ACC}\t${AVG_OVERALL_EM}"
    ROW+="\t${AVG_IN_ACC}\t${AVG_IN_EM}"
    for lang in "${IN_DOMAIN_LANGS[@]}"; do ROW+="\t${ACC[$lang]}\t${EM[$lang]}"; done
    ROW+="\t${AVG_OOD_ACC}\t${AVG_OOD_EM}"
    for lang in "${OUT_DOMAIN_LANGS[@]}"; do ROW+="\t${ACC[$lang]}\t${EM[$lang]}"; done

    printf "%b\n" "$ROW" >> "$TSV_PATH"
    echo "=== [Step ${CKPT_STEP}] Row written to $TSV_PATH ==="

    unset ACC EM
done

echo "Done. Results in $TSV_PATH"
