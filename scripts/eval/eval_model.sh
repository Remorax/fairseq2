#!/bin/bash
set -euo pipefail

# Usage: bash eval_model.sh MODEL_NAME [--metrics recall em ...]
# Evaluates a fairseq2 registry model (no fine-tuned checkpoint) across all languages.
# Examples:
#   bash eval_model.sh llama3_2_3b_instruct
#   bash eval_model.sh llama3_8b_instruct
#   bash eval_model.sh llama3_2_3b_instruct --metrics recall em

MODEL_NAME=$1
EXTRA_ARGS=("${@:2}")

TEST_DIR="/fs/alvis0/viyer/spectrum/fs2/data/hotpotqa_multilingual_rc/test"
FS2_DIR="/fs/alvis0/viyer/spectrum/fs2/fairseq2"
PYTHON="/home/viyer/miniconda3/envs/fs2/bin/python3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

OUTPUT_BASE="/fs/alvis0/viyer/spectrum/fs2/checkpoints/${MODEL_NAME}/outputs"
TSV_PATH="/fs/alvis0/viyer/spectrum/fs2/results/results_rc.tsv"

IN_DOMAIN_LANGS=("in" "th" "ko" "vi")
OUT_DOMAIN_LANGS=("en" "ja")
LANGS=("${IN_DOMAIN_LANGS[@]}" "${OUT_DOMAIN_LANGS[@]}")

# Initialize TSV header only if not already present
HDR1="model\tOverall\t\t\tIn-domain\t\t\t\t\t\t\t\t\t\t\t\t\t\t\tOut of domain\t\t\t\t\t\t\t\t"
HDR2="\tAvg\t\t\tAvg\t\t"
for lang in "${IN_DOMAIN_LANGS[@]}"; do HDR2+="\t${lang^}\t\t"; done
HDR2+="\tAvg\t\t"
for lang in "${OUT_DOMAIN_LANGS[@]}"; do HDR2+="\t${lang^}\t\t"; done
HDR3=""; for _ in {1..9}; do HDR3+="\tLang\tRecall\tJudge"; done

if [ ! -f "$TSV_PATH" ] || ! head -3 "$TSV_PATH" | grep -qF "model"; then
    printf "%b\n" "$HDR1" >> "$TSV_PATH"
    printf "%b\n" "$HDR2" >> "$TSV_PATH"
    printf "%b\n" "$HDR3" >> "$TSV_PATH"
fi

echo "========== Evaluating ${MODEL_NAME} =========="
mkdir -p "$OUTPUT_BASE"

while IFS= read -r TEST_PATH; do
    base=$(basename "$TEST_PATH")
    lang=$(echo "$base" | sed 's/hotpotQA_\(.*\)_test\.jsonl/\1/')
    LANG_DIR="${OUTPUT_BASE}/${lang}"
    GEN_OUT_DIR="${LANG_DIR}/gen_output"
    mkdir -p "$LANG_DIR"

    echo "=== ${lang}: generate ==="
    cat > "${LANG_DIR}/generate_cfg.yaml" <<YAML
model:
  name: ${MODEL_NAME}
  dtype: bfloat16
tokenizer:
  name: ${MODEL_NAME}
dataset:
  family: lm_generate
  batch_size: 4
  config_overrides:
    paths:
      - ${TEST_PATH}
seq_generator:
  name: sampling
  config:
    temperature: 0.9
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
YAML
    (cd "$FS2_DIR" && torchrun --nproc_per_node=8 -m recipes.lm.generate \
        --config-file "${LANG_DIR}/generate_cfg.yaml" -- "${GEN_OUT_DIR}/")

    echo "=== ${lang}: score ==="
    "$PYTHON" "${SCRIPT_DIR}/postprocess_fs2.py" \
        --gen_output_dir "$GEN_OUT_DIR" \
        --output_dir "$LANG_DIR" --input_file "$TEST_PATH" \
        "${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}"
done < <(find "$TEST_DIR" -name "hotpotQA_*_test.jsonl" | sort)

# Aggregate scores
declare -A LSC ACC CTA
for lang in "${LANGS[@]}"; do
    S="${OUTPUT_BASE}/${lang}/summary_hotpotQA_${lang}_test.json"
    if [ -f "$S" ]; then
        LSC[$lang]=$(python3 -c "import json; d=json.load(open('$S')); print(f\"{d['metrics'].get('lang_score',0)*100:.2f}\")")
        ACC[$lang]=$(python3 -c "import json; d=json.load(open('$S')); print(f\"{d['metrics'].get('acc_score',0)*100:.2f}\")")
        CTA[$lang]=$(python3 -c "import json; d=json.load(open('$S')); print(f\"{d['metrics'].get('cta_score',0)*100:.2f}\")")
    else
        LSC[$lang]="N/A"; ACC[$lang]="N/A"; CTA[$lang]="N/A"
    fi
done

_avg() { python3 -c "v=[x for x in '$*'.split() if x!='N/A']; print(f'{sum(float(x) for x in v)/len(v):.2f}' if v else 'N/A')"; }

ROW="${MODEL_NAME}"
ROW+="\t$(_avg ${LSC[in]} ${LSC[th]} ${LSC[ko]} ${LSC[vi]} ${LSC[en]} ${LSC[ja]})"
ROW+="\t$(_avg ${ACC[in]} ${ACC[th]} ${ACC[ko]} ${ACC[vi]} ${ACC[en]} ${ACC[ja]})"
ROW+="\t$(_avg ${CTA[in]} ${CTA[th]} ${CTA[ko]} ${CTA[vi]} ${CTA[en]} ${CTA[ja]})"
ROW+="\t$(_avg ${LSC[in]} ${LSC[th]} ${LSC[ko]} ${LSC[vi]})"
ROW+="\t$(_avg ${ACC[in]} ${ACC[th]} ${ACC[ko]} ${ACC[vi]})"
ROW+="\t$(_avg ${CTA[in]} ${CTA[th]} ${CTA[ko]} ${CTA[vi]})"
for lang in "${IN_DOMAIN_LANGS[@]}"; do ROW+="\t${LSC[$lang]}\t${ACC[$lang]}\t${CTA[$lang]}"; done
ROW+="\t$(_avg ${LSC[en]} ${LSC[ja]})\t$(_avg ${ACC[en]} ${ACC[ja]})\t$(_avg ${CTA[en]} ${CTA[ja]})"
for lang in "${OUT_DOMAIN_LANGS[@]}"; do ROW+="\t${LSC[$lang]}\t${ACC[$lang]}\t${CTA[$lang]}"; done

printf "%b\n" "$ROW" >> "$TSV_PATH"
unset LSC ACC CTA

echo "Done. Results in $TSV_PATH"
