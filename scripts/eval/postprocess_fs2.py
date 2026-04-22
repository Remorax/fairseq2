#!/usr/bin/env python3
import os, json, glob, argparse
import sys
sys.path.insert(0, "/fs/alvis0/viyer/spectrum/TR-RAG/scripts/eval")

from metrics import (
    _load_api_key,
    calculate_em_score,
    calculate_3gram_recall_score,
    calculate_lang_consistency,
    calculate_llm_judge_reward,
)
from openai import OpenAI

parser = argparse.ArgumentParser()
parser.add_argument("--gen_output_dir", required=True)
parser.add_argument("--output_dir", required=True)
parser.add_argument("--input_file", required=True)
parser.add_argument("--metrics", nargs="+", choices=["recall", "em", "judge", "lang"],
                    default=["recall", "judge", "lang"])
args = parser.parse_args()
args.metrics = set(args.metrics)
os.makedirs(args.output_dir, exist_ok=True)

prep = {r["id"]: r for r in (json.loads(l) for l in open(args.input_file))}

gen = {}
for rf in sorted(glob.glob(os.path.join(args.gen_output_dir, "output", "rank_*.jsonl"))):
    for line in open(rf):
        rec = json.loads(line)
        gen[rec["id"]] = rec["response"]

merged = []
for id_, p in sorted(prep.items()):
    if id_ not in gen:
        continue
    raw = gen[id_]
    pred = raw.split("</think>")[-1].strip() if "</think>" in raw else raw.strip()
    merged.append({**p, "raw_prediction": raw, "prediction": pred})

judge_scores  = [0.0] * len(merged)
judge_reasons = [""]  * len(merged)
if "judge" in args.metrics:
    client = OpenAI(api_key=_load_api_key())
    for i, item in enumerate(merged):
        ref = item["tgt"][0] if isinstance(item["tgt"], list) else item["tgt"]
        combined_context = item.get("combined_context", item.get("src", ""))
        judge_scores[i], judge_reasons[i] = calculate_llm_judge_reward(
            combined_context, ref, item["prediction"], client,
            judge_model="gpt-5.4", reasoning_effort="medium",
        )

final_results = []
for i, item in enumerate(merged):
    pred, ref = item["prediction"], item["tgt"]
    if isinstance(ref, list): ref = ref[0]
    m = {}
    if "recall" in args.metrics:
        m["acc_score"] = calculate_3gram_recall_score(pred, ref)
    if "em" in args.metrics:
        m["em_score"] = calculate_em_score(pred, ref)
    if "lang" in args.metrics:
        m["lang_score"] = 1.0 if calculate_lang_consistency(pred, ref) else 0.0
    if "judge" in args.metrics:
        l = len(pred)
        len_score = max(0.0, 1.0 - 0.001 * (l - 1500)) if l > 1500 else 1.0
        acc = m.get("acc_score", 0.0)
        cta = judge_scores[i]
        m.update(len_score=len_score, cta_score=cta,
                 final_score=cta + acc + len_score + 0.5 * m.get("lang_score", 0.0))
    final_results.append({"source_file": args.input_file, "reference": item["tgt"],
                          "prediction": pred, "raw_prediction": item["raw_prediction"],
                          "metrics": m, "judge_reasoning": judge_reasons[i]})

base = os.path.basename(args.input_file)
with open(os.path.join(args.output_dir, f"result_{base}"), "w") as f:
    for r in final_results: f.write(json.dumps(r, ensure_ascii=False) + "\n")

keys = final_results[0]["metrics"].keys()
avg = {k: sum(r["metrics"].get(k, 0) for r in final_results) / len(final_results) for k in keys}
with open(os.path.join(args.output_dir, f"summary_{base.replace('.jsonl', '.json')}"), "w") as f:
    json.dump({"metrics": avg, "count": len(final_results)}, f, indent=4)
print(avg)
