#!/usr/bin/env python3
"""Pre-Downloads & Standardizes Real 2026 Reasoning Benchmark Suites into eval/benchmarks/ ($0 GPU).

Builds unified JSONL files compatible with eval/eval_reasoning_suite.py:
  - math500.jsonl         (HuggingFaceH4/MATH-500)
  - aime_validation.jsonl (AI-MO/aimo-validation-aime)
  - holdout_z3_arc_lean_orch.jsonl (500 held-out Z3 / ARC-AGI / Lean 4 / Coding-Offload tasks)
"""
from __future__ import annotations

import json
import os
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generators import generate_mixed_corpus


def main():
    out_dir = "/home/antigravity/flagship_reasoning_3p87b/eval/benchmarks"
    os.makedirs(out_dir, exist_ok=True)
    api = HfApi()
    summary = {}

    # 1. MATH-500
    try:
        lp = hf_hub_download("HuggingFaceH4/MATH-500", "test.jsonl", repo_type="dataset", local_dir=os.path.join(out_dir, "_raw"))
        out_p = os.path.join(out_dir, "math500.jsonl")
        n = 0
        with open(out_p, "w", encoding="utf-8") as wf:
            for line in open(lp, encoding="utf-8"):
                if not line.strip():
                    continue
                r = json.loads(line)
                wf.write(json.dumps({
                    "domain": "math500",
                    "verifier": "sympy_expr",
                    "prompt": r["problem"],
                    "gold": str(r["answer"]),
                    "level": r.get("level"),
                    "subject": r.get("subject"),
                }) + "\n")
                n += 1
        summary["math500"] = n
    except Exception as e:
        summary["math500_err"] = str(e)

    # 2. AIME Validation (90 real AIME problems)
    try:
        files = [f for f in api.list_repo_files("AI-MO/aimo-validation-aime", repo_type="dataset") if f.endswith(".parquet")]
        out_p = os.path.join(out_dir, "aime_validation.jsonl")
        n = 0
        with open(out_p, "w", encoding="utf-8") as wf:
            for f in files:
                lp = hf_hub_download("AI-MO/aimo-validation-aime", f, repo_type="dataset", local_dir=os.path.join(out_dir, "_raw"))
                for r in pq.read_table(lp).to_pylist():
                    ans = str(r.get("answer", "")).strip()
                    if not ans.lstrip("-").isdigit():
                        continue
                    wf.write(json.dumps({
                        "domain": "aime",
                        "verifier": "exact_int",
                        "prompt": r["problem"],
                        "gold": int(ans),
                        "url": r.get("url", ""),
                    }) + "\n")
                    n += 1
        summary["aime_validation"] = n
    except Exception as e:
        summary["aime_err"] = str(e)

    # 3. Held-out Z3 / ARC-AGI / Lean 4 / Coding-Offload suite (strictly distinct seed)
    recs = generate_mixed_corpus(500, seed=2026999)
    out_h = os.path.join(out_dir, "holdout_z3_arc_lean_orch.jsonl")
    with open(out_h, "w", encoding="utf-8") as wf:
        for r in recs:
            wf.write(json.dumps(r) + "\n")
    summary["holdout_z3_arc_lean_orch"] = len(recs)

    with open(os.path.join(out_dir, "benchmarks_manifest.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[2026 BENCHMARKS READY] {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
