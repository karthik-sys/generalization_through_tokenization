#!/usr/bin/env python3
"""Builds decontaminated, 6-domain Stage 3 SFT & Stage 4 RLVR datasets directly on the B200 pod (CPU only)."""
from __future__ import annotations

import json
import os
import random
import re
import sys

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generators import (
    gen_arc_grid,
    gen_coding_offload,
    gen_lean4_proof,
    gen_math_multihop,
    gen_sympy_algebra,
    gen_z3_constraint,
)

BOX_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")


def norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_decontam_set(api: HfApi, dl_dir: str) -> set:
    blocked = set()
    for repo in ("HuggingFaceH4/MATH-500", "AI-MO/aimo-validation-aime"):
        try:
            files = [f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith((".parquet", ".jsonl"))]
            for f in files[:2]:
                lp = hf_hub_download(repo, f, repo_type="dataset", local_dir=os.path.join(dl_dir, "decontam", repo.replace("/", "_")))
                rows = pq.read_table(lp).to_pylist() if f.endswith(".parquet") else [json.loads(l) for l in open(lp) if l.strip()]
                for r in rows:
                    for k in ("problem", "question"):
                        if isinstance(r.get(k), str) and len(r[k]) > 20:
                            blocked.add(norm(r[k])[:160])
        except Exception as e:
            print(f"[WARN] decontam {repo}: {e}", flush=True)
    print(f"[DECONTAM] Loaded {len(blocked)} held-out benchmark fingerprints", flush=True)
    return blocked


def main():
    out_dir = "/workspace/flagship_reasoning_3p87b/cache/real_stage0"
    os.makedirs(out_dir, exist_ok=True)
    api = HfApi()
    blocked = load_decontam_set(api, out_dir)

    sft_recs = []
    rlvr_recs = []
    seen_p = set()

    def is_clean(prob: str) -> bool:
        n = norm(prob)[:160]
        if len(n) < 15 or n in blocked or n in seen_p:
            return False
        seen_p.add(n)
        return True

    # 1. OpenR1-Math-220k (high-density verified CoT traces)
    try:
        files = [f for f in api.list_repo_files("open-r1/OpenR1-Math-220k", repo_type="dataset") if f.startswith("all/") and f.endswith(".parquet")]
        for f in files[:2]:
            lp = hf_hub_download("open-r1/OpenR1-Math-220k", f, repo_type="dataset", local_dir=os.path.join(out_dir, "raw_sft"))
            rows = pq.read_table(lp).to_pylist()
            for r in rows:
                if len(sft_recs) >= 15000:
                    break
                prob = str(r.get("problem", "")).strip()
                ans = str(r.get("answer", "")).strip()
                gens = r.get("generations") or []
                sol = str(gens[0]).strip() if gens else str(r.get("solution", "")).strip()
                if not prob or not sol or not is_clean(prob):
                    continue
                if "<think>" not in sol:
                    sol = f"<think>\n{sol}\n</think>\n<answer>{ans}</answer>" if ans else f"<think>\n{sol}\n</think>"
                elif ans and "<answer>" not in sol:
                    sol = f"{sol}\n<answer>{ans}</answer>"
                sft_recs.append({"domain": "openr1_math", "prompt": prob, "response": sol})
                if ans and len(rlvr_recs) < 6000:
                    if re.fullmatch(r"-?\d+", ans):
                        rlvr_recs.append({"domain": "math", "verifier": "exact_int", "prompt": prob, "gold": int(ans)})
                    elif len(ans) <= 40:
                        rlvr_recs.append({"domain": "math", "verifier": "sympy_expr", "prompt": prob, "gold": ans})
        print(f"[OpenR1-Math] sft={len(sft_recs)} rlvr={len(rlvr_recs)}", flush=True)
    except Exception as e:
        print(f"[WARN] OpenR1-Math: {e}", flush=True)

    # 2. NuminaMath-CoT
    try:
        files = [f for f in api.list_repo_files("AI-MO/NuminaMath-CoT", repo_type="dataset") if f.startswith("data/") and f.endswith(".parquet")]
        added = 0
        for f in files[:2]:
            lp = hf_hub_download("AI-MO/NuminaMath-CoT", f, repo_type="dataset", local_dir=os.path.join(out_dir, "raw_sft"))
            rows = pq.read_table(lp).to_pylist()
            for r in rows:
                if added >= 10000:
                    break
                prob = str(r.get("problem", "")).strip()
                sol = str(r.get("solution", "")).strip()
                if not prob or not sol or not is_clean(prob):
                    continue
                m = BOX_RE.findall(sol)
                ans = m[-1].strip() if m else ""
                resp = f"<think>\n{sol}\n</think>\n<answer>{ans}</answer>" if ans else f"<think>\n{sol}\n</think>"
                sft_recs.append({"domain": "numina_math", "prompt": prob, "response": resp})
                added += 1
                if ans and len(rlvr_recs) < 10000:
                    if re.fullmatch(r"-?\d+", ans):
                        rlvr_recs.append({"domain": "math", "verifier": "exact_int", "prompt": prob, "gold": int(ans)})
                    elif len(ans) <= 40 and "\\" not in ans:
                        rlvr_recs.append({"domain": "math", "verifier": "sympy_expr", "prompt": prob, "gold": ans})
        print(f"[NuminaMath] added={added} total_sft={len(sft_recs)} total_rlvr={len(rlvr_recs)}", flush=True)
    except Exception as e:
        print(f"[WARN] NuminaMath: {e}", flush=True)

    # 3. v2 Boosted Z3, Multi-Step Modular Math, ARC-AGI-1/2/3, Lean 4, SymPy, and Coding-Offload
    from data.generators import gen_arc_agi2_compositional, gen_arc_agi3_interactive
    rng = random.Random(202699)
    for _ in range(12000):
        sft_recs.append(gen_z3_constraint(rng))
    for _ in range(12000):
        sft_recs.append(gen_math_multihop(rng, 4, 12))
    for _ in range(5000):
        sft_recs.append(gen_arc_grid(rng))
    for _ in range(8000):
        sft_recs.append(gen_arc_agi2_compositional(rng))
    for _ in range(6000):
        sft_recs.append(gen_arc_agi3_interactive(rng))
    for _ in range(2500):
        sft_recs.append(gen_lean4_proof(rng))
    for _ in range(2500):
        sft_recs.append(gen_sympy_algebra(rng))
    for _ in range(2500):
        sft_recs.append(gen_coding_offload(rng))

    rng2 = random.Random(202688)
    for _ in range(5000):
        rlvr_recs.append(gen_z3_constraint(rng2))
    for _ in range(5000):
        rlvr_recs.append(gen_math_multihop(rng2, 5, 12))
    for _ in range(2500):
        rlvr_recs.append(gen_arc_grid(rng2))
    for _ in range(4000):
        rlvr_recs.append(gen_arc_agi2_compositional(rng2))
    for _ in range(3000):
        rlvr_recs.append(gen_arc_agi3_interactive(rng2))
    for _ in range(1500):
        rlvr_recs.append(gen_lean4_proof(rng2))
    for _ in range(1500):
        rlvr_recs.append(gen_sympy_algebra(rng2))

    rng.shuffle(sft_recs)
    rng2.shuffle(rlvr_recs)

    sft_path = os.path.join(out_dir, "real_sft_enriched.jsonl")
    rlvr_path = os.path.join(out_dir, "real_rlvr_enriched.jsonl")
    with open(sft_path, "w", encoding="utf-8") as f:
        for r in sft_recs:
            f.write(json.dumps(r) + "\n")
    with open(rlvr_path, "w", encoding="utf-8") as f:
        for r in rlvr_recs:
            f.write(json.dumps(r) + "\n")
    print(f"[DONE] SFT={len(sft_recs)} -> {sft_path} | RLVR={len(rlvr_recs)} -> {rlvr_path}", flush=True)


if __name__ == "__main__":
    main()
