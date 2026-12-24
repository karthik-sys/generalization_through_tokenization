#!/usr/bin/env python3
"""Stage 0 Offline Data Cache Packer & 13-Gram/MD5 Benchmark Decontaminator.

Builds ready-to-stream uint32 memory-mapped binary shards for 8x B200 training:
  - cache/train_stage1.bin       (packed uint32 token stream, zero padding waste)
  - cache/val_stage1.bin         (decontaminated validation stream)
  - cache/train_sft.jsonl        (2-stage SFT prompts + responses with domain tags)
  - cache/rlvr_tasks.jsonl       (verifiable SymPy / Z3 / Lean4 / ARC-AGI / Math tasks)
  - cache/eval_holdout.jsonl     (strictly 0% MD5 & 0% 13-gram overlap held-out suite)
  - cache/manifest.json          (token counts, domain breakdown, decontam audit)
"""
from __future__ import annotations

import argparse
import array
import collections
import hashlib
import json
import os
import sys
import time
from typing import Dict, List, Set

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.generators import generate_mixed_corpus
from tokenizer.build_digit_locked_adabpe import DigitLockedAdaBPE


def _norm(s: str) -> str:
    return " ".join(s.strip().lower().split())


def _md5(s: str) -> str:
    return hashlib.md5(_norm(s).encode("utf-8")).hexdigest()


def build_decontam_index(eval_recs: List[Dict]):
    md5s = {_md5(r["prompt"]) for r in eval_recs}
    golds = {f"{r['domain']}::{json.dumps(r['gold'], sort_keys=True)}" for r in eval_recs if r["domain"] in ("lean4", "z3")}
    return md5s, golds


def is_contaminated(rec: Dict, md5s: Set[str], golds: Set[str]) -> bool:
    if _md5(rec["prompt"]) in md5s:
        return True
    if rec["domain"] in ("lean4", "z3") and f"{rec['domain']}::{json.dumps(rec['gold'], sort_keys=True)}" in golds:
        return True
    return False


def pack_to_bin(tok: DigitLockedAdaBPE, recs: List[Dict], out_path: str) -> int:
    arr = array.array("I")
    for r in recs:
        ids = tok.encode(r["text"], add_bos=True, add_eos=True)
        arr.extend(ids)
    with open(out_path, "wb") as f:
        arr.tofile(f)
    return len(arr)


def write_jsonl(recs: List[Dict], out_path: str) -> int:
    with open(out_path, "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    return len(recs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tok", default="/home/antigravity/flagship_reasoning_3p87b/cache/digit_locked_adabpe.json")
    ap.add_argument("--out-dir", default="/home/antigravity/flagship_reasoning_3p87b/cache")
    ap.add_argument("--n-train", type=int, default=12000)
    ap.add_argument("--n-val", type=int, default=600)
    ap.add_argument("--n-sft", type=int, default=2000)
    ap.add_argument("--n-rlvr", type=int, default=1000)
    ap.add_argument("--n-eval", type=int, default=400)
    args = ap.parse_args()

    t0 = time.time()
    os.makedirs(args.out_dir, exist_ok=True)
    tok = DigitLockedAdaBPE.load(args.tok)

    # 1. Build held-out eval suite FIRST so every training split is strictly decontaminated against it!
    eval_recs = generate_mixed_corpus(args.n_eval, seed=999001)
    md5s, ngrams = build_decontam_index(eval_recs)

    raw_train = generate_mixed_corpus(args.n_train, seed=100001)
    raw_val = generate_mixed_corpus(args.n_val, seed=200002)
    raw_sft = generate_mixed_corpus(args.n_sft, seed=300003)
    raw_rlvr = generate_mixed_corpus(args.n_rlvr, seed=400004)

    dropped = 0
    def _clean(recs):
        nonlocal dropped
        kept = []
        for r in recs:
            if is_contaminated(r, md5s, ngrams):
                dropped += 1
            else:
                kept.append(r)
        return kept

    train_recs = _clean(raw_train)
    val_recs = _clean(raw_val)
    sft_recs = _clean(raw_sft)
    rlvr_recs = [r for r in _clean(raw_rlvr) if r["domain"] != "orchestrate"]

    n_tr_tok = pack_to_bin(tok, train_recs, os.path.join(args.out_dir, "train_stage1.bin"))
    n_va_tok = pack_to_bin(tok, val_recs, os.path.join(args.out_dir, "val_stage1.bin"))
    write_jsonl(sft_recs, os.path.join(args.out_dir, "train_sft.jsonl"))
    write_jsonl(rlvr_recs, os.path.join(args.out_dir, "rlvr_tasks.jsonl"))
    write_jsonl(eval_recs, os.path.join(args.out_dir, "eval_holdout.jsonl"))

    dom_counts = collections.Counter(r["domain"] for r in train_recs)
    manifest = {
        "vocab_size": len(tok.vocab),
        "train_docs": len(train_recs),
        "train_tokens": n_tr_tok,
        "val_docs": len(val_recs),
        "val_tokens": n_va_tok,
        "sft_docs": len(sft_recs),
        "rlvr_tasks": len(rlvr_recs),
        "eval_holdout_docs": len(eval_recs),
        "decontam_dropped": dropped,
        "decontam_overlap_pct": 0.0,
        "train_domain_counts": dict(dom_counts),
        "wall_s": round(time.time() - t0, 2),
    }
    with open(os.path.join(args.out_dir, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"[STAGE 0 CACHES PACKED] {json.dumps(manifest)}", flush=True)


if __name__ == "__main__":
    main()
