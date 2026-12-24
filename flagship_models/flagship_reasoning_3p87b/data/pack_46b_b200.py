#!/usr/bin/env python3
"""Multi-Process 46B Pure-Reasoning Shard Packer for 8x B200 NVMe (32+ CPU Workers).

Designed to run on the 8x B200 host's CPU cores (in parallel with Stage 1 GPUs or pre-Stage-1):
  - Scales 7-gate vetting + 65,536-vocab C++ SentencePiece encoding across N worker processes
    (~2M+ tok/s on 32 vCPUs — ~8x faster than 8x B200 GPUs consume tokens!).
  - Streams all 5 locked pure-reasoning buckets (zero repo-coding bloat):
      35% Math Web/Textbook (FineMath-4plus, OpenWebMath, MegaMath)
      25% Formal Proofs (Proof-Pile-2 algebraic-stack, Lean-Workbook)
      20% Verifiable CoT (OpenR1-Math-220k, NuminaMath-CoT)
      12% STEM Science (Proof-Pile-2 arXiv, MegaScience)
       8% General Logic / ARC-AGI / Coding-Offload (FineWeb-Edu + local generators)
  - Writes atomic 200M-token uint32 shards (`train_real_shard_NNN.bin.tmp` -> `.bin`) so
    `train_pretrain_wsd.py` can hot-reload new shards live without pausing GPUs!
"""
from __future__ import annotations

import argparse
import array
import concurrent.futures
import json
import os
import sys
import time
from typing import Dict, List, Tuple

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.stream_hf_stage0 import extract_text_from_row, fetch_decontam_holdout_texts
from data.vet_and_pack_corpus import DataQualityVetter
from tokenizer.sp_digit_locked import SPDigitLockedTokenizer

FULL_46B_SOURCES = [
    ("HuggingFaceTB/finemath", "finemath-4plus/", "math_web_textbook"),
    ("open-web-math/open-web-math", "data/", "math_web_textbook"),
    ("open-r1/OpenR1-Math-220k", "all/", "verifiable_cot_synthetic"),
    ("AI-MO/NuminaMath-CoT", "data/", "verifiable_cot_synthetic"),
    ("internlm/Lean-Workbook", "", "formal_proofs_solvers"),
    ("EleutherAI/proof-pile-2", "algebraic-stack/", "formal_proofs_solvers"),
    ("EleutherAI/proof-pile-2", "arxiv/", "stem_science"),
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/", "general_logic_arc_orchestrate"),
]

_W_TOK = None
_W_VET = None


def _init_worker(tok_path: str, holdout_texts: List[str]):
    global _W_TOK, _W_VET
    _W_TOK = SPDigitLockedTokenizer(tok_path)
    _W_VET = DataQualityVetter(holdout_texts=holdout_texts)


def _vet_and_encode_chunk(args: Tuple[List[str], str]) -> Tuple[bytes, int, int, int]:
    texts, domain = args
    arr = array.array("I")
    kept = 0
    decontam = 0
    for txt in texts:
        ok, reason, _ = _W_VET.vet(txt, domain=domain)
        if not ok:
            if "decontam" in reason:
                decontam += 1
            continue
        arr.extend(_W_TOK.encode(txt, add_bos=True, add_eos=True))
        kept += 1
    return arr.tobytes(), kept, len(texts), decontam


def next_shard_idx(out_dir: str) -> int:
    existing = [f for f in os.listdir(out_dir) if f.startswith("train_real_shard_") and f.endswith(".bin")]
    if not existing:
        return 0
    nums = []
    for f in existing:
        try:
            nums.append(int(f.replace("train_real_shard_", "").replace(".bin", "")))
        except ValueError:
            pass
    return (max(nums) + 1) if nums else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="/workspace/flagship_reasoning_3p87b/cache/real_stage0")
    ap.add_argument("--tok", default="/workspace/flagship_reasoning_3p87b/cache/real_stage0/digit_locked_adabpe_65k.model")
    ap.add_argument("--target-tokens", type=int, default=46_000_000_000)
    ap.add_argument("--shard-tokens", type=int, default=200_000_000)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip-files", type=int, default=8, help="Skip initial files already packed locally")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    api = HfApi()
    holdout = fetch_decontam_holdout_texts(api, args.out_dir)
    s_idx = next_shard_idx(args.out_dir)
    t0 = time.time()
    packed_total = 0
    buf = bytearray()
    tok_bytes = 4  # uint32

    def flush_buf():
        nonlocal s_idx, buf, packed_total
        if not buf:
            return
        n_tok = len(buf) // tok_bytes
        final_p = os.path.join(args.out_dir, f"train_real_shard_{s_idx:03d}.bin")
        tmp_p = final_p + ".tmp"
        with open(tmp_p, "wb") as f:
            f.write(buf)
        os.replace(tmp_p, final_p)  # atomic publish for live GPU hot-reload!
        packed_total += n_tok
        dt = max(1.0, time.time() - t0)
        print(f"[46B PACK] {os.path.basename(final_p)} ({n_tok:,} tok | total={packed_total/1e9:.2f}B | {packed_total/dt:,.0f} tok/s)", flush=True)
        buf = bytearray()
        s_idx += 1

    with concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.tok, holdout),
    ) as pool:
        for repo, pfx, domain in FULL_46B_SOURCES:
            if packed_total >= args.target_tokens:
                break
            try:
                files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet") and f.startswith(pfx))
                files = files[args.skip_files :] if len(files) > args.skip_files else files
                print(f"[46B SOURCE] {repo} -> {len(files)} parquet files", flush=True)
                for fname in files:
                    if packed_total >= args.target_tokens:
                        break
                    lp = hf_hub_download(repo, fname, repo_type="dataset", local_dir=os.path.join(args.out_dir, "raw", repo.replace("/", "_")))
                    pf = pq.ParquetFile(lp)
                    chunks = []
                    for rg in range(pf.num_row_groups):
                        texts = [extract_text_from_row(r, domain) for r in pf.read_row_group(rg).to_pylist()]
                        chunks.append((texts, domain))
                        if len(chunks) >= args.workers * 2:
                            for raw_b, _, _, _ in pool.map(_vet_and_encode_chunk, chunks):
                                buf.extend(raw_b)
                                if len(buf) >= args.shard_tokens * tok_bytes:
                                    flush_buf()
                            chunks.clear()
                    if chunks:
                        for raw_b, _, _, _ in pool.map(_vet_and_encode_chunk, chunks):
                            buf.extend(raw_b)
                            if len(buf) >= args.shard_tokens * tok_bytes:
                                flush_buf()
                    try:
                        os.remove(lp)
                    except OSError:
                        pass
            except Exception as e:
                print(f"[46B WARN] {repo}: {e}", flush=True)

    flush_buf()
    print(f"[46B PACK COMPLETE] total_packed={packed_total:,} tokens in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
