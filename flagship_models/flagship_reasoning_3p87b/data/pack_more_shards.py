#!/usr/bin/env python3
"""Autonomous Multi-Shard Stage 0 Scale-Up Packer ($0 GPU).

Uses our already-trained 65,536-vocab Digit-Locked AdaBPE-Math tokenizer and real MATH-500/AIME
decontamination index to continuously stream, 7-gate vet, and pack additional 50M-token uint32 shards
(train_real_shard_002.bin .. train_real_shard_019.bin -> ~1B+ real vetted tokens) onto local NVMe!
"""
from __future__ import annotations

import array
import json
import os
import sys
import time

import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data.stream_hf_stage0 import extract_text_from_row, fetch_decontam_holdout_texts
from data.vet_and_pack_corpus import DataQualityVetter
from tokenizer.sp_digit_locked import SPDigitLockedTokenizer

# Next wave of shards (starting AFTER the files already packed in shards 000-001!)
EXTRA_SOURCES = [
    ("HuggingFaceTB/finemath", "finemath-4plus/", "math_web_textbook", 1, 8),
    ("open-web-math/open-web-math", "data/", "math_web_textbook", 1, 6),
    ("open-r1/OpenR1-Math-220k", "all/", "verifiable_cot_synthetic", 1, 6),
    ("AI-MO/NuminaMath-CoT", "data/", "verifiable_cot_synthetic", 2, 5),
    ("HuggingFaceFW/fineweb-edu", "sample/10BT/", "general_logic_arc_orchestrate", 1, 3),
]


def main():
    out_dir = "/home/antigravity/flagship_reasoning_3p87b/cache/real_stage0"
    tok = SPDigitLockedTokenizer(os.path.join(out_dir, "digit_locked_adabpe_65k.model"))
    api = HfApi()
    holdout_texts = fetch_decontam_holdout_texts(api, out_dir)
    vetter = DataQualityVetter(holdout_texts=holdout_texts)

    shard_idx = 2
    shard_target = 50_000_000
    max_shards = 20  # up to ~1.0B tokens (~4 GB uint32, well within 85 GB free disk!)
    buf = array.array("I")
    total_new_toks = 0
    t0 = time.time()

    def flush_shard():
        nonlocal shard_idx, buf, total_new_toks
        if not buf:
            return
        sp = os.path.join(out_dir, f"train_real_shard_{shard_idx:03d}.bin")
        with open(sp, "wb") as f:
            buf.tofile(f)
        total_new_toks += len(buf)
        print(
            f"[PACKED] {os.path.basename(sp)} ({len(buf):,} tok | cum_new={total_new_toks:,} | "
            f"vet_kept={vetter.stats['accepted']:,}/{vetter.stats['total_seen']:,} | "
            f"decontam_caught={vetter.stats['drop_q5_decontam_13gram']} | {(time.time()-t0)/60:.1f}m)",
            flush=True,
        )
        buf = array.array("I")
        shard_idx += 1

    for repo, pfx, domain, start_f, end_f in EXTRA_SOURCES:
        if shard_idx >= max_shards:
            break
        try:
            files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet") and f.startswith(pfx))
            chosen = files[start_f:end_f]
            print(f"[SCALE STREAM] {repo} -> {len(chosen)} parquet files", flush=True)
            for fname in chosen:
                if shard_idx >= max_shards:
                    break
                lp = hf_hub_download(repo, fname, repo_type="dataset", local_dir=os.path.join(out_dir, "raw", repo.replace("/", "_")))
                pf = pq.ParquetFile(lp)
                for rg in range(pf.num_row_groups):
                    if shard_idx >= max_shards:
                        break
                    for row in pf.read_row_group(rg).to_pylist():
                        txt = extract_text_from_row(row, domain)
                        ok, _, _ = vetter.vet(txt, domain=domain)
                        if not ok:
                            continue
                        buf.extend(tok.encode(txt, add_bos=True, add_eos=True))
                        if len(buf) >= shard_target:
                            flush_shard()
                try:
                    os.remove(lp)
                except OSError:
                    pass
        except Exception as e:
            print(f"[SCALE WARN] {repo}: {e}", flush=True)

    flush_shard()
    print(f"[SCALE PACK DONE] total_new_tokens={total_new_toks:,} | shards=002..{shard_idx-1:03d} | stats={dict(vetter.stats)}", flush=True)


if __name__ == "__main__":
    main()
