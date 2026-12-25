#!/usr/bin/env bash
# Turnkey 8x B200 Launch Runbook for FlagshipLM-3.87B-ARLoop (Stages 1 -> 4 + 2026 Benchmarks)
set -euo pipefail

ROOT="${ROOT:-/workspace/flagship_reasoning_3p87b}"
CACHE="${CACHE:-$ROOT/cache/real_stage0}"
BENCH="${BENCH:-$ROOT/eval/benchmarks}"
CKPT_DIR="${CKPT_DIR:-/workspace/ckpt_3p87b}"
mkdir -p "$CKPT_DIR" "$CKPT_DIR/logs"

echo "=== 0. Pre-Flight GPU Unit Tests & Deps ==="
pip install -q sentencepiece pyarrow huggingface_hub sympy z3-solver
python3 -u "$ROOT/tests/test_all_cpu.py"

echo "=== 0b. Starting Background 16-Worker 46B Shard Packer (Zero GPU Wait!) ==="
nohup python3 -u "$ROOT/data/pack_46b_b200.py" \
  --out-dir "$CACHE" \
  --tok "$CACHE/digit_locked_adabpe_65k.model" \
  --workers 16 --target-tokens 46000000000 \
  > "$CKPT_DIR/logs/pack_46b.log" 2>&1 &
PACK_PID=$!
echo "Background 46B shard packer PID=$PACK_PID"

echo "=== 1. Stage 1 — Flat WSD Base Pretrain (8x B200, 16K ctx, Full BPTT K=2->4->6, MXFP8 body) ==="
torchrun --nproc_per_node=8 "$ROOT/train/train_pretrain_wsd.py" \
  --config "$ROOT/configs/flagship_3p87b_arloop.json" \
  --stage stage1 \
  --train-bin "$CACHE/train_real_shard_*.bin" \
  --val-bin "$CACHE/val_real.bin" \
  --out-dir "$CKPT_DIR" \
  --seq-len 16384 --micro-bs 2 --grad-accum 4 --steps 20000 --save-every 2000 --val-every 250 \
  2>&1 | tee "$CKPT_DIR/logs/stage1_wsd.log"

echo "=== 2. Stage 2 — 64K YaRN Cooldown (Tail-BPTT=4, K=8->12) ==="
torchrun --nproc_per_node=8 "$ROOT/train/train_pretrain_wsd.py" \
  --config "$ROOT/configs/flagship_3p87b_arloop.json" \
  --stage stage2 \
  --init-ckpt "$CKPT_DIR/stage1_step20000.pt" \
  --train-bin "$CACHE/train_real_shard_*.bin" \
  --val-bin "$CACHE/val_real.bin" \
  --out-dir "$CKPT_DIR" \
  --seq-len 65536 --micro-bs 1 --grad-accum 8 --steps 4000 --save-every 1000 --val-every 200 \
  2>&1 | tee "$CKPT_DIR/logs/stage2_cooldown.log"

echo "=== 3. Stage 3 — 2-Stage Pure-Reasoning & Coding-Offload SFT ==="
python3 -u "$ROOT/train/train_sft_2stage.py" \
  --config "$ROOT/configs/flagship_3p87b_arloop.json" \
  --tok "$CACHE/digit_locked_adabpe_65k.model" \
  --sft-jsonl "$CACHE/real_sft.jsonl" \
  --init-ckpt "$CKPT_DIR/stage2_step4000.pt" \
  --out-ckpt "$CKPT_DIR/sft_stage3_final.pt" \
  --steps 2000 --batch-size 4 --max-len 8192 --K 6 \
  2>&1 | tee "$CKPT_DIR/logs/stage3_sft.log"

echo "=== 4. Stage 4 — Execution-Verified RLVR (DAPO + 0.15 RLTT, Matched BF16) ==="
python3 -u "$ROOT/train/train_rlvr_dapo_rltt.py" \
  --config "$ROOT/configs/flagship_3p87b_arloop.json" \
  --tok "$CACHE/digit_locked_adabpe_65k.model" \
  --tasks-jsonl "$CACHE/real_rlvr.jsonl" \
  --init-ckpt "$CKPT_DIR/sft_stage3_final.pt" \
  --out-ckpt "$CKPT_DIR/rlvr_stage4_final.pt" \
  --steps 3500 --G 8 --K 6 --max-new 2048 \
  2>&1 | tee "$CKPT_DIR/logs/stage4_rlvr.log"

echo "=== 5. Final 2026 Benchmark Evaluation (MATH-500, AIME, Z3/ARC/Lean4/Orch) ==="
for bname in math500 aime_validation holdout_z3_arc_lean_orch; do
  python3 -u "$ROOT/eval/eval_reasoning_suite.py" \
    --config "$ROOT/configs/flagship_3p87b_arloop.json" \
    --tok "$CACHE/digit_locked_adabpe_65k.model" \
    --ckpt "$CKPT_DIR/rlvr_stage4_final.pt" \
    --eval-jsonl "$BENCH/${bname}.jsonl" \
    --K 6 --n-samples 8 --temp 0.7 \
    --out-json "$CKPT_DIR/logs/eval_${bname}_K6.json"
done
