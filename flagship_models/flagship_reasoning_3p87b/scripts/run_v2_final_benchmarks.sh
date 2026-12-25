#!/usr/bin/env bash
# Turnkey 4-GPU Parallel 2026 Final Benchmark Suite for FlagshipLM-3.87B-ARLoop v2
# Runs full MATH-500, AIME-90, 6-Domain Holdout-500, ARC-2/3 Holdout-300, Official Public
# ARC-AGI-1 (419) & ARC-AGI-2 (167), plus K=4 -> K=6 -> K=8 depth scaling & 4-Axis maj@N.
set -euo pipefail

CKPT="${1:?Usage: $0 <path/to/rlvr_v2_final.pt> [out_dir]}"
OUT_DIR="${2:-/persist/ckpt_3p87b_v2/eval_results}"
ROOT="/persist/flagship_reasoning_3p87b"
CFG="$ROOT/configs/flagship_3p87b_arloop_v2.json"
TOK="$ROOT/cache/real_stage0/digit_locked_adabpe_65k.model"
DATA="$ROOT/cache/real_stage0"

mkdir -p "$OUT_DIR"

# Stage checkpoint once onto fast local NVMe so all 4 ranks load in ~5s
LOCAL_CKPT="/tmp/eval_v2_ckpt.pt"
echo "[BENCH] Staging $CKPT -> $LOCAL_CKPT ..."
cp "$CKPT" "$LOCAL_CKPT"

run_eval() {
  local name="$1"; shift
  echo "=== [BENCH] $name ==="
  torchrun --standalone --nproc_per_node=4 "$ROOT/eval/eval_reasoning_suite.py" \
    --config "$CFG" --tok "$TOK" --ckpt "$LOCAL_CKPT" \
    --out-json "$OUT_DIR/${name}.json" "$@"
}

# 1. Full 500/500 6-Domain Holdout: K=4 (72L) vs K=6 (104L) vs K=8 (136L) depth scaling
run_eval "holdout500_K4_greedy" --eval-jsonl "$DATA/holdout_z3_arc_lean_orch.jsonl" --K 4 --n-samples 1 --temp 0.0 --max-new 1536
run_eval "holdout500_K6_greedy" --eval-jsonl "$DATA/holdout_z3_arc_lean_orch.jsonl" --K 6 --n-samples 1 --temp 0.0 --max-new 1536
run_eval "holdout200_K8_greedy" --eval-jsonl "$DATA/holdout_z3_arc_lean_orch.jsonl" --K 8 --n-samples 1 --temp 0.0 --max-new 1536 --max-items 200

# 2. Disjoint Held-Out ARC-AGI-2 Compositional & ARC-AGI-3 Interactive (300/300)
run_eval "holdout_arc2_arc3_K6_maj4" --eval-jsonl "$DATA/holdout_arc2_arc3_300.jsonl" --K 6 --n-samples 4 --temp 0.6 --max-new 1536

# 3. Official MATH-500 (Full 500/500): K=6 greedy + K=6 maj@4 (4-Axis Self-Check Weighted)
run_eval "math500_K6_maj4" --eval-jsonl "$DATA/math500.jsonl" --K 6 --n-samples 4 --temp 0.6 --max-new 2048

# 4. Official AIME (Full 90/90): K=6 pass@8 & maj@8 (4-Axis Self-Check Weighted)
run_eval "aime90_K6_maj8" --eval-jsonl "$DATA/aime_validation.jsonl" --K 6 --n-samples 8 --temp 0.7 --max-new 2048

# 5. Official Public ARC-AGI-1 (419) & ARC-AGI-2 (167) Evaluation Sets
run_eval "public_arc_agi1_K6_maj4" --eval-jsonl "$DATA/public_arc_agi1_eval.jsonl" --K 6 --n-samples 4 --temp 0.6 --max-new 1536 --max-items 200
run_eval "public_arc_agi2_K6_maj4" --eval-jsonl "$DATA/public_arc_agi2_eval.jsonl" --K 6 --n-samples 4 --temp 0.6 --max-new 1536

# 6. Disjoint Held-Out 3D Spatial Physics, Compact-Obs Action-IR & Persistent Binding (200/200)
run_eval "holdout_spatial3d_K6_maj4" --eval-jsonl "$DATA/holdout_spatial3d_200.jsonl" --K 6 --n-samples 4 --temp 0.6 --max-new 1024

echo "=== [BENCH] ALL 2026 BENCHMARKS COMPLETE -> $OUT_DIR ==="
