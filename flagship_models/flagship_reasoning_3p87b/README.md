# FlagshipLM-3.87B-ARLoop v2 (Pure-Reasoning From-Scratch)

From-scratch **3.87B unique-parameter** Adaptive Recurrent Loop (`ARLoop`) pure-reasoning language model with **digit-locked 65k AdaBPE tokenization**, **2D Axial Grid-RoPE + Turn Index**, **Gated Inter-Loop Renorm**, **Ouro Adaptive Halting**, and a **7-Domain Precision-First 4-Axis Forensic Reasoning Flywheel**.

## Architecture (`configs/flagship_3p87b_arloop_v2.json`, `model/flagship_arloop.py`)
- **Physical Backbone:** `3,875,160,227` unique parameters (`d_model=3584`, `ffn_dim=11264`, `28Q / 4KV` GQA, `head_dim=128`, `4` prelude + `16` shared looped body + `4` coda = `24` unique layers).
- **Dynamic Test-Time Depth (`8 + 16K` effective layers):**
  - `K = 2` → **40** effective layers (`6.28B` eff. params)
  - `K = 4` → **72** effective layers (`11.10B` eff. params)
  - `K = 6` → **104** effective layers (`15.92B` eff. params)
  - `K = 8` → **136** effective layers (`20.74B` eff. params)
  - `K = 12` → **200** effective layers (`30.38B` eff. params)
- **v2 Upgrades:**
  - **2D Axial Grid-RoPE + Turn Index (`use_grid_rope_2d`):** Encodes `(row, col, turn)` natively inside `<grid>` blocks for ARC-AGI-1, ARC-AGI-2 compositional induction, and ARC-AGI-3 interactive grid planning.
  - **Gated Inter-Loop Renorm (`use_inter_loop_renorm`):** Soft residual normalization stabilizing deep `K=6/8/12` recurrence without collapsing early loops.
  - **Ouro Adaptive Halting Head (`use_ouro_halting`):** Per-token exit confidence head.
  - **Digit-Locked 65k AdaBPE (`tokenizer/`):** Single-digit `0–9` isolation + `<think>`, `<answer>`, `<grid>`, `<tool_call>` control tokens.

## 4-Stage Training Pipeline (4× NVIDIA B200)
1. **Stage 1 — Pretrain (`train/train_pretrain_wsd.py`):** `K=2 → 4 → 6` curriculum on vetted pure-reasoning shards with `MuonClip` + `Liger-CE` + `torchao` FP8 + `torch.compile`.
2. **Stage 2 — 16K Native WSD Cooldown (`train/train_pretrain_wsd.py --stage stage2`):** `K=6` full-BPTT + `aux_ks=(2, 4)` at `16,384` context.
3. **Stage 3 — Pure-Reasoning SFT (`train/train_sft_2stage.py`):** `74,989` loop-scrubbed traces (`12K` ModMath with explicit `(check: ...)` self-checks, `12K` Z3 5-step Gaussian elimination, `19K` ARC-AGI-1/2/3, `25K` OpenR1/NuminaMath, `7.5K` Lean 4 / SymPy / Coding-Offload).
4. **Stage 4 — Execution-Verified RLVR + 4-Axis Forensic Flywheel (`train/train_rlvr_dapo_rltt.py --use-4axis-flywheel`):**
   - **Matched BF16** rollout & learner (`DAPO` clip `[0.20, 0.28]` + `0.15 RLTT` cross-loop credit).
   - **7-Domain 4-Axis Forensic Verifier (`eval/reasoning_4axis_flywheel.py`, `<1 ms/trace`, `$0` API cost, `0.0%` FPR):**
     - Audits ModMath (`raw = a (+|-|*) b = c`, `q*M + r`, `s1..s8`), Z3 Step 3/4/5, ARC-AGI-1/2 grid shape/palette/cell-accuracy, ARC-AGI-3 Agent/Goal/Delta/Manhattan/Action consistency, Lean 4 cheat quarantine (`sorry`/`admit`/`axiom`), and explicit `(check: ...)` assertions while abstaining on free-form LaTeX prose (zero length bias).
     - **Exact tokenizer-aligned `STEP_DRIFT` prefix protection:** protects verified steps `1..k` (`weight=0.0`) and focuses negative advantage (`1.25×`) strictly from the first drifted step onward.
     - **Zero-extra-forward-pass Intra-Group SimPO (`TIER_S > TIER_A`)** + canonical-deduped `online_tier_s_vault.jsonl`.

## Evaluation (`eval/eval_reasoning_suite.py`, `scripts/run_v2_final_benchmarks.sh`)
4-GPU parallel `torchrun` harness supporting `K=4 → 6 → 8 → 12` depth sweeps and zero-oracle **4-Axis Self-Check Weighted Majority Vote (`maj@N`)** across `MATH-500`, `AIME-90`, 6-Domain Holdout (`500`), Disjoint `ARC-2/3` (`300`), and official public `ARC-AGI-1` (`419`) & `ARC-AGI-2` (`167`).
