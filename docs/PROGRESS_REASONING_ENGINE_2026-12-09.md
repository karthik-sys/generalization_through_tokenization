# FLAGSHIP-R1 Reasoning Engine — Session Progress & Handoff (2026-12-09)

> Portable progress write-up. Paste into a new session for full context. The campaign's
> auto-memory (`MEMORY.md` + `memory/*.md`) also auto-loads in a new session in this project.

## 0. Current state (as of this handoff)
- **Nothing running.** The reasoning pod is idle (GPU 0%).
- **Reasoning pod:** `hqd7bh0e7g94zb` (A40, CA-MTL-1, ~$0.59/h) — **idle but still billing**. Mounts the reasoning volume.
- **Reasoning volume:** `wv58o3rlmi` ("flag-persist", 80 GB, CA-MTL-1, region-locked). All scripts/data/checkpoints live here at `/workspace`. ~72% full after cleanup.
- **Separate program:** A100 pod `c95hpouwmnlbpa` (EU-RO-1) runs the *code-model* `train_16k` job — unrelated to this thread, left untouched.
- To resume: start/attach a CA-MTL-1 GPU pod with volume `wv58o3rlmi` at `/workspace`; `pip install tiktoken datasets sympy` (fresh pods lack them).

## 1. What this session accomplished
1. **Disaster recovery.** The original flagship A40 was terminated; its ephemeral `/root` work was lost. Recovered everything from the persistent volume `wv58o3rlmi` (base models + scripts survived). Freed ~25 GB of superseded checkpoints.
2. **Lever #2 — variable-K loop training — PROVEN.** Continue-trained the parser with K cycled during training so inference-time loop depth becomes usable.
3. **Composite reasoning engine — Phase 1 built & forked.** Designed a comprehension-gated engine and built/tested its new component (a comprehension critic) end-to-end.

## 2. Key models / checkpoints (all on `/workspace`, volume `wv58o3rlmi`)
| Checkpoint | What it is |
|---|---|
| `looped_r1_s60000.pt` | 777M base looped transformer (prelude4→16-block tied loop×K→coda4, d1536, gpt2 vocab) |
| `real2_parser_s1000.pt` | **The parser** — 777M continue-trained on NL→IR corpus (`v1=3*4` / `ans=...`). gsm8k ~31.7% greedy |
| `varkIR_s300.pt` | **Variable-K keeper** — parser + variable-K (round-robin K2–6). gsm8k peaks **35% @K4** |
| `criticv3_s150.pt` | **Comprehension critic (v3, on-policy)** — faithfulness verdict head on the parser |
| `critic_s100.pt` | Comprehension critic v2 (clean-frame negatives) |
| `fulllora_s300.pt` | GSM8K-native (prose+calculator), no-EOS wall fixed |
| `selfdistill_lora_s120.pt` | Safe self-distill consolidator |

Executor: `nl2ir/exec_ir.py` / `exec_ir2.py` (Python+SymPy — the free, perfect verifier). Serving engine: `engine2.py`.

## 3. Findings (with numbers — all trace-verified)

### 3a. Variable-K loop training WORKS (lever #2)
Fixed-K training collapses with inference depth; variable-K training fixes it:

| K | baseline (fixed-K) | varkIR (variable-K) |
|---|---|---|
| 2 | 30% | 30% |
| 3 | 25% | 32% |
| 4 | 24% | **35%** (peak) |
| 6 | **8%** (collapse) | 34% |

- Best varkIR (K4, 35%) beats fixed-K base's best (K2, 30%) by **+5pp** on gsm8k, no new data.
- v2 (Poisson μ=4, wider K≤8): flatter, ~5pp below v1 everywhere, but holds flat to K=10 (26→30, no collapse). **Simple round-robin K≤6 is the keeper.**
- **Depth helps MEDIUM problems, NOT hard ones.** On hard (depth≥5) gsm8k: K2=K4=11%, K6=10% — flat. More loops can't fix a wrong problem *setup*.
- Research (Parcae/Geiping/Ouro/RecurTrace, 2 agents): don't do sinusoidal/relative step-enc surgery (unproven/risky); extending the learned step-emb table + Poisson is best-supported. No stability constraint needed at our LR (2e-5 ≪ divergence ~4–6e-4).

### 3b. Composite engine Phase 1 — comprehension critic
**Thesis (from research):** faithfulness-checking ("does this IR match the text?") is a *local, easier* task than correctness-checking, so a 777M critic might escape the capacity wall that made prior correctness-verifiers rerank *worse* than greedy.

Built: auto positives (gsm8k `<<>>`→IR) + 144 agent-generated hard-frame minimal pairs + on-policy negatives (varkIR's *own* wrong IRs). Trained critic v2 (clean) and v3 (on-policy).

| Test | Result | Read |
|---|---|---|
| Clean frame pairs (pairwise) | **79.2%** | ✅ faithfulness IS learnable (correctness-verifier never was) |
| v3 on-policy val acc | 0.825 | learned the real (harder) error distribution |
| Critic-rerank vs greedy, hard gsm8k | **10% = 10%** | ❌ no lift |
| Oracle ceiling (pass@K) | **12.5%** | only 5/40 hard problems *ever* get a correct setup in the candidate set |

**Conclusion:** the critic is a *validated, real* component — but it **can't crack the hard tier because the hard tier is COVERAGE-bound, not selection-bound.** You can't re-rank a correct setup that was never generated. The critic belongs on the **medium tier** (high coverage) as a quality re-ranker/gate.

## 4. The through-line / core insight
**The wall is COMPREHENSION/BINDING, not compute, and not selection.** On hard problems the parser emits coherent IR with the *wrong setup* (e.g. "every second glass 60%" → treats all at 60%; overtime structure unbound). Every compute lever (variable-K depth) and every selection lever (critic rerank, prior verifiers) bottoms out here, because the bottleneck is *producing* a correct setup, upstream of selecting one.

## 5. The composite engine (validated shape)
`wording-robust front-end → NL→IR parser (varkIR, variable-K depth) → exec_ir executor (free verifier) → critic re-rank [MEDIUM tier only] → separate-served specialists`, + KB type-check/retrieval (Phase 3).

## 6. THE next lever (hard tier) — comprehension PRODUCTION
Selection/verification is exhausted at 777M. To lift the hard tier you must make the parser *generate* correct hard setups:
- **Teach hard comprehension** (rebuild the lost hard-tier teaching pipeline; `metamath_corpus`/`eval_math500` survive on the volume): teacher-generate correct hard setups → exec-filter → SFT the parser → re-measure *coverage* (pass@K), not just selection.
- **Or a wider base** (1536→2048; binding ≈ residual-stream bandwidth — the inventory's verdict).

## 7. How to resume in a new session
1. Auto-memory loads automatically (gives this context). Key memory files: `comprehension_critic_phase1_2026-12-09`, `looped_transformer_varK_research_2026-12-08`, `execrl_fixed_selection_wall_goal_reframe_2026-12-08`, `gsm8k_wall_is_binding_not_symbolic_2026-12-05`.
2. Reconnect the CA-MTL-1 pod + volume `wv58o3rlmi`; everything is at `/workspace`.
3. Decide: comprehension-production program (hard tier) vs medium-tier critic integration.
