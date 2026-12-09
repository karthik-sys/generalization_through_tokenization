# FLAGSHIP-R1 Reasoning Engine — Full Handoff (last 2–3 weeks)

> Everything needed to resume the reasoning program in a new session. Paste this in, or rely on
> the auto-memory (it loads automatically in a new session in this project).

## 0. TL;DR / current state
- **The model:** 777M **looped transformer** — prelude(4) → 16-block tied loop ×K → coda(4), d_model=1536, gpt2 tiktoken, abacus place-embeddings (inert at inference), per-step `step_emb`.
- **The paradigm:** **NL→IR factorization.** A *parser* turns a word problem into intermediate representation (`v1 = 3*4` / `ans = solve: x+2=5`); an *executor* (`exec_ir.py` / `exec_ir2.py` = Python eval + SymPy) runs it. This cleanly separates COMPREHENSION (NL→IR) from COMPUTATION (executor). The executor is a free, perfect verifier.
- **THE core verdict (everything points here):** the wall is **COMPREHENSION / BINDING** — not compute, not selection. The model emits coherent IR with the *wrong setup* on hard problems. Hard-tier accuracy is **coverage-bound** (the parser rarely *produces* a correct setup), which is upstream of any selection/verifier/depth lever.
- **Infra (DO NOT TERMINATE):** pod `hqd7bh0e7g94zb` (A40, CA-MTL-1, idle, ~$0.59/h); volume `wv58o3rlmi` ("flag-persist", 80 GB, CA-MTL-1, region-locked). Everything at `/workspace`. Fresh pods need `pip install tiktoken datasets sympy`.

## 1. Models / checkpoints (all on `/workspace`, volume `wv58o3rlmi`)
| Checkpoint | What it is / score |
|---|---|
| `looped_r1_s60000.pt` | 777M base looped model (pretrained 60k steps/7.37B tok OpenMathReasoning). Reasons in English prose; fails on binding/depth≥3; no clean EOS. USB-backed. |
| `real2_parser_s1000.pt` | **The parser** — base continue-trained on the NL→IR corpus (`nl2ir/real_ids.bin`). gsm8k ~31.7% greedy / 45% pass@6; svamp 77.5; multiarith 87.5; asdiv 87.2 |
| `varkIR_s300.pt` | **Variable-K keeper** (round-robin K2–6). gsm8k 30/32/**35**/34 @ K2/3/4/6 — peak **35% @K4** |
| `vark2_s300.pt` | Variable-K v2 (Poisson μ4, K2–8). Flatter 26→30 across K2–10, no collapse; ~5pp below v1 (wider K dilutes at fixed budget) |
| `criticv3_s150.pt` | **Comprehension critic (on-policy)** — faithfulness verdict ("does IR match text?") |
| `critic_s100.pt` | Comprehension critic v1 (clean-frame negatives) |
| `fulllora_s300.pt` | GSM8K-native (prose + `<<calc:>>` offload). 0→18%, killed the no-EOS wall |
| `selfdistill_lora_s120.pt` | Safe self-distill consolidator (+MultiArith 21 / +ASDiv 24, no regression) |
| **LOST** (`/root` of dead pod): `parser_hard3` (hard-tier taught), the teaching corpus. Rebuildable; base survives. |

Executor: `nl2ir/exec_ir.py` / `exec_ir2.py`. Serving engine with dispatch: `engine2.py`. Variable-K trainer: `full_ft.py` / `full_ft_v2.py`. Eval: `nl2ir/parser_eval.py`, `vark_eval.py`, `eval_hard.py`.

## 2. The 2–3 week journey (chronological, with the finding each step produced)
- **Nov 17** — GSM8K native parse = **open-surface wall** (54% train / 2% test): the model parses in-dist surface forms but not held-out phrasings. `gsm8k_native_parse_is_open_surface_wall`
- **Nov 19** — **Wording-invariance 0.20→0.78** via paraphrase-explosion (diversity, not volume); c1 native-capability audit = real **0.35 not 0.89** (0.89 was harness/reparse gaming); flagship A/B/C decision = B-spine + A-internalize + retrieve. `reasoning_engine_plan`, `c1_native_capability_audit`, `flagship_reasoning_findings_and_abc_decision`
- **Nov 21** — Hybrid e2e v1: **wall = comprehension, not structure** (gsm8k .03, svamp .50). `hybrid_e2e_v1_wrongstructure_wall`
- **Nov 26** — V4 cross-domain router, svamp pass@6 .61. `v4_crossdomain_reasoning_engine`
- **Nov 30** — PRC consolidated spec (orchestrator-offload, 1.5–3B target). `prc_consolidated_spec_and_param_answer`
- **Dec 4** — **SFT regimen collapse**: masked tool-SFT destroys the English-reasoning prior in ~100 steps; 50% replay FAILS; pivot to self-distill + full-loss LoRA + heavy replay. `flagship_sft_regimen_collapse_and_redesign`
- **Dec 5** — MetaMath Fable SFT **regressed 18→10%** (prose-strip); **GSM8K WALL = BINDING not symbolic** — 85.7% solvable by perfect comprehension + calculator; failures are operand-binding ("A=2B,B=4C", "half that much", "every second", 150%). `metamath_fable_v1_prose_strip_regression`, `gsm8k_wall_is_binding_not_symbolic`
- **Dec 6** — **SELECTION wall**: 94% train / 85% test reachable, but heuristic select w/o gold = 1.5%; self-consistency@6 = 0 gain (correct is a minority sample). STaR pipeline built. `gsm8k_selection_wall_and_star_pipeline`
- **Dec 7** — **Self-distill VALIDATED** (no regression, lifts in-dist); **CONVERGENCE**: wall = COVERAGE (pass@6 ~30%) not just selection, base is WIDTH-bound (1536); pod recovery (code on `/workspace` vol not `/root`). `selfdistill_validated_no_regression_lifts_indist`, `gsm8k_coverage_vs_selection_and_convergent_levers`
- **Dec 8** — **EXEC-RL fixed** (parser + exec_ir2 reward 0→0.5); but outcome-only exec-RL = reward-hacking (caught by trace-read); **Geiping 2502.05171 recurrent-depth IS our prelude/loop/coda arch** (code+weights released); hard-tier toolchain + trustworthy baseline (MATH-L1–L5+AQuA: **pass@1 6.4% / pass@8 15.7%**); both PRM/verifier designs rerank WORSE than greedy at 777M (verification = comprehension = same capacity wall). `execrl_fixed_selection_wall_goal_reframe`, `reasoning_research_geiping_recurrent_depth_and_verifier`, `looped_transformer_varK_research`
- **Dec 9 (this session)** — **Variable-K PROVEN** (+5pp, below) and **composite-engine comprehension critic built & forked** (below). `looped_transformer_varK_research`, `comprehension_critic_phase1`

## 3. This session's two results (with numbers, trace-verified)

### 3a. Variable-K loop training WORKS (lever #2)
Fixed-K training can't use extra inference depth; variable-K training unlocks it:

| K | baseline (fixed-K) | varkIR (variable-K) |
|---|---|---|
| 2 | 30% | 30% |
| 3 | 25% | 32% |
| 4 | 24% | **35%** (peak) |
| 6 | **8%** (collapse) | 34% |

Best varkIR (K4, 35%) beats fixed-K best (K2, 30%) by **+5pp** on gsm8k, no new data. **Round-robin K≤6 is the keeper** (Poisson/wider-K was flatter & ~5pp lower). **Depth helps MEDIUM problems only** — on hard (depth≥5) gsm8k it's flat (K2=K4=11%). Research (Parcae/Geiping/Ouro/RecurTrace): don't do sinusoidal/relative step-enc surgery; extend learned step-emb + Poisson is best-supported; no stability constraint needed at our LR (2e-5).

### 3b. Composite-engine comprehension critic — built & forked
Thesis: faithfulness-checking ("does IR match text?") is a *local, easier* task than correctness-checking, so a 777M critic might escape the verifier capacity wall. Built: auto positives (gsm8k `<<>>`→IR) + 144 agent hard-frame minimal pairs + **on-policy negatives (parser's OWN wrong IRs)**.

| Test | Result | Read |
|---|---|---|
| Clean frame pairs (pairwise) | **79.2%** | ✅ faithfulness IS learnable (correctness-verifier never was) |
| v3 on-policy val acc | 0.825 | learned the real error distribution |
| Critic-rerank vs greedy (hard gsm8k) | **10% = 10%** | ❌ no lift |
| Oracle ceiling (pass@K) | **12.5%** (5/40) | only 5/40 hard problems ever get a correct setup to select |

**Conclusion:** the critic is a *validated, real* component, but it **can't crack the hard tier because the hard tier is COVERAGE-bound, not selection-bound** — you can't re-rank a correct setup that was never generated. The critic's home is the **medium tier** (high coverage) as a quality re-ranker.

## 4. The walls (mechanisms — the map)
- **COMPREHENSION / BINDING (dominant).** Wrong relational frame / operand binding. SFT on more data (prose-strip, 51k scale, concept, compositional) all flat/regress. Depth-invariant.
- **SELECTION.** Correct answer is a reachable minority sample; voting/rerank can't rescue a systematically wrong frame; both 777M verifiers rerank worse than greedy.
- **COVERAGE (pass@N).** Correct setup never generated for ~70% of hard problems; a perfect verifier only harvests existing pass@N.
- **EMISSION / EOS.** Base never emits EOS; fixed by full-loss SFT + verify-decode.
- **DISPATCH.** Mis-routes op on novel phrasing; fix = routing-SFT (not more compute).
- **SFT COLLAPSE.** Masked tool-SFT destroys the prose prior in ~100 steps; only self-distill + full-loss + LoRA + heavy replay preserve it.
- **777M CAPACITY CEILING.** gsm8k ~18% greedy / parser ~31.7%; binding ≈ residual-stream bandwidth (1536). True ~80% needs frontier-teacher program-distillation at scale OR a wider base.

## 5. Proven levers (each with its number)
- **NL→IR + deterministic executor** — the whole paradigm (rule parser 32–41% ≫ neural 5% ≫ native 16%; executor guarantees arithmetic).
- **Variable-K** — +5pp gsm8k, loop is load-bearing (K1→K2 DOUBLES 4→8/80).
- **Self-distill (own exec-verified traces)** — non-regressing; +MultiArith 21 / +ASDiv 24; fixes greedy stop.
- **Full-loss (not masked) LoRA SFT** — gsm8k 0→18%, kills no-EOS.
- **Teacher-generate → exec-filter → SFT + replay** — hard-tier MATH pass@1 6.4→11.4, pass@8 15.7→23.6.
- **External-state / tool-offload** — universal (arithmetic + addressing skills → 0.75–1.0 when harness owns state).
- **Verify-decode** — cracks op-DAG length wall (tvm 0.14→0.97).
- **Wording-invariance via paraphrase-explosion** — 0.20→0.78 (~4×).

## 6. Composite engine (validated shape)
`wording-robust front-end → NL→IR parser (varkIR, variable-K depth) → exec_ir executor (free verifier) → critic re-rank [MEDIUM tier only] → separate-served specialists` + KB type-check/retrieval (Phase 3).

## 7. THE next lever (hard tier) = comprehension PRODUCTION
Selection/verification/depth are exhausted at 777M. To lift the hard tier you must make the parser *generate* correct hard setups:
1. **Teach hard comprehension** — rebuild the hard-tier teaching pipeline (teacher-generate correct hard setups → exec-filter → SFT the parser → re-measure **coverage**, not just selection). `metamath_corpus` / `eval_math500` survive on the volume.
2. **Or a wider base** (1536→2048; binding ≈ residual-stream bandwidth).

## 8. How to resume + where everything is
- **Auto-memory loads automatically in a new session.** Key reasoning memory files to read: `comprehension_critic_phase1_2026-12-09`, `looped_transformer_varK_research_2026-12-08`, `reasoning_research_geiping_recurrent_depth_and_verifier_2026-12-08`, `execrl_fixed_selection_wall_goal_reframe_2026-12-08`, `gsm8k_coverage_vs_selection_and_convergent_levers_2026-12-07`, `selfdistill_validated_no_regression_lifts_indist_2026-12-07`, `gsm8k_selection_wall_and_star_pipeline_2026-12-06`, `gsm8k_wall_is_binding_not_symbolic_2026-12-05`, `flagship_sft_regimen_collapse_and_redesign_2026-12-04`, `flagship_reasoning_findings_and_abc_decision_2026-11-19`.
- **Pod** `hqd7bh0e7g94zb` (A40, CA-MTL-1) — keep running; **volume `wv58o3rlmi`** at `/workspace` has all models/scripts/data.
- First decision for the next session: comprehension-production program (hard tier) vs medium-tier critic integration.
