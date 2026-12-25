#!/usr/bin/env python3
"""End-to-End CPU Unit Test Suite for FlagshipLM-3.87B-ARLoop ($0 GPU)."""
import os
import sys
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from model.flagship_arloop import FlagshipARLoopConfig, FlagshipARLoopLM
from optim.muon_clip import MuonClipOptimizer
from eval.verifiers import run_adversarial_fuzz_suite
from train.train_rlvr_dapo_rltt import dapo_rltt_update_step


def test_exact_3p87b_param_count():
    cfg = FlagshipARLoopConfig.from_json(os.path.join(ROOT, "configs/flagship_3p87b_arloop.json"))
    with torch.device("meta"):
        m = FlagshipARLoopLM(cfg)
    p = m.num_params()
    uniq_b = p["unique"] / 1e9
    eff12_b = p["eff_K12"] / 1e9
    assert 3.80 <= uniq_b <= 3.95, f"Unexpected unique params: {uniq_b:.3f}B"
    assert 29.5 <= eff12_b <= 31.5, f"Unexpected K=12 eff params: {eff12_b:.2f}B"
    print(f"[PASS] Exact Meta Param Count: unique={uniq_b:.3f}B | K2={p['eff_K2']/1e9:.2f}B | K4={p['eff_K4']/1e9:.2f}B | K6={p['eff_K6']/1e9:.2f}B | K12={eff12_b:.2f}B")


def test_forward_backward_muonclip_qkclip():
    cfg = FlagshipARLoopConfig(
        vocab_size=256, d_model=128, ffn_dim=384, n_heads=4, n_kv=2, head_dim=32,
        n_prelude=1, n_loop=2, n_coda=1, max_seq_len=64, use_mxfp8_loop_body=True, grad_ckpt=False,
    )
    m = FlagshipARLoopLM(cfg)
    opt = MuonClipOptimizer(m, muon_lr=1e-2, adam_lr=1e-3, qk_clip_tau=100.0)
    x = torch.randint(0, 256, (2, 32))
    y = torch.randint(0, 256, (2, 32))

    # 1. Stage 1 Full BPTT (K=6, LoopRPT aux at k=2,4)
    lg, aux = m(x, K=6, tail_bptt=0, aux_ks=(2, 4), track_qk_max=True)
    assert set(aux.keys()) == {2, 4}
    loss = 0.7 * F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1)) + 0.15 * (
        F.cross_entropy(aux[2].reshape(-1, 256), y.reshape(-1)) + F.cross_entropy(aux[4].reshape(-1, 256), y.reshape(-1))
    )
    opt.zero_grad()
    loss.backward()
    # Force one QK-clip trigger to verify per-head rescaling works cleanly
    m.loop[0].last_max_attn_logits = torch.tensor([50.0, 200.0, 40.0, 150.0])
    info = opt.step()
    assert info["qk_clipped_heads"] >= 2.0, f"QK-Clip failed to trigger: {info}"

    # 2. Stage 2 Tail-BPTT (K=12, tail=4) + YaRN context extension
    m.extend_context(128, yarn_scale=2.0)
    lg2, _ = m(x, K=12, tail_bptt=4)
    loss2 = F.cross_entropy(lg2.reshape(-1, 256), y.reshape(-1))
    opt.zero_grad()
    loss2.backward()
    opt.step()
    print(f"[PASS] Forward/Backward (MXFP8 + ARLoop + Halpern + HyGA + LoopRPT + TailBPTT + QK-Clip={int(info['qk_clipped_heads'])})")


def test_dapo_rltt_step():
    cfg = FlagshipARLoopConfig(
        vocab_size=256, d_model=128, ffn_dim=384, n_heads=4, n_kv=2, head_dim=32,
        n_prelude=1, n_loop=2, n_coda=1, max_seq_len=64, use_mxfp8_loop_body=True, grad_ckpt=False,
    )
    m = FlagshipARLoopLM(cfg)
    m.set_mxfp8(False)  # Matched BF16 RLVR
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4)
    seqs = torch.randint(3, 256, (4, 24))
    rews = torch.tensor([1.0, 0.0, 1.0, 0.0])
    res = dapo_rltt_update_step(m, opt, seqs, p_len=8, rewards=rews, K=6, pad_id=0)
    assert res["applied"] == 1.0
    # Zero-variance group must be skipped by Dynamic Sampling
    res_skip = dapo_rltt_update_step(m, opt, seqs, p_len=8, rewards=torch.zeros(4), K=6, pad_id=0)
    assert res_skip["applied"] == 0.0
    print(f"[PASS] DAPO + RLTT Cross-Loop Update & Dynamic Sampling Skip")


def test_verifiers():
    fuzz = run_adversarial_fuzz_suite()
    assert fuzz["false_positives"] == 0 and fuzz["positive_sanity_ok"], f"Verifier fuzz failed: {fuzz}"
    print(f"[PASS] Hardened Verifiers Fuzz Suite: {fuzz}")


if __name__ == "__main__":
    test_exact_3p87b_param_count()
    test_forward_backward_muonclip_qkclip()
    test_dapo_rltt_step()
    test_verifiers()
    print("=== ALL CPU UNIT TESTS PASSED ===")
