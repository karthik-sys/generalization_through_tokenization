#!/usr/bin/env python3
"""Inference-Time Scaling: GenSelect + TEMPO-Calibrated LoRA-TTT (arXiv:2602.02143 & TEMPO Dec 2026).

1. GenSelect: Samples N diverse candidate solutions at K=6..12, then uses the model itself
   to pairwise/listwise select the best verified candidate (beats majority voting).
2. TEMPO-Calibrated TTT: Adapts lightweight LoRA/Coda parameters on unlabeled test-time prompts
   interleaved with periodic anchor-set recalibration to prevent reward/entropy drift.
"""
from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_genselect_prompt(problem: str, candidates: List[str]) -> str:
    parts = [
        f"Problem: {problem}\n\n"
        f"Below are {len(candidates)} candidate solutions. Carefully verify each step for arithmetic, "
        f"algebraic, and logical soundness, then output ONLY the 1-based index of the single best solution "
        f"inside <answer>INDEX</answer>.\n"
    ]
    for i, c in enumerate(candidates, 1):
        parts.append(f"--- Candidate {i} ---\n{c.strip()}\n")
    parts.append("Which candidate is completely correct? Output <answer>k</answer>:\n")
    return "\n".join(parts)


def select_best_candidate(
    model,
    tok,
    problem: str,
    candidates: List[str],
    K: int = 6,
    device: torch.device = torch.device("cpu"),
) -> Tuple[int, str]:
    """Runs GenSelect reranking over N candidate solutions; returns (0-based winner_idx, winner_text)."""
    import re
    if len(candidates) == 1:
        return 0, candidates[0]
    prompt = build_genselect_prompt(problem, candidates)
    p_ids = tok.encode(prompt, add_bos=True, add_eos=False)
    cur = torch.tensor([p_ids], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        for _ in range(96):
            if cur.shape[1] >= model.cfg.max_seq_len - 1:
                break
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg, _ = model(cur, K=K)
            nxt = lg[:, -1, :].argmax(dim=-1, keepdim=True)
            cur = torch.cat([cur, nxt], dim=1)
            if nxt.item() == tok.eos_id:
                break
    out = tok.decode(cur[0, len(p_ids) :].tolist())
    m = re.search(r"<answer>\s*(\d+)\s*</answer>", out)
    if m:
        idx = int(m.group(1)) - 1
        if 0 <= idx < len(candidates):
            return idx, candidates[idx]
    return 0, candidates[0]


def tempo_ttt_step(
    model: nn.Module,
    opt: torch.optim.Optimizer,
    unlabeled_ids: torch.Tensor,
    anchor_x: torch.Tensor,
    anchor_y: torch.Tensor,
    K: int = 6,
    anchor_weight: float = 0.35,
) -> Dict[str, float]:
    """Single TEMPO-calibrated TTT step: minimizes test-time entropy on confident tokens
    while anchoring to a small labeled calibration set to prevent TTT reward/diversity collapse.
    """
    use_amp = unlabeled_ids.is_cuda
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        lg_u, _ = model(unlabeled_ids, K=K)
        p_u = torch.softmax(lg_u.float(), dim=-1)
        log_p_u = torch.log_softmax(lg_u.float(), dim=-1)
        ent = -(p_u * log_p_u).sum(dim=-1)
        # Only adapt on moderately confident tokens (avoid collapsing uncertain reasoning forks!)
        conf_mask = (ent < 1.5).float()
        loss_u = (ent * conf_mask).sum() / conf_mask.sum().clamp(min=1.0)

        lg_a, _ = model(anchor_x, K=K)
        loss_a = F.cross_entropy(lg_a.float().reshape(-1, lg_a.shape[-1]), anchor_y.reshape(-1))
        loss = (1.0 - anchor_weight) * loss_u + anchor_weight * loss_a

    opt.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    return {"ttt_entropy_loss": round(loss_u.item(), 4), "anchor_ce_loss": round(loss_a.item(), 4)}
