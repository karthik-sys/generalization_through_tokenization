"""Production MuonClip Hybrid Optimizer (Kimi K2 arXiv:2507.20534 + Gate 2 Verified).

- Muon (5-step Newton-Schulz orthogonalized Nesterov momentum) on all 2D hidden matrices
  with RMS-matched update scaling `0.2 * sqrt(max(out, in))` and decoupled weight decay `0.1`.
- AdamW on embeddings, LM head, RMSNorms, biases, step_emb, and HyGA scalar/head gates.
- Per-head QK-Clip (tau = 100.0): post-step rescales ONLY heads whose max attention logit > tau
  by sqrt(tau / max_logit) on wq & wk rows — self-deactivates cleanly once attention stabilizes.
"""
from __future__ import annotations

import math
from typing import Dict, List

import torch
import torch.nn as nn


@torch.no_grad()
def zeropower_via_newtonschulz5(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    a, b, c = (3.4445, -4.7750, 2.0315)
    orig_dtype = G.dtype
    X = G.to(torch.bfloat16 if G.is_cuda else torch.float32)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(orig_dtype)


class MuonClipOptimizer:
    def __init__(
        self,
        model: nn.Module,
        muon_lr: float = 2e-3,
        adam_lr: float = 3e-4,
        momentum: float = 0.95,
        weight_decay: float = 0.1,
        qk_clip_tau: float = 100.0,
    ):
        self.model = model
        self.base_muon_lr = muon_lr
        self.base_adam_lr = adam_lr
        self.muon_lr = muon_lr
        self.momentum = momentum
        self.weight_decay = weight_decay
        self.qk_clip_tau = qk_clip_tau

        muon_params: List[nn.Parameter] = []
        adam_decay: List[nn.Parameter] = []
        adam_nodecay: List[nn.Parameter] = []

        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            is_emb_or_head = ("tok_emb" in name) or ("lm_head" in name) or ("step_emb" in name) or ("head_gate" in name)
            if p.ndim == 2 and not is_emb_or_head:
                muon_params.append(p)
            elif p.ndim >= 2:
                adam_decay.append(p)
            else:
                adam_nodecay.append(p)

        self.muon_params = muon_params
        self.muon_bufs: Dict[int, torch.Tensor] = {id(p): torch.zeros_like(p) for p in muon_params}
        on_cuda = any(p.is_cuda for p in adam_decay + adam_nodecay)
        self.adam = torch.optim.AdamW(
            [
                {"params": adam_decay, "weight_decay": weight_decay},
                {"params": adam_nodecay, "weight_decay": 0.0},
            ],
            lr=adam_lr,
            betas=(0.9, 0.95),
            eps=1e-8,
            fused=on_cuda,
        )

    def set_lr_scale(self, scale: float) -> None:
        self.muon_lr = self.base_muon_lr * scale
        for g in self.adam.param_groups:
            g["lr"] = self.base_adam_lr * scale

    def zero_grad(self) -> None:
        self.adam.zero_grad(set_to_none=True)
        for p in self.muon_params:
            p.grad = None

    @torch.no_grad()
    def _apply_qk_clip(self) -> int:
        """Per-head QK-Clip (tau=100.0): rescales wq/wk rows only for heads exceeding tau."""
        clipped_heads = 0
        tau = self.qk_clip_tau
        if tau <= 0:
            return 0
        for m in self.model.modules():
            max_lg = getattr(m, "last_max_attn_logits", None)
            if max_lg is None:
                continue
            # max_lg has shape (n_heads,)
            over = max_lg > tau
            if not over.any():
                m.last_max_attn_logits = None
                continue
            nh, nkv, hd = m.nh, m.nkv, m.hd
            rep = nh // nkv
            # Rescale offending Q heads by sqrt(tau / max_lg)
            wq = m.wq.weight.view(nh, hd, -1)
            for h_idx in torch.nonzero(over, as_tuple=False).flatten().tolist():
                eta = math.sqrt(tau / float(max_lg[h_idx].item()))
                wq[h_idx].mul_(eta)
                clipped_heads += 1
            # For each KV group, rescale by min eta across its Q heads if any Q head exceeded tau
            wk = m.wk.weight.view(nkv, hd, -1)
            for kv_idx in range(nkv):
                grp_max = float(max_lg[kv_idx * rep : (kv_idx + 1) * rep].max().item())
                if grp_max > tau:
                    eta_kv = math.sqrt(tau / grp_max)
                    wk[kv_idx].mul_(eta_kv)
            m.last_max_attn_logits = None
        return clipped_heads

    @torch.no_grad()
    def step(self) -> Dict[str, float]:
        self.adam.step()
        for p in self.muon_params:
            g = p.grad
            if g is None:
                continue
            buf = self.muon_bufs[id(p)]
            buf.mul_(self.momentum).add_(g)
            g_nesterov = g + self.momentum * buf
            upd = zeropower_via_newtonschulz5(g_nesterov, steps=5)
            # Kimi K2 RMS-matching factor: 0.2 * sqrt(max(out, in))
            rms_scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1]))
            if self.weight_decay > 0.0:
                p.mul_(1.0 - self.muon_lr * self.weight_decay)
            p.add_(upd, alpha=-self.muon_lr * rms_scale)
        clipped = self._apply_qk_clip()
        return {"qk_clipped_heads": float(clipped), "muon_lr": self.muon_lr}

    def state_dict(self) -> Dict:
        return {
            "adam": self.adam.state_dict(),
            "muon_bufs": [self.muon_bufs[id(p)].cpu() for p in self.muon_params],
            "muon_lr": self.muon_lr,
        }

    def load_state_dict(self, sd: Dict) -> None:
        self.adam.load_state_dict(sd["adam"])
        for p, b in zip(self.muon_params, sd["muon_bufs"]):
            self.muon_bufs[id(p)].copy_(b.to(p.device))
        self.muon_lr = sd.get("muon_lr", self.base_muon_lr)
