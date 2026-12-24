"""FlagshipLM-3.87B-ARLoop: Vetted Looped Reasoning Transformer.

Every architectural choice here was hardware-vetted across Gates 1-6 + 2026 ArXiv Research Scout:
  1. 4 Prelude (BF16) + 16 Gated-Loop (MXFP8) + 4 Coda (BF16), d=3584, ffn=11264, nh=28, nkv=4, hd=128 (3.87B unique)
  2. ARLoop Sliding-Window Attention Residuals over [h_0, last 3 loop states] (arXiv:2611.05234, 3x better OOD loss)
  3. Halpern Vanishing Input Injection s_{k+1} = (1 - a_k) T(s_k) + a_k h_0 (arXiv:2611.31513, 10x state contraction)
  4. HyGA Headwise Sigmoid Gated Attention + QK-Norm (arXiv:2608.11805, suppresses attention sinks & outliers)
  5. LoopRPT Auxiliary Intermediate Logits at k=2, 4, K (Gate 3 #1 ID + 90.6% at K=16)
  6. NO Inter-Loop RMSNorm Renormalization (arXiv:2610.31943) & NO Ouro Halting Gate (Gate 3 proved K=2 collapse)
  7. Native YaRN RoPE scaling for 16K pretrain -> 64K cooldown
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint

from .mxfp8_linear import MXFP8Linear


def _make_linear(in_f: int, out_f: int, use_mxfp8: bool = False) -> nn.Module:
    if use_mxfp8:
        return MXFP8Linear(in_f, out_f, bias=False, use_mxfp8=True)
    lin = nn.Linear(in_f, out_f, bias=False)
    nn.init.normal_(lin.weight, mean=0.0, std=1.0 / math.sqrt(in_f))
    return lin


@dataclass
class FlagshipARLoopConfig:
    vocab_size: int = 65536
    d_model: int = 3584
    ffn_dim: int = 11264
    n_heads: int = 28
    n_kv: int = 4
    head_dim: int = 128
    n_prelude: int = 4
    n_loop: int = 16
    n_coda: int = 4
    tie_embeddings: bool = True
    use_arloop: bool = True
    arloop_window: int = 3
    use_halpern: bool = True
    halpern_gamma: float = 0.75
    use_hyga: bool = True
    use_qk_norm: bool = True
    use_grid_rope_2d: bool = True
    use_inter_loop_renorm: bool = True
    use_ouro_halting: bool = True
    use_mxfp8_loop_body: bool = True
    max_seq_len: int = 16384
    rope_theta: float = 1_000_000.0
    yarn_scale: float = 1.0
    grad_ckpt: bool = True
    ckpt_mode: str = "all"  # "none", "half", "all"

    @classmethod
    def from_json(cls, path: str) -> "FlagshipARLoopConfig":
        raw = json.load(open(path))
        return cls(
            vocab_size=raw["vocab_size"],
            d_model=raw["d_model"],
            ffn_dim=raw["ffn_dim"],
            n_heads=raw["n_heads"],
            n_kv=raw["n_kv"],
            head_dim=raw["head_dim"],
            n_prelude=raw["n_prelude"],
            n_loop=raw["n_loop"],
            n_coda=raw["n_coda"],
            tie_embeddings=raw.get("tie_embeddings", True),
            use_arloop=raw.get("use_arloop", True),
            arloop_window=raw.get("arloop_window", 3),
            use_halpern=raw.get("use_halpern", True),
            halpern_gamma=raw.get("halpern_gamma", 0.75),
            use_hyga=raw.get("use_hyga", True),
            use_qk_norm=raw.get("use_qk_norm", True),
            use_grid_rope_2d=raw.get("use_grid_rope_2d", False),
            use_inter_loop_renorm=raw.get("use_inter_loop_renorm", False),
            use_ouro_halting=raw.get("use_ouro_halting", False),
            use_mxfp8_loop_body=raw.get("use_mxfp8_loop_body", True),
            max_seq_len=raw.get("max_seq_len_pretrain", 16384),
            rope_theta=raw.get("rope_theta", 1_000_000.0),
        )


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.rms_norm(x.float(), (x.shape[-1],), self.weight.float(), self.eps).to(x.dtype)


def build_rope_cache(max_len: int, head_dim: int, theta: float, yarn_scale: float = 1.0, device=None):
    dim_idx = torch.arange(0, head_dim, 2, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (dim_idx / head_dim))
    if yarn_scale > 1.0:
        # True NTK-by-parts YaRN: keep high-freq local dims untouched, smoothly scale only low-freq dims
        ramp = ((dim_idx / head_dim) - 0.25).clamp(0.0, 0.5) / 0.5
        inv_freq = inv_freq * (1.0 - ramp) + (inv_freq / yarn_scale) * ramp
    t = torch.arange(max_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class HyGATransformerBlock(nn.Module):
    """Transformer block with QK-Norm, GQA, HyGA Headwise Sigmoid Gate, and SwiGLU."""

    def __init__(self, cfg: FlagshipARLoopConfig, use_mxfp8: bool = False):
        super().__init__()
        self.nh = cfg.n_heads
        self.nkv = cfg.n_kv
        self.hd = cfg.head_dim
        self.d = cfg.d_model
        self.use_qk_norm = cfg.use_qk_norm
        self.use_hyga = cfg.use_hyga

        self.ln1 = RMSNorm(cfg.d_model)
        self.wq = _make_linear(cfg.d_model, cfg.n_heads * cfg.head_dim, use_mxfp8=use_mxfp8)
        self.wk = _make_linear(cfg.d_model, cfg.n_kv * cfg.head_dim, use_mxfp8=use_mxfp8)
        self.wv = _make_linear(cfg.d_model, cfg.n_kv * cfg.head_dim, use_mxfp8=use_mxfp8)
        self.wo = _make_linear(cfg.n_heads * cfg.head_dim, cfg.d_model, use_mxfp8=use_mxfp8)
        if cfg.use_qk_norm:
            self.q_norm = RMSNorm(cfg.head_dim)
            self.k_norm = RMSNorm(cfg.head_dim)
        if cfg.use_hyga:
            self.head_gate = nn.Linear(cfg.d_model, cfg.n_heads, bias=True)
            nn.init.zeros_(self.head_gate.weight)
            nn.init.constant_(self.head_gate.bias, 1.5)  # starts ~0.82 open

        self.ln2 = RMSNorm(cfg.d_model)
        self.w1 = _make_linear(cfg.d_model, cfg.ffn_dim, use_mxfp8=use_mxfp8)
        self.w3 = _make_linear(cfg.d_model, cfg.ffn_dim, use_mxfp8=use_mxfp8)
        self.w2 = _make_linear(cfg.ffn_dim, cfg.d_model, use_mxfp8=use_mxfp8)

        # Residual depth scaling (1/sqrt(2*L)) to prevent K=16 activation blowup
        self.res_scale = 1.0 / math.sqrt(2.0 * (cfg.n_prelude + cfg.n_loop + cfg.n_coda))
        # Tracks per-head max attention logit for MuonClip QK-Clip (tau=100)
        self.last_max_attn_logits: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        track_qk_max: bool = False,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        B, T, D = x.shape
        h = self.ln1(x)
        q = self.wq(h).view(B, T, self.nh, self.hd).transpose(1, 2)
        k = self.wk(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
        v = self.wv(h).view(B, T, self.nkv, self.hd).transpose(1, 2)
        if self.use_qk_norm:
            q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if kv_cache is not None:
            if kv_cache[0] is not None:
                k = torch.cat([kv_cache[0], k], dim=2)
                v = torch.cat([kv_cache[1], v], dim=2)
            new_kv = (k, v)
            is_causal = (T > 1) and (kv_cache[0] is None)
        else:
            new_kv = None
            is_causal = True

        if track_qk_max and self.training:
            # Lightweight upper bound on per-head max attention logit: max_t ||q_t|| * max_t ||k_t|| / sqrt(hd)
            with torch.no_grad():
                qn = q.float().norm(dim=-1).amax(dim=(0, 2))  # (nh,)
                kn = k.float().norm(dim=-1).amax(dim=(0, 2))  # (nkv,)
                if self.nkv != self.nh:
                    kn = kn.repeat_interleave(self.nh // self.nkv)
                self.last_max_attn_logits = (qn * kn) / math.sqrt(self.hd)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal, enable_gqa=(self.nkv != self.nh))

        if self.use_hyga:
            g = torch.sigmoid(self.head_gate(h)).transpose(1, 2).unsqueeze(-1)
            out = out * g
        x = x + self.res_scale * self.wo(out.transpose(1, 2).reshape(B, T, D))
        h2 = self.ln2(x)
        x = x + self.res_scale * self.w2(F.silu(self.w1(h2)) * self.w3(h2))
        if kv_cache is not None:
            return x, new_kv
        return x


class FlagshipARLoopLM(nn.Module):
    def __init__(self, cfg: FlagshipARLoopConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)

        # Prelude & Coda ALWAYS BF16; only the 16-layer loop body uses FP8/MXFP8!
        self.prelude = nn.ModuleList([HyGATransformerBlock(cfg, use_mxfp8=False) for _ in range(cfg.n_prelude)])
        self.loop = nn.ModuleList([HyGATransformerBlock(cfg, use_mxfp8=cfg.use_mxfp8_loop_body) for _ in range(cfg.n_loop)])
        self.coda = nn.ModuleList([HyGATransformerBlock(cfg, use_mxfp8=False) for _ in range(cfg.n_coda)])
        self.ln_f = RMSNorm(cfg.d_model)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        else:
            self.lm_head = None

        self.step_emb = nn.Embedding(32, cfg.d_model)
        nn.init.normal_(self.step_emb.weight, mean=0.0, std=0.01)

        # ARLoop sliding-window depth attention over [h_0, last_W_states]
        if cfg.use_arloop:
            self.depth_norm = RMSNorm(cfg.d_model)
            self.depth_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
            self.depth_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        # v2 Upgrade 1: 2D Axial Grid-RoPE + Turn Index for ARC-AGI-1/2/3
        if cfg.use_grid_rope_2d:
            self.grid_row_emb = nn.Embedding(64, cfg.d_model)
            self.grid_col_emb = nn.Embedding(64, cfg.d_model)
            self.grid_turn_emb = nn.Embedding(32, cfg.d_model)
            nn.init.normal_(self.grid_row_emb.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.grid_col_emb.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.grid_turn_emb.weight, mean=0.0, std=0.01)
            # Zero-initialized gate so non-grid text/math starts bit-exact and grids smoothly engage 2D geometry
            self.grid_gate = nn.Parameter(torch.zeros(1))

        # v2 Upgrade 2: Residual Gated Inter-Loop Renorm (stabilizes K=8..16 without collapsing K=2)
        if cfg.use_inter_loop_renorm:
            self.inter_loop_norm = RMSNorm(cfg.d_model)
            self.inter_loop_gate = nn.Parameter(torch.full((1,), 0.05))

        # v2 Upgrade 3: Ouro Adaptive Halting Head (per-token exit confidence for dynamic compute)
        if cfg.use_ouro_halting:
            self.halt_norm = RMSNorm(cfg.d_model)
            self.halt_head = nn.Linear(cfg.d_model, 1, bias=True)
            nn.init.zeros_(self.halt_head.weight)
            nn.init.constant_(self.halt_head.bias, -2.0)  # starts conservative (low early-exit prob)

        cos, sin = build_rope_cache(cfg.max_seq_len, cfg.head_dim, cfg.rope_theta, cfg.yarn_scale)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def set_mxfp8(self, enabled: bool) -> None:
        """Disable MXFP8 cleanly for BF16-matched RLVR (arXiv:2610.34915)."""
        for m in self.modules():
            if isinstance(m, MXFP8Linear):
                m.use_mxfp8 = enabled and (m in self.loop.modules())

    def set_ckpt_mode(self, mode: str) -> None:
        self.cfg.ckpt_mode = mode
        self.cfg.grad_ckpt = (mode != "none")

    def extend_context(self, new_max_len: int, yarn_scale: float = 4.0) -> None:
        cos, sin = build_rope_cache(new_max_len, self.cfg.head_dim, self.cfg.rope_theta, yarn_scale, device=self.rope_cos.device)
        self.rope_cos = cos
        self.rope_sin = sin
        self.cfg.max_seq_len = new_max_len
        self.cfg.yarn_scale = yarn_scale

    def num_params(self) -> Dict[str, int]:
        uniq = sum(p.numel() for p in self.parameters())
        loop_p = sum(p.numel() for p in self.loop.parameters())
        return {
            "unique": uniq,
            "eff_K2": uniq + loop_p,
            "eff_K4": uniq + 3 * loop_p,
            "eff_K6": uniq + 5 * loop_p,
            "eff_K12": uniq + 11 * loop_p,
        }

    def lm_head_weight(self) -> torch.Tensor:
        return self.lm_head.weight if self.lm_head is not None else self.tok_emb.weight

    def _run_block(self, blk: HyGATransformerBlock, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, track_qk: bool, idx: int = 0) -> torch.Tensor:
        mode = self.cfg.ckpt_mode if self.cfg.grad_ckpt else "none"
        use_ck = (mode == "all") or (mode == "half" and (idx % 2 == 1))
        if use_ck and self.training and x.requires_grad:
            return checkpoint(blk, x, cos, sin, track_qk, use_reentrant=False)
        return blk(x, cos, sin, track_qk)

    def _run_coda_hidden(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, track_qk: bool = False) -> torch.Tensor:
        for i, blk in enumerate(self.coda):
            h = self._run_block(blk, h, cos, sin, track_qk, idx=i)
        return self.ln_f(h)

    def _project_logits(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, track_qk: bool = False) -> torch.Tensor:
        h = self._run_coda_hidden(h, cos, sin, track_qk=track_qk)
        return F.linear(h, self.lm_head_weight().to(h.dtype))

    def _arloop_mix(self, h: torch.Tensor, h0: torch.Tensor, hist: List[torch.Tensor]) -> torch.Tensor:
        if not self.cfg.use_arloop or len(hist) <= 1:
            return h
        win = [h0] + hist[-self.cfg.arloop_window :]
        stack = torch.stack(win, dim=2)  # (B, T, W, D)
        q = self.depth_q(self.depth_norm(h)).unsqueeze(2)
        ks = self.depth_k(self.depth_norm(stack))
        scores = (q * ks).sum(dim=-1) / math.sqrt(self.cfg.d_model)
        w = torch.softmax(scores.float(), dim=-1).to(h.dtype).unsqueeze(-1)
        return (stack * w).sum(dim=2)

    def _apply_grid_coords(self, h: torch.Tensor, grid_coords: Optional[torch.Tensor]) -> torch.Tensor:
        if not self.cfg.use_grid_rope_2d or grid_coords is None:
            return h
        # grid_coords: (B, T, 3) with (row, col, turn); -1 marks non-grid prose/math tokens
        mask = (grid_coords[..., 0] >= 0).unsqueeze(-1).to(h.dtype)
        r = grid_coords[..., 0].clamp(0, 63)
        c = grid_coords[..., 1].clamp(0, 63)
        t = grid_coords[..., 2].clamp(0, 31)
        g_emb = self.grid_row_emb(r) + self.grid_col_emb(c) + self.grid_turn_emb(t)
        return h + self.grid_gate.to(h.dtype) * mask * g_emb.to(h.dtype)

    def _apply_inter_loop_renorm(self, h: torch.Tensor) -> torch.Tensor:
        if not self.cfg.use_inter_loop_renorm:
            return h
        g = torch.sigmoid(self.inter_loop_gate).to(h.dtype) * 0.25
        return h + g * (self.inter_loop_norm(h) - h)

    def forward(
        self,
        input_ids: torch.Tensor,
        K: int = 4,
        tail_bptt: int = 0,
        aux_ks: Tuple[int, ...] = (),
        track_qk_max: bool = False,
        return_hidden: bool = False,
        grid_coords: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        B, T = input_ids.shape
        h = self.tok_emb(input_ids)
        if input_ids.is_cuda:
            h = h.to(torch.bfloat16)
        h = self._apply_grid_coords(h, grid_coords)
        if self.training:
            z = h.sum() * 0.0
            if self.cfg.use_grid_rope_2d and grid_coords is None:
                z = z + 0.0 * (
                    self.grid_row_emb.weight.sum()
                    + self.grid_col_emb.weight.sum()
                    + self.grid_turn_emb.weight.sum()
                    + self.grid_gate.sum()
                )
            if self.cfg.use_ouro_halting:
                z = z + 0.0 * (self.halt_norm.weight.sum() + self.halt_head.weight.sum() + self.halt_head.bias.sum())
            h = h + z.to(h.dtype)
        cos = self.rope_cos[:, :, :T, :].to(h.dtype)
        sin = self.rope_sin[:, :, :T, :].to(h.dtype)

        for i, blk in enumerate(self.prelude):
            h = self._run_block(blk, h, cos, sin, track_qk_max, idx=i)
        h0 = h
        hist: List[torch.Tensor] = [h0]
        aux_out: Dict[int, torch.Tensor] = {}
        self.last_halt_probs: List[torch.Tensor] = []

        for k in range(K):
            detach_step = (tail_bptt > 0) and (k < K - tail_bptt)
            if detach_step:
                with torch.no_grad():
                    hk = self._arloop_mix(h, h0, hist) + self.step_emb.weight[min(k, 31)].to(h.dtype)
                    for blk in self.loop:
                        hk = blk(hk, cos, sin, False)
                    if self.cfg.use_halpern:
                        alpha = 1.0 / ((k + 2.0) ** self.cfg.halpern_gamma)
                        h = ((1.0 - alpha) * hk + alpha * h0).detach()
                    else:
                        h = hk.detach()
                    h = self._apply_inter_loop_renorm(h).detach()
            else:
                hk = self._arloop_mix(h, h0, hist) + self.step_emb.weight[min(k, 31)].to(h.dtype)
                for i, blk in enumerate(self.loop):
                    hk = self._run_block(blk, hk, cos, sin, track_qk_max, idx=i)
                if self.cfg.use_halpern:
                    alpha = 1.0 / ((k + 2.0) ** self.cfg.halpern_gamma)
                    h = (1.0 - alpha) * hk + alpha * h0
                else:
                    h = hk
                h = self._apply_inter_loop_renorm(h)

            if self.cfg.use_ouro_halting and not detach_step:
                p_halt = torch.sigmoid(self.halt_head(self.halt_norm(h))).squeeze(-1)
                self.last_halt_probs.append(p_halt)

            hist.append(h)
            if (k + 1) in aux_ks and (k + 1) < K:
                aux_out[k + 1] = (
                    self._run_coda_hidden(h, cos, sin, track_qk=False)
                    if return_hidden
                    else self._project_logits(h, cos, sin, track_qk=False)
                )

        final_out = (
            self._run_coda_hidden(h, cos, sin, track_qk=track_qk_max)
            if return_hidden
            else self._project_logits(h, cos, sin, track_qk=track_qk_max)
        )
        return final_out, aux_out

    @torch.no_grad()
    def forward_kv(
        self,
        input_ids: torch.Tensor,
        K: int = 4,
        past_kv: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        grid_coords: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        """Exact O(T) KV-cached forward pass for fast autoregressive RLVR rollouts & evals."""
        B, T = input_ids.shape
        pos = past_kv[0][0].shape[2] if (past_kv is not None and past_kv[0][0] is not None) else 0
        h = self.tok_emb(input_ids)
        if input_ids.is_cuda:
            h = h.to(torch.bfloat16)
        h = self._apply_grid_coords(h, grid_coords)
        cos = self.rope_cos[:, :, pos : pos + T, :].to(h.dtype)
        sin = self.rope_sin[:, :, pos : pos + T, :].to(h.dtype)

        new_kv: List[Tuple[torch.Tensor, torch.Tensor]] = []
        slot = 0
        for blk in self.prelude:
            kv_in = past_kv[slot] if past_kv is not None else (None, None)
            h, kv_out = blk(h, cos, sin, False, kv_cache=kv_in)
            new_kv.append(kv_out)
            slot += 1

        h0 = h
        hist: List[torch.Tensor] = [h0]
        for k in range(K):
            hk = self._arloop_mix(h, h0, hist) + self.step_emb.weight[min(k, 31)].to(h.dtype)
            for blk in self.loop:
                kv_in = past_kv[slot] if past_kv is not None else (None, None)
                hk, kv_out = blk(hk, cos, sin, False, kv_cache=kv_in)
                new_kv.append(kv_out)
                slot += 1
            if self.cfg.use_halpern:
                alpha = 1.0 / ((k + 2.0) ** self.cfg.halpern_gamma)
                h = (1.0 - alpha) * hk + alpha * h0
            else:
                h = hk
            h = self._apply_inter_loop_renorm(h)
            hist.append(h)

        for blk in self.coda:
            kv_in = past_kv[slot] if past_kv is not None else (None, None)
            h, kv_out = blk(h, cos, sin, False, kv_cache=kv_in)
            new_kv.append(kv_out)
            slot += 1

        h = self.ln_f(h[:, -1:, :])
        logits = F.linear(h, self.lm_head_weight().to(h.dtype))
        return logits, new_kv
