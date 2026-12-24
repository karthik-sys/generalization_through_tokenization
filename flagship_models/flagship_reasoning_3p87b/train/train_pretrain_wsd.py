#!/usr/bin/env python3
"""Stages 1 & 2: Production WSD Pretraining & 64K Long-Context Cooldown for FlagshipLM-3.87B-ARLoop.

Supports single-GPU or multi-GPU DDP (`torchrun --nproc_per_node=8 train/train_pretrain_wsd.py ...`):
  - Stage 1 (Flat WSD): 16K ctx, Full BPTT K=2->4->6, LoopRPT aux loss at k=2,4,K, MuonClip (tau=100), MXFP8 loop body
  - Stage 2 (Cooldown): 32K->64K YaRN ctx, Tail-BPTT (tail=4) at K=8->12, linear LR decay
  - Streams zero-padding packed uint32 memmap .bin shards from Stage 0 cache.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from typing import Tuple

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.flagship_arloop import FlagshipARLoopConfig, FlagshipARLoopLM
from optim.muon_clip import MuonClipOptimizer


class MemmapBinDataset:
    def __init__(self, bin_pattern: str, seq_len: int, seed: int = 2026):
        self.bin_pattern = bin_pattern
        self.seq_len = seq_len
        self.rng = np.random.default_rng(seed)
        self.paths: list = []
        self.shards: list = []
        self.probs = None
        self.n_tokens = 0
        self.refresh()

    def refresh(self) -> int:
        """Hot-reloads any newly published atomic .bin shards from pack_46b_b200.py without pausing GPUs."""
        import glob
        paths = sorted(glob.glob(self.bin_pattern)) if any(c in self.bin_pattern for c in "*?[") else [self.bin_pattern]
        if paths == self.paths and self.shards:
            return len(self.shards)
        assert paths, f"No .bin shards matched: {self.bin_pattern}"
        self.paths = paths
        self.shards = [np.memmap(p, dtype=np.uint32, mode="r") for p in paths]
        weights = np.array([max(0, len(s) - self.seq_len - 2) for s in self.shards], dtype=np.float64)
        assert weights.sum() > 0, f"Shards too small for seq_len={self.seq_len}"
        self.probs = weights / weights.sum()
        self.n_tokens = sum(len(s) for s in self.shards)
        return len(self.shards)

    def sample_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        s_idxs = self.rng.choice(len(self.shards), size=batch_size, p=self.probs)
        for si in s_idxs:
            sh = self.shards[si]
            st = int(self.rng.integers(0, len(sh) - self.seq_len - 1))
            xs.append(sh[st : st + self.seq_len].astype(np.int64))
            ys.append(sh[st + 1 : st + 1 + self.seq_len].astype(np.int64))
        return torch.from_numpy(np.stack(xs)).to(device, non_blocking=True), torch.from_numpy(np.stack(ys)).to(device, non_blocking=True)


def wsd_lr_scale(step: int, total_steps: int, stage: str, warmup_frac: float = 0.05) -> float:
    w_steps = max(1, int(total_steps * warmup_frac))
    if stage == "stage1":
        return min(1.0, step / w_steps)
    else:
        if step <= w_steps:
            return step / w_steps
        frac = (step - w_steps) / max(1, total_steps - w_steps)
        return max(0.05, 1.0 - 0.95 * frac)


def pick_k_and_tail(step: int, total_steps: int, stage: str, k4_step: int = 0, k6_step: int = 0) -> Tuple[int, int]:
    if stage == "stage1":
        if k4_step > 0 or k6_step > 0:
            if k6_step > 0 and step > k6_step:
                return 6, 0
            if k4_step > 0 and step > k4_step:
                return 4, 0
            return 2, 0
        frac = step / max(1, total_steps)
        if frac <= 0.35:
            return 2, 0
        elif frac <= 0.70:
            return 4, 0
        return 6, 0
    else:
        frac = step / max(1, total_steps)
        return (8, 4) if frac <= 0.50 else (12, 4)


@torch.no_grad()
def eval_val_loss(model: FlagshipARLoopLM, va_ds: MemmapBinDataset, device: torch.device, K: int, n_batches: int = 4, liger_ce=None) -> float:
    model.eval()
    tot = 0.0
    for _ in range(n_batches):
        x, y = va_ds.sample_batch(1, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if liger_ce is not None:
                h_fin, _ = model(x, K=K, tail_bptt=0, return_hidden=True)
                w_head = model.lm_head_weight().to(h_fin.dtype)
                tot += liger_ce(w_head, h_fin.reshape(-1, h_fin.shape[-1]), y.reshape(-1)).item()
            else:
                lg, _ = model(x, K=K, tail_bptt=0)
                tot += F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1)).item()
    model.train()
    return tot / max(1, n_batches)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/home/antigravity/flagship_reasoning_3p87b/configs/flagship_3p87b_arloop.json")
    ap.add_argument("--stage", choices=["stage1", "stage2"], default="stage1")
    ap.add_argument("--train-bin", required=True)
    ap.add_argument("--val-bin", required=True)
    ap.add_argument("--init-ckpt", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--out-dir", default="/workspace/ckpt_3p87b")
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--micro-bs", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--steps", type=int, default=1000)
    ap.add_argument("--stage1-k4-step", type=int, default=0, help="Explicit step after which Stage 1 switches to K=4")
    ap.add_argument("--stage1-k6-step", type=int, default=0, help="Explicit step after which Stage 1 switches to K=6")
    ap.add_argument("--stage2-k6-fullbptt", action="store_true", help="Run Stage 2 WSD cooldown at K=6 full-BPTT (tb=0) with LoopRPT aux_ks=(2,4) so K=2/4/6 all improve together")
    ap.add_argument("--lr-mult", type=float, default=1.0, help="Multiplier on base muon_lr/adam_lr (e.g. 0.35 for clean WSD cooldown)")
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--val-every", type=int, default=200)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--no-mxfp8", action="store_true")
    ap.add_argument("--torchao-fp8", action="store_true", help="Use Blackwell torchao Float8Linear (tensorwise) on 16-layer loop body")
    ap.add_argument("--liger-ce", action="store_true", help="Use LigerFusedLinearCrossEntropyLoss (zero 65k logit materialization)")
    ap.add_argument("--auto-ckpt", action="store_true", help="Auto-select ckpt_mode: none for K<=2, half for K==4, all for K>=6")
    ap.add_argument("--compile-blocks", action="store_true")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.optimize_ddp = False
    torch._dynamo.config.cache_size_limit = 64
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9:
        # Blackwell sm_10.0 cuDNN FMHA is 3.27x faster than PyTorch FlashAttention-2
        torch.backends.cuda.enable_cudnn_sdp(True)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(False)
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    cfg = FlagshipARLoopConfig.from_json(args.config)
    cfg.max_seq_len = max(cfg.max_seq_len, args.seq_len)
    if args.no_mxfp8 or args.torchao_fp8:
        cfg.use_mxfp8_loop_body = False
    if args.stage == "stage2" and args.seq_len > 32768:
        cfg.yarn_scale = args.seq_len / 32768.0
    with torch.device(device):
        model = FlagshipARLoopLM(cfg).to(torch.bfloat16 if device.type == "cuda" else torch.float32)

    if args.torchao_fp8 and device.type == "cuda":
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training

        def _fp8_filter(mod: torch.nn.Module, fqn: str) -> bool:
            return (
                isinstance(mod, torch.nn.Linear)
                and "head_gate" not in fqn
                and (mod.in_features % 16 == 0)
                and (mod.out_features % 16 == 0)
            )

        convert_to_float8_training(
            model.loop,
            config=Float8LinearConfig.from_recipe_name("tensorwise"),
            module_filter_fn=_fp8_filter,
        )
        if rank == 0:
            print("[FP8] Enabled torchao Float8Linear (tensorwise) on 16-layer loop body (Prelude/Coda/Emb/Head=BF16)", flush=True)

    liger_ce = None
    if args.liger_ce and device.type == "cuda":
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        liger_ce = LigerFusedLinearCrossEntropyLoss()
        if rank == 0:
            print("[LIGER] Enabled LigerFusedLinearCrossEntropyLoss for main + LoopRPT aux", flush=True)

    raw_cfg = json.load(open(args.config))
    opt_cfg = raw_cfg["optim"]
    opt = MuonClipOptimizer(
        model,
        muon_lr=opt_cfg["muon_lr"] * args.lr_mult,
        adam_lr=opt_cfg["adam_lr"] * args.lr_mult,
        weight_decay=opt_cfg["weight_decay"],
        qk_clip_tau=opt_cfg["qk_clip_tau"],
    )

    start_step = 1
    if args.resume and os.path.exists(args.resume):
        sd = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model"], strict=True)
        if "opt" in sd:
            opt.load_state_dict(sd["opt"])
        start_step = int(sd.get("step", 0)) + 1
        if rank == 0:
            print(f"[RESUME] Restored step {start_step - 1} from {args.resume}", flush=True)
    elif args.init_ckpt and os.path.exists(args.init_ckpt):
        sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(sd["model"] if "model" in sd else sd, strict=True)
        if rank == 0:
            print(f"[INIT] Loaded weights from {args.init_ckpt}", flush=True)

    if args.compile_blocks and device.type == "cuda":
        for blk in list(model.prelude) + list(model.loop) + list(model.coda):
            blk.compile()

    train_model = DDP(model, device_ids=[local_rank]) if world > 1 else model
    tr_ds = MemmapBinDataset(args.train_bin, args.seq_len, seed=2026 + rank)
    va_ds = MemmapBinDataset(args.val_bin, args.seq_len, seed=9999 + rank)

    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        print(
            f"=== FlagshipLM-3.87B-ARLoop | {args.stage} | params={model.num_params()} | "
            f"shards={len(tr_ds.shards)} ({tr_ds.n_tokens/1e6:.1f}M tok) | world={world} ===",
            flush=True,
        )

    t0 = time.time()
    toks_done = 0
    for step in range(start_step, args.steps + 1):
        step_t0 = time.time()
        if step % 100 == 0:
            tr_ds.refresh()
        sc = wsd_lr_scale(step, args.steps, args.stage)
        opt.set_lr_scale(sc)
        if args.stage == "stage2" and args.stage2_k6_fullbptt:
            K, tail = 6, 0
        else:
            K, tail = pick_k_and_tail(step, args.steps, args.stage, args.stage1_k4_step, args.stage1_k6_step)
        if args.auto_ckpt:
            model.set_ckpt_mode("half" if K <= 2 else "all")
        if tail > 0:
            # Put LoopRPT aux on non-detached tail loops so gradients reach the loop body
            aux_ks = tuple(k for k in (K - 2,) if k > K - tail)
        else:
            aux_ks = (2, 4) if K >= 6 else ((2,) if K >= 4 else ())

        opt.zero_grad()
        loss_acc = 0.0
        import contextlib
        step_toks = args.micro_bs * args.seq_len * world * args.grad_accum
        for mb_i in range(args.grad_accum):
            x, y = tr_ds.sample_batch(args.micro_bs, device)
            sync_ctx = train_model.no_sync() if (world > 1 and mb_i < args.grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    if liger_ce is not None:
                        h_fin, aux_h = train_model(
                            x, K=K, tail_bptt=tail, aux_ks=aux_ks,
                            track_qk_max=(mb_i == args.grad_accum - 1), return_hidden=True
                        )
                        w_head = model.lm_head_weight().to(h_fin.dtype)
                        y_flat = y.reshape(-1)
                        loss_main = liger_ce(w_head, h_fin.reshape(-1, h_fin.shape[-1]), y_flat)
                        if aux_h:
                            aux_l = sum(liger_ce(w_head, ah.reshape(-1, ah.shape[-1]), y_flat) for ah in aux_h.values()) / len(aux_h)
                            loss = (0.70 * loss_main + 0.30 * aux_l) / args.grad_accum
                        else:
                            loss = loss_main / args.grad_accum
                    else:
                        lg, aux = train_model(x, K=K, tail_bptt=tail, aux_ks=aux_ks, track_qk_max=(mb_i == args.grad_accum - 1))
                        loss_main = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y.reshape(-1))
                        if aux:
                            aux_l = sum(F.cross_entropy(a.float().reshape(-1, a.shape[-1]), y.reshape(-1)) for a in aux.values()) / len(aux)
                            loss = (0.70 * loss_main + 0.30 * aux_l) / args.grad_accum
                        else:
                            loss = loss_main / args.grad_accum
                loss.backward()
            loss_acc += loss.item()
            toks_done += args.micro_bs * args.seq_len * world

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), opt_cfg["grad_clip"]).item()
        st_info = opt.step()

        if rank == 0 and (step <= 3 or step % args.log_every == 0 or step == args.steps):
            dt = max(1e-3, time.time() - t0)
            step_dt = max(1e-3, time.time() - step_t0)
            print(
                f"[{args.stage} step {step}/{args.steps}] K={K} tb={tail} ck={model.cfg.ckpt_mode} loss={loss_acc:.4f} gn={gn:.2f} "
                f"qk_clip={int(st_info['qk_clipped_heads'])} lr={st_info['muon_lr']:.2e} "
                f"shards={len(tr_ds.shards)} step_tps={step_toks/step_dt:,.0f} avg_tps={toks_done/dt:,.0f}",
                flush=True,
            )

        if rank == 0 and (step % args.val_every == 0 or step == args.steps):
            v_loss = eval_val_loss(model, va_ds, device, K=K, liger_ce=liger_ce)
            print(f"  [VAL step {step}] K={K} val_loss={v_loss:.4f}", flush=True)

        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            ckpt_p = os.path.join(args.out_dir, f"{args.stage}_step{step}.pt")
            tmp_p = ckpt_p + ".tmp"
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg.__dict__}, tmp_p)
            os.replace(tmp_p, ckpt_p)
            print(f"[SAVED] {ckpt_p}", flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
