#!/usr/bin/env python3
"""Stage 3: 2-Stage Pure-Reasoning SFT Trainer (4x B200 DDP + Packed Response-Only Loss + LoopRPT + Coding-Offload).

Trains on verified <think>...</think><answer>...</answer> and <tool_call> (coding offload)
trajectories from real_sft.jsonl with prompt tokens masked out (-100) via LigerFusedLinearCrossEntropyLoss.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.flagship_arloop import FlagshipARLoopConfig, FlagshipARLoopLM
from optim.muon_clip import MuonClipOptimizer
from tokenizer import load_tokenizer


class PackedSFTDataset:
    """Packs multiple (prompt, response) pairs into dense max_len sequences with prompt tokens masked to -100."""

    def __init__(self, tok, jsonl_path: str, max_len: int, seed: int = 2026):
        self.tok = tok
        self.max_len = max_len
        self.rng = random.Random(seed)
        self.samples: List[Tuple[List[int], List[int]]] = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                p_ids = tok.encode(f"Problem: {r['prompt']}\n", add_bos=True, add_eos=False)
                s_ids = tok.encode(r["response"], add_bos=False, add_eos=True)
                if len(s_ids) < 2:
                    continue
                if len(p_ids) + len(s_ids) > max_len + 1:
                    s_ids = s_ids[: max(2, max_len + 1 - len(p_ids))]
                    if len(p_ids) + len(s_ids) > max_len + 1:
                        p_ids = p_ids[: max_len - 1]
                        s_ids = s_ids[:2]
                self.samples.append((p_ids, s_ids))
        assert self.samples, f"No valid SFT records in {jsonl_path}"

    def sample_packed_batch(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for _ in range(batch_size):
            x_seq: List[int] = []
            y_seq: List[int] = []
            while len(x_seq) < self.max_len:
                p_ids, s_ids = self.samples[self.rng.randrange(len(self.samples))]
                full = p_ids + s_ids
                ex_x = full[:-1]
                ex_y = [-100] * (len(p_ids) - 1) + full[len(p_ids) :]
                rem = self.max_len - len(x_seq)
                if len(ex_x) <= rem:
                    x_seq.extend(ex_x)
                    y_seq.extend(ex_y)
                else:
                    if not x_seq:
                        x_seq.extend(ex_x[:rem])
                        y_seq.extend(ex_y[:rem])
                    break
            if len(x_seq) < self.max_len:
                pad_n = self.max_len - len(x_seq)
                x_seq.extend([self.tok.pad_id] * pad_n)
                y_seq.extend([-100] * pad_n)
            xs.append(x_seq)
            ys.append(y_seq)
        return (
            torch.tensor(xs, dtype=torch.long, device=device),
            torch.tensor(ys, dtype=torch.long, device=device),
        )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/home/antigravity/flagship_reasoning_3p87b/configs/flagship_3p87b_arloop.json")
    ap.add_argument("--tok", default="/home/antigravity/flagship_reasoning_3p87b/cache/real_stage0/digit_locked_adabpe_65k.model")
    ap.add_argument("--sft-jsonl", required=True)
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--out-dir", default="/workspace/ckpt_3p87b")
    ap.add_argument("--out-name", default="sft_stage3_final.pt")
    ap.add_argument("--steps", type=int, default=763)
    ap.add_argument("--micro-bs", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--muon-lr", type=float, default=3e-4)
    ap.add_argument("--adam-lr", type=float, default=3e-5)
    ap.add_argument("--save-every", type=int, default=250)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--torchao-fp8", action="store_true")
    ap.add_argument("--liger-ce", action="store_true")
    ap.add_argument("--auto-ckpt", action="store_true")
    ap.add_argument("--compile-blocks", action="store_true")
    args = ap.parse_args()

    torch.set_float32_matmul_precision("high")
    torch._dynamo.config.optimize_ddp = False
    torch._dynamo.config.cache_size_limit = 64
    if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] >= 9:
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

    tok = load_tokenizer(args.tok)
    cfg = FlagshipARLoopConfig.from_json(args.config)
    cfg.max_seq_len = max(cfg.max_seq_len, args.max_len)
    if args.torchao_fp8:
        cfg.use_mxfp8_loop_body = False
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
            print("[SFT FP8] Enabled torchao Float8Linear (tensorwise) on 16-layer loop body", flush=True)

    sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"] if "model" in sd else sd, strict=True)
    if rank == 0:
        print(f"[SFT INIT] Loaded weights from {args.init_ckpt}", flush=True)

    if args.auto_ckpt:
        model.set_ckpt_mode("none" if args.K <= 2 else ("half" if args.K <= 4 else "all"))

    if args.compile_blocks and device.type == "cuda":
        for blk in list(model.prelude) + list(model.loop) + list(model.coda):
            blk.compile()

    liger_ce = None
    if args.liger_ce and device.type == "cuda":
        from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss
        liger_ce = LigerFusedLinearCrossEntropyLoss(ignore_index=-100)
        if rank == 0:
            print("[SFT LIGER] Enabled LigerFusedLinearCrossEntropyLoss(ignore_index=-100)", flush=True)

    opt = MuonClipOptimizer(model, muon_lr=args.muon_lr, adam_lr=args.adam_lr, weight_decay=0.01, qk_clip_tau=100.0)
    train_model = DDP(model, device_ids=[local_rank]) if world > 1 else model
    ds = PackedSFTDataset(tok, args.sft_jsonl, args.max_len, seed=202603 + rank)

    aux_ks = (2, 4) if args.K >= 6 else ((2,) if args.K >= 4 else ())
    step_toks = args.micro_bs * args.max_len * world * args.grad_accum
    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        print(
            f"=== Stage 3 Pure-Reasoning SFT | samples={len(ds.samples)} | K={args.K} | "
            f"ck={model.cfg.ckpt_mode} | step_toks={step_toks:,} | steps={args.steps} ({step_toks*args.steps/1e6:.1f}M tok) ===",
            flush=True,
        )

    t0 = time.time()
    toks_done = 0
    for step in range(1, args.steps + 1):
        step_t0 = time.time()
        sc = min(1.0, step / max(1, int(args.steps * 0.08)))
        if step > args.steps * 0.8:
            sc = max(0.05, 1.0 - 0.95 * (step - args.steps * 0.8) / max(1.0, args.steps * 0.2))
        opt.set_lr_scale(sc)

        opt.zero_grad()
        loss_acc = 0.0
        for mb_i in range(args.grad_accum):
            x, y = ds.sample_packed_batch(args.micro_bs, device)
            sync_ctx = train_model.no_sync() if (world > 1 and mb_i < args.grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    if liger_ce is not None:
                        h_fin, aux_h = train_model(
                            x, K=args.K, aux_ks=aux_ks,
                            track_qk_max=(mb_i == args.grad_accum - 1), return_hidden=True
                        )
                        w_head = model.lm_head_weight().to(h_fin.dtype)
                        y_flat = y.reshape(-1)
                        loss_main = liger_ce(w_head, h_fin.reshape(-1, h_fin.shape[-1]), y_flat)
                        if aux_h:
                            aux_l = sum(liger_ce(w_head, ah.reshape(-1, ah.shape[-1]), y_flat) for ah in aux_h.values()) / len(aux_h)
                            loss = (0.75 * loss_main + 0.25 * aux_l) / args.grad_accum
                        else:
                            loss = loss_main / args.grad_accum
                    else:
                        lg, aux = train_model(x, K=args.K, aux_ks=aux_ks, track_qk_max=(mb_i == args.grad_accum - 1))
                        y_flat = y.reshape(-1)
                        loss_main = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), y_flat, ignore_index=-100)
                        if aux:
                            aux_l = sum(
                                F.cross_entropy(a.float().reshape(-1, a.shape[-1]), y_flat, ignore_index=-100)
                                for a in aux.values()
                            ) / len(aux)
                            loss = (0.75 * loss_main + 0.25 * aux_l) / args.grad_accum
                        else:
                            loss = loss_main / args.grad_accum
                loss.backward()
            loss_acc += loss.item()
            toks_done += args.micro_bs * args.max_len * world

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item()
        st_info = opt.step()

        if rank == 0 and (step <= 3 or step % args.log_every == 0 or step == args.steps):
            dt = max(1e-3, time.time() - t0)
            step_dt = max(1e-3, time.time() - step_t0)
            print(
                f"[SFT step {step}/{args.steps}] K={args.K} loss={loss_acc:.4f} gn={gn:.2f} "
                f"qk_clip={int(st_info['qk_clipped_heads'])} lr={st_info['muon_lr']:.2e} "
                f"step_tps={step_toks/step_dt:,.0f} avg_tps={toks_done/dt:,.0f}",
                flush=True,
            )

        if rank == 0 and (step % args.save_every == 0 or step == args.steps):
            ckpt_p = os.path.join(args.out_dir, f"sft_step{step}.pt" if step < args.steps else args.out_name)
            tmp_p = ckpt_p + ".tmp"
            torch.save({"model": model.state_dict(), "step": step, "cfg": cfg.__dict__}, tmp_p)
            os.replace(tmp_p, ckpt_p)
            print(f"[SFT SAVED] {ckpt_p}", flush=True)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
