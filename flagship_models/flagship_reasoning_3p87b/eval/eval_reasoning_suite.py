#!/usr/bin/env python3
"""Production 4-GPU Parallel Evaluation Harness for FlagshipLM-3.87B-ARLoop v2.

Evaluates held-out pure-reasoning suites (MATH-500, AIME, Z3, Lean 4, ARC-AGI-1/2/3,
SymPy, Coding-Offload) with:
  - Configurable loop depth K (2, 4, 6, 8, 12 -> 40 to 200 effective layers)
  - 4-GPU parallel sharding via `torchrun --nproc_per_node=4` (4x faster full benchmarks)
  - Simultaneous `pass@1`, zero-oracle 4-Axis Self-Check Weighted `maj@N`, and `pass@N`
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import sys
import time
from typing import Dict, List

import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from eval.reasoning_4axis_flywheel import rerank_and_vote_candidates
from eval.verifiers import (
    extract_strict_answer,
    verify_arc_grid,
    verify_coding_offload_call,
    verify_exact_int,
    verify_lean4_proof_static,
    verify_sympy_expr,
    verify_z3_assignment,
)
from model.flagship_arloop import FlagshipARLoopConfig, FlagshipARLoopLM
from tokenizer import load_tokenizer


def score_item(item: Dict, text: str) -> float:
    v = item.get("verifier", "exact_int")
    if v == "exact_int":
        return verify_exact_int(text, item["gold"])
    if v == "exact_str":
        ans = extract_strict_answer(text)
        return 1.0 if ans is not None and ans.strip().upper() == str(item["gold"]).strip().upper() else 0.0
    if v == "sympy_expr":
        return verify_sympy_expr(text, item["gold"])
    if v == "z3_assignment":
        return verify_z3_assignment(text, item["gold"])
    if v == "lean4_static":
        return verify_lean4_proof_static(text, item["gold"])
    if v == "arc_grid":
        return verify_arc_grid(text, item["gold"])
    if v == "coding_offload":
        return verify_coding_offload_call(text)
    return 0.0


@torch.no_grad()
def generate_candidates(
    model: FlagshipARLoopLM,
    prompt_ids: List[int],
    n_samples: int,
    K: int,
    max_new: int,
    temp: float,
    eos_id: int,
    pad_id: int,
    device: torch.device,
    stop_ids: tuple[int, ...] = (),
) -> List[List[int]]:
    cur = torch.tensor([prompt_ids] * n_samples, dtype=torch.long, device=device)
    done = torch.zeros(n_samples, dtype=torch.bool, device=device)
    use_amp = device.type == "cuda"
    all_stop_ids = (eos_id,) + tuple(stop_ids)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
        lg, kv = model.forward_kv(cur, K=K, past_kv=None)
    for _ in range(max_new):
        if cur.shape[1] >= model.cfg.max_seq_len - 1:
            break
        last = lg[:, -1, :].float()
        if temp <= 0.0:
            nxt = last.argmax(dim=-1, keepdim=True)
        else:
            probs = torch.softmax(last / temp, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
        nxt = torch.where(done.unsqueeze(1), torch.full_like(nxt, pad_id), nxt)
        cur = torch.cat([cur, nxt], dim=1)
        sq = nxt.squeeze(1)
        for sid in all_stop_ids:
            done |= (sq == sid)
        if done.all():
            break
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
            lg, kv = model.forward_kv(nxt, K=K, past_kv=kv)
    return [cur[i, len(prompt_ids) :].tolist() for i in range(n_samples)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="/persist/flagship_reasoning_3p87b/configs/flagship_3p87b_arloop_v2.json")
    ap.add_argument("--tok", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--eval-jsonl", required=True)
    ap.add_argument("--K", type=int, default=6)
    ap.add_argument("--n-samples", type=int, default=1)
    ap.add_argument("--temp", type=float, default=0.0)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--max-items", type=int, default=0)
    ap.add_argument("--out-json", default="")
    args = ap.parse_args()

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if world > 1:
        dist.init_process_group("nccl")
        torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    tok = load_tokenizer(args.tok)
    cfg = FlagshipARLoopConfig.from_json(args.config)
    cfg.use_mxfp8_loop_body = False
    model = FlagshipARLoopLM(cfg).to(device, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
    sd = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(sd["model"] if "model" in sd else sd, strict=True)
    model.eval()

    items = [json.loads(l) for l in open(args.eval_jsonl, encoding="utf-8") if l.strip()]
    if args.max_items > 0:
        items = items[: args.max_items]
    my_items = items[rank::world]

    t0 = time.time()
    local_records = []
    stop_ids = tuple(
        tok.encode(tag, add_bos=False, add_eos=False)[-1]
        for tag in ("</answer>", "</tool_call>")
        if tok.encode(tag, add_bos=False, add_eos=False)
    )

    for idx, it in enumerate(my_items):
        p_ids = tok.encode(f"Problem: {it['prompt']}\n", add_bos=True, add_eos=False)
        cands = generate_candidates(model, p_ids, args.n_samples, args.K, args.max_new, args.temp, tok.eos_id, tok.pad_id, device, stop_ids=stop_ids)
        texts = [tok.decode(c) for c in cands]
        scores = [score_item(it, t) for t in texts]
        p1 = sum(scores) / len(scores)
        pn = 1.0 if max(scores) > 0.5 else 0.0
        if args.n_samples > 1:
            best_trace, _meta = rerank_and_vote_candidates(texts, verifier=it.get("verifier", "exact_int"))
            maj = score_item(it, best_trace)
        else:
            maj = p1
        local_records.append((it.get("domain", "general"), p1, maj, pn))
        if rank == 0 and ((idx + 1) % 25 == 0 or (idx + 1) == len(my_items)):
            n_done = len(local_records)
            print(
                f"[EVAL r0 {n_done}/{len(my_items)} (world={world}) K={args.K}] "
                f"pass@1={100*sum(r[1] for r in local_records)/n_done:.1f}% "
                f"maj@{args.n_samples}={100*sum(r[2] for r in local_records)/n_done:.1f}% "
                f"pass@{args.n_samples}={100*sum(r[3] for r in local_records)/n_done:.1f}% ({time.time()-t0:.1f}s)",
                flush=True,
            )

    if world > 1:
        gathered: List = [None] * world
        dist.all_gather_object(gathered, local_records)
        all_records = [r for sub in gathered for r in sub]
    else:
        all_records = local_records

    if rank == 0:
        by_dom_p1 = collections.defaultdict(list)
        by_dom_maj = collections.defaultdict(list)
        by_dom_pn = collections.defaultdict(list)
        for dom, p1, maj, pn in all_records:
            by_dom_p1[dom].append(p1)
            by_dom_maj[dom].append(maj)
            by_dom_pn[dom].append(pn)

        n_tot = max(1, len(all_records))
        summary = {
            "ckpt": args.ckpt,
            "eval_jsonl": args.eval_jsonl,
            "K": args.K,
            "eff_layers": 8 + 16 * args.K,
            "n_samples": args.n_samples,
            "n_total": len(all_records),
            "overall_pass1": round(100.0 * sum(r[1] for r in all_records) / n_tot, 2),
            "overall_majN_4axis": round(100.0 * sum(r[2] for r in all_records) / n_tot, 2),
            "overall_passN": round(100.0 * sum(r[3] for r in all_records) / n_tot, 2),
            "by_domain": {
                d: {
                    "n": len(by_dom_p1[d]),
                    "pass1": round(100.0 * sum(by_dom_p1[d]) / len(by_dom_p1[d]), 2),
                    "majN_4axis": round(100.0 * sum(by_dom_maj[d]) / len(by_dom_maj[d]), 2),
                    "passN": round(100.0 * sum(by_dom_pn[d]) / len(by_dom_pn[d]), 2),
                }
                for d in sorted(by_dom_p1)
            },
            "wall_s": round(time.time() - t0, 1),
        }
        print(f"[EVAL SUMMARY] {json.dumps(summary, indent=2)}", flush=True)
        if args.out_json:
            os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
            with open(args.out_json, "w") as f:
                json.dump(summary, f, indent=2)

    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
