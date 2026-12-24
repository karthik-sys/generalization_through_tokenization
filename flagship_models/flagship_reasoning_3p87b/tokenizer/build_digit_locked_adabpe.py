#!/usr/bin/env python3
"""Stage 0: Digit-Locked AdaBPE-Math Tokenizer Builder & Stress Gate.

Vetted by Gate 1 + Research Scout (arXiv:2610.19331 & AdaBPE arXiv:2610.32921):
  - Strictly isolates EVERY single digit [0-9] (100.0% single-digit isolation).
  - Preserves formal math / Lean 4 / Z3 / SymPy operators as atomic tokens (100.0% op-digit purity).
  - Uses AdaBPE domain-weighted merge scoring (formal/LaTeX chunks boosted 3.75x = 0.30/0.08
    so rare formal syntax is never starved by English prose).
  - Saves a self-contained JSON tokenizer (zero external C++ runtime dependency) + fast encoder/decoder.
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import time
from typing import Dict, List, Tuple

SPECIAL_TOKENS = [
    "<pad>", "<bos>", "<eos>",
    "<think>", "</think>",
    "<tool_call>", "</tool_call>",
    "<tool_result>", "</tool_result>",
    "<verify>", "</verify>",
    "<answer>", "</answer>",
]

ATOMIC_OPERATORS = (
    ":=", "->", "=>", "<=", ">=", "!=", "==", "&&", "||", "::",
    "\\frac", "\\sqrt", "\\pmod", "\\equiv", "\\cdot", "\\times", "\\sum", "\\prod", "\\int",
    "forall", "exists", "theorem", "lemma", "assert", "check-sat", "declare-const",
)

# Strictly separates single digits [0-9], atomic formal operators, punctuation, and prose chunks.
SPLIT_RE = re.compile(
    r"(?:<pad>|<bos>|<eos>|<think>|</think>|<tool_call>|</tool_call>|<tool_result>|</tool_result>|<verify>|</verify>|<answer>|</answer>)"
    r"|[0-9]"
    r"|\\(?:frac|sqrt|pmod|equiv|cdot|times|sum|prod|int)\b"
    r"|:=|->|=>|<=|>=|!=|==|&&|\|\||::"
    r"|[()\[\]{}+\-*/^=<>:;,.\n\t]"
    r"| ?[A-Za-z_]+"
    r"| +"
    r"|."
)


class DigitLockedAdaBPE:
    """Self-contained Digit-Locked AdaBPE-Math tokenizer (exact round-trip, 100% digit isolation)."""

    def __init__(self, vocab: Dict[str, int], merges: List[Tuple[str, str]]):
        self.vocab = vocab
        self.id_to_tok = {i: t for t, i in vocab.items()}
        self.merges = [tuple(m) for m in merges]
        self.merge_ranks = {tuple(m): i for i, m in enumerate(self.merges)}
        self.pad_id = vocab["<pad>"]
        self.bos_id = vocab["<bos>"]
        self.eos_id = vocab["<eos>"]
        self._atomic_set = set(SPECIAL_TOKENS) | set(ATOMIC_OPERATORS) | set("0123456789")
        self._chunk_cache: Dict[str, List[int]] = {}

    def _encode_chunk(self, chunk: str) -> List[int]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        if chunk in self._atomic_set and chunk in self.vocab:
            res = [self.vocab[chunk]]
            self._chunk_cache[chunk] = res
            return res
        # Byte-safe fallback via UTF-8 hex bytes if unknown char appears
        w = [c if c in self.vocab else f"<0x{b:02X}>" for c in chunk for b in ([0] if c in self.vocab else c.encode("utf-8"))]
        while len(w) >= 2:
            best_rank = None
            best_i = -1
            for i in range(len(w) - 1):
                r = self.merge_ranks.get((w[i], w[i + 1]))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_i = i
            if best_i < 0:
                break
            w[best_i : best_i + 2] = [w[best_i] + w[best_i + 1]]
        res = [self.vocab.get(tok, self.pad_id) for tok in w]
        if len(self._chunk_cache) < 200_000:
            self._chunk_cache[chunk] = res
        return res

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids: List[int] = [self.bos_id] if add_bos else []
        for chunk in SPLIT_RE.findall(text):
            ids.extend(self._encode_chunk(chunk))
        if add_eos:
            ids.append(self.eos_id)
        return ids

    def decode(self, ids: List[int], skip_special: bool = False) -> str:
        out_bytes = bytearray()
        out_parts: List[str] = []
        spec = set(SPECIAL_TOKENS)
        for i in ids:
            t = self.id_to_tok.get(int(i), "")
            if skip_special and t in spec:
                continue
            if len(t) == 6 and t.startswith("<0x") and t.endswith(">"):
                out_bytes.append(int(t[3:5], 16))
            else:
                if out_bytes:
                    out_parts.append(out_bytes.decode("utf-8", errors="replace"))
                    out_bytes.clear()
                out_parts.append(t)
        if out_bytes:
            out_parts.append(out_bytes.decode("utf-8", errors="replace"))
        return "".join(out_parts)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "merges": self.merges}, f)

    @classmethod
    def load(cls, path: str) -> "DigitLockedAdaBPE":
        d = json.load(open(path, encoding="utf-8"))
        return cls(d["vocab"], [tuple(m) for m in d["merges"]])

    @classmethod
    def train(cls, docs_with_domain: List[Tuple[str, str]], target_vocab: int = 8192) -> "DigitLockedAdaBPE":
        """AdaBPE domain-weighted BPE training (formal domain weighted 3.75x = 0.30/0.08)."""
        vocab: Dict[str, int] = {}
        for tok in SPECIAL_TOKENS:
            vocab[tok] = len(vocab)
        # Reserve all 256 byte fallback tokens + ASCII printable + atomic operators
        for b in range(256):
            vocab[f"<0x{b:02X}>"] = len(vocab)
        for ch in [chr(c) for c in range(32, 127)] + ["\n", "\t"]:
            if ch not in vocab:
                vocab[ch] = len(vocab)
        for op in ATOMIC_OPERATORS:
            if op not in vocab:
                vocab[op] = len(vocab)

        atomic = set(SPECIAL_TOKENS) | set(ATOMIC_OPERATORS) | set("0123456789")
        word_freqs: Dict[Tuple[str, ...], float] = collections.Counter()
        for text, domain in docs_with_domain:
            # AdaBPE: formal/math/lean/z3 chunks get 3.75x weight (theta_general=0.30 / theta_formal=0.08)
            w_dom = 3.75 if domain in ("math", "lean4", "z3", "formal") else 1.0
            for chunk in SPLIT_RE.findall(text):
                if chunk in atomic or len(chunk) < 2:
                    continue
                syms = tuple(c if c in vocab else f"<0x{b:02X}>" for c in chunk for b in ([0] if c in vocab else c.encode("utf-8")))
                word_freqs[syms] += w_dom

        merges: List[Tuple[str, str]] = []
        n_merges = max(0, target_vocab - len(vocab))
        for _ in range(n_merges):
            pairs: Dict[Tuple[str, str], float] = collections.Counter()
            for w, f in word_freqs.items():
                if len(w) < 2:
                    continue
                for i in range(len(w) - 1):
                    pairs[(w[i], w[i + 1])] += f
            if not pairs:
                break
            best, freq = pairs.most_common(1)[0]
            if freq < 4.0:
                break
            a, b = best
            ab = a + b
            # Hard guard: NEVER merge anything containing a digit!
            if any(ch.isdigit() for ch in ab):
                break
            merges.append(best)
            if ab not in vocab:
                vocab[ab] = len(vocab)
            new_wf: Dict[Tuple[str, ...], float] = {}
            for w, f in word_freqs.items():
                if len(w) < 2:
                    new_wf[w] = new_wf.get(w, 0.0) + f
                    continue
                out = []
                i = 0
                while i < len(w):
                    if i < len(w) - 1 and w[i] == a and w[i + 1] == b:
                        out.append(ab)
                        i += 2
                    else:
                        out.append(w[i])
                        i += 1
                tw = tuple(out)
                new_wf[tw] = new_wf.get(tw, 0.0) + f
            word_freqs = new_wf
        return cls(vocab, merges)


def verify_tokenizer_gates(tok: DigitLockedAdaBPE) -> Dict[str, float]:
    rng = random.Random(2026)
    digit_ok = 0
    for _ in range(500):
        num = str(rng.randint(1000, 99999999))
        ids = tok.encode(num)
        pcs = [tok.id_to_tok[i] for i in ids]
        if len(pcs) == len(num) and all(len(p) == 1 and p.isdigit() for p in pcs):
            digit_ok += 1
    exprs = [
        "1234+5678=6912", "(a+b)<=c", "x:=y->z", "a!=b && c>=d",
        "\\frac{123}{456}", "0 1 2 3 4 5 6 7 8 9", "(assert (>= x 42))",
        "<think>x=42</think><answer>42</answer>",
    ]
    op_ok = 0
    rt_ok = 0
    for ex in exprs:
        ids = tok.encode(ex)
        pcs = [tok.id_to_tok[i] for i in ids]
        if not any(any(c.isdigit() for c in p) and any(not c.isdigit() for c in p) for p in pcs):
            op_ok += 1
        if tok.decode(ids) == ex:
            rt_ok += 1
    return {
        "vocab_size": len(tok.vocab),
        "single_digit_isolation_pct": round(100.0 * digit_ok / 500, 1),
        "op_digit_purity_pct": round(100.0 * op_ok / len(exprs), 1),
        "roundtrip_pct": round(100.0 * rt_ok / len(exprs), 1),
    }


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from data.generators import generate_mixed_corpus

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/home/antigravity/flagship_reasoning_3p87b/cache/digit_locked_adabpe.json")
    ap.add_argument("--vocab-size", type=int, default=4096)
    ap.add_argument("--docs", type=int, default=4000)
    args = ap.parse_args()

    t0 = time.time()
    docs = [(rec["text"], rec["domain"]) for rec in generate_mixed_corpus(args.docs, seed=2026)]
    tok = DigitLockedAdaBPE.train(docs, target_vocab=args.vocab_size)
    tok.save(args.out)
    stats = verify_tokenizer_gates(tok)
    assert stats["single_digit_isolation_pct"] == 100.0, f"Digit isolation failed: {stats}"
    assert stats["op_digit_purity_pct"] == 100.0, f"Op purity failed: {stats}"
    assert stats["roundtrip_pct"] == 100.0, f"Roundtrip failed: {stats}"
    print(f"[STAGE 0 TOKENIZER READY in {time.time()-t0:.1f}s] {args.out} -> {json.dumps(stats)}", flush=True)
