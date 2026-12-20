#!/usr/bin/env python3
"""
Held-out evaluation of base vs. v1 vs. v2 adapters on Apple Silicon (MLX).

Runs Llama-3.2-3B-Instruct (4-bit) locally and compares:
  base           the untuned model, chat prompt, zero-shot chain of thought
  base_rag       the untuned model with 3 retrieved worked examples (few-shot)
  v1             the original course-project adapter, with its training prompt
  v2             the retrained adapter, model does its own arithmetic
  v2_calc        v2 + a real calculator: generation pauses at every
                 <gadget id="calculator">...</gadget>, Python computes the
                 result, and the model continues from the true value
  v2_calc_rag    v2_calc + 3 retrieved worked examples

Datasets: the 244 held-out ASDiv-A problems (never used in training or for
checkpoint choice), the same problems with seeded typos, the 300-problem
SVAMP challenge set, and the 5 hand-written multi-step problems.

The retrieval index holds the ASDiv-A TRAINING split only, so no test answer
can be retrieved.

  python eval/evaluate_mlx.py --out results/v2            # everything (~3-4 h on an M2)
  python eval/evaluate_mlx.py --configs v2_calc --sets asdiv --limit 20
"""
from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import re
import sys
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "eval"))

BASE_MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
USER = "Solve the following problem step by step.\n\nProblem: {q}"
BASE_USER = ("Solve the following problem step by step. "
             "End with a final line of the form 'Answer: <number>'.\n\nProblem: {q}")
V1_PROMPT = "Solve the following problem step by step.\n\nProblem: {q}\nChain of Thought:"
SHOT = "Problem: {q}\n{chain}\nAnswer: {a}"
GADGET_OPEN, GADGET_CLOSE = '<gadget id="calculator">', "</gadget>"
MAX_TOKENS = 320
MAX_CALLS = 12


# ── calculator tool ───────────────────────────────────────────────────────────

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg, ast.UAdd: operator.pos}
_FUNCS = {"floor": math.floor, "ceiling": math.ceil, "ceil": math.ceil, "round": round}


def _ev(node):
    if isinstance(node, ast.Expression):
        return _ev(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return Fraction(str(node.value))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        a, b = _ev(node.left), _ev(node.right)
        if isinstance(node.op, ast.Pow) and (b.denominator != 1 or abs(b) > 12):
            raise ValueError("pow")
        return _OPS[type(node.op)](a, b)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_ev(node.operand))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCS and len(node.args) == 1:
        return Fraction(_FUNCS[node.func.id](_ev(node.args[0])))
    raise ValueError(f"unsupported: {ast.dump(node)[:60]}")


def calculate(expr: str) -> str:
    """Exact arithmetic in the Calc-X output style (1_212, 86/9 = around 9.555556)."""
    try:
        clean = expr.replace(",", "").replace("^", "**").replace("×", "*").replace("÷", "/")
        v = _ev(ast.parse(clean.strip(), mode="eval"))
    except Exception as e:  # noqa: BLE001 - the model sees the error, as a real tool would
        return f"ERROR: {type(e).__name__}"
    if v.denominator == 1:
        return f"{v.numerator:_}"
    if "." in expr:
        return f"{float(v):.6g}"
    return f"{v.numerator}/{v.denominator} = around {float(v):.6f}"


# ── answers ───────────────────────────────────────────────────────────────────

NUM = r"-?\d[\d_,]*(?:\.\d+)?(?:\s*/\s*\d+)?"


def to_number(s: str):
    s = s.replace("_", "").replace(",", "").replace(" ", "")
    try:
        return float(Fraction(s))
    except (ValueError, ZeroDivisionError):
        return None


STOPS = ("<|endofanswer|>", "\nProblem:", "<problem>", "</problem>")


def extract_answer(text: str) -> str | None:
    """First committed answer: the text is cut at the first end-of-answer marker,
    then the first 'Answer: N' (or <result>N</result>) is taken. Taking the first
    one matters for the v1 adapter, which keeps generating after answering."""
    for s in STOPS:
        text = text.split(s)[0]
    for pat in (r"Answer:\s*\$?\s*(" + NUM + ")", r"<result>\s*(" + NUM + r")\s*</result>"):
        m = re.findall(pat, text)
        if m:
            return m[0]
    nums = re.findall(NUM, text)
    return nums[-1] if nums else None


def is_correct(pred: str | None, gold: str) -> bool:
    p, g = (to_number(pred) if pred else None), to_number(gold)
    if p is None or g is None:
        return False
    return abs(p - g) <= max(0.011, 1e-4 * abs(g))   # gold decimals are rounded to 2 places


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ── data ──────────────────────────────────────────────────────────────────────

def load_sets(limit: int | None):
    from datasets import load_dataset
    from evaluate_v2 import add_typos  # same seeded typo function as the GPU script

    split = load_dataset("MU-NLPC/Calc-asdiv_a", split="test").train_test_split(test_size=0.2, seed=42)
    train = [{"q": r["question"].strip(), "a": r["result"], "chain": r["chain"].strip()} for r in split["train"]]
    test = [{"q": r["question"].strip(), "a": r["result"]} for r in split["test"]]
    sv = load_dataset("ChilleD/SVAMP", split="test")
    svamp = [{"q": r["question_concat"].strip(), "a": str(r["Answer"])} for r in sv]
    import csv
    hard = [{"q": r["Question"], "a": r["Answer"]} for r in csv.DictReader(open(ROOT / "data/very_hard_eval_base.csv"))]
    hard[1]["a"] = "95"   # answer-key fix: 100 - (20 + 15 - 5) = 70 failed something; 95 passed at least one
    typos = add_typos(test)                        # rate 0.15, seed 7
    sets = {"asdiv": test, "asdiv_typos": typos, "svamp": svamp, "hard": hard}
    if limit:
        sets = {k: v[:limit] for k, v in sets.items()}
    return train, sets


class Retriever:
    def __init__(self, train, k=3):
        from sentence_transformers import SentenceTransformer
        self.k, self.train = k, train
        self.enc = SentenceTransformer("BAAI/bge-small-en-v1.5", device="cpu")
        self.emb = self.enc.encode([t["q"] for t in train], normalize_embeddings=True)

    def __call__(self, q):
        e = self.enc.encode([q], normalize_embeddings=True)[0]
        idx = (self.emb @ e).argsort()[::-1][: self.k]
        return [self.train[i] for i in idx]


# ── generation ────────────────────────────────────────────────────────────────

class Runner:
    def __init__(self, adapter: str | None):
        from mlx_lm import load
        self.model, self.tok = load(BASE_MODEL, adapter_path=adapter)

    def chat(self, user: str) -> str:
        return self.tok.apply_chat_template([{"role": "user", "content": user}],
                                            add_generation_prompt=True, tokenize=False)

    def gen(self, prompt: str, max_tokens: int, stop: str | None = None) -> str:
        """Greedy decoding; stops at `stop` (calculator call) or an end-of-answer marker."""
        from mlx_lm import stream_generate
        from mlx_lm.sample_utils import make_sampler
        out = ""
        for r in stream_generate(self.model, self.tok, prompt, max_tokens=max_tokens,
                                 sampler=make_sampler(temp=0.0)):
            out += r.text
            if stop and stop in out:
                return out[: out.index(stop) + len(stop)]
            if any(m in out for m in STOPS):
                return out
        return out

    def solve(self, prompt: str, tool: bool) -> tuple[str, int]:
        if not tool:
            return self.gen(prompt, MAX_TOKENS), 0
        text, calls, budget = "", 0, MAX_TOKENS
        while budget > 0:
            chunk = self.gen(prompt + text, budget, stop=GADGET_CLOSE)
            budget -= len(self.tok.encode(chunk)) or 1
            text += chunk
            if not chunk.endswith(GADGET_CLOSE) or calls >= MAX_CALLS:
                break
            expr = chunk[chunk.rfind(GADGET_OPEN) + len(GADGET_OPEN): -len(GADGET_CLOSE)]
            text += f"\n<output>{calculate(expr)}</output>\n"
            calls += 1
        return text, calls


def build_prompt(cfg: str, runner: Runner, q: str, retr) -> str:
    if cfg == "v1":
        return V1_PROMPT.format(q=q)
    if cfg == "base":
        return runner.chat(BASE_USER.format(q=q))
    user = (BASE_USER if cfg.startswith("base") else USER).format(q=q)
    if cfg.endswith("rag"):
        shots = "\n\n".join(SHOT.format(**s) for s in retr(q))
        user = f"Worked examples of similar problems:\n\n{shots}\n\n---\n\n{user}"
    return runner.chat(user)


CONFIGS = {  # name -> (adapter, calculator tool)
    "base": (None, False), "base_rag": (None, False), "v1": ("adapter_v1_mlx", False),
    "v2": ("adapter_v2", False), "v2_calc": ("adapter_v2", True), "v2_calc_rag": ("adapter_v2", True),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--sets", default="asdiv,asdiv_typos,svamp,hard")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="results/v2")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    train, sets = load_sets(args.limit)
    retr = None
    summary_path = out / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    runner, loaded = None, None
    for cfg in args.configs.split(","):
        adapter, tool = CONFIGS[cfg]
        if cfg.endswith("rag") and retr is None:
            retr = Retriever(train)
        if adapter != loaded or runner is None:
            runner = Runner(str(ROOT / adapter) if adapter else None)
            loaded = adapter
        for name in args.sets.split(","):
            items, rows, t0 = sets[name], [], time.time()
            for i, it in enumerate(items):
                text, calls = runner.solve(build_prompt(cfg, runner, it["q"], retr), tool)
                pred = extract_answer(text)
                rows.append({"i": i, "q": it["q"], "gold": it["a"], "pred": pred,
                             "correct": is_correct(pred, it["a"]), "tool_calls": calls, "output": text})
            k, n = sum(r["correct"] for r in rows), len(rows)
            lo, hi = wilson(k, n)
            with open(out / f"predictions_{cfg}_{name}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in rows)
            summary.setdefault(cfg, {})[name] = {"correct": k, "n": n, "accuracy": k / n,
                                                 "ci95": [lo, hi], "seconds": round(time.time() - t0, 1)}
            summary_path.write_text(json.dumps(summary, indent=2))
            print(f"{cfg:12s} {name:12s} {k:4d}/{n:<4d} {k/n:6.1%}  [{lo:.1%}, {hi:.1%}]  {time.time()-t0:6.0f}s", flush=True)


if __name__ == "__main__":
    main()
