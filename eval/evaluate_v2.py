#!/usr/bin/env python3
"""
Leak-free evaluation of base vs. QLoRA fine-tuned Llama-3.2-3B, with and without RAG.

What v2 fixes compared with the course-project notebooks:
  * Held-out test set: the same seed-42 80/20 split used for training, so the
    ~244 test problems were never seen in fine-tuning.
  * No retrieval leakage: the RAG index is built from the TRAINING split only.
    (The original index held all of ASDiv-A, answers included.)
  * Same prompt the model was trained on ("Solve ... step by step / Chain of
    Thought:"), and room to reason (256 new tokens instead of 10).
  * A 2x2 ablation: {base, fine-tuned} x {no RAG, RAG}.
  * Robustness sets: typo-perturbed test problems (seeded), SVAMP (a challenge
    set built to break shallow ASDiv heuristics), and 5 hand-written multi-step
    problems (answer key corrected).
  * Accuracy with Wilson 95% confidence intervals; every prediction is saved.

Run on a GPU (free Colab T4 is enough, ~1-2 h for everything):
  pip install -r requirements.txt
  export HF_TOKEN=...            # account must have accepted the Llama 3.2 license
  python eval/evaluate_v2.py --out results/v2

Quick pipeline check on a laptop CPU with a tiny model (numbers meaningless):
  python eval/evaluate_v2.py --base-model HuggingFaceTB/SmolLM2-135M-Instruct \
      --no-adapter --limit 6 --out results/smoke
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROMPT = "Solve the following problem step by step.\n\n{examples}Problem: {q}\nChain of Thought:"
EXAMPLE = "Problem: {q}\nChain of Thought: {c}\nAnswer: {a}\n\n"


# ── data ──────────────────────────────────────────────────────────────────────

def load_asdiv_split():
    """Exactly the split used in training (notebooks/01_finetune_qlora.ipynb)."""
    from datasets import load_dataset
    ds = load_dataset("MU-NLPC/Calc-asdiv_a", split="test")
    split = ds.train_test_split(test_size=0.2, seed=42)
    return split["train"], split["test"]


def asdiv_items(ds):
    return [{"q": r["question"], "a": str(r["result"]), "chain": r.get("chain", "")} for r in ds]


def svamp_items():
    from datasets import load_dataset
    ds = load_dataset("ChilleD/SVAMP", split="test")
    out = []
    for r in ds:
        body = r.get("Body") or r.get("body") or ""
        q = r.get("Question") or r.get("question") or ""
        text = r.get("question_concat") or f"{body.strip()} {q.strip()}".strip()
        out.append({"q": text, "a": str(r.get("Answer", r.get("answer")))})
    return out


def hard_items():
    import csv
    rows = list(csv.DictReader(open(ROOT / "data" / "very_hard_eval_base.csv")))
    items = [{"q": r["Question"], "a": r["Answer"]} for r in rows]
    for it in items:  # answer-key fix: "passed at least one subject" = 100 - 5 failed both
        if "passed at least one subject" in it["q"]:
            it["a"] = "95"
    return items


def add_typos(items, rate=0.15, seed=7):
    """Seeded character-level typos in ~rate of words; numbers are left intact."""
    rng = random.Random(seed)
    out = []
    for it in items:
        words = it["q"].split(" ")
        for i, w in enumerate(words):
            if len(w) > 3 and not any(ch.isdigit() for ch in w) and rng.random() < rate:
                j = rng.randrange(1, len(w) - 1)
                op = rng.choice(["drop", "swap", "double"])
                if op == "drop":
                    w = w[:j] + w[j + 1:]
                elif op == "swap":
                    w = w[:j - 1] + w[j] + w[j - 1] + w[j + 1:]
                else:
                    w = w[:j] + w[j] + w[j:]
                words[i] = w
        out.append({**it, "q": " ".join(words)})
    return out


# ── retrieval (train split only) ──────────────────────────────────────────────

class Retriever:
    def __init__(self, train, k=3, model="BAAI/bge-small-en-v1.5", device="cpu"):
        from sentence_transformers import SentenceTransformer
        self.train, self.k = train, k
        self.enc = SentenceTransformer(model, device=device)
        self.emb = self.enc.encode([t["q"] for t in train], normalize_embeddings=True,
                                   batch_size=64, show_progress_bar=False)

    def examples(self, q):
        import numpy as np
        v = self.enc.encode([q], normalize_embeddings=True, show_progress_bar=False)[0]
        top = np.argsort(-self.emb @ v)[: self.k]
        return "".join(EXAMPLE.format(q=self.train[i]["q"], c=self.train[i]["chain"] or "-",
                                      a=self.train[i]["a"]) for i in top)


# ── model ─────────────────────────────────────────────────────────────────────

def load_model(base, adapter, four_bit):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(base, token=os.environ.get("HF_TOKEN"))
    tok.pad_token = tok.pad_token or tok.eos_token
    tok.padding_side = "left"
    kw = {"token": os.environ.get("HF_TOKEN")}
    if four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16)
        kw["device_map"] = "auto"
    model = AutoModelForCausalLM.from_pretrained(base, **kw)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


NUM = re.compile(r"-?\d[\d,]*\.?\d*")


def extract_answer(text):
    """Number after the first 'Answer:', else a <result> tag, else the last number before any new problem."""
    text = text.split("<|endofanswer|>")[0]
    m = re.search(r"Answer:\s*(" + NUM.pattern + ")", text)
    if m:
        return m.group(1)
    m = re.search(r"<result>\s*(" + NUM.pattern + r")\s*</result>", text)  # Calc-X chain format
    if m:
        return m.group(1)
    nums = NUM.findall(text.split("Problem:")[0])
    return nums[-1] if nums else ""


def correct(pred, gold):
    try:
        return math.isclose(float(pred.replace(",", "").rstrip(".")), float(gold.replace(",", "")),
                            rel_tol=1e-4, abs_tol=1e-6)
    except ValueError:
        return False


def generate(tok, model, prompts, max_new, batch):
    import torch
    outs = []
    for i in range(0, len(prompts), batch):
        enc = tok(prompts[i:i + batch], return_tensors="pt", padding=True).to(model.device)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                               pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-model", default="meta-llama/Llama-3.2-3B-Instruct")
    ap.add_argument("--adapter", default=str(ROOT / "adapter"))
    ap.add_argument("--no-adapter", action="store_true", help="skip the fine-tuned systems")
    ap.add_argument("--sets", default="asdiv_test,asdiv_typos,svamp,hard")
    ap.add_argument("--limit", type=int, default=0, help="max problems per set (0 = all)")
    ap.add_argument("--k", type=int, default=3, help="retrieved examples for RAG")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "results" / "v2"))
    args = ap.parse_args()

    import torch
    gpu = torch.cuda.is_available()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train, test = load_asdiv_split()
    train, test = asdiv_items(train), asdiv_items(test)
    sets = {}
    for name in args.sets.split(","):
        sets[name] = {"asdiv_test": lambda: test, "asdiv_typos": lambda: add_typos(test),
                      "svamp": svamp_items, "hard": hard_items}[name]()
        if args.limit:
            sets[name] = sets[name][: args.limit]
    print(f"train {len(train)} (RAG index) · " + " · ".join(f"{k} {len(v)}" for k, v in sets.items()))

    retriever = Retriever(train, k=args.k, device="cuda" if gpu else "cpu")
    systems = [("base", None), ("base+rag", None)]
    if not args.no_adapter:
        systems += [("finetuned", args.adapter), ("finetuned+rag", args.adapter)]

    summary = {"config": {**vars(args), "gpu": gpu, "train_size": len(train)}, "results": {}}
    loaded = {}
    for system, adapter in systems:
        key = adapter or "base"
        if key not in loaded:
            loaded.clear()  # free the previous model before loading the next
            if gpu:
                torch.cuda.empty_cache()
            loaded[key] = load_model(args.base_model, adapter, four_bit=gpu)
        tok, model = loaded[key]
        for name, items in sets.items():
            t0 = time.time()
            prompts = [PROMPT.format(examples=retriever.examples(it["q"]) if "rag" in system else "", q=it["q"])
                       for it in items]
            texts = generate(tok, model, prompts, args.max_new_tokens, args.batch)
            preds = [extract_answer(t) for t in texts]
            ok = [correct(p, it["a"]) for p, it in zip(preds, items)]
            k, n = sum(ok), len(ok)
            lo, hi = wilson(k, n)
            summary["results"].setdefault(system, {})[name] = {
                "correct": k, "n": n, "accuracy": round(k / n, 4) if n else 0,
                "ci95": [round(lo, 4), round(hi, 4)], "seconds": round(time.time() - t0, 1)}
            with open(out / f"predictions_{system}_{name}.jsonl", "w") as f:
                for it, t, p, c in zip(items, texts, preds, ok):
                    f.write(json.dumps({"q": it["q"], "gold": it["a"], "pred": p, "correct": c,
                                        "output": t}) + "\n")
            print(f"{system:<15}{name:<12}{k:>4}/{n:<4} {100 * k / max(n, 1):5.1f}%  "
                  f"CI95 [{100 * lo:4.1f}, {100 * hi:4.1f}]  {time.time() - t0:6.1f}s")
            json.dump(summary, open(out / "summary.json", "w"), indent=2)

    print(f"\nsaved {out / 'summary.json'}")


if __name__ == "__main__":
    main()
