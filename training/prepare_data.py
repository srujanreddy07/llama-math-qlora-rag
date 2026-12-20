#!/usr/bin/env python3
"""Build the chat-format LoRA training data for the v2 adapter.

Uses exactly the same seed-42 ASDiv-A split as the original course notebook,
so the 244 test problems stay unseen. 10% of the training split is held back
as a validation set for picking the checkpoint (the test set is never used
for any training decision).
"""
import json, random, sys
from pathlib import Path
from datasets import load_dataset

SYSTEM = None
USER = "Solve the following problem step by step.\n\nProblem: {q}"


def to_example(r):
    return {"messages": [
        {"role": "user", "content": USER.format(q=r["question"].strip())},
        {"role": "assistant", "content": f'{r["chain"].strip()}\nAnswer: {r["result"]}'},
    ]}


def main(out_dir="training/data"):
    ds = load_dataset("MU-NLPC/Calc-asdiv_a", split="test")
    split = ds.train_test_split(test_size=0.2, seed=42)          # same as notebook 01
    train = list(split["train"])
    random.Random(0).shuffle(train)
    n_val = len(train) // 10
    parts = {"valid": train[:n_val], "train": train[n_val:]}
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    test_q = {r["question"].strip() for r in split["test"]}
    for name, rows in parts.items():
        assert not test_q & {r["question"].strip() for r in rows}, "test leakage"
        with open(out / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(to_example(r)) + "\n")
        print(f"{name}: {len(rows)}")
    print(f"test (untouched): {len(split['test'])}")


if __name__ == "__main__":
    main(*sys.argv[1:])
