#!/usr/bin/env python3
"""Charts for the README.

  python eval/make_charts.py                          # v1 stress-test chart (docs/v1_stress_test.png)
  python eval/make_charts.py results/v2/summary.json  # v2 chart with 95% CIs (docs/v2_accuracy.png)
"""

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]

# v1: course-project stress test, 5 problems per set, read from the saved run screenshots
# (symbolic baseline re-run from source). See README for caveats.
V1_SETS = ["ASDiv sample", "with typos", "very hard"]
V1 = {
    "Rule-based baseline": [3, 0, 1],
    "Base Llama-3.2-3B": [5, 2, 0],
    "QLoRA fine-tuned": [5, 3, 0],
    "Fine-tuned + RAG": [5, 4, 3],
}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def grouped(ax, groups, series, values, err=None, ymax=None):
    w, gap = 0.8 / len(series), 0.02
    for i, name in enumerate(series):
        xs = [g + (i - (len(series) - 1) / 2) * w for g in range(len(groups))]
        kw = {}
        if err:
            kw = {"yerr": err[i], "capsize": 2, "ecolor": INK2, "error_kw": {"linewidth": 0.8}}
        ax.bar(xs, values[i], w - gap, color=SERIES[i], label=name, zorder=2, **kw)
    ax.set_xticks(range(len(groups)), groups, color=INK, fontsize=10)
    if ymax:
        ax.set_ylim(0, ymax)
    style(ax)
    ax.legend(frameon=False, fontsize=8.5, ncol=len(series), loc="upper left",
              bbox_to_anchor=(0, 1.12), labelcolor=INK)


def v1():
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
    names = list(V1)
    grouped(ax, V1_SETS, names, [V1[n] for n in names], ymax=5.6)
    ax.set_ylabel("problems solved (of 5)", color=INK2, fontsize=9)
    totals = "   ·   ".join(f"{n.split(' (')[0]}: {sum(V1[n])}/15" for n in names)
    ax.set_title("v1 stress test (15 problems): retrieval helps most on hard and noisy inputs",
                 color=INK, fontsize=11, loc="left", pad=30)
    fig.text(0.01, 0.01, "Totals  " + totals, color=INK2, fontsize=7.5)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(os.path.join(ROOT, "docs", "v1_stress_test.png"), facecolor="white")


def v2(path):
    s = json.load(open(path))["results"]
    systems = [k for k in ("base", "base+rag", "finetuned", "finetuned+rag") if k in s]
    sets = list(next(iter(s.values())))
    label = {"asdiv_test": "ASDiv held-out", "asdiv_typos": "with typos", "svamp": "SVAMP", "hard": "hand-written"}
    vals, errs = [], []
    for sy in systems:
        acc = [100 * s[sy][st]["accuracy"] for st in sets]
        lo = [a - 100 * s[sy][st]["ci95"][0] for a, st in zip(acc, sets)]
        hi = [100 * s[sy][st]["ci95"][1] - a for a, st in zip(acc, sets)]
        vals.append(acc)
        errs.append([lo, hi])
    fig, ax = plt.subplots(figsize=(8, 3.8), dpi=200)
    grouped(ax, [label.get(x, x) for x in sets], systems, vals, err=errs, ymax=100)
    ax.set_ylabel("accuracy % (95% CI)", color=INK2, fontsize=9)
    ax.set_title("v2: leak-free evaluation, {base, fine-tuned} × {no RAG, RAG}", color=INK, fontsize=11,
                 loc="left", pad=30)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "docs", "v2_accuracy.png"), facecolor="white")


if __name__ == "__main__":
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    v2(sys.argv[1]) if len(sys.argv) > 1 else v1()
