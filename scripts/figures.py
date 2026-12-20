"""Figures for the reproduction report.

Usage: python scripts/figures.py
Writes notes/figs/*.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "notes" / "figs"
FIG.mkdir(parents=True, exist_ok=True)


def hist(run):
    p = ROOT / "runs" / run / "metrics.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def curve(runs, key="test_acc"):
    series = {}
    for r in runs:
        h = [x for x in hist(r) if key in x]
        if h:
            series[r] = ([x["epoch"] for x in h], [x[key] for x in h])
    return series


def plot_grokking():
    groups = {
        "StepJEPA p_drop=0.5": [f"pq_canonical_s{i}" for i in range(5)],
        "w/o JEPA": [f"pq_nojepa_s{i}" for i in range(3)],
        "Explicit CoT": [f"pq_cot_s{i}" for i in range(3)],
        "p_drop=0": [f"pq_pdrop0_s{i}" for i in range(2)],
        "p_drop=1 (neutral s0)": [f"pq_neutral_pdrop10_s{i}" for i in range(2)],
        "p_drop=1 (query s0, ours)": [f"pq_query_pdrop10_s{i}" for i in range(2)],
        "shuffled JEPA targets": [f"pq_shuffle_step_s{i}" for i in range(2)],
    }
    fig, ax = plt.subplots(figsize=(9, 5.5))
    plotted = 0
    for label, runs in groups.items():
        s = curve(runs)
        if not s:
            continue
        plotted += 1
        for i, (r, (xs, ys)) in enumerate(s.items()):
            ax.plot(xs, ys, alpha=0.35, linewidth=1,
                    color=plt.cm.tab10(plotted % 10))
        n = max(len(v[0]) for v in s.values())
        mean = []
        for e in range(n):
            vals = [v[1][e] for v in s.values() if e < len(v[1])]
            mean.append(sum(vals) / len(vals))
        ax.plot(range(n), mean, linewidth=2.2, label=label,
                color=plt.cm.tab10(plotted % 10))
    if not plotted:
        plt.close(fig)
        return
    ax.axhline(50, linestyle="--", color="gray", linewidth=1, label="chance")
    ax.set_xlabel("epoch")
    ax.set_ylabel("ProntoQA test accuracy (%)")
    ax.set_title("19M from-scratch ProntoQA: grokking curves (thin = seeds, thick = mean)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_ylim(0, 105)
    fig.tight_layout()
    fig.savefig(FIG / "grokking_curves.png", dpi=140)
    plt.close(fig)
    print("wrote grokking_curves.png")


def plot_bandwidth():
    ks = [1, 2, 4]
    data = {}
    for k in ks:
        rows = [hist(f"igsm_K{k}_s{s}") for s in (0, 1)]
        rows = [r for r in rows if r]
        if not rows:
            continue
        def last(key):
            vals = [r[-1][key] for r in rows if key in r[-1]]
            return sum(vals) / len(vals) if vals else None
        data[k] = (last("test_acc"), last("test8_acc"), last("test10_acc"))
    if not data:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    labels = ["3-6 step (ID)", "8 step (OOD)", "10 step (OOD)"]
    width = 0.25
    for i, lab in enumerate(labels):
        xs = [k + (i - 1) * width for k in data]
        ys = [data[k][i] if data[k][i] is not None else 0 for k in data]
        ax.bar(xs, ys, width, label=lab)
    ax.set_xticks(list(data))
    ax.set_xlabel("K (latent slots per step)")
    ax.set_ylabel("accuracy (%)")
    ax.set_title("Per-step latent bandwidth, 19M scratch iGSM-Small (30k train)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "bandwidth.png", dpi=140)
    plt.close(fig)
    print("wrote bandwidth.png")


if __name__ == "__main__":
    plot_grokking()
    plot_bandwidth()
