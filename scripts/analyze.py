"""Aggregate completed runs into comparison tables against the paper.

Usage: python scripts/analyze.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Paper reference values (arXiv 2611.40377v1, Table 6 / Table 1 / Table 12b)
PAPER_PRONTOQA = {
    "pq_canonical": (98.62, 2.53, "5/5"),
    "pq_nojepa": (51.46, 1.20, "0/3"),
    "pq_cot": (49.29, 1.45, "0/3"),
    "pq_direct": (50.09, 1.45, "0/3"),
    "pq_pdrop0": (67.33, 28.08, "1/3"),
    "pq_neutral_pdrop10": (50.79, 1.06, "0/3"),
    "pq_codi": (52.04, 1.57, "0/3"),
    "pq_simcot": (51.00, 1.09, "0/3"),
}
GROK_THRESHOLD = 90.0


def load_runs():
    out = {}
    for d in sorted((ROOT / "runs").iterdir()):
        if not d.is_dir() or d.name.startswith("_"):
            continue
        sj = d / "summary.json"
        if not sj.exists():
            continue
        s = json.loads(sj.read_text())
        cfg = json.loads((d / "config.json").read_text())
        hist = [json.loads(l) for l in (d / "metrics.jsonl").read_text().splitlines() if l.strip()]
        out[d.name] = {"summary": s, "cfg": cfg, "hist": hist}
    return out


def group_of(name):
    for k in sorted(PAPER_PRONTOQA, key=len, reverse=True):
        if name.startswith(k + "_s"):
            return k
    if name.startswith("pq_query_pdrop10"):
        return "pq_query_pdrop10"
    if name.startswith("pq_query_pdrop05"):
        return "pq_query_pdrop05"
    if name.startswith("pq_shuffle_step"):
        return "pq_shuffle_step"
    if name.startswith("igsm_K"):
        return name.rsplit("_s", 1)[0]
    if name.startswith("igsm_cot"):
        return "igsm_cot"
    return name.rsplit("_s", 1)[0]


def final_test(r):
    h = [x for x in r["hist"] if "test_acc" in x]
    return h[-1]["test_acc"] if h else None


def test_at_best_val(r):
    """Paper protocol (Appendix B): 'All checkpoints are validation-selected.'"""
    h = [x for x in r["hist"] if "test_acc" in x and "val_acc" in x]
    if not h:
        return None
    best = max(h, key=lambda x: (x["val_acc"], -x["epoch"]))
    return best["test_acc"]


def ood_test(r, key):
    h = [x for x in r["hist"] if f"{key}_acc" in x]
    return h[-1][f"{key}_acc"] if h else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    runs = load_runs()
    groups = {}
    for name, r in runs.items():
        groups.setdefault(group_of(name), []).append((name, r))

    report = {"groups": {}, "runs": {}}
    print(f"completed runs: {len(runs)}\n")
    print("=== ProntoQA (19M from scratch, 60 ep, n=800 test) ===")
    print("primary metric = test at best-validation epoch (paper: validation-selected)")
    print(f"{'group':26s} {'n':>2s} {'mean':>7s} {'std':>6s} {'grok':>5s}  "
          f"{'paper mean':>10s} {'paper grok':>10s}  per-seed (final)")
    for g, items in sorted(groups.items()):
        vals = [test_at_best_val(r) for _, r in items]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        mean = st.mean(vals)
        sd = st.stdev(vals) if len(vals) > 1 else 0.0
        grok = sum(v >= GROK_THRESHOLD for v in vals)
        pm = PAPER_PRONTOQA.get(g)
        entry = {"n": len(vals), "mean": mean, "std": sd, "grok": f"{grok}/{len(vals)}",
                 "per_seed_val_selected": {n: test_at_best_val(r) for n, r in items},
                 "per_seed_final": {n: final_test(r) for n, r in items},
                 "paper": pm}
        report["groups"][g] = entry
        ps = f"{pm[0]:10.2f} {pm[2]:>10s}" if pm else f"{'-':>10s} {'-':>10s}"
        print(f"{g:26s} {len(vals):2d} {mean:7.2f} {sd:6.2f} {grok:2d}/{len(vals):<2d}  {ps}  "
              + " ".join(f"{v:.1f}" for v in vals))

    print("\n=== iGSM-Small (19M scratch, 10k train, 10 ep) ===")
    print(f"{'group':16s} {'ID(3-6)':>8s} {'8-step':>8s} {'10-step':>8s}")
    for g, items in sorted(groups.items()):
        if not g.startswith("igsm"):
            continue
        ids, e8, e10 = [], [], []
        for _, r in items:
            v = final_test(r)
            if v is not None:
                ids.append(v)
            a, b = ood_test(r, "test8"), ood_test(r, "test10")
            if a is not None:
                e8.append(a)
            if b is not None:
                e10.append(b)
        if not ids:
            continue
        f = lambda xs: f"{st.mean(xs):8.2f}" if xs else f"{'-':>8s}"
        print(f"{g:16s} {f(ids)} {f(e8)} {f(e10)}")
        report["groups"][g] = {"id": ids, "test8": e8, "test10": e10}
    print("\npaper Table 12b (19M scratch, shared RoPE, 100k train):")
    print("  K=1  37.7 / 11.9 / 8.5    K=2  76.5 / 21.0 / 14.4    K=4  89.9 / 34.2 / 21.8")
    print("paper Table 1 Explicit CoT: 98.1 / 30.3 / 19.7")

    for name, r in runs.items():
        report["runs"][name] = {
            "final_test": final_test(r),
            "peak_test": r["summary"].get("peak_test"),
            "best_val": r["summary"].get("best_val"),
            "wall_s": r["summary"].get("wall_s"),
            "test8": ood_test(r, "test8"), "test10": ood_test(r, "test10"),
        }
    if args.json:
        Path(args.json).write_text(json.dumps(report, indent=2))
        print(f"\nwrote {args.json}")


if __name__ == "__main__":
    main()
