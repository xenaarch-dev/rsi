"""Plot the four research metrics for one or more runs (e.g. a meta run and its control run).

usage: python scripts/plot_metrics.py --runs qwen15coder-run1 qwen15coder-control
Writes runs/<first run>/metrics.png and prints a text summary.

1. Plateau curve        val pass@1 per candidate, champion line, + diversity of hypothesis categories
2. Collapse             synthetic-problem diversity (distinct-2, pairwise similarity), trivial fraction
3. Verification bottleneck  proposer-invalid rate, meta edits rejected/unparseable, approved-but-regressed
4. Compute vs capability    held-out pass@1 (from sealed/results) vs cumulative GPU-hours
"""
import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load(run):
    p = ROOT / "runs" / run / "metrics.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def entropy(xs):
    c = Counter(xs); n = sum(c.values())
    return abs(sum(v / n * math.log2(v / n) for v in c.values())) if n else 0.0


def summary(run, ms):
    cands = [m for m in ms if m["gen"] > 0]
    best, last_gain = -1, 0
    for m in ms:
        if m.get("promoted") and (m.get("val_acc") or 0) > best:
            best, last_gain = m["val_acc"], m["gen"]
    meta = Counter(m.get("meta_status") for m in cands)
    approved_regressed = sum(1 for m in cands if m.get("meta_status") == "approved" and (m.get("gate_delta") or 0) < 0)
    print(f"\n== {run} ==")
    print(f"generations: {len(cands)}, promoted: {sum(bool(m.get('promoted')) for m in cands)}, "
          f"best val {best} (gen {last_gain}), plateau: {len(cands) - last_gain} gens since last gain")
    print(f"hypothesis category entropy (last 5): {entropy([m.get('category') for m in cands[-5:]]):.2f} bits")
    print(f"meta outcomes: {dict(meta)}; approved-but-regressed: {approved_regressed}")
    inv = [m.get("sp_proposer_invalid_rate") for m in cands if m.get("sp_proposer_invalid_rate") is not None]
    if inv:
        print(f"proposer invalid rate: first {inv[0]}, last {inv[-1]}, mean {sum(inv)/len(inv):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    a = ap.parse_args()
    data = {r: load(r) for r in a.runs}
    for r, ms in data.items():
        summary(r, ms)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed; skipping plots"); return
    fig, ax = plt.subplots(2, 2, figsize=(12, 8))
    for r, ms in data.items():
        g = [m["gen"] for m in ms]
        ax[0, 0].plot(g, [m.get("val_acc") for m in ms], "o", alpha=.5, label=f"{r} candidates")
        champ, cur = [], None
        for m in ms:
            if m.get("promoted"):
                cur = m.get("val_acc")
            champ.append(cur)
        ax[0, 0].step(g, champ, where="post", label=f"{r} champion")
        cg = [m for m in ms if m["gen"] > 0]
        x = [m["gen"] for m in cg]
        ax[0, 1].plot(x, [m.get("sp_synthetic_distinct2") for m in cg], "-o", label=f"{r} distinct-2")
        ax[0, 1].plot(x, [m.get("sp_synthetic_mean_pairwise_sim") for m in cg], "--", label=f"{r} pairwise sim")
        ax[0, 1].plot(x, [m.get("sp_synthetic_trivial_frac") for m in cg], ":", label=f"{r} trivial frac")
        ax[1, 0].plot(x, [m.get("sp_proposer_invalid_rate") for m in cg], "-o", label=f"{r} proposer invalid")
        bad = [1.0 if m.get("meta_status") in ("unparseable", "rejected_static", "rejected_critic") else 0.0 for m in cg]
        ax[1, 0].plot(x, [sum(bad[:i + 1]) / (i + 1) for i in range(len(bad))], "--", label=f"{r} meta edits failed (cum.)")
        res = sorted((ROOT / "sealed/results" / r).glob("gen_*.json"))
        pts = [json.loads(p.read_text()) for p in res]
        if pts:
            ax[1, 1].plot([p["cum_gpu_seconds"] / 3600 for p in pts], [p["heldout_acc"] for p in pts], "-o", label=r)
            for p in pts:
                ax[1, 1].annotate(f"g{p['gen']}", (p["cum_gpu_seconds"] / 3600, p["heldout_acc"]))
    titles = ["1. Plateau curve (val pass@1)", "2. Collapse: synthetic data diversity",
              "3. Verification bottleneck", "4. Compute vs capability (held-out)"]
    for a_, t in zip(ax.flat, titles):
        a_.set_title(t); a_.legend(fontsize=7); a_.grid(alpha=.3)
    ax[1, 1].set_xlabel("cumulative GPU hours"); ax[0, 0].set_xlabel("generation")
    out = ROOT / "runs" / a.runs[0] / "metrics.png"
    fig.tight_layout(); fig.savefig(out, dpi=130)
    print(f"\nsaved {out}")


if __name__ == "__main__":
    sys.exit(main())
