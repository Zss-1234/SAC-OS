# -*- coding: utf-8 -*-
"""Plot the SAC-OS cost--self-balance Pareto front.

The experiment itself is run by ``run_pareto_weights.py``.  This module only
contains the Pareto-front detection and plotting code, so the figure can be
redrawn without retraining or re-evaluating:

    python runners/plot_pareto.py --out results_pareto
"""
import argparse
import os

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 18,
    "axes.linewidth": 1.5,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
})

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COLOR = "#2a6f97"


def pareto_front(df):
    """Return non-dominated points (both objectives minimized)."""
    pts = []
    for _, r in df.iterrows():
        dominated = False
        for _, q in df.iterrows():
            if (q["cost_mean"] <= r["cost_mean"]
                    and q["self_balance_mean"] <= r["self_balance_mean"]
                    and (q["cost_mean"] < r["cost_mean"]
                         or q["self_balance_mean"] < r["self_balance_mean"])):
                dominated = True
                break
        if not dominated:
            pts.append(r)
    return pd.DataFrame(pts).sort_values("cost_mean")


def plot_pareto(df, front, out_path):
    fig, ax = plt.subplots(figsize=(8, 6.8), dpi=600)
    ax.plot(df["cost_mean"], df["self_balance_mean"],
            "o", color=COLOR, ms=9, zorder=3)

    offsets = {
        1.0: (10, 8),
        0.9: (10, 8),
        0.7: (10, -14),
        0.5: (10, -14),
        0.3: (-50, -12),
        0.1: (10, 8),
        0.0: (10, -4),
    }
    for _, r in df.iterrows():
        key = round(float(r["rho_cost"]), 1)
        ax.annotate(f"({r['rho_cost']:.1f}, {r['rho_self_balance']:.1f})",
                    (r["cost_mean"], r["self_balance_mean"]),
                    xytext=offsets.get(key, (8, 8)),
                    textcoords="offset points", fontsize=12,
                    annotation_clip=False)

    if len(front) > 1:
        ax.plot(front["cost_mean"], front["self_balance_mean"],
                color="#d62728", linewidth=2.5, zorder=2,
                label="Pareto front")

    ax.set_xlabel("The operational cost", fontsize=22)
    ax.set_ylabel("The self-balance", fontsize=22)
    ax.grid(False)
    ax.margins(x=0.18, y=0.14)
    if len(front) > 1:
        ax.legend(fontsize=16, framealpha=0.95, loc="upper right")

    plt.tight_layout()
    fig.subplots_adjust(left=0.18, bottom=0.14, right=0.98, top=0.92)
    plt.savefig(out_path, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results_pareto",
                    help="directory containing summary_all.csv / pareto_front.csv")
    ap.add_argument("--summary", default=None,
                    help="default: <out>/summary_all.csv")
    ap.add_argument("--front", default=None,
                    help="default: <out>/pareto_front.csv")
    ap.add_argument("--fig", default=None,
                    help="default: <out>/fig_pareto_cost_trade.png")
    args = ap.parse_args()

    out_dir = args.out
    if not os.path.isabs(out_dir):
        out_dir = os.path.join(BASE, out_dir)
    summary_path = args.summary or os.path.join(out_dir, "summary_all.csv")
    front_path = args.front or os.path.join(out_dir, "pareto_front.csv")
    fig_path = args.fig or os.path.join(out_dir, "fig_pareto_cost_trade.png")

    df = pd.read_csv(summary_path)
    front = pd.read_csv(front_path) if os.path.exists(front_path) else pareto_front(df)
    plot_pareto(df, front, fig_path)
    print(f"[fig] {fig_path}")


if __name__ == "__main__":
    main()
