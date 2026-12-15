# -*- coding: utf-8 -*-
"""Plot the two safety ablation pairs from the five-seed training logs.

Outputs:
  results_safety_ablation_train/fig_sac_vs_without_training_lines.png
  results_safety_ablation_train/fig_sac_vs_rs_training_lines.png
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_IN = os.path.join(BASE, "results_safety_ablation_train", "train_curves.csv")
DEFAULT_OUT = os.path.join(BASE, "results_safety_ablation_train")

COLORS = {
    "SAC-OS": "#2ca02c",
    "SAC without OS": "#7f7f7f",
    "SAC-RS": "#d62728",
}


def smooth(y, window=10):
    y = np.asarray(y, dtype=float)
    if window <= 1 or len(y) < window:
        return y
    pad = window // 2
    ypad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(ypad, kernel, mode="valid")[:len(y)]


def plot_pair(df, label_a, label_b, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 6.4), dpi=300)
    for label in [label_a, label_b]:
        sub = df[df["method"] == label].sort_values("episode")
        ep = sub["episode"].to_numpy(dtype=float)
        viol = np.cumsum(sub["violations_mean"].to_numpy(dtype=float))
        obj = smooth(sub["objective_mean"].to_numpy(dtype=float), 10)
        axes[0].plot(ep, viol, color=COLORS[label], linewidth=2.5, label=label)
        axes[1].plot(ep, obj, color=COLORS[label], linewidth=2.5, label=label)

    axes[0].set_xlabel("Episodes", fontsize=20)
    axes[0].set_ylabel("Cumulative SoC violations", fontsize=20)
    axes[0].tick_params(labelsize=14)
    axes[0].legend(fontsize=15, framealpha=0.95)
    axes[0].grid(alpha=0.2)

    axes[1].set_xlabel("Episodes", fontsize=20)
    axes[1].set_ylabel("The weighted sum of multiple objectives", fontsize=18, labelpad=12)
    axes[1].tick_params(labelsize=14)
    axes[1].legend(fontsize=15, framealpha=0.95)
    axes[1].grid(alpha=0.2)

    for ax in axes:
        ax.margins(x=0.01)
    plt.subplots_adjust(left=0.12, right=0.98, bottom=0.14, top=0.90, wspace=0.38)
    plt.savefig(out_path, dpi=300, facecolor="white", pad_inches=0.5, bbox_inches="tight")
    plt.close(fig)
    print(f"[plot] {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default=DEFAULT_IN)
    ap.add_argument("--out", default=DEFAULT_OUT)
    args = ap.parse_args()
    df = pd.read_csv(args.input)
    os.makedirs(args.out, exist_ok=True)
    plot_pair(df, "SAC-OS", "SAC without OS",
              os.path.join(args.out, "fig_sac_vs_without_training_lines.png"))
    plot_pair(df, "SAC-OS", "SAC-RS",
              os.path.join(args.out, "fig_sac_vs_rs_training_lines.png"))


if __name__ == "__main__":
    main()
