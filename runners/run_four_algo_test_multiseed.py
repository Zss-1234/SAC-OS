# -*- coding: utf-8 -*-
"""Evaluate four algorithms on the fixed test set over three seeds.

For each algorithm and seed, this runner calls evaluate_test.py on the same
chronological 2021 test set, then aggregates the daily curves and plots the
three test metrics as line charts (31-day moving average).

Outputs (default):
  results_test_multiseed/
    <algo>_multiseed_<algo>_s<seed>_daily.csv
    summary_all.csv
    summary_seeds.csv
    fig_test_weighted_lines.png
    fig_test_cost_lines.png
    fig_test_trade_lines.png
    fig_test_three_metrics_lines.png

Run from the repository root or right-click Run in PyCharm:
    python runners/run_four_algo_test_multiseed.py
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGOS = ["sac", "ddpg", "td3", "dqn"]
PLOT_ALGOS = ["ddpg", "td3", "sac", "dqn"]
LABELS = {"sac": "SAC-OS", "ddpg": "DDPG", "td3": "TD3", "dqn": "DQN"}
COLORS = {"sac": "#2ca02c", "ddpg": "#1f77b4",
          "td3": "#ff7f0e", "dqn": "#800080"}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 18,
    "axes.linewidth": 1.5,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
})


def _safe(tag):
    return tag.replace("/", "_").replace("\\", "_").replace(" ", "_")


def run_eval(algo, seed, out_dir, tag_prefix="multiseed"):
    tag = f"{tag_prefix}/{algo}_s{seed}"
    cmd = [
        sys.executable,
        os.path.join(BASE, "runners", "evaluate_test.py"),
        "--algo", algo,
        "--tag", tag,
        "--out", out_dir,
    ]
    print(f"[eval] {algo} seed={seed}", flush=True)
    subprocess.run(cmd, cwd=BASE, check=True)


def smooth(y, window=31):
    if window is None or window <= 1:
        return y
    pad = window // 2
    ypad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(ypad, kernel, mode="valid")[:len(y)]


def load_daily(out_dir, algo, seed, tag_prefix="multiseed"):
    tag = f"{tag_prefix}/{algo}_s{seed}"
    path = os.path.join(out_dir, f"{algo}_{_safe(tag)}_daily.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def plot_metric(daily, metric, ylabel, out_path, smooth_window=31):
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=300)
    for algo in PLOT_ALGOS:
        curves = []
        for seed in sorted(daily[algo].keys()):
            y = daily[algo][seed][metric].to_numpy(dtype=float)
            curves.append(smooth(y, smooth_window))
        n = min(len(c) for c in curves)
        m = np.vstack([c[:n] for c in curves])
        mean = m.mean(axis=0)
        ax.plot(np.arange(len(mean)), mean,
                color=COLORS[algo], linewidth=2.4, label=LABELS[algo])
    ax.set_xlabel("Test day", fontsize=20)
    ax.set_ylabel(ylabel, fontsize=20)
    ax.set_title(f"Test-set {ylabel.lower()} ({smooth_window}-day moving average)",
                 fontsize=20)
    ax.tick_params(labelsize=16)
    ax.grid(alpha=0.2)
    ax.legend(fontsize=15, framealpha=0.95)
    ax.margins(x=0.01)
    plt.tight_layout()
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_three(daily, out_path, smooth_window=31):
    specs = [
        ("weighted", "Weighted objective"),
        ("cost", "Operational cost"),
        ("trade_abs", "Sum of absolute traded power"),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 10.0),
                             dpi=300, sharex=True)
    for ax, (metric, ylabel) in zip(axes, specs):
        for algo in PLOT_ALGOS:
            curves = []
            for seed in sorted(daily[algo].keys()):
                y = daily[algo][seed][metric].to_numpy(dtype=float)
                curves.append(smooth(y, smooth_window))
            n = min(len(c) for c in curves)
            m = np.vstack([c[:n] for c in curves])
            ax.plot(np.arange(len(m.mean(axis=0))), m.mean(axis=0),
                    color=COLORS[algo], linewidth=2.3, label=LABELS[algo])
        ax.set_ylabel(ylabel, fontsize=20)
        ax.tick_params(labelsize=16)
        ax.grid(alpha=0.2)
        ax.margins(x=0.01)
    axes[-1].set_xlabel("Test day", fontsize=20)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=1,
               bbox_to_anchor=(0.99, 0.995), fontsize=16,
               frameon=True, framealpha=0.95)
    plt.tight_layout(h_pad=3.5, rect=(0, 0, 1, 0.84))
    plt.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--tag-prefix", default="four_algo_five_seeds",
                    help="model tag prefix, e.g. four_algo_five_seeds or multiseed")
    ap.add_argument("--fig-prefix", default="fig_test",
                    help="output figure prefix, e.g. fig_test or fig13")
    ap.add_argument("--fig-mode", choices=["prefix", "manuscript"], default="manuscript",
                    help="manuscript: output fig3/fig4/fig5 only; prefix: use --fig-prefix")
    ap.add_argument("--out", default="results_four_algo_five_seeds_test")
    ap.add_argument("--smooth", type=int, default=31)
    ap.add_argument("--no-run", action="store_true",
                    help="only replot existing daily CSVs")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_dir = os.path.abspath(os.path.join(BASE, args.out))
    os.makedirs(out_dir, exist_ok=True)

    if not args.no_run:
        for algo in ALGOS:
            for seed in seeds:
                run_eval(algo, seed, args.out, args.tag_prefix)

    daily = {algo: {} for algo in ALGOS}
    seed_rows = []
    for algo in ALGOS:
        for seed in seeds:
            df = load_daily(out_dir, algo, seed, args.tag_prefix)
            daily[algo][seed] = df
            seed_rows.append({
                "algo": algo,
                "label": LABELS[algo],
                "seed": seed,
                "days": len(df),
                "weighted_mean": df["weighted"].mean(),
                "weighted_std": df["weighted"].std(ddof=1),
                "cost_mean": df["cost"].mean(),
                "cost_std": df["cost"].std(ddof=1),
                "trade_mean": df["trade_abs"].mean(),
                "trade_std": df["trade_abs"].std(ddof=1),
            })

    seed_df = pd.DataFrame(seed_rows)
    seed_df.to_csv(os.path.join(out_dir, "summary_seeds.csv"),
                   index=False, encoding="utf-8-sig")

    agg_rows = []
    for algo in ALGOS:
        sub = seed_df[seed_df["algo"] == algo]
        agg_rows.append({
            "algo": algo,
            "label": LABELS[algo],
            "seeds": len(sub),
            "weighted_mean": sub["weighted_mean"].mean(),
            "weighted_std": sub["weighted_mean"].std(ddof=1),
            "cost_mean": sub["cost_mean"].mean(),
            "cost_std": sub["cost_mean"].std(ddof=1),
            "trade_mean": sub["trade_mean"].mean(),
            "trade_std": sub["trade_mean"].std(ddof=1),
        })
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(os.path.join(out_dir, "summary_all.csv"),
                  index=False, encoding="utf-8-sig")

    if args.fig_mode == "manuscript":
        plot_metric(daily, "weighted", "Weighted objective",
                    os.path.join(out_dir, "fig3_weighted_lines.png"),
                    args.smooth)
        plot_metric(daily, "cost", "Operational cost",
                    os.path.join(out_dir, "fig4_cost_lines.png"),
                    args.smooth)
        plot_metric(daily, "trade_abs", "Sum of absolute traded power",
                    os.path.join(out_dir, "fig5_trade_lines.png"),
                    args.smooth)
    else:
        plot_metric(daily, "weighted", "Weighted objective",
                    os.path.join(out_dir, f"{args.fig_prefix}_weighted_lines.png"),
                    args.smooth)
        plot_metric(daily, "cost", "Operational cost",
                    os.path.join(out_dir, f"{args.fig_prefix}_cost_lines.png"),
                    args.smooth)
        plot_metric(daily, "trade_abs", "Sum of absolute traded power",
                    os.path.join(out_dir, f"{args.fig_prefix}_trade_lines.png"),
                    args.smooth)
        plot_three(daily, os.path.join(out_dir, f"{args.fig_prefix}_three_metrics_lines.png"),
                   args.smooth)

    print("\n[summary]")
    print(agg_df.to_string(index=False))
    print(f"\n[out] {out_dir}")


if __name__ == "__main__":
    main()
