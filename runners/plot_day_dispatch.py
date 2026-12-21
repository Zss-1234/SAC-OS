# -*- coding: utf-8 -*-
"""Plot a one-day SAC-OS dispatch trajectory in the Figure 7 four-panel style.

Default: test day 2021-02-28 (test-set index 58), SAC-OS seed 0.
Outputs:
  results_day_dispatch/fig7_day_dispatch.png
  results_day_dispatch/day_dispatch_hourly.csv

Run from the repository root:
  python runners/plot_day_dispatch.py
  python runners/plot_day_dispatch.py --day 58 --tag four_algo_five_seeds/sac_s0
"""
import argparse
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "runners"))
import evaluate_test as et  # noqa: E402


def build_agent(mod):
    return mod.SACContinuous(
        actor_lr=5e-4, critic_lr=3e-3, alpha_lr=3e-4,
        hidden_dim=128, num_episodes=10, batch_size=64,
        projected_action=True,
    )


def collect_day(agent, env, day, projected):
    state = et._reset_to_day(env, day)
    rows = []
    done = False
    while not done:
        hour = env.step_count
        t = env.idx + env.step_count
        price = float(env.df["price"][t])
        load = float(env.df["Global_active_power"][t])
        pv = float(env.df["pv"][t])
        wt = float(env.df["wt"][t])
        state_t = torch.tensor([state], dtype=torch.float32)
        action = et._action(agent, "sac", state_t, env)
        next_state, reward, done, info = env.step(action, projected=projected)
        rows.append({
            "hour": hour,
            "date": env.df["datetime"][t] if "datetime" in env.df else "",
            "price": price,
            "load": load,
            "pv": pv,
            "wt": wt,
            "p_ess_1": float(info["p_ess_1"]),
            "p_ess_2": float(info["p_ess_2"]),
            "soc_1": float(info["soc_1"]),
            "soc_2": float(info["soc_2"]),
            "trade": float(info["trade"]),
        })
        state = next_state
    return pd.DataFrame(rows)


def plot_day(df, out_path):
    df = df.copy()
    df["gap"] = df["load"] - df["pv"] - df["wt"]
    df["ess_sum"] = df["p_ess_1"] + df["p_ess_2"]
    df["dg_total"] = (df["load"] + df["ess_sum"] - df["pv"] - df["wt"]
                      - df["trade"])
    x = df["hour"].to_numpy()
    markers = [7, 19, 21]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 26,
        "axes.linewidth": 2.0,
        "xtick.major.width": 2.0,
        "ytick.major.width": 2.0,
        "xtick.major.size": 7,
        "ytick.major.size": 7,
        "xtick.labelsize": 28,
        "ytick.labelsize": 28,
        "axes.labelsize": 38,
        "legend.fontsize": 28,
    })
    fig, axes = plt.subplots(4, 1, figsize=(20, 20), dpi=300)
    fig.subplots_adjust(left=0.11, right=0.949, top=0.939, bottom=0.078,
                        hspace=0.44)

    blue, orange = "#1f78b4", "#fe7f0e"
    navy, lime = "#000080", "#00ff00"
    price_blue, red = "#0000ff", "#e00000"

    ax = axes[0]
    ax.plot(x, df["gap"], color=blue, linewidth=3.0,
            marker="*", markersize=16, markevery=markers,
            label="Gaps between consumption\n(load) and generation (PV, WT)")
    ax.set_ylabel("Power (kW)")
    ax.legend(loc="lower left", framealpha=0.95, fancybox=True)

    ax = axes[1]
    ax.plot(x, df["soc_1"], color=navy, linewidth=3.0,
            marker="*", markersize=18, markevery=markers, label="SoC_1")
    ax.plot(x, df["soc_2"], color=lime, linewidth=3.0,
            marker="o", markersize=17, markevery=markers, label="SoC_2")
    ax.set_ylabel("State of charge")
    ax.legend(loc="lower left", framealpha=0.95, fancybox=True)

    ax = axes[2]
    ax.plot(x, df["dg_total"], color=blue, linewidth=3.0,
            marker="o", markersize=15, markevery=markers,
            label="Total generation of DGs")
    ax.plot(x, df["trade"], color=orange, linewidth=3.0,
            marker="*", markersize=17, markevery=markers,
            label="The traded power")
    ax.set_ylabel("Power (kW)")
    ax.legend(loc="lower left", framealpha=0.95, fancybox=True)

    ax = axes[3]
    ax.plot(x, df["price"], color=price_blue, linewidth=3.0,
            marker="*", markersize=16, markevery=markers)
    ax.set_ylabel("Electricity price ($/kWh)")

    for ax in axes:
        ax.set_xlabel("Time")
        ax.set_xlim(-1.15, 24.15)
        ax.tick_params(axis="y", colors="blue", labelsize=28)
        ax.tick_params(axis="x", colors="black", labelsize=28)
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_linewidth(2.0)
        for h in [7, 19, 21]:
            ax.axvline(h, color=red, linestyle="--", linewidth=2.0)
        ax.margins(y=0.12)

    axes[0].text(7, 1.22, "Gap at peak time",
                 transform=axes[0].get_xaxis_transform(),
                 ha="center", va="bottom", color=red,
                 fontsize=30, clip_on=False)
    axes[0].text(20, 1.22, "Gap during peak period",
                 transform=axes[0].get_xaxis_transform(),
                 ha="center", va="bottom", color=red,
                 fontsize=30, clip_on=False)

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", type=int, default=58,
                    help="test-set day index; default 58 = 2021-02-28")
    ap.add_argument("--tag", default="four_algo_five_seeds/sac_s0",
                    help="model/<tag>")
    ap.add_argument("--out", default="results_day_dispatch")
    ap.add_argument("--name", default="fig7_day_dispatch")
    args = ap.parse_args()

    mod = et._setup_import("sac")
    agent = build_agent(mod)
    et._load_actor(agent, os.path.join(BASE, "model", args.tag))
    env = mod.my_env.MicroGridForContinuous(
        {"with_datetime": False, "r_mode": "self_balance_plus_emission"},
        run_mode="test",
    )
    projected = bool(getattr(agent, "projected_action", False))
    df = collect_day(agent, env, args.day, projected)

    out_dir = os.path.join(BASE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "day_dispatch_hourly.csv")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    png_path = os.path.join(out_dir, f"{args.name}.png")
    plot_day(df, png_path)
    print(f"[day] {args.day}")
    print(f"[csv] {csv_path}")
    print(f"[fig] {png_path}")


if __name__ == "__main__":
    main()
