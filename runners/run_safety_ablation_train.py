# -*- coding: utf-8 -*-
"""Train SAC-OS, SAC-RS and SAC without OS for seeds 0-4.

PyCharm usage:
    Right-click this file -> Run 'run_safety_ablation_train'

Outputs:
  model/multiseed_safety_ablation_train/sac_s{0..4}
  model/multiseed_safety_ablation_train/sac_rs_s{0..4}
  model/multiseed_safety_ablation_train/sac_without_scaling_s{0..4}
  list/multiseed_safety_ablation_train/...

The trained models are used directly by run_safety_ablation_test.py.
"""
import argparse
import os
import pickle
import subprocess
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEEDS = [0, 1, 2, 3, 4]
MODELS_PREFIX = "multiseed_safety_ablation_train"
OUT_DIR = "results_safety_ablation_train"
METHODS = [
    ("run_sac_os.py", "sac", "SAC-OS", "#2ca02c"),
    ("run_sac_rs.py", "sac_rs", "SAC-RS", "#d62728"),
    ("run_sac_without_scaling.py", "sac_without_scaling", "SAC without OS", "#7f7f7f"),
]


def _load_pickle(path):
    with open(path, "rb") as f:
        return pickle.load(f)


def _smooth(y, window):
    y = np.asarray(y, dtype=float)
    if window <= 1 or len(y) < window:
        return y, np.arange(len(y))
    kernel = np.ones(window, dtype=float) / window
    out = np.convolve(y, kernel, mode="valid")
    return out, np.arange(window - 1, len(y))


def plot_training_curves(seeds, prefix):
    """Plot mean |trade| and violations per episode over seeds."""
    out_dir = os.path.join(BASE, OUT_DIR)
    os.makedirs(out_dir, exist_ok=True)
    rows = []

    series = {}
    for _, tag, label, color in METHODS:
        trades, costs, viols, objs = [], [], [], []
        for seed in seeds:
            base = os.path.join(BASE, "list", prefix, f"{tag}_s{seed}")
            trade_path = os.path.join(base, "trade", "trade_list.pickle")
            cost_path = os.path.join(base, "cost", "total_cost_list.pickle")
            if not os.path.isfile(trade_path):
                print(f"[plot] missing trade log: {trade_path}", flush=True)
                continue
            if not os.path.isfile(cost_path):
                print(f"[plot] missing cost log: {cost_path}", flush=True)
                continue
            trade = np.abs(np.asarray(_load_pickle(trade_path), dtype=float))
            cost = np.asarray(_load_pickle(cost_path), dtype=float)
            viol_path = os.path.join(base, "out_range", "out_range_list.pickle")
            if os.path.isfile(viol_path):
                viol = np.asarray(_load_pickle(viol_path), dtype=float)
            else:
                viol = np.zeros_like(trade)
            n = min(len(trade), len(viol), len(cost))
            trades.append(trade[:n])
            costs.append(cost[:n])
            viols.append(viol[:n])
            # 0.7*cost + 0.3*self_balance; self_balance = 5*|trade|
            objs.append(0.7 * cost[:n] + 1.5 * trade[:n])

        if not trades:
            continue
        n = min(len(x) for x in trades)
        trade_mat = np.vstack([x[:n] for x in trades])
        cost_mat = np.vstack([x[:n] for x in costs])
        viol_mat = np.vstack([x[:n] for x in viols])
        obj_mat = np.vstack([x[:n] for x in objs])
        trade_mean = trade_mat.mean(axis=0)
        trade_std = trade_mat.std(axis=0, ddof=1) if len(trades) > 1 else np.zeros(n)
        cost_mean = cost_mat.mean(axis=0)
        cost_std = cost_mat.std(axis=0, ddof=1) if len(costs) > 1 else np.zeros(n)
        viol_mean = viol_mat.mean(axis=0)
        viol_std = viol_mat.std(axis=0, ddof=1) if len(viols) > 1 else np.zeros(n)
        obj_mean = obj_mat.mean(axis=0)
        obj_std = obj_mat.std(axis=0, ddof=1) if len(objs) > 1 else np.zeros(n)
        series[label] = {
            "color": color,
            "trade_mean": trade_mean, "trade_std": trade_std,
            "cost_mean": cost_mean, "cost_std": cost_std,
            "viol_mean": viol_mean, "viol_std": viol_std,
            "obj_mean": obj_mean, "obj_std": obj_std,
        }
        for ep in range(n):
            rows.append({
                "method": label, "episode": ep + 1,
                "trade_mean": trade_mean[ep], "trade_std": trade_std[ep],
                "cost_mean": cost_mean[ep], "cost_std": cost_std[ep],
                "violations_mean": viol_mean[ep], "violations_std": viol_std[ep],
                "objective_mean": obj_mean[ep], "objective_std": obj_std[ep],
            })

    if not series:
        print("[plot] no training logs found, skip figures.", flush=True)
        return

    import csv
    with open(os.path.join(out_dir, "train_curves.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "method", "episode", "trade_mean", "trade_std",
            "cost_mean", "cost_std",
            "violations_mean", "violations_std",
            "objective_mean", "objective_std",
        ])
        writer.writeheader()
        writer.writerows(rows)

    specs = [
        ("trade", "fig9_train_trade.png", "Mean |trade| per episode (kW)", "Training trade"),
        ("viol", "fig10_train_violations.png", "Requested violations per episode", "Training requested violations"),
        ("obj", "fig11_train_objective.png", "Comprehensive objective per episode", "Training comprehensive objective"),
        ("cost", "fig12_train_cost.png", "Total cost per episode", "Training cost"),
    ]
    for key, fname, ylabel, title in specs:
        fig, ax = plt.subplots(figsize=(7.2, 4.6), dpi=600)
        for label, s in series.items():
            mean = s[f"{key}_mean"]
            std = s[f"{key}_std"]
            sm, x = _smooth(mean, 31)
            ss, _ = _smooth(std, 31)
            ax.plot(x, sm, color=s["color"], linewidth=2.4, label=label)
            ax.fill_between(x, sm - ss, sm + ss, color=s["color"], alpha=0.15)
        ax.set_xlabel("Episode", fontsize=14)
        ax.set_ylabel(ylabel, fontsize=14)
        ax.set_title(title, fontsize=14)
        ax.legend(fontsize=11, framealpha=0.95)
        ax.grid(alpha=0.2)
        ax.tick_params(labelsize=10)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, fname), bbox_inches="tight", facecolor="white")
        plt.close(fig)
        print(f"[plot] {os.path.join(out_dir, fname)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--models-prefix", default=MODELS_PREFIX)
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip a seed/method whose model directory already exists")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    print(f"models-prefix={args.models_prefix}, seeds={seeds}, episodes={args.episodes}")

    for seed in seeds:
        print(f"\n================ seed {seed} ================", flush=True)
        for script, tag, _, _ in METHODS:
            out_tag = f"{args.models_prefix}/{tag}_s{seed}"
            model_dir = os.path.join(BASE, "model", args.models_prefix, f"{tag}_s{seed}")
            if args.skip_existing and os.path.isdir(model_dir):
                print(f"[skip] {script} seed={seed}: {model_dir} exists", flush=True)
                continue
            cmd = [
                sys.executable,
                os.path.join("runners", script),
                "--episodes", str(args.episodes),
                "--seed", str(seed),
                "--tag", out_tag,
            ]
            print("\n" + "#" * 80, flush=True)
            print("RUN:", " ".join(cmd), flush=True)
            print("#" * 80, flush=True)
            subprocess.run(cmd, cwd=BASE, check=True)

    plot_training_curves(seeds, args.models_prefix)
    subprocess.run(
        [sys.executable, os.path.join("runners", "plot_safety_training_pairs.py")],
        cwd=BASE, check=True,
    )

    print("\n全部三种方法的训练结束。", flush=True)
    print("下一步：python runners/run_safety_ablation_test.py "
          f"--models {args.models_prefix} --seeds {','.join(str(s) for s in seeds)}", flush=True)


if __name__ == "__main__":
    main()
