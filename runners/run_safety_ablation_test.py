# -*- coding: utf-8 -*-
"""Test-set comparison: SAC-OS vs SAC without OS, and SAC-OS vs SAC-RS.

For each method and seed (default 0,1,2,3,4), the trained actor is evaluated on the
same fixed chronological test set (359 days; 24 hourly steps per day).
Reported metrics:
  - cumulative SoC constraint violations over the test set
  - sum of absolute traded power with the main grid
    (mean per day)

Outputs:
  results_safety_ablation_test/test_ablation_seeds.csv
  results_safety_ablation_test/test_ablation_summary.csv
  results_safety_ablation_test/fig_test_os_vs_without.png
  results_safety_ablation_test/fig_test_os_vs_rs.png
  list/multiseed_safety_ablation_test/run_info.txt

Run from the repository root (or right-click Run in PyCharm):
    python runners/run_safety_ablation_test.py
"""
import argparse
import csv
import glob
import importlib.util
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
sys.path.insert(0, os.path.join(BASE, "sac"))

from utils.action_projection import project_action  # noqa: E402

J_LAMBDA = 100.0
DEFAULT_SEEDS = "0,1,2,3,4"
DEFAULT_MODELS = "multiseed_safety_ablation_train"
DEFAULT_OUT = "results_safety_ablation_test"
DEFAULT_LIST = "multiseed_safety_ablation_test"

METHODS = {
    "sac": {
        "file": os.path.join(BASE, "sac", "sac.py"),
        "label": "SAC-OS",
        "color": "#2ca02c",
        "projected": True,
        "tag": "sac",
    },
    "sac_without_scaling": {
        "file": os.path.join(BASE, "sac", "sac_without_scaling.py"),
        "label": "SAC without OS",
        "color": "#7f7f7f",
        "projected": False,
        "tag": "sac_without_scaling",
    },
    "sac_rs": {
        "file": os.path.join(BASE, "sac", "sac_rs.py"),
        "label": "SAC-RS",
        "color": "#d62728",
        "projected": False,
        "tag": "sac_rs",
    },
}


def load_module(name):
    path = METHODS[name]["file"]
    spec = importlib.util.spec_from_file_location(f"ablation_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def load_actor(agent, model_dir):
    paths = glob.glob(os.path.join(model_dir, "actor", "*.pth"))
    if not paths:
        raise FileNotFoundError(f"no actor found in {model_dir}\\actor\\*.pth")
    path = max(paths, key=os.path.getmtime)
    state = torch.load(path, map_location=agent.device, weights_only=True)
    agent.actor.load_state_dict(state)
    agent.actor.eval()
    return path


def reset_to_day(env, day):
    """Fixed test-set reset: same initial SoC protocol for every method."""
    env.idx = 24 * day
    env.step_count = 0
    t = env.idx
    load = env.df["Global_active_power"][t]
    pv = env.df["pv"][t]
    wind = env.df["wt"][t]
    price = env.df["price"][t]
    soc_1 = (env.min_soc_1 + env.max_soc_1) / 2.0
    soc_2 = (env.min_soc_2 + env.max_soc_2) / 2.0
    env.set_state(load, pv, wind, soc_1, soc_2, price)
    return env._obs(load, pv, wind, soc_1, soc_2, price)


def deterministic_action(agent, method, state, env):
    s = torch.tensor([state], dtype=torch.float32)
    with torch.no_grad():
        x = F.relu(agent.actor.fc1(s))
        x = F.relu(agent.actor.fc2(x))
        mu = agent.actor.fc_mu(x)
        b = agent.actor.action_bound
        mt = torch.cat([
            ((torch.tanh(mu[:, i]) + 1) / 2 * b[f"max_mt_{i + 1}"]).view(-1, 1)
            for i in range(4)
        ], dim=1)
        if METHODS[method]["projected"]:
            ess = torch.cat([torch.tanh(mu[:, 4]).view(-1, 1),
                             torch.tanh(mu[:, 5]).view(-1, 1)], dim=1)
            raw = torch.cat([mt, ess], dim=1)
            raw = project_action(raw, s, env)
        else:
            u1 = torch.tanh(mu[:, 4])
            u2 = torch.tanh(mu[:, 5])
            ess = torch.cat([
                torch.where(u1 >= 0, u1 * b["ess_1_charge"], u1 * b["ess_1_discharge"]).view(-1, 1),
                torch.where(u2 >= 0, u2 * b["ess_2_charge"], u2 * b["ess_2_discharge"]).view(-1, 1),
            ], dim=1)
            raw = torch.cat([mt, ess], dim=1)
    return raw


def evaluate_one(method, seed, models, max_days):
    meta = METHODS[method]
    # The env classes use ../data and ../model relative paths.
    os.chdir(os.path.dirname(meta["file"]))
    mod = load_module(method)
    agent = mod.SACContinuous(
        actor_lr=5e-4, critic_lr=3e-3, alpha_lr=3e-4,
        hidden_dim=128, num_episodes=10, batch_size=64,
        **({"projected_action": True} if meta["projected"] else {}),
    )
    model_dir = os.path.join(BASE, "model", models, f"{meta['tag']}_s{seed}")
    load_actor(agent, model_dir)

    env = mod.my_env.MicroGridForContinuous(
        {"with_datetime": False, "r_mode": "self_balance_plus_emission"},
        run_mode="test",
    )
    num_days = len(env.df) // 24
    days = num_days if max_days <= 0 else min(num_days, max_days)

    rows = []
    for day in range(days):
        state = reset_to_day(env, day)
        done = False
        cost = trade = self_bal = viol = viol_actual = 0.0
        while not done:
            action = deterministic_action(agent, method, state, env)
            if meta["projected"]:
                next_state, _, done, info = env.step(action, projected=True)
            else:
                next_state, _, done, info = env.step(action)
            cost += float(info["total_cost"])
            trade += abs(float(info["trade"]))
            self_bal += float(info.get("r_self_balance", 0.0))
            viol += float(info.get("out_range", 0.0))
            viol_actual += float(info.get("actual_out_range", 0.0))
            state = next_state

        j = 0.7 * cost + 1.5 * trade + J_LAMBDA * viol
        weighted = 0.7 * cost + 1.5 * trade
        rows.append({
            "day": day,
            "cost": cost,
            "trade_abs": trade,
            "self_balance": self_bal,
            "violations": viol,
            "requested_violations": viol,
            "actual_violations": viol_actual,
            "weighted": weighted,
            "j": j,
        })
    arr = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0]}
    return {
        "method": method,
        "label": meta["label"],
        "seed": seed,
        "days": len(rows),
        "cost_mean": float(arr["cost"].mean()),
        "cost_std": float(arr["cost"].std(ddof=1)),
        "trade_mean": float(arr["trade_abs"].mean()),
        "trade_std": float(arr["trade_abs"].std(ddof=1)),
        "weighted_mean": float(arr["weighted"].mean()),
        "weighted_std": float(arr["weighted"].std(ddof=1)),
        "j_mean": float(arr["j"].mean()),
        "j_std": float(arr["j"].std(ddof=1)),
        "violations_total": float(arr["violations"].sum()),
        "violations_per_day": float(arr["violations"].mean()),
        "requested_violations_total": float(arr["requested_violations"].sum()),
        "requested_violations_per_day": float(arr["requested_violations"].mean()),
        "actual_violations_total": float(arr["actual_violations"].sum()),
        "feasible_days": int((arr["actual_violations"] == 0).sum()),
        "feasibility_rate": float((arr["actual_violations"] == 0).mean()),
        "daily": rows,
    }


def aggregate(rows):
    out = []
    for method in ["sac", "sac_without_scaling", "sac_rs"]:
        rs = [r for r in rows if r["method"] == method]
        if not rs:
            continue
        out.append({
            "method": method,
            "label": METHODS[method]["label"],
            "seeds": len(rs),
            "cost_mean": float(np.mean([r["cost_mean"] for r in rs])),
            "cost_std": float(np.std([r["cost_mean"] for r in rs], ddof=1)),
            "trade_mean": float(np.mean([r["trade_mean"] for r in rs])),
            "trade_std": float(np.std([r["trade_mean"] for r in rs], ddof=1)),
            "weighted_mean": float(np.mean([r["weighted_mean"] for r in rs])),
            "weighted_std": float(np.std([r["weighted_mean"] for r in rs], ddof=1)),
            "j_mean": float(np.mean([r["j_mean"] for r in rs])),
            "j_std": float(np.std([r["j_mean"] for r in rs], ddof=1)),
            "violations_mean": float(np.mean([r["violations_total"] for r in rs])),
            "violations_std": float(np.std([r["violations_total"] for r in rs], ddof=1)),
            "requested_violations_mean": float(np.mean([r["requested_violations_total"] for r in rs])),
            "requested_violations_std": float(np.std([r["requested_violations_total"] for r in rs], ddof=1)),
            "actual_violations_mean": float(np.mean([r["actual_violations_total"] for r in rs])),
            "actual_violations_std": float(np.std([r["actual_violations_total"] for r in rs], ddof=1)),
            "feasibility_mean": float(np.mean([r["feasibility_rate"] for r in rs])),
            "feasibility_std": float(np.std([r["feasibility_rate"] for r in rs], ddof=1)),
        })
    return out


def save_csv(path, rows):
    if not rows:
        return
    keys = [k for k in rows[0].keys() if k != "daily"]
    clean = [{k: r[k] for k in keys} for r in rows]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(clean)


def save_daily_csv(path, rows):
    fields = ["method", "label", "seed", "day", "cost", "trade_abs",
              "self_balance", "violations", "requested_violations",
              "actual_violations", "weighted", "j"]
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            for d in r["daily"]:
                w.writerow({
                    "method": r["method"],
                    "label": r["label"],
                    "seed": r["seed"],
                    **d,
                })


def _smooth(y, window):
    if window is None or window <= 1:
        return y
    pad = window // 2
    ypad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(ypad, kernel, mode="valid")[:len(y)]


def _daily_series(rows, method, key, cumulative=False, smooth=1):
    runs = []
    for r in rows:
        if r["method"] != method:
            continue
        arr = np.asarray([d[key] for d in r["daily"]], dtype=float)
        if cumulative:
            arr = np.cumsum(arr)
        elif smooth > 1:
            arr = _smooth(arr, smooth)
        runs.append(arr)
    n = min(len(r) for r in runs)
    m = np.vstack([r[:n] for r in runs])
    mean = m.mean(axis=0)
    std = m.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros(n)
    return mean, std


def plot_pair(rows, method_a, method_b, out_path, smooth=31):
    fig, axes = plt.subplots(2, 1, figsize=(8.6, 8.2), dpi=300, sharex=True)
    for method in [method_a, method_b]:
        color = METHODS[method]["color"]
        label = METHODS[method]["label"]

        mean, _ = _daily_series(rows, method, "violations", cumulative=True)
        x = np.arange(len(mean))
        axes[0].plot(x, mean, color=color, linewidth=2.6, label=label)

        mean, _ = _daily_series(rows, method, "weighted", smooth=smooth)
        axes[1].plot(x, mean, color=color, linewidth=2.6, label=label)

    axes[0].set_ylabel("Cumulative SoC violations", fontsize=18)
    axes[0].tick_params(labelsize=14)
    axes[0].legend(fontsize=14, framealpha=0.95, loc="upper left")
    axes[0].grid(alpha=0.2)

    axes[1].set_ylabel("Weighted objective", fontsize=18)
    axes[1].set_xlabel("Test day", fontsize=19)
    axes[1].tick_params(labelsize=14)
    axes[1].legend(fontsize=14, framealpha=0.95)
    axes[1].grid(alpha=0.2)

    for ax in axes:
        ax.margins(x=0.01)
    plt.subplots_adjust(left=0.17, right=0.98, top=0.97, bottom=0.08, hspace=0.22)
    plt.savefig(out_path, dpi=300, facecolor="white", pad_inches=0.3, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=DEFAULT_SEEDS)
    ap.add_argument("--models", default=DEFAULT_MODELS)
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--list-prefix", default=DEFAULT_LIST)
    ap.add_argument("--max-days", type=int, default=0)
    ap.add_argument("--smooth", type=int, default=31,
                    help="trade 折线的滑动平均窗口（天）；1 表示不平滑")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_dir = os.path.join(BASE, args.out)
    os.makedirs(out_dir, exist_ok=True)

    list_dir = os.path.join(BASE, "list", args.list_prefix)
    os.makedirs(list_dir, exist_ok=True)
    with open(os.path.join(list_dir, "run_info.txt"), "w", encoding="utf-8") as f:
        f.write(f"models={args.models}\n")
        f.write(f"seeds={args.seeds}\n")
        f.write(f"out={args.out}\n")
        f.write(f"max_days={args.max_days}\n")
        f.write(f"smooth={args.smooth}\n")
        f.write(f"no_plot={args.no_plot}\n")

    rows = []
    missing = []
    for method in ["sac", "sac_without_scaling", "sac_rs"]:
        for seed in seeds:
            model_dir = os.path.join(
                BASE, "model", args.models, f"{METHODS[method]['tag']}_s{seed}"
            )
            if not glob.glob(os.path.join(model_dir, "actor", "*.pth")):
                missing.append(model_dir)
    if missing:
        print("[missing actor weights]")
        for p in missing:
            print("  ", p)
        raise FileNotFoundError(
            "Some comparison models have no actor/*.pth. "
            "Train them first or pass the correct --models directory."
        )

    for method in ["sac", "sac_without_scaling", "sac_rs"]:
        for seed in seeds:
            print(f"[eval] {METHODS[method]['label']} seed={seed}", flush=True)
            rows.append(evaluate_one(method, seed, args.models, args.max_days))

    summary = aggregate(rows)
    save_csv(os.path.join(out_dir, "test_ablation_seeds.csv"), rows)
    save_csv(os.path.join(out_dir, "test_ablation_summary.csv"), summary)
    save_daily_csv(os.path.join(out_dir, "test_ablation_daily.csv"), rows)

    print("\n[summary]")
    for r in summary:
        print(f"{r['label']:18s} "
              f"requested={r['requested_violations_mean']:.1f}±{r['requested_violations_std']:.1f}  "
              f"actual={r['actual_violations_mean']:.1f}±{r['actual_violations_std']:.1f}  "
              f"J={r['j_mean']:.1f}±{r['j_std']:.1f}  "
              f"feasible={100 * r['feasibility_mean']:.1f}%")

    if not args.no_plot:
        plot_pair(rows, "sac", "sac_without_scaling",
                  os.path.join(out_dir, "fig_test_os_vs_without.png"),
                  smooth=args.smooth)
        plot_pair(rows, "sac", "sac_rs",
                  os.path.join(out_dir, "fig_test_os_vs_rs.png"),
                  smooth=args.smooth)
        print(f"\n[fig] {os.path.join(out_dir, 'fig_test_os_vs_without.png')}")
        print(f"[fig] {os.path.join(out_dir, 'fig_test_os_vs_rs.png')}")


if __name__ == "__main__":
    main()
