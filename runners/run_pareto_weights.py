# -*- coding: utf-8 -*-
"""Weight-sweep Pareto experiment for SAC-OS.

Objectives (both minimized):
  x = mean operational cost on the held-out test set
  y = mean self-balance metric = 5 * mean(|trade|)

Every weight is trained and stored independently under model/pareto and
list/pareto; no multiseed/ablation checkpoints are reused.

The sweep uses rho_cost in {0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0},
with rho_self-balance = 1 - rho_cost.  Default seeds: 0,1,2,3,4.

Outputs (default results_pareto/):
  summary_all.csv
  pareto_points.csv
  pareto_front.csv
  fig_pareto_cost_trade.png

Run:
    python runners/run_pareto_weights.py
    python runners/run_pareto_weights.py --seeds 0,1,2,3,4 --episodes 500
    python runners/run_pareto_weights.py --no-train   # reuse weights
"""
import argparse
import os
import subprocess
import sys

import numpy as np
import pandas as pd

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "runners"))
import _bootstrap as bs  # noqa: E402
from plot_pareto import pareto_front, plot_pareto  # noqa: E402

# rho_cost -> tag
WEIGHTS = [0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
TAGS = {
    0.0: "pareto/rho000",
    0.1: "pareto/rho010",
    0.3: "pareto/rho030",
    0.5: "pareto/rho050",
    0.7: "pareto/rho070",
    0.9: "pareto/rho090",
    1.0: "pareto/rho100",
}
NEW_WEIGHTS = WEIGHTS
COLOR = "#2a6f97"


def safe(tag):
    return tag.replace("/", "_").replace("\\", "_").replace(" ", "_")


def train_new_weights(seeds, episodes, skip_existing=False):
    bs.setup("sac")
    import sac as algo

    for rho_c in NEW_WEIGHTS:
        rho_s = 1.0 - rho_c
        for seed in seeds:
            tag = f"{TAGS[rho_c]}_s{seed}"
            actor_dir = os.path.join(BASE, "model", tag, "actor")
            if skip_existing and os.path.isdir(actor_dir):
                if any(f.endswith(".pth") for f in os.listdir(actor_dir)):
                    print(f"[skip] existing model: {tag}", flush=True)
                    continue
            bs.set_seed(seed)
            print(f"[train] rho_cost={rho_c:.1f}, seed={seed}, tag={tag}", flush=True)
            agent = algo.SACContinuous(
                actor_lr=5e-4,
                critic_lr=3e-3,
                alpha_lr=3e-4,
                hidden_dim=128,
                num_episodes=episodes,
                batch_size=64,
            )
            agent.env.r_cost_factor = rho_c
            agent.env.r_self_balance_factor = rho_s
            bs.redirect_outputs(agent, tag)
            agent.train()


def eval_all(seeds, out_dir):
    for rho_c in WEIGHTS:
        for seed in seeds:
            tag = f"{TAGS[rho_c]}_s{seed}"
            print(f"[eval] rho_cost={rho_c:.1f}, seed={seed}", flush=True)
            cmd = [
                sys.executable,
                os.path.join(BASE, "runners", "evaluate_test.py"),
                "--algo", "sac",
                "--tag", tag,
                "--out", out_dir,
            ]
            subprocess.run(cmd, cwd=BASE, check=True)


def read_daily(out_dir, tag, seed):
    path = os.path.join(out_dir, f"sac_{safe(tag)}_s{seed}_daily.csv")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def collect(seeds, out_dir):
    rows = []
    for rho_c in WEIGHTS:
        for seed in seeds:
            df = read_daily(out_dir, TAGS[rho_c], seed)
            rows.append({
                "rho_cost": rho_c,
                "rho_self_balance": 1.0 - rho_c,
                "seed": seed,
                "cost_mean": float(df["cost"].mean()),
                "trade_mean": float(df["trade_abs"].mean()),
                "self_balance_mean": float(5.0 * df["trade_abs"].mean()),
            })
    return pd.DataFrame(rows)


def aggregate(df):
    out = []
    for rho_c in WEIGHTS:
        sub = df[df["rho_cost"] == rho_c]
        out.append({
            "rho_cost": rho_c,
            "rho_self_balance": 1.0 - rho_c,
            "seeds": len(sub),
            "cost_mean": sub["cost_mean"].mean(),
            "cost_std": sub["cost_mean"].std(ddof=1),
            "trade_mean": sub["trade_mean"].mean(),
            "trade_std": sub["trade_mean"].std(ddof=1),
            "self_balance_mean": sub["self_balance_mean"].mean(),
            "self_balance_std": sub["self_balance_mean"].std(ddof=1),
        })
    return pd.DataFrame(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--out", default="results_pareto")
    ap.add_argument("--no-train", action="store_true",
                    help="skip training and reuse existing checkpoints")
    ap.add_argument("--plot-only", action="store_true",
                    help="skip evaluation and redraw from existing pareto_points.csv")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip weight/seed pairs whose independent Pareto model already exists")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    out_dir = os.path.abspath(os.path.join(BASE, args.out))
    os.makedirs(out_dir, exist_ok=True)

    if args.plot_only:
        per_seed = pd.read_csv(os.path.join(out_dir, "pareto_points.csv"))
    else:
        if not args.no_train:
            train_new_weights(seeds, args.episodes,
                              skip_existing=args.skip_existing)
        eval_all(seeds, out_dir)
        per_seed = collect(seeds, out_dir)
        per_seed.to_csv(os.path.join(out_dir, "pareto_points.csv"),
                        index=False, encoding="utf-8-sig")

    agg = aggregate(per_seed)
    agg.to_csv(os.path.join(out_dir, "summary_all.csv"),
               index=False, encoding="utf-8-sig")

    front = pareto_front(agg)
    front.to_csv(os.path.join(out_dir, "pareto_front.csv"),
                 index=False, encoding="utf-8-sig")
    plot_pareto(agg, front,
                os.path.join(out_dir, "fig_pareto_cost_trade.png"))

    print("\n[aggregate]")
    print(agg.to_string(index=False))
    print("\n[pareto front]")
    print(front[["rho_cost", "cost_mean", "self_balance_mean"]].to_string(index=False))
    print(f"\n[out] {out_dir}")
    print("\n下一步（只重画 Pareto 图，不重新训练/测试）：")
    print(f"  python runners/plot_pareto.py --out {args.out}")
    print("\n也可以复用现有 pareto_points.csv 重画：")
    print(f"  python runners/run_pareto_weights.py --plot-only --out {args.out}")


if __name__ == "__main__":
    main()
