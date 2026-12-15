# -*- coding: utf-8 -*-
"""测试集 cost 拆解：trade_cost / mt_cost / bes_cost。"""
import argparse
import csv
import os
import sys

import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "runners"))
import evaluate_test as et


def build(algo):
    mod = et._setup_import(algo)
    if algo == "sac":
        agent = mod.SACContinuous(
            actor_lr=5e-4, critic_lr=3e-3, alpha_lr=3e-4,
            hidden_dim=128, num_episodes=10, batch_size=64,
            projected_action=True,
        )
    elif algo == "ddpg":
        agent = mod.DDPG(actor_lr=5e-4, critic_lr=3e-3,
                         num_episodes=10, hidden_dim=128, batch_size=64)
    elif algo == "td3":
        agent = mod.TD3(actor_lr=5e-4, critic_lr=3e-3,
                        num_episodes=10, hidden_dim=128, batch_size=64)
    else:
        raise ValueError(algo)
    return mod, agent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["sac", "ddpg", "td3"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="results_cost_breakdown")
    ap.add_argument("--max-days", type=int, default=0)
    args = ap.parse_args()

    mod, agent = build(args.algo)
    et._load_actor(agent, os.path.join(BASE, "model", args.tag))
    env = mod.my_env.MicroGridForContinuous(
        {"with_datetime": False, "r_mode": "self_balance_plus_emission"},
        run_mode="test",
    )
    num_days = len(env.df) // 24
    days = num_days if args.max_days <= 0 else min(num_days, args.max_days)
    projected = bool(getattr(agent, "projected_action", False))

    rows = []
    for day in range(days):
        state = et._reset_to_day(env, day)
        done = False
        trade_cost = mt_cost = bes_cost = total_cost = 0.0
        trade_abs = self_balance = 0.0
        while not done:
            state_t = torch.tensor([state], dtype=torch.float32)
            action = et._action(agent, args.algo, state_t, env)
            next_state, reward, done, info = env.step(action, projected=projected)
            trade_cost += float(info["trade_cost"])
            mt_cost += float(info["mt_cost"])
            bes_cost += float(info["bes_cost"])
            total_cost += float(info["total_cost"])
            trade_abs += abs(float(info["trade"]))
            self_balance += float(info["r_self_balance"])
            state = next_state

        rows.append({
            "day": day,
            "trade_cost": trade_cost,
            "mt_cost": mt_cost,
            "bes_cost": bes_cost,
            "total_cost": total_cost,
            "trade_abs": trade_abs,
            "self_balance": self_balance,
        })

    out_dir = os.path.join(BASE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    safe = args.tag.replace("/", "_").replace("\\", "_")
    path = os.path.join(out_dir, f"{args.algo}_{safe}_cost_breakdown.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    arr = {k: np.array([r[k] for r in rows], dtype=float) for k in rows[0] if k != "day"}
    print(f"{args.algo} tag={args.tag} days={len(rows)}")
    for k in ("trade_cost", "mt_cost", "bes_cost", "total_cost", "trade_abs"):
        print(f"  {k:10s}: {arr[k].mean():8.2f} ± {arr[k].std(ddof=1):8.2f}")
    print("[csv]", path)


if __name__ == "__main__":
    main()
