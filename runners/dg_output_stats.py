# -*- coding: utf-8 -*-
"""测试集 DG 出力统计：整体分布、分小时均值、按电价分组。"""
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
    ap.add_argument("--out", default="results_dg_stats")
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

    records = []
    for day in range(days):
        state = et._reset_to_day(env, day)
        done = False
        while not done:
            hour = env.step_count
            price = float(env.state["price"])
            state_t = torch.tensor([state], dtype=torch.float32)
            action = et._action(agent, args.algo, state_t, env)
            dg = float(action[0, :4].sum().item())
            next_state, reward, done, info = env.step(action, projected=projected)
            records.append({
                "day": day,
                "hour": hour,
                "price": price,
                "dg_total": dg,
                "mt_cost": float(info["mt_cost"]),
                "total_cost": float(info["total_cost"]),
            })
            state = next_state

    out_dir = os.path.join(BASE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    safe = args.tag.replace("/", "_").replace("\\", "_")
    path = os.path.join(out_dir, f"{args.algo}_{safe}_dg_steps.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        w.writeheader()
        w.writerows(records)

    dg = np.array([r["dg_total"] for r in records])
    hours = np.array([r["hour"] for r in records])
    prices = np.array([r["price"] for r in records])
    print(f"{args.algo} tag={args.tag} steps={len(dg)}")
    print(f"  DG mean={dg.mean():7.2f}  median={np.median(dg):7.2f}  p90={np.percentile(dg,90):7.2f}  max={dg.max():7.2f}")
    print(f"  DG>0.1 ratio={np.mean(dg > 0.1):.3f}")
    print("  hourly mean DG:")
    for h in range(24):
        m = hours == h
        if m.any():
            print(f"    {h:02d}: {dg[m].mean():7.2f}")
    q = np.quantile(prices, [1/3, 2/3])
    for label, mask in (("low", prices <= q[0]), ("mid", (prices > q[0]) & (prices <= q[1])), ("high", prices > q[1])):
        if mask.any():
            print(f"  price {label:4s}: DG mean={dg[mask].mean():7.2f}  n={mask.sum()}")
    print("[csv]", path)


if __name__ == "__main__":
    main()
