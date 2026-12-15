# -*- coding: utf-8 -*-
"""
在独立测试集上评估训练好的 SAC / DDPG / TD3。

特点：
- 读取 model/<tag>/actor/*.pth
- 固定遍历测试集的全部 359 天（不随机抽）
- SAC 用确定性均值动作；DDPG/TD3 用不带噪声的 actor 输出
- 输出每日三项指标 CSV + 均值/标准差汇总 CSV

用法（仓库根目录）：
    python runners/evaluate_test.py --algo sac --tag sac_alpha1
    python runners/evaluate_test.py --algo sac --tag multiseed/sac_s0 --raw-action
    python runners/evaluate_test.py --algo ddpg --tag ddpg
    python runners/evaluate_test.py --algo td3  --tag td3
"""
import argparse
import csv
import glob
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)


def _setup_import(algo):
    """切到算法目录，保证 ../data 和 ../model 路径正确。"""
    sub = {"sac": "sac", "ddpg": "ddpg", "td3": "ddpg", "dqn": "dqn"}[algo]
    os.chdir(os.path.join(BASE, sub))
    sys.path.insert(0, os.getcwd())

    if algo == "sac":
        import sac as mod
    elif algo == "ddpg":
        import ddpg as mod
    elif algo == "td3":
        import td3 as mod
    else:
        import sequential_dqn as mod
    return mod


def _newest(paths):
    return max(paths, key=os.path.getmtime) if paths else None


def _load_actor(agent, model_dir):
    paths = glob.glob(os.path.join(model_dir, "actor", "*.pth"))
    path = _newest(paths)
    if path is None:
        raise FileNotFoundError(f"没有找到 actor: {model_dir}\\actor\\*.pth")
    state = torch.load(path, map_location=agent.device, weights_only=True)
    agent.actor.load_state_dict(state)
    agent.actor.eval()
    print(f"[model] {path}")
    return path


def _load_dqn(agent, model_dir):
    names = ["q_u", "q_l_1", "q_l_2", "q_l_3", "q_l_4", "q_l_5", "q_l_6"]
    for name in names:
        path = os.path.join(model_dir, f"{name}.pth")
        if not os.path.exists(path):
            raise FileNotFoundError(f"没有找到 DQN 权重: {path}")
        net = getattr(agent, f"{name}_net")
        net.load_state_dict(torch.load(path, map_location=agent.device,
                                       weights_only=True))
        net.eval()
        print(f"[model] {path}")


def _reset_to_day(env, day):
    """固定到测试集的第 day 天，SOC 取区间中点（测试模式）。"""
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


def _sac_deterministic(agent, state, test_env):
    """SAC 用均值动作（tanh(mu)），不采样。"""
    with torch.no_grad():
        x = F.relu(agent.actor.fc1(state))
        x = F.relu(agent.actor.fc2(x))
        mu = agent.actor.fc_mu(x)
        b = agent.actor.action_bound
        mt_1 = (torch.tanh(mu[:, 0]) + 1) / 2 * b["max_mt_1"]
        mt_2 = (torch.tanh(mu[:, 1]) + 1) / 2 * b["max_mt_2"]
        mt_3 = (torch.tanh(mu[:, 2]) + 1) / 2 * b["max_mt_3"]
        mt_4 = (torch.tanh(mu[:, 3]) + 1) / 2 * b["max_mt_4"]
        ess_1 = torch.tanh(mu[:, 4])
        ess_2 = torch.tanh(mu[:, 5])
        raw = torch.cat([mt_1.view(-1, 1), mt_2.view(-1, 1),
                         mt_3.view(-1, 1), mt_4.view(-1, 1),
                         ess_1.view(-1, 1), ess_2.view(-1, 1)], dim=1)
        if getattr(agent, "projected_action", False):
            from utils.action_projection import project_action
            raw = project_action(raw, state, test_env)
    return raw


def _action(agent, algo, state, test_env):
    if algo == "sac":
        return _sac_deterministic(agent, state, test_env)
    if algo == "dqn":
        state_np = state.detach().cpu().numpy().reshape(-1)
        with torch.no_grad():
            return agent.non_epsilon_take_action(state_np.tolist())
    with torch.no_grad():
        return agent.actor(state).detach()


def _safe_name(tag):
    return tag.replace("/", "_").replace("\\", "_").replace(" ", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["sac", "ddpg", "td3", "dqn"], required=True)
    ap.add_argument("--tag", required=True, help="model/<tag>，例如 sac_alpha1")
    ap.add_argument("--out", default="results_test", help="输出目录")
    ap.add_argument("--hidden-dim", type=int, default=128)
    ap.add_argument("--max-days", type=int, default=0,
                    help="只评估前 N 天，0 表示全部测试日")
    ap.add_argument("--raw-action", action="store_true",
                    help="SAC 按原始动作评估（ERM 存 raw 的旧模型）")
    args = ap.parse_args()

    mod = _setup_import(args.algo)

    if args.algo == "sac":
        agent = mod.SACContinuous(
            actor_lr=5e-4, critic_lr=3e-3, alpha_lr=3e-4,
            hidden_dim=args.hidden_dim, num_episodes=10, batch_size=64,
            projected_action=not args.raw_action,
        )
    elif args.algo == "dqn":
        agent = mod.DoubleSDQNAgent(
            discrete_bins=[20, 20, 20, 20, 20, 20],
            batch_size=64, hidden_dim=args.hidden_dim, lr=3e-3,
        )
    else:
        agent = mod.DDPG(
            actor_lr=5e-4, critic_lr=3e-3,
            num_episodes=10, hidden_dim=args.hidden_dim, batch_size=64,
        ) if args.algo == "ddpg" else mod.TD3(
            actor_lr=5e-4, critic_lr=3e-3,
            num_episodes=10, hidden_dim=args.hidden_dim, batch_size=64,
        )

    model_dir = os.path.join(BASE, "model", args.tag)
    if args.algo == "dqn":
        _load_dqn(agent, model_dir)
    else:
        _load_actor(agent, model_dir)

    if args.algo == "dqn":
        test_env = mod.my_env.MicroGridForDQN(
            [20, 20, 20, 20, 20, 20],
            {"with_datetime": False},
            run_mode="test",
        )
    else:
        test_env = mod.my_env.MicroGridForContinuous(
            {"with_datetime": False, "r_mode": "self_balance_plus_emission"},
            run_mode="test",
        )
    num_days = len(test_env.df) // 24
    days = num_days if args.max_days <= 0 else min(num_days, args.max_days)
    projected = bool(getattr(agent, "projected_action", False))

    rows = []
    for day in range(days):
        state = _reset_to_day(test_env, day)
        done = False
        episode_cost = 0.0
        episode_trade = 0.0
        episode_self = 0.0
        while not done:
            state_t = torch.tensor([state], dtype=torch.float32)
            action = _action(agent, args.algo, state_t, test_env)
            if args.algo == "dqn":
                next_state, reward, done, info = test_env.step(action)
            else:
                next_state, reward, done, info = test_env.step(
                    action, projected=projected)
            episode_cost += float(info["total_cost"])
            episode_trade += abs(float(info["trade"]))
            episode_self += float(info["r_self_balance"])
            state = next_state

        weighted = 0.7 * episode_cost + 0.3 * episode_self
        rows.append({
            "day": day,
            "weighted": weighted,
            "cost": episode_cost,
            "trade_abs": episode_trade,
            "self_balance": episode_self,
        })

    out_dir = os.path.join(BASE, args.out)
    os.makedirs(out_dir, exist_ok=True)
    safe = _safe_name(args.tag)
    daily_path = os.path.join(out_dir, f"{args.algo}_{safe}_daily.csv")
    with open(daily_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["day", "weighted", "cost", "trade_abs", "self_balance"])
        w.writeheader()
        w.writerows(rows)

    arr = {k: np.array([r[k] for r in rows], dtype=float)
           for k in ["weighted", "cost", "trade_abs", "self_balance"]}
    summary = {
        "algo": args.algo,
        "tag": args.tag,
        "days": len(rows),
        "weighted_mean": arr["weighted"].mean(),
        "weighted_std": arr["weighted"].std(ddof=1) if len(rows) > 1 else 0.0,
        "cost_mean": arr["cost"].mean(),
        "cost_std": arr["cost"].std(ddof=1) if len(rows) > 1 else 0.0,
        "trade_mean": arr["trade_abs"].mean(),
        "trade_std": arr["trade_abs"].std(ddof=1) if len(rows) > 1 else 0.0,
    }

    summary_path = os.path.join(out_dir, "summary_all.csv")
    fields = ["algo", "tag", "days", "weighted_mean", "weighted_std",
              "cost_mean", "cost_std", "trade_mean", "trade_std"]

    old_rows = []
    existing_fields = None
    if os.path.exists(summary_path):
        with open(summary_path, "r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            existing_fields = reader.fieldnames
            old_rows = list(reader)

    # summary_all.csv may already hold a different experiment table
    # (e.g. the Pareto aggregate).  In that case write this evaluation
    # summary to a separate file instead of corrupting/overwriting it.
    if existing_fields is not None and existing_fields != fields:
        summary_path = os.path.join(out_dir, "summary_all_eval.csv")
        old_rows = []
        if os.path.exists(summary_path):
            with open(summary_path, "r", newline="", encoding="utf-8-sig") as f:
                old_rows = list(csv.DictReader(f))

    old_rows = [r for r in old_rows
                if not (r.get("algo") == args.algo and r.get("tag") == args.tag)]

    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in old_rows:
            w.writerow(r)
        w.writerow(summary)

    print(f"[daily]   {daily_path}")
    print(f"[summary] {summary_path}")
    print(f"\n{alg_label(args.algo)}  tag={args.tag}  days={len(rows)}")
    print(f"  weighted : {summary['weighted_mean']:.2f} ± {summary['weighted_std']:.2f}")
    print(f"  cost     : {summary['cost_mean']:.2f} ± {summary['cost_std']:.2f}")
    print(f"  |trade|  : {summary['trade_mean']:.2f} ± {summary['trade_std']:.2f}")


def alg_label(algo):
    return {"sac": "SAC", "ddpg": "DDPG", "td3": "TD3", "dqn": "DQN"}[algo]


if __name__ == "__main__":
    main()
