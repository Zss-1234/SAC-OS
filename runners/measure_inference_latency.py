# -*- coding: utf-8 -*-
"""Measure per-decision inference latency for SAC-OS and the baselines.

Protocol:
  - batch size = 1
  - torch.no_grad()
  - 100 warm-up steps (discarded)
  - 1000 timed steps
  - SAC-OS timing includes actor forward, action decoding and OS projection
  - environment step / data loading excluded
  - CPU execution

Run:
    python runners/measure_inference_latency.py
Output:
    results_inference/inference_latency.csv
"""
import argparse
import csv
import os
import subprocess
import sys
import time

import numpy as np
import torch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(BASE, "runners"))
import evaluate_test as et  # noqa: E402

TAGS = {
    "sac": "multiseed/sac_s0",
    "ddpg": "multiseed/ddpg_s0",
    "td3": "multiseed/td3_s0",
    "dqn": "multiseed/dqn_s0",
}
WARMUP = 100
REPEAT = 1000


def build_agent(algo, mod):
    if algo == "sac":
        agent = mod.SACContinuous(
            actor_lr=5e-4, critic_lr=3e-3, alpha_lr=3e-4,
            hidden_dim=128, num_episodes=10, batch_size=64,
            projected_action=True,
        )
        et._load_actor(agent, os.path.join(BASE, "model", TAGS[algo]))
        env = mod.my_env.MicroGridForContinuous(
            {"with_datetime": False, "r_mode": "self_balance_plus_emission"},
            run_mode="test",
        )
        return agent, env
    if algo == "dqn":
        agent = mod.DoubleSDQNAgent(
            discrete_bins=[20] * 6, batch_size=64,
            hidden_dim=128, lr=3e-3,
        )
        et._load_dqn(agent, os.path.join(BASE, "model", TAGS[algo]))
        env = mod.my_env.MicroGridForDQN(
            [20] * 6, {"with_datetime": False}, run_mode="test",
        )
        return agent, env
    cls = mod.DDPG if algo == "ddpg" else mod.TD3
    agent = cls(actor_lr=5e-4, critic_lr=3e-3,
                num_episodes=10, hidden_dim=128, batch_size=64)
    et._load_actor(agent, os.path.join(BASE, "model", TAGS[algo]))
    env = mod.my_env.MicroGridForContinuous(
        {"with_datetime": False, "r_mode": "self_balance_plus_emission"},
        run_mode="test",
    )
    return agent, env


def timed_call(algo, agent, env, state):
    if algo == "sac":
        return et._sac_deterministic(agent, state, env)
    if algo == "dqn":
        state_np = state.detach().cpu().numpy().reshape(-1).tolist()
        return agent.non_epsilon_take_action(state_np)
    with torch.no_grad():
        return agent.actor(state).detach()


def worker(algo, out_dir):
    torch.set_num_threads(1)
    mod = et._setup_import(algo)
    agent, env = build_agent(algo, mod)
    et._reset_to_day(env, 0)
    # state returned by _reset_to_day is the observation vector used by the policy
    state_np = et._reset_to_day(env, 0)
    state = torch.tensor([state_np], dtype=torch.float32)

    # warm-up
    for _ in range(WARMUP):
        timed_call(algo, agent, env, state)

    times_ms = []
    for _ in range(REPEAT):
        t0 = time.perf_counter_ns()
        timed_call(algo, agent, env, state)
        times_ms.append((time.perf_counter_ns() - t0) / 1e6)

    arr = np.asarray(times_ms, dtype=float)
    row = {
        "algo": algo,
        "mean_ms": float(arr.mean()),
        "std_ms": float(arr.std(ddof=1)),
        "p95_ms": float(np.percentile(arr, 95)),
        "n": len(arr),
    }
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"latency_{algo}.csv")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)
    print(f"[latency] {algo}: {row['mean_ms']:.4f} ms (p95 {row['p95_ms']:.4f})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", choices=list(TAGS), default=None)
    ap.add_argument("--out", default="results_inference")
    args = ap.parse_args()
    out_dir = os.path.abspath(os.path.join(BASE, args.out))

    if args.worker:
        worker(args.worker, out_dir)
        return

    for algo in TAGS:
        cmd = [sys.executable, os.path.abspath(__file__),
               "--worker", algo, "--out", args.out]
        subprocess.run(cmd, cwd=BASE, check=True)

    rows = []
    for algo in TAGS:
        path = os.path.join(out_dir, f"latency_{algo}.csv")
        with open(path, "r", newline="", encoding="utf-8-sig") as f:
            rows.extend(list(csv.DictReader(f)))
    out = os.path.join(out_dir, "inference_latency.csv")
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["algo", "mean_ms", "std_ms", "p95_ms", "n"])
        w.writeheader()
        w.writerows(rows)
    print(f"[out] {out}")


if __name__ == "__main__":
    main()
