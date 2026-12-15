# -*- coding: utf-8 -*-
"""Train the four OS-enabled algorithms over five fresh seeds and plot training curves.

This runner intentionally does not reuse older models and does not run the test-set
evaluation.  It trains SAC-OS, DDPG, TD3 and DQN for seeds 0-4 from scratch and then
generates the training-result figures.

Outputs (default):
  model/four_algo_five_seeds/{sac,ddpg,td3,dqn}_s{0..4}
  list/four_algo_five_seeds/...
  results_four_algo_five_seeds_train/fig3_comprehensive_objective.png
  results_four_algo_five_seeds_train/fig4_operational_cost.png
  results_four_algo_five_seeds_train/fig5_traded_power.png

Test-set evaluation is left to a separate test runner.

Run from the repository root:
  python runners/run_four_algo_train_multiseed.py
"""
import argparse
import os
import subprocess
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALGOS = [
    ("run_sac_os.py", "sac", "SAC-OS"),
    ("run_ddpg.py", "ddpg", "DDPG"),
    ("run_td3.py", "td3", "TD3"),
    ("run_dqn.py", "dqn", "DQN"),
]


def model_dir(prefix, tag, seed):
    return os.path.join(BASE, "model", prefix, f"{tag}_s{seed}")


def has_actor(prefix, tag, seed):
    actor_dir = os.path.join(model_dir(prefix, tag, seed), "actor")
    if not os.path.isdir(actor_dir):
        return False
    return any(f.endswith(".pth") for f in os.listdir(actor_dir))


def run(cmd):
    print("\n" + "=" * 80, flush=True)
    print("RUN:", " ".join(cmd), flush=True)
    print("=" * 80, flush=True)
    subprocess.run(cmd, cwd=BASE, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500)
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--prefix", default="four_algo_five_seeds")
    ap.add_argument("--out", default="results_four_algo_five_seeds_train")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip a model only when its actor .pth already exists")
    ap.add_argument("--no-training-plots", action="store_true",
                    help="skip the training-curve figures")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise SystemExit("no seeds selected")

    print(f"prefix={args.prefix}, seeds={seeds}, episodes={args.episodes}")

    for seed in seeds:
        print(f"\n================ seed {seed} ================", flush=True)
        for script, tag, label in ALGOS:
            if args.skip_existing and has_actor(args.prefix, tag, seed):
                print(f"[skip] {label} seed={seed}: actor exists", flush=True)
                continue
            out_tag = f"{args.prefix}/{tag}_s{seed}"
            run([
                sys.executable,
                os.path.join("runners", script),
                "--episodes", str(args.episodes),
                "--seed", str(seed),
                "--tag", out_tag,
            ])

    if not args.no_training_plots:
        run([
            sys.executable,
            os.path.join("runners", "plot_multiseed_dir.py"),
            "--prefix", args.prefix,
            "--seeds", ",".join(str(s) for s in seeds),
            "--compare-prefix", "multiseed_safety_ablation_train",
            "--out", args.out,
            "--only-main",
        ])

    print("\ntraining and training plots finished:", os.path.join(BASE, args.out), flush=True)


if __name__ == "__main__":
    main()
