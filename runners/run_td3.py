# -*- coding: utf-8 -*-
"""
实验一对比基线：TD3，对应论文 Fig.3/4/5。
用法：
    python runners/run_td3.py                 # 500 轮
    python runners/run_td3.py --episodes 40   # 冒烟
"""
import argparse
import _bootstrap as bs

bs.setup("ddpg")  # td3.py 与 ddpg.py 同在 ddpg/ 目录
import td3 as algo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500, help="训练轮数，需被10整除；论文=500，冒烟=40")
    ap.add_argument("--tag", default="td3", help="结果/模型输出子目录名，多组实验时改它避免覆盖")
    ap.add_argument("--seed", type=int, default=0, help="随机种子")  # ← 新增
    args = ap.parse_args()

    bs.set_seed(args.seed)  # ← 新增

    agent = algo.TD3(
        actor_lr=5e-4,
        critic_lr=3e-3,
        num_episodes=args.episodes,
        hidden_dim=128,
        batch_size=64,
    )
    bs.redirect_outputs(agent, args.tag)
    print(f"[TD3] 开始训练，episodes={args.episodes}，输出标签={args.tag}")
    agent.train()
    print("[TD3] 训练完成")


if __name__ == "__main__":
    main()
