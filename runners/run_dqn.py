# -*- coding: utf-8 -*-
"""
实验一对比基线：序列分解 DQN（离散20档），对应论文 Fig.3/4/5。
用法：
    python runners/run_dqn.py                 # 500 轮
    python runners/run_dqn.py --episodes 40  # 冒烟
"""
import argparse
import os

import _bootstrap as bs
import torch

bs.setup("dqn")
import sequential_dqn as algo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500, help="训练轮数，需被10整除；论文=500，冒烟=40")
    ap.add_argument("--tag", default="dqn", help="结果/模型输出子目录名，多组实验时改它避免覆盖")
    ap.add_argument("--seed", type=int, default=0, help="随机种子")  # ← 新增
    args = ap.parse_args()

    bs.set_seed(args.seed)  # ← 新增

    # 论文：离散化 level=20，6 个动作（4台DG+2个ESS）各20档；lr=3e-3，hidden=128，batch=64
    discrete_bins = [20, 20, 20, 20, 20, 20]
    agent = algo.DoubleSDQNAgent(
        discrete_bins=discrete_bins,
        batch_size=64,
        hidden_dim=128,
        lr=3e-3,
    )
    agent.num_episodes = args.episodes  # 原类写死500，这里覆盖
    bs.redirect_outputs(agent, args.tag)
    print(f"[DQN] 开始训练，episodes={args.episodes}，输出标签={args.tag}")
    agent.train()

    model_dir = os.path.join("..", "model", args.tag)
    os.makedirs(model_dir, exist_ok=True)
    for name in ["q_u", "q_l_1", "q_l_2", "q_l_3", "q_l_4", "q_l_5", "q_l_6"]:
        torch.save(getattr(agent, f"{name}_net").state_dict(),
                   os.path.join(model_dir, f"{name}.pth"))
    print(f"[DQN] 训练完成，模型保存到 {model_dir}")


if __name__ == "__main__":
    main()
