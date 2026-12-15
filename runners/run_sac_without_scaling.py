# -*- coding: utf-8 -*-
"""
消融实验B：SAC without OS（去掉安全运行模块，不使用越界惩罚）。
与 SAC-OS 对比训练阶段的主网交易功率 trade。
注意：本实验使用 env/microgrid_for_sac_without_scaling.py 环境，要求 CSV 含 datetime 列（合成数据已含）。
用法：
    python runners/run_sac_without_scaling.py                 # 500 轮
    python runners/run_sac_without_scaling.py --episodes 40   # 冒烟
"""
import argparse
import _bootstrap as bs

bs.setup("sac")
import sac_without_scaling as algo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500, help="训练轮数，需被10整除；论文=500，冒烟=40")
    ap.add_argument("--tag", default="sac_without_scaling", help="结果/模型输出子目录名，多组实验时改它避免覆盖")
    ap.add_argument("--seed", type=int, default=0, help="随机种子")  # ← 新增
    args = ap.parse_args()

    bs.set_seed(args.seed)  # ← 新增

    agent = algo.SACContinuous(
        actor_lr=5e-4,
        critic_lr=3e-3,
        alpha_lr=3e-4,
        hidden_dim=128,
        num_episodes=args.episodes,
        batch_size=64,
    )
    bs.redirect_outputs(agent, args.tag)
    print(f"[SAC-without-OS] 开始训练，episodes={args.episodes}，输出标签={args.tag}")
    agent.train()
    print("[SAC-without-OS] 训练完成")


if __name__ == "__main__":
    main()
