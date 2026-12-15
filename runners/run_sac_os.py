# -*- coding: utf-8 -*-
"""
实验一（主算法）：SAC-OS，对应论文 Fig.3 综合目标 / Fig.4 运行成本 / Fig.5 主网交易功率。
权重 rho_cost=0.7, rho_self_balance=0.3（环境默认值）。

用法（仓库根目录）：
    python runners/run_sac_os.py                 # 论文完整 500 轮
    python runners/run_sac_os.py --episodes 40  # 冒烟快速验证（必须能被10整除）
"""
import argparse
import _bootstrap as bs

bs.setup("sac")
import sac as algo  # 加载 sac/sac.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=500, help="训练轮数，需被10整除；论文=500，冒烟=40")
    ap.add_argument("--tag", default="sac", help="结果/模型输出子目录名，多组实验时改它避免覆盖")
    ap.add_argument("--seed", type=int, default=0, help="随机种子")  # ← 新增
    ap.add_argument("--actor-lr", type=float, default=5e-4, help="actor 学习率")
    ap.add_argument("--alpha-lr", type=float, default=3e-4, help="alpha 学习率")
    args = ap.parse_args()

    bs.set_seed(args.seed)  # ← 新增

    # 论文超参：actor_lr=5e-4, critic_lr=3e-3, alpha_lr=3e-4, hidden=128, batch=64
    agent = algo.SACContinuous(
        actor_lr=args.actor_lr,
        critic_lr=3e-3,
        alpha_lr=args.alpha_lr,
        hidden_dim=128,
        num_episodes=args.episodes,
        batch_size=64,
    )
    bs.redirect_outputs(agent, args.tag)
    print(f"[SAC-OS] 开始训练，episodes={args.episodes}，输出标签={args.tag}")
    agent.train()
    print("[SAC-OS] 训练完成，结果 pickle 与模型已保存")


if __name__ == "__main__":
    main()
