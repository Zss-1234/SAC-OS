# -*- coding: utf-8 -*-
"""
多种子曲线（均值 ± 1 标准差），读取独立的 list/<prefix>/ 目录，
输出到 results_<prefix>/，不会覆盖单种子的 results/。

用法：
    python runners/plot_multiseed_dir.py --prefix multiseed --seeds 0,1,2
"""
import argparse
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 18,
    "axes.linewidth": 1.5,
    "xtick.labelsize": 16,
    "ytick.labelsize": 16,
})

COLORS = {
    "DDPG": "#1f77b4", "TD3": "#ff7f0e", "SAC-OS": "#2ca02c", "DQN": "#800080",
    "cost only (1,0)": "#1f77b4", "0.7/0.3": "#ff7f0e",
    "balance only (0,1)": "#2ca02c", "SAC without OS": "#7f7f7f",
}

PATHS = {
    "return": ["object/return_list.pickle", "return_list.pickle",
               "mv_object/mv_return_list.pickle", "mv_return_list.pickle"],
    "cost":   ["cost/total_cost_list.pickle", "total_cost_list.pickle",
               "mv_cost/mv_total_cost_list.pickle", "mv_total_cost_list.pickle"],
    "trade":  ["trade/trade_list.pickle", "trade_list.pickle"],
    "out_range": ["out_range/out_range_list.pickle", "out_range_list.pickle"],
}

J_LAMBDA = 100


def _smooth(y, window):
    if window is None or window <= 1:
        return y
    pad = window // 2
    ypad = np.pad(y, (pad, pad), mode="edge")
    kernel = np.ones(window, dtype=float) / window
    return np.convolve(ypad, kernel, mode="valid")[:len(y)]


def load(list_dir, tag, seed, kind):
    sub = f"{tag}_s{seed}"
    for rel in PATHS[kind]:
        p = os.path.join(list_dir, sub, rel)
        if os.path.exists(p):
            with open(p, "rb") as f:
                return np.asarray(pickle.load(f), dtype=float).ravel()
    return None


def series(list_dir, tag, seeds, kind, transform, smooth):
    runs = []
    for s in seeds:
        r = load(list_dir, tag, s, kind)
        if r is not None:
            runs.append(_smooth(transform(r), smooth))
    if not runs:
        return None, None
    n = min(len(r) for r in runs)
    m = np.vstack([r[:n] for r in runs])
    return m.mean(axis=0), (m.std(axis=0, ddof=1) if len(runs) > 1 else np.zeros(n))


def draw(list_dir, out_dir, items, seeds, kind, ylabel, fname,
         transform=lambda x: x, smooth=31):
    fig, ax = plt.subplots(figsize=(8, 6.8), dpi=600)
    plotted = []
    labels = []
    for label, tag in items:
        mean, _ = series(list_dir, tag, seeds, kind, transform, smooth)
        if mean is None:
            print(f"[跳过] {tag} 没有数据")
            continue
        x = np.arange(len(mean))
        color = COLORS.get(label)
        ax.plot(x, mean, label=label, color=color, linewidth=3.0)
        plotted.append(mean)
        labels.append(label)

    ax.set_xlabel("Episodes", fontsize=22)
    ax.set_ylabel(ylabel, fontsize=22)
    ax.legend(fontsize=16, framealpha=0.95, loc="upper right")
    ax.grid(False)
    ax.margins(x=0.01)

    if not plotted:
        print(f"[跳过] {fname} 没有可绘制的数据")
        plt.close(fig)
        return

    plt.tight_layout()
    fig.subplots_adjust(left=0.18, bottom=0.14, right=0.98, top=0.92)
    out = os.path.join(out_dir, fname)
    plt.savefig(out, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[图] {out}")


def _paper_axes(ax, xlabel, ylabel):
    """Apply the same visual style as the manuscript result figures."""
    ax.set_xlabel(xlabel, fontsize=22)
    ax.set_ylabel(ylabel, fontsize=22)
    ax.legend(fontsize=16, framealpha=0.95, loc="upper right")
    ax.grid(False)
    ax.margins(x=0.01)
    ax.tick_params(labelsize=16)


def _paper_save(fig, out):
    plt.tight_layout()
    fig.subplots_adjust(left=0.18, bottom=0.14, right=0.98, top=0.92)
    plt.savefig(out, dpi=600, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_os_compare(list_dir, out_dir, seeds, smooth=31,
                    tag_a="sac", label_a="SAC-OS", color_a="#2ca02c",
                    tag_b="sac_without_scaling", label_b="SAC without OS",
                    color_b="#7f7f7f",
                    fig_name="fig9_sac_vs_without_os.png",
                    viol_name="fig_violations_sac_vs_without_os.png",
                    trade_name="fig9_trade_sac_vs_without_os.png",
                    j_name="fig9_J_sac_vs_without_os.png",
                    j_lambda=J_LAMBDA):
    """Pairwise comparison: per-episode comprehensive objective + cumulative violations."""
    compare = [
        (tag_a, label_a, color_a),
        (tag_b, label_b, color_b),
    ]

    fig, ax = plt.subplots(figsize=(8, 6.8), dpi=600)
    plotted = False
    for tag, label, color in compare:
        y, _ = series(list_dir, tag, seeds, "return", lambda x: -x, smooth)
        if y is None:
            print(f"[跳过] {tag} 没有 return 数据")
            continue
        ax.plot(np.arange(len(y)), y, label=label, color=color, linewidth=3.0)
        plotted = True
    if plotted:
        _paper_axes(ax, "Episodes", "The weighted sum of multiple objectives")
        out = os.path.join(out_dir, fig_name)
        _paper_save(fig, out)
        print(f"[图] {out}")
    plt.close(fig)

    # trade figure
    fig, ax = plt.subplots(figsize=(8, 6.8), dpi=600)
    plotted = False
    for tag, label, color in compare:
        y, _ = series(list_dir, tag, seeds, "trade", np.abs, smooth)
        if y is None:
            print(f"[跳过] {tag} 没有 trade 数据")
            continue
        ax.plot(np.arange(len(y)), y, label=label, color=color, linewidth=3.0)
        plotted = True
    if plotted:
        _paper_axes(ax, "Episodes", "The sum of absolute traded power")
        out = os.path.join(out_dir, trade_name)
        _paper_save(fig, out)
        print(f"[图] {out}")
    plt.close(fig)

    # constrained objective J = raw objective + lambda * violations
    fig, ax = plt.subplots(figsize=(8, 6.8), dpi=600)
    plotted = False
    for tag, label, color in compare:
        c, _ = series(list_dir, tag, seeds, "cost", lambda x: x, 1)
        t, _ = series(list_dir, tag, seeds, "trade", np.abs, 1)
        v, _ = series(list_dir, tag, seeds, "out_range", lambda x: x, 1)
        if c is None or t is None or v is None:
            print(f"[跳过] {tag} 缺少 cost/trade/out_range 数据")
            continue
        n = min(len(c), len(t), len(v))
        j = 0.7 * c[:n] + 1.5 * t[:n] + j_lambda * v[:n]
        j = _smooth(j, smooth)
        ax.plot(np.arange(len(j)), j, label=label, color=color, linewidth=3.0)
        plotted = True
    if plotted:
        _paper_axes(ax, "Episodes", f"Constrained objective (J, lambda={j_lambda:g})")
        out = os.path.join(out_dir, j_name)
        _paper_save(fig, out)
        print(f"[图] {out}")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 6.8), dpi=600)
    plotted = False
    for tag, label, color in compare:
        y, _ = series(list_dir, tag, seeds, "out_range", lambda x: x, 1)
        if y is None:
            print(f"[跳过] {tag} 没有 out_range 数据")
            continue
        y = np.cumsum(y)
        ax.plot(np.arange(len(y)), y, label=label, color=color, linewidth=3.0)
        plotted = True
    if plotted:
        _paper_axes(ax, "Episodes", "Cumulative SoC violations")
        out = os.path.join(out_dir, viol_name)
        _paper_save(fig, out)
        print(f"[图] {out}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="multiseed", help="Fig.3/4/5 使用的多种子目录")
    ap.add_argument("--compare-prefix", default="multiseed_safety_ablation_train", help="Fig.9 对比使用的目录")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--smooth", type=int, default=31)
    ap.add_argument("--out", default=None)
    ap.add_argument("--only-main", action="store_true",
                    help="只绘制四个算法的 Fig. 3-5，跳过消融和安全性对比图")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    list_dir = os.path.join(BASE, "list", args.prefix)
    compare_dir = os.path.join(BASE, "list", args.compare_prefix)
    out_dir = os.path.join(BASE, args.out or "results_multiseed")
    os.makedirs(out_dir, exist_ok=True)

    main_items = [("DDPG", "ddpg"), ("TD3", "td3"), ("SAC-OS", "sac"), ("DQN", "dqn")]
    abl_items = [("cost only (1,0)", "ablation_cost_only"),
                 ("0.7/0.3", "ablation_comprehensive"),
                 ("balance only (0,1)", "ablation_balance_only")]

    draw(list_dir, out_dir, main_items, seeds, "return",
         "The weighted sum of multiple objectives",
         "fig3_comprehensive_objective.png", transform=lambda x: -x, smooth=args.smooth)
    draw(list_dir, out_dir, main_items, seeds, "cost",
         "The operational cost", "fig4_operational_cost.png", smooth=args.smooth)
    draw(list_dir, out_dir, main_items, seeds, "trade",
         "The sum of absolute traded power", "fig5_traded_power.png",
         transform=np.abs, smooth=args.smooth)
    if args.only_main:
        return
    draw(list_dir, out_dir, abl_items, seeds, "cost",
         "The operational cost", "fig7_cost_weights.png", smooth=args.smooth)
    draw(list_dir, out_dir, abl_items, seeds, "trade",
         "The sum of absolute traded power", "fig8_trade_weights.png",
         transform=np.abs, smooth=args.smooth)
    plot_os_compare(compare_dir, out_dir, seeds, args.smooth)

    plot_os_compare(compare_dir, out_dir, seeds, args.smooth,
                    tag_b="sac_rs", label_b="SAC-RS", color_b="#d62728",
                    fig_name="fig10_sac_vs_sac_rs.png",
                    viol_name="fig_violations_sac_vs_sac_rs.png",
                    trade_name="fig10_trade_sac_vs_sac_rs.png",
                    j_name="fig10_J_sac_vs_sac_rs.png")

    # 不含 SAC-OS：纯 SAC vs SAC-RS
    plot_os_compare(compare_dir, out_dir, seeds, args.smooth,
                    tag_a="sac_without_scaling", label_a="SAC without OS",
                    color_a="#7f7f7f",
                    tag_b="sac_rs", label_b="SAC-RS", color_b="#d62728",
                    fig_name="fig11_sac_without_scaling_vs_sac_rs.png",
                    viol_name="fig_violations_sac_without_scaling_vs_sac_rs.png",
                    trade_name="fig11_trade_sac_without_scaling_vs_sac_rs.png",
                    j_name="fig11_J_sac_without_scaling_vs_sac_rs.png")


if __name__ == "__main__":
    main()
