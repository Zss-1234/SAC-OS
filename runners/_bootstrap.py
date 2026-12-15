# -*- coding: utf-8 -*-
"""
运行引导：统一处理包导入路径、工作目录切换、输出目录创建、多实验结果隔离。

原仓库代码用的是相对路径（../processed、../model、../list），且以“在算法子目录内运行”为前提。
本模块在入口脚本里先调用 setup()，即可在仓库根目录统一启动任意算法，无需手动切换目录。
"""
import os
import sys

# runners/ 的上一级就是仓库根
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def setup(algo_subdir: str):
    """把仓库根加入模块搜索路径，并把工作目录切到算法子目录，使 ../ 相对路径生效。"""
    if REPO_ROOT not in sys.path:
        sys.path.insert(0, REPO_ROOT)
    work_dir = os.path.join(REPO_ROOT, algo_subdir)
    if work_dir not in sys.path:
        sys.path.insert(0, work_dir)
    os.chdir(work_dir)
    # 预创建默认输出根目录
    for sub in ("model", "list"):
        os.makedirs(os.path.join(REPO_ROOT, sub), exist_ok=True)
    return work_dir


def redirect_outputs(agent, tag: str):
    """
    把 agent 上所有 *_path 输出重定向到 ../list/<tag>/ 与 ../model/<tag>/，
    用于同算法多组实验（如不同权重消融）互不覆盖。重定向前先建好父目录。
    """
    for attr, value in list(agent.__dict__.items()):
        if not attr.endswith("_path") or not isinstance(value, str):
            continue
        new = value
        # 原路径形如 ../list/sac/cost/xxx.pickle 或 ../model/sac/actor/xxx.pth
        if "/list/" in new:
            head, rest = new.split("/list/", 1)
            tail = rest.split("/", 1)[1] if "/" in rest else rest
            new = os.path.join(head, "list", tag, tail)
        elif "/model/" in new:
            head, rest = new.split("/model/", 1)
            tail = rest.split("/", 1)[1] if "/" in rest else rest
            new = os.path.join(head, "model", tag, tail)
        parent = os.path.dirname(new)
        if parent:
            os.makedirs(parent, exist_ok=True)
        setattr(agent, attr, new)
def set_seed(seed: int):
    """固定所有随机源，保证可复现"""
    import random
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
