# -*- coding: utf-8 -*-
"""
合成演示数据生成器（先用来把训练链路跑通，不代表论文真实结果）。

生成环境代码要求的 processed/your_data.csv：
- 行数 = 1440 天 × 24 小时 = 34560 行（环境按“天”划分训练/测试，每天 24 步）
- 列名必须与环境一致：
    datetime            仅无OS消融环境(env/microgrid_for_sac_rs.py)用到，格式 "%Y-%m-%d %H:%M:%S"
    Global_active_power 家庭负荷(kW)
    pv                  光伏出力(kW)
    wt                  风电出力(kW)
    price               实时电价($/kWh)

用法：在仓库根目录执行  python processed/make_synthetic_data.py
后续换成论文真实数据时，只需把真实数据整理成相同列名、相同的“天×24小时”顺序，
另存为 processed/your_data.csv 覆盖即可，代码不用改。
"""
import os
import numpy as np
import pandas as pd

# ---- 可调参数 ----
DAYS = 1440          # 环境 divide_dataset 写死使用 range(1440)，不要改小
HOURS = 24
SEED = 42
OUT_PATH = os.path.join(os.path.dirname(__file__), "your_data.csv")

rng = np.random.default_rng(SEED)


def main():
    n = DAYS * HOURS
    hours = np.tile(np.arange(HOURS), DAYS)  # 每行属于当天第几个小时 0..23

    # 1) 负荷：早晚双峰（7点、19-21点高），基础值 + 周期 + 噪声
    morning = 1.6 * np.exp(-((hours - 7) ** 2) / (2 * 1.8 ** 2))
    evening = 2.0 * np.exp(-((hours - 20) ** 2) / (2 * 2.2 ** 2))
    base = 0.8
    load = base + morning + evening + rng.normal(0, 0.15, n)
    load = np.clip(load, 0.2, 6.0)

    # 2) 光伏：仅白天 6-18 点，钟形曲线，加云遮噪声
    pv_shape = 2.6 * np.exp(-((hours - 12.5) ** 2) / (2 * 3.0 ** 2))
    pv = np.where((hours >= 6) & (hours <= 18), pv_shape, 0.0)
    pv = np.clip(pv * rng.uniform(0.5, 1.0, n), 0, 3.5)

    # 3) 风电：全天随机波动
    wt = np.clip(rng.uniform(0, 1.8, n), 0, 2.5)

    # 4) 电价：白天/晚高峰偏高，凌晨低谷，加小幅波动
    price_base = 0.12 + 0.08 * np.exp(-((hours - 20) ** 2) / (2 * 3.0 ** 2)) \
        + 0.05 * np.exp(-((hours - 12) ** 2) / (2 * 2.5 ** 2))
    price = price_base + rng.normal(0, 0.01, n)
    price = np.clip(price, 0.05, 0.40)

    # 时间戳：从任意起始日起，逐小时排列（环境只用其字符串格式，不做日历运算）
    start = pd.Timestamp("2021-01-01 00:00:00")
    datetime = pd.date_range(start=start, periods=n, freq="h").strftime("%Y-%m-%d %H:%M:%S")

    df = pd.DataFrame({
        "datetime": datetime,
        "Global_active_power": np.round(load, 4),
        "pv": np.round(pv, 4),
        "wt": np.round(wt, 4),
        "price": np.round(price, 4),
    })
    df.to_csv(OUT_PATH, index=False)
    print(f"[OK] 已生成 {OUT_PATH}，共 {len(df)} 行（{DAYS}天×{HOURS}小时）")
    print(df.head(3).to_string())


if __name__ == "__main__":
    main()
