# -*- coding: utf-8 -*-
"""
data/build_load_dataset.py
UCI 原始家庭用电（分钟级）-> 小时级负荷 CSV

规则:
    1) 缺失 <= 3 小时: 按时间线性插值
    2) 缺失 >  3 小时: 整天剔除（避免插值造出假曲线）
    3) 不做量级放大（SCALE=1.0，与论文数据同量级）

在 data/ 目录下运行:
    python build_load_dataset.py
输出:
    processed/load_hourly_2007_2009.csv   列: datetime, load_kw
"""

import os
import pandas as pd

# ==================== 配置 ====================
BASE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get("UCI_LOAD_RAW", os.path.join(BASE, "raw", "household_power_consumption.txt"))
OUT_PATH = os.path.join(BASE, "processed", "load_hourly_2007_2009.csv")
SCALE = 1.0           # 1.0 = 与论文一致，不放大
MAX_GAP_HOURS = 3     # 超过这个长度的缺口，整天剔除
# =============================================

START = pd.Timestamp("2007-01-01 00:00:00")
END   = pd.Timestamp("2010-01-01 00:00:00")   # 不含 2010


def read_raw(path):
    kw = dict(sep=";", na_values=["?"], low_memory=False)
    if path.lower().endswith(".zip"):
        kw["compression"] = "zip"
    df = pd.read_csv(path, **kw)
    df = df.loc[:, [c for c in df.columns if not str(c).startswith("Unnamed")]]
    df["datetime"] = pd.to_datetime(df["Date"] + " " + df["Time"], dayfirst=True)
    return df


def to_hourly(df):
    """按数据集说明第 1 条计算负荷，再聚合成小时平均功率。

    每分钟未被三路子表计量的电能 (Wh)：
        Global_active_power * 1000 / 60
        - Sub_metering_1 - Sub_metering_2 - Sub_metering_3

    小时电量 (kWh)   = 该小时分钟电能之和 / 1000
    小时平均功率 (kW) = 小时电量 / 1h
    因此这里等价于：先对分钟值取平均（按有效分钟外推到整小时），
    再乘 60/1000 把 Wh/min 换算成 kWh/h。
    """
    df = df.set_index("datetime").sort_index()
    df = df[~df.index.duplicated(keep="first")]

    unmetered_wh = (
        df["Global_active_power"].astype(float) * 1000.0 / 60.0
        - df["Sub_metering_1"].astype(float)
        - df["Sub_metering_2"].astype(float)
        - df["Sub_metering_3"].astype(float)
    )

    return unmetered_wh.resample("h").mean() * 60.0 / 1000.0


def fill_and_drop(hourly):
    """先用原始数据找出长缺口，填充后把受影响的整天剔除。"""
    na = hourly.isna()
    drop_days = []
    if na.any():
        groups = (na != na.shift()).cumsum()
        for gid, cnt in na.groupby(groups).sum().items():
            if cnt <= MAX_GAP_HOURS:
                continue                      # 短缺口：留给插值
            block = na[groups == gid]
            days = pd.date_range(block.index[0].normalize(),
                                 block.index[-1].normalize(), freq="D")
            drop_days.extend(days)
            print(f"      超长缺口 {int(cnt)}h: {block.index[0]} -> "
                  f"{block.index[-1]}  -> 剔除 {len(days)} 天")

    filled = hourly.interpolate(method="time").bfill().ffill()
    if drop_days:
        keep = ~filled.index.normalize().isin(pd.DatetimeIndex(drop_days))
        filled = filled[keep]
    return filled, sorted(set(drop_days))


def main():
    print(f"[1/4] 读取: {RAW}")
    df = read_raw(RAW)
    print(f"      分钟级行数 = {len(df):,}")

    print("[2/4] 聚合到小时 ...")
    hourly = to_hourly(df)

    print("[3/4] 截取 2007-01-01 ~ 2009-12-31 ...")
    hourly = hourly[(hourly.index >= START) & (hourly.index < END)]
    print(f"      原始小时数 = {len(hourly):,}")

    print("[4/4] 处理缺口 ...")
    hourly, dropped = fill_and_drop(hourly)
    print(f"      剔除 {len(dropped)} 天，剩余 {len(hourly):,} 小时 "
          f"({len(hourly) // 24} 天)")

    assert hourly.notna().all(), "仍有缺失值"
    assert len(hourly) % 24 == 0, "行数不是 24 的整数倍"
    cnt = pd.Series(1, index=hourly.index).groupby(hourly.index.normalize()).sum()
    assert (cnt == 24).all(), "存在不足 24 小时的天"

    raw_mean, raw_max = hourly.mean(), hourly.max()
    hourly = hourly * SCALE

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    hourly.rename("load_kw").to_csv(OUT_PATH, index_label="datetime")
    print(f"      已写出 {OUT_PATH}")
    print(f"      原始: mean={raw_mean:.4f}  max={raw_max:.4f} kW")
    print(f"      输出: mean={hourly.mean():.4f}  max={hourly.max():.4f} kW"
          f"  (x{SCALE:g})")


if __name__ == "__main__":
    main()