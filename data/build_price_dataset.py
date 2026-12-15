# -*- coding: utf-8 -*-
"""
data/build_price_dataset.py
CAISO 日前电价 (2019-2021) -> 小时级 price CSV（原稿口径）

输入:  CAISO price CSV files under CAISO_PRICE_DIR (default: data/raw/caiso)
输出:  <SAC-OS>\data\processed\price_hourly_2019_2021.csv   (datetime, price)

口径说明:
    · 数值按原稿方式缩放：$/MWh 的数值 ÷100 当作 $/kWh 使用
    · 上限截断到 1.22，与原数据最大值一致
"""

import os

import pandas as pd

# ==================== 配置 ====================
BASE     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # SAC-OS/
SRC_DIR  = os.environ.get("CAISO_PRICE_DIR", os.path.join(BASE, "data", "raw", "caiso"))
OUT_PATH = os.path.join(BASE, "data", "processed", "price_hourly_2019_2021.csv")

ZONE     = "SCE"        # PGAE / SCE / SDGE / VEA
YEARS    = (2019, 2020, 2021)
DIVISOR  = 100.0        # 原稿口径；改回 1000.0 即为官方量级
CLIP     = None        # 上限截断；None 表示不截断
MAX_GAP_HOURS = 3
# =============================================

START = pd.Timestamp("2019-01-01 00:00:00")
END   = pd.Timestamp("2022-01-01 00:00:00")


def load_year(year):
    p = os.path.join(SRC_DIR, f"{year} CAISO Day-Ahead Price.csv")
    df = pd.read_csv(p)
    df = df[df["Zone"] == ZONE].copy()
    # 原始格式: 1/1/19 0:00  ->  月/日/年 时:分（当地太平洋时间）
    df["datetime"] = pd.to_datetime(df["Date"], format="%m/%d/%y %H:%M")
    df = df.rename(columns={"Price (cents/kWh)": "price"})
    print(f"  {year}: {len(df):5d} 行")
    return df[["datetime", "price"]]


def fill_and_drop(s):
    """短缺口插值，长缺口整天剔除。"""
    na = s.isna()
    drop_days = []
    if na.any():
        groups = (na != na.shift()).cumsum()
        for gid, cnt in na.groupby(groups).sum().items():
            if cnt == 0 or cnt <= MAX_GAP_HOURS:
                continue
            block = na[groups == gid]
            days = pd.date_range(block.index[0].normalize(),
                                 block.index[-1].normalize(), freq="D")
            drop_days.extend(days)
            print(f"  长缺口 {int(cnt):3d}h: {block.index[0]} -> {block.index[-1]}"
                  f"  -> 剔除 {len(days)} 天")
    s = s.interpolate(method="time").bfill().ffill()
    if drop_days:
        s = s[~s.index.normalize().isin(pd.DatetimeIndex(drop_days))]
    return s, sorted(set(drop_days))


def main():
    print("[1/4] 读取三个年度文件 ...")
    df = pd.concat([load_year(y) for y in YEARS], ignore_index=True)

    print("[2/4] 合并去重（DST 回拨产生的重复小时）...")
    s = df.set_index("datetime")["price"].astype(float).sort_index()
    n0 = len(s)
    s = s.groupby(level=0).mean()
    print(f"  {n0} 行 -> {len(s)} 个唯一时刻")

    full = pd.date_range(START, END, freq="h", inclusive="left")
    s = s.reindex(full)
    print(f"  补齐到 {len(full)} 个整点，缺口 {int(s.isna().sum())} 小时")

    print("[3/4] 处理缺口 ...")
    s, dropped = fill_and_drop(s)
    print(f"  剔除 {len(dropped)} 天，剩余 {len(s)} 行（{len(s)//24} 天）")

    assert s.notna().all(), "仍有缺失值"
    assert len(s) % 24 == 0, "行数不是 24 的整数倍"
    cnt = pd.Series(1, index=s.index).groupby(s.index.normalize()).sum()
    assert (cnt == 24).all(), "存在不是 24 小时的天"

    print("[4/4] 缩放 + 截断 ...")
    print(f"  原始: min={s.min():.2f}  mean={s.mean():.2f}  max={s.max():.2f}")
    s = s / DIVISOR
    print(f"  ÷{DIVISOR:g}: min={s.min():.4f}  mean={s.mean():.4f}  max={s.max():.4f}")
    if CLIP is not None:
        n_clip = int((s > CLIP).sum())
        s = s.clip(upper=CLIP)
        print(f"  截断到 {CLIP}: 影响 {n_clip} 小时")
        print(f"  最终: min={s.min():.4f}  mean={s.mean():.4f}  max={s.max():.4f}")

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    s.rename("price").to_csv(OUT_PATH, index_label="datetime")
    print(f"  已写出 {OUT_PATH}")


if __name__ == "__main__":
    main()