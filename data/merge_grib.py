# -*- coding: utf-8 -*-
"""
data/merge_dataset.py
把 load / pvwt / price 三份小时数据合并为环境可用的训练集与测试集。

对齐规则:
    · 时间轴: pvwt 与 price 实际共有且完整的时刻
    · load  : 年对年映射（2019←2007, 2020←2008, 2021←2009），不做平均
    · 源年份缺失的日期: 不做兜底，整天剔除
    · 前两年 (2019-2020) -> your_data_train.csv       最后一年 (2021) -> your_data_test.csv
"""

import os

import numpy as np
import pandas as pd

BASE    = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROC    = os.path.join(BASE, "data", "processed")
OUT_DIR = os.path.join(BASE, "data")

LOAD_CSV  = os.path.join(PROC, "load_hourly_2007_2009.csv")
PVWT_CSV  = os.path.join(PROC, "pvwt_hourly_2019_2021.csv")
PRICE_CSV = os.path.join(PROC, "price_hourly_2019_2021.csv")

TRAIN_CSV = os.path.join(OUT_DIR, "your_data_train.csv")
TEST_CSV  = os.path.join(OUT_DIR, "your_data_test.csv")
ALL_CSV   = os.path.join(OUT_DIR, "your_data.csv")   # train + test 合并

SPLIT = pd.Timestamp("2021-01-01 00:00:00")
YEAR_MAP = {2019: 2007, 2020: 2008, 2021: 2009}


def load_series(path, col, name):
    df = pd.read_csv(path)
    df["datetime"] = pd.to_datetime(df["datetime"])
    s = df.set_index("datetime")[col].astype(float).sort_index()
    s = s[~s.index.duplicated(keep="first")]
    print(f"  {name:6s} {len(s):6d} 行  {s.index.min()} ~ {s.index.max()}")
    return s


def build_load_tables(load):
    tables = {}
    for year, sub in load.groupby(load.index.year):
        tables[int(year)] = {
            (ts.month, ts.day, ts.hour): v
            for ts, v in zip(sub.index, sub.values)
        }
    for y, t in sorted(tables.items()):
        print(f"      源年份 {y}: {len(t)} 个键")
    return tables


def map_load(timeline, tables):
    """年对年映射；源年份缺这一天就返回 NaN，不做任何兜底。"""
    out, missing = [], 0
    for ts in timeline:
        key = (ts.month, ts.day, ts.hour)
        v = tables[YEAR_MAP[int(ts.year)]].get(key)
        if v is None:
            missing += 1
            out.append(np.nan)
        else:
            out.append(v)
    print(f"  负荷缺失 {missing} 小时（不兜底，后续整天剔除）")
    return np.array(out)


def main():
    print("[1/4] 读取三份数据 ...")
    load = load_series(LOAD_CSV, "load_kw", "load")

    pvwt = pd.read_csv(PVWT_CSV)
    pvwt["datetime"] = pd.to_datetime(pvwt["datetime"])
    pvwt = pvwt.set_index("datetime").sort_index().astype(float)
    pvwt = pvwt[~pvwt.index.duplicated(keep="first")]
    print(f"  pvwt   {len(pvwt):6d} 行  {pvwt.index.min()} ~ {pvwt.index.max()}")

    price = load_series(PRICE_CSV, "price", "price")

    print("[2/4] 求交集时间轴 ...")
    common = pvwt.index.intersection(price.index).sort_values()
    days = pd.Series(1, index=common).groupby(common.normalize()).sum()
    good_days = days[days == 24].index
    timeline = common[common.normalize().isin(good_days)]

    dropped = days[days != 24]
    if len(dropped):
        print(f"  剔除不完整的天 {len(dropped)} 天: "
              f"{[str(d.date()) for d in dropped.index]}")
    print(f"  时间轴 {timeline[0]} ~ {timeline[-1]}，"
          f"{len(timeline)} 行（{len(timeline) // 24} 天）")

    print("[3/4] 合并 ...")
    tables = build_load_tables(load)
    df = pd.DataFrame({
        "datetime": timeline,
        "Global_active_power": map_load(timeline, tables),
        "pv": pvwt["pv"].reindex(timeline).values,
        "wt": pvwt["wt"].reindex(timeline).values,
        "price": price.reindex(timeline).values,
    })

    # 负荷缺失的天：整天剔除（不兜底）
    bad_mask = df["Global_active_power"].isna()
    if bad_mask.any():
        bad_days = df.loc[bad_mask, "datetime"].dt.normalize().unique()
        print(f"  负荷缺失 {len(bad_days)} 天，整天剔除:")
        print("   ", [str(pd.Timestamp(d).date()) for d in bad_days])
        df = df[~df["datetime"].dt.normalize().isin(bad_days)].reset_index(drop=True)

    bad = df[df.isna().any(axis=1)]
    if len(bad):
        print(bad.head(10).to_string(index=False))
        raise SystemExit("合并后仍有缺失值")
    cnt = df.groupby(df["datetime"].dt.normalize()).size()
    assert (cnt == 24).all(), "存在不是 24 小时的天"

    # 单户负荷 ×50 聚合为社区微网，使 DG/ESS 容量与负荷匹配
    # 注意：这是建模假设（时间形态保留，绝对量级放大），论文中需说明
    POWER_SCALE = 50.0
    for col in ("Global_active_power", "pv", "wt"):
        df[col] = df[col] * POWER_SCALE

    print("[4/4] 切分并写出 ...")
    train = df[df["datetime"] < SPLIT].reset_index(drop=True)
    test  = df[df["datetime"] >= SPLIT].reset_index(drop=True)
    train.to_csv(TRAIN_CSV, index=False)
    test.to_csv(TEST_CSV, index=False)
    # train + test 原样合并（df 已经是同一时间轴，直接写即可）
    df.to_csv(ALL_CSV, index=False)

    print(f"  train {len(train)} 行（{len(train)//24} 天）-> {TRAIN_CSV}")
    print(f"  test  {len(test)} 行（{len(test)//24} 天）-> {TEST_CSV}")
    print(f"  all   {len(df)} 行（{len(df)//24} 天）-> {ALL_CSV}")
    for name, d in (("train", train), ("test", test)):
        print(f"  {name}: load {d.Global_active_power.mean():7.3f} kW | "
              f"pv {d.pv.mean():6.3f} kW | wt {d.wt.mean():6.3f} kW | "
              f"price {d.price.mean():.4f} $/kWh")


if __name__ == "__main__":
    main()