"""差分、除 3600、算 pv/wt、转时区"""
# -*- coding: utf-8 -*-
"""
data/build_pvwt_dataset.py
ERA5 原始表（UTC）-> 光伏/风电出力（洛杉矶本地时间）

输入:  processed/era5_raw_hourly_2019_2021.csv     (valid_time, t2m, ssrd, u10, v10, ...)
输出:  processed/pvwt_hourly_2019_2021.csv         (datetime, pv, wt)

流程:
    ① ssrd 差分（日累计 -> 小时累计）
    ② ÷3600 -> 辐照度 GHI (W/m²)
    ③ ×2.59 kWp -> 光伏出力
    ④ √(u²+v²) -> 风速
    ⑤ 立方功率曲线 -> 风电出力
    ⑥ UTC -> 洛杉矶本地时间，处理 DST
    ⑦ 校验并写出
"""

import os

import numpy as np
import pandas as pd

# ==================== 配置 ====================
IN_PATH  = os.path.join("processed", "era5_raw_hourly_2019_2021.csv")
OUT_PATH = os.path.join("processed", "pvwt_hourly_2019_2021.csv")

TZ         = "America/Los_Angeles"
PV_KWP     = 2.59        # 光伏装机容量 kWp（由原数据拟合）
WT_K       = 0.00416     # 功率曲线系数 kW/(m/s)^3
WT_RATED   = 1.40        # 额定功率 kW
WT_CUT_IN  = 3.0         # 切入风速 m/s
WT_CUT_OUT = 25.0        # 切出风速 m/s
MAX_GAP_HOURS = 3        # 允许插值的最大缺口（DST 那 1 小时）
# =============================================

START = pd.Timestamp("2019-01-01 00:00:00")
END   = pd.Timestamp("2022-01-01 00:00:00")


def hourly_radiation(ssrd):
    """ssrd 是'每天 UTC 0 点起累计'，还原成每小时辐射量 (J/m^2)。"""
    vals, idx = ssrd.values.astype(float), ssrd.index
    hours = idx.hour
    inc = np.zeros(len(vals))
    for i in range(1, len(vals)):
        if hours[i] == 0:
            inc[i] = 0.0                      # 前一天收尾值，丢弃
        elif hours[i] == 1:
            inc[i] = vals[i]                  # 当天第一个小时
        else:
            inc[i] = vals[i] - vals[i - 1]
    return pd.Series(np.clip(inc, 0, None), index=idx)


def wind_power(ws):
    """立方功率曲线：切入以下为 0，额定封顶，切出归零。"""
    p = np.minimum(WT_K * np.power(ws, 3), WT_RATED)
    p = np.where((ws >= WT_CUT_IN) & (ws < WT_CUT_OUT), p, 0.0)
    return pd.Series(p, index=ws.index)


def to_local_and_fill(df):
    """UTC -> 洛杉矶墙钟时间；合并重复小时、补 DST 缺小时、剔除不完整的天。"""
    df = df.copy()
    df.index = df.index.tz_convert(TZ).tz_localize(None)
    df = df.groupby(level=0).mean()                    # 秋季回拨：两个 01:00 取平均

    full = pd.date_range(START, END, freq="h", inclusive="left")
    df = df.reindex(full)

    na = df["pv"].isna()
    drop_days = []
    groups = (na != na.shift()).cumsum()
    for gid, cnt in na.groupby(groups).sum().items():
        if cnt == 0 or cnt <= MAX_GAP_HOURS:
            continue                                   # 短缺口留给插值
        block = na[groups == gid]
        days = pd.date_range(block.index[0].normalize(),
                             block.index[-1].normalize(), freq="D")
        drop_days.extend(days)
        print(f"      长缺口 {int(cnt)}h: {block.index[0]} -> {block.index[-1]}"
              f"  -> 剔除 {len(days)} 天")

    df = df.interpolate(method="time").bfill().ffill()
    if drop_days:
        keep = ~df.index.normalize().isin(pd.DatetimeIndex(drop_days))
        df = df[keep]
    return df


def main():
    print(f"[1/6] 读取 {IN_PATH}")
    raw = pd.read_csv(IN_PATH)
    raw["t"] = pd.to_datetime(raw["valid_time"], utc=True)
    raw = raw.set_index("t").sort_index()
    print(f"      {len(raw)} 行，{raw.index.min()} ~ {raw.index.max()} (UTC)")

    print("[2/6] ssrd 差分 -> 辐照度 ...")
    rad = hourly_radiation(raw["ssrd"])
    ghi = rad / 3600.0
    print(f"      GHI: max={ghi.max():.1f}  mean={ghi.mean():.1f} W/m2")

    print("[3/6] 辐照度 -> 光伏出力 ...")
    pv = ghi / 1000.0 * PV_KWP

    print("[4/6] 风速 -> 风电出力 ...")
    ws = np.sqrt(raw["u10"] ** 2 + raw["v10"] ** 2)
    wt = wind_power(ws)
    print(f"      ws: max={ws.max():.2f} m/s   wt: max={wt.max():.3f} kW")

    print("[5/6] 转洛杉矶本地时间并处理 DST ...")
    out = to_local_and_fill(pd.DataFrame({"pv": pv, "wt": wt}))
    print(f"      {out.index.min()} ~ {out.index.max()}，{len(out)} 行")

    assert out.notna().all().all(), "仍有缺失值"
    assert len(out) % 24 == 0, "行数不是 24 的整数倍"
    cnt = pd.Series(1, index=out.index).groupby(out.index.normalize()).sum()
    assert (cnt == 24).all(), "存在不是 24 小时的天"

    print("[6/6] 写出 ...")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    out.to_csv(OUT_PATH, index_label="datetime")
    peak = out["pv"].groupby(out.index.hour).mean().idxmax()
    print(f"      已写出 {OUT_PATH}  {len(out)} 行 ({len(out) // 24} 天)")
    print(f"      pv: max={out['pv'].max():.3f}  mean={out['pv'].mean():.3f} kW")
    print(f"      wt: max={out['wt'].max():.3f}  mean={out['wt'].mean():.3f} kW")
    print(f"      光伏日均出力峰值出现在 {peak}:00（应约 13 点）")


if __name__ == "__main__":
    main()