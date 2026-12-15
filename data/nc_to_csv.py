# -*- coding: utf-8 -*-
"""
data/nc_to_csv.py
把 36 个 ERA5 月度 GRIB 文件（_era5_tmp_*.nc）原样转成一张逐小时 CSV。

特点：
    - 保持原始数值：t2m 用 K，ssrd 用 J/m²（每天累计），u10/v10 用 m/s
    - 不做差分、不转摄氏度、不转时区
    - 只做必要的清洗：去空行、去重复时刻、排序

前置：conda install -c conda-forge eccodes
运行：python nc_to_csv.py
输出：processed/era5_raw_hourly_2019_2021.csv
"""
"""读 GRIB、取格点、去空行、去重复、排序"""
import glob
import os

import pandas as pd
import xarray as xr

# ==================== 配置 ====================
BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NC_DIR = os.environ.get("ERA5_NC_DIR", os.path.join(BASE, "data"))
OUT_PATH = os.path.join(BASE, "data", "processed", "era5_raw_hourly_2019_2021.csv")
# =============================================

EXPECT_ROWS = 26304        # 2019-01-01 00:00 ~ 2021-12-31 23:00（UTC）


def main():
    files = sorted(glob.glob(os.path.join(NC_DIR, "_era5_tmp_*.nc")))
    print(f"[1/4] 找到 {len(files)} 个文件")
    if not files:
        raise SystemExit("没找到 _era5_tmp_*.nc，检查 NC_DIR")

    print("[2/4] 合并读取（cfgrib）...")
    ds = xr.open_mfdataset(
        files,
        combine="nested",
        concat_dim="time",
        engine="cfgrib",
        backend_kwargs={"indexpath": ""},
    )
    ds = ds.sortby("time")

    print("[3/4] 取单格点 -> 表格 ...")
    df = ds.isel(latitude=0, longitude=0).to_dataframe().reset_index()
    df["valid_time"] = pd.to_datetime(df["valid_time"], utc=True)

    cols = ["valid_time", "t2m", "ssrd", "u10", "v10", "latitude", "longitude"]
    df = df[cols]

    n0 = len(df)
    df = (df.dropna(subset=["t2m", "ssrd", "u10", "v10"])
            .drop_duplicates("valid_time")
            .sort_values("valid_time")
            .reset_index(drop=True))
    print(f"      合并后 {n0} 行 -> 清洗后 {len(df)} 行"
          f"（去掉空行 {n0 - len(df)}）")

    assert len(df) == EXPECT_ROWS, f"行数应为 {EXPECT_ROWS}，实际 {len(df)}"
    gap = pd.date_range(df["valid_time"].iloc[0], df["valid_time"].iloc[-1], freq="h")
    assert len(gap) == len(df), "时间轴不连续"

    print("[4/4] 写出 ...")
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"      已写出 {OUT_PATH}")
    print(f"      时间范围: {df['valid_time'].min()} ~ {df['valid_time'].max()} (UTC)")
    for c in ["t2m", "ssrd", "u10", "v10"]:
        s = df[c]
        print(f"      {c:5s} min={s.min():12.3f}  mean={s.mean():12.3f}  max={s.max():12.3f}")


if __name__ == "__main__":
    main()