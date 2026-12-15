# -*- coding: utf-8 -*-
"""
按 月 下载 ERA5-Land 南加州 2019-2021 逐小时气象，下完自动合并成一个文件。
先装依赖： pip install xarray netCDF4
运行： python download_era5.py
"""
import os
import cdsapi
import xarray as xr

CDS_KEY = os.environ.get("CDSAPI_KEY")
if not CDS_KEY:
    raise SystemExit("Set the CDS API key in the CDSAPI_KEY environment variable")
client = cdsapi.Client(url="https://cds.climate.copernicus.eu/api", key=CDS_KEY)

AREA = [34.3, -118.5, 33.9, -118.1]  # 南加州单点附近

tmp_files = []
for year in ["2019", "2020", "2021"]:
    for m in range(1, 13):
        mm = f"{m:02d}"
        out = f"_era5_tmp_{year}_{mm}.nc"
        if os.path.exists(out):
            print(f"已存在 {out}，跳过")
            tmp_files.append(out)
            continue
        request = {
            "variable": [
                "2m_temperature",
                "surface_solar_radiation_downwards",
                "10m_u_component_of_wind",
                "10m_v_component_of_wind",
            ],
            "year": year,
            "month": mm,
            "day": [f"{d:02d}" for d in range(1, 32)],
            "time": [f"{h:02d}:00" for h in range(24)],
            "area": AREA,
            "download_format": "unarchived",
        }
        print(f"===== 下载 {year}-{mm} =====")
        client.retrieve("reanalysis-era5-land", request).download(out)
        tmp_files.append(out)

# 合并所有月文件
print("合并中...")
ds = xr.open_mfdataset(tmp_files, combine="nested", concat_dim="time")
ds = ds.sortby("time")
ds.to_netcdf("era5_ca_2019_2021.nc")
print("完成！最终文件 era5_ca_2019_2021.nc，发给我。")
