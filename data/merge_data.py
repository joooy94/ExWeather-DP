import xarray as xr
import numpy as np
import zipfile
from pathlib import Path
import shutil
import glob
import os

# ==========================================
# 1. 核心底座：完美解压与合并函数
# ==========================================
def open_era5_dataset(path: str) -> xr.Dataset:
    data_path = Path(path)
    if not zipfile.is_zipfile(data_path):
        return xr.open_dataset(data_path)

    extract_dir = data_path.parent / data_path.stem
    extract_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(data_path, "r") as zf:
        nc_members = [name for name in zf.namelist() if name.endswith(".nc")]
        if not nc_members:
            raise RuntimeError(f"压缩包里没有 .nc 文件: {data_path}")
        for name in nc_members:
            target = extract_dir / Path(name).name
            if not target.exists():
                with zf.open(name) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)

    datasets = [xr.open_dataset(extract_dir / Path(name).name) for name in nc_members]
    return xr.merge(datasets, compat="override")

# ==========================================
# 2. 安全的真实气象站字典 (已完成严格边界测试)
# ==========================================
STATIONS_CONFIG = {
    "South_China": {
        "广州站": (23.1167, 113.2500), "深圳站": (22.5455, 114.0683),
        "香港天文台": (22.3167, 114.1667), "海口站": (20.0440, 110.1999),
        "南宁站": (22.8170, 108.3665), "汕头站": (23.4000, 116.6833),
        "湛江站": (21.2000, 110.4000), "桂林站": (25.3167, 110.3000)
    },
    "North_China": {
        "北京站": (39.9075, 116.3972), "天津站": (39.1422, 117.1767),
        "石家庄站": (38.0428, 114.5149), "太原站": (37.8706, 112.5489),
        "济南站": (36.6512, 117.1201), "呼和浩特站": (40.8414, 111.7519),
        "威县站": (36.9833, 115.2500), "怀来站": (40.3491, 115.7880),
        "馆陶站": (36.5000, 115.1274)
    },
    "East_China": {
        "上海站": (31.2222, 121.4581), "南京站": (32.0617, 118.7778),
        "杭州站": (30.2300, 120.1700), "合肥站": (31.8639, 117.2808),
        "南昌站": (28.6820, 115.8579), "苏州站": (31.3041, 120.5954),
        "宁波站": (29.7800, 121.5500), "温州站": (28.0300, 120.6500),
        "徐州站": (34.2611, 117.1858), 
        "福州站": (26.0614, 119.3061), # 从华南收编
        "曹县站": (34.8483, 115.5803)  # 从华北收编
    },
    "Southwest_China": {
        "成都站": (30.6667, 104.0167), "重庆站": (29.5630, 106.5946),
        "昆明站": (25.0389, 102.7183), "贵阳站": (26.6500, 106.6333),
        "拉萨站": (29.7000, 91.1333), "宜宾站": (28.8000, 104.6000),
        "绵阳站": (31.4500, 104.7333), "大理站": (25.7000, 100.1833),
        "遵义站": (27.7000, 106.8833), "林芝站": (29.6667, 94.3667)
    },
    "Northwest_China": {
        "西安站": (34.3000, 108.9333), "兰州站": (36.0500, 103.8833),
        "乌鲁木齐站": (43.7833, 87.6167), "西宁站": (36.6167, 101.7667),
        "银川站": (38.4667, 106.2667), "宝鸡站": (34.3500, 107.3833),
        "酒泉站": (39.7667, 98.4833), "喀什站": (39.4667, 75.9833),
        "格尔木站": (36.4167, 94.9000), "哈密站": (42.8167, 93.5167)
    }
}

# 深度学习的 8 大黄金特征 (顺序固定)
FEATURES = ['t2m', 'd2m', 'tcwv', 'msl', 'u10', 'v10', 'tp', 'ssrd']


def _bounds_and_weight(coord_values: np.ndarray, target: float):
    """
    在一维坐标轴上找到包围 target 的两个网格点及线性权重。
    返回: (low, high, w)，其中 w in [0, 1]。
    """
    vals = np.asarray(coord_values, dtype=float)
    if vals[0] > vals[-1]:
        vals = vals[::-1]

    target = float(np.clip(target, vals[0], vals[-1]))
    idx = np.searchsorted(vals, target)

    if idx == 0:
        return float(vals[0]), float(vals[0]), 0.0
    if idx >= len(vals):
        return float(vals[-1]), float(vals[-1]), 0.0

    low = float(vals[idx - 1])
    high = float(vals[idx])
    if np.isclose(low, high):
        return low, high, 0.0
    w = (target - low) / (high - low)
    return low, high, float(w)


def bilinear_extract_stations(yearly_ds: xr.Dataset, stations_dict: dict) -> xr.Dataset:
    """
    对每个台站在 (latitude, longitude) 网格上做双线性插值。
    输出维度为 (valid_time, station)。
    """
    feature_ds = yearly_ds[FEATURES]
    lat_values = yearly_ds["latitude"].values
    lon_values = yearly_ds["longitude"].values

    station_series = []
    station_names = []

    for station_name, (lat, lon) in stations_dict.items():
        lat_low, lat_high, w_lat = _bounds_and_weight(lat_values, lat)
        lon_low, lon_high, w_lon = _bounds_and_weight(lon_values, lon)

        if lat_low == lat_high and lon_low == lon_high:
            interpolated = feature_ds.sel(latitude=lat_low, longitude=lon_low)
        elif lat_low == lat_high:
            f0 = feature_ds.sel(latitude=lat_low, longitude=lon_low)
            f1 = feature_ds.sel(latitude=lat_low, longitude=lon_high)
            interpolated = (1.0 - w_lon) * f0 + w_lon * f1
        elif lon_low == lon_high:
            f0 = feature_ds.sel(latitude=lat_low, longitude=lon_low)
            f1 = feature_ds.sel(latitude=lat_high, longitude=lon_low)
            interpolated = (1.0 - w_lat) * f0 + w_lat * f1
        else:
            f_ll = feature_ds.sel(latitude=lat_low, longitude=lon_low)
            f_lh = feature_ds.sel(latitude=lat_low, longitude=lon_high)
            f_hl = feature_ds.sel(latitude=lat_high, longitude=lon_low)
            f_hh = feature_ds.sel(latitude=lat_high, longitude=lon_high)
            interpolated = (
                (1.0 - w_lat) * (1.0 - w_lon) * f_ll
                + (1.0 - w_lat) * w_lon * f_lh
                + w_lat * (1.0 - w_lon) * f_hl
                + w_lat * w_lon * f_hh
            )

        station_series.append(interpolated)
        station_names.append(station_name)

    station_ds = xr.concat(station_series, dim=xr.DataArray(station_names, dims="station", name="station"))
    station_ds = station_ds.transpose("valid_time", "station")
    return station_ds

# ==========================================
# 3. 终极整合与提取流水线
# ==========================================
def process_region(region_name, year="2021", data_dir="./era5_data", output_dir="./processed_data"):
    stations_dict = STATIONS_CONFIG[region_name]
    num_stations = len(stations_dict)
    print(f"\n🚀 开始处理 {region_name} ({year}年) | 包含 {num_stations} 个安全台站")
    
    # 1. 获取 12 个月的文件
    file_pattern = os.path.join(data_dir, region_name, f"ERA5_{region_name}_{year}_*.nc")
    file_paths = sorted(glob.glob(file_pattern))
    
    if len(file_paths) != 12:
        print(f"⚠️ 警告：{region_name} 只找到 {len(file_paths)} 个文件，跳过处理。")
        return
        
    # 2. 逐月加载
    monthly_datasets = []
    for fp in file_paths:
        monthly_datasets.append(open_era5_dataset(fp))
        
    # 3. 时间维度全年拼接
    print("✨ 正在拼接全年时间轴...")
    yearly_ds = xr.concat(monthly_datasets, dim='valid_time')
    
    # 4. 对台站做双线性插值（不依赖 scipy）
    print("🔍 正在 ERA5 网格中进行双线性插值，提取台站序列...")
    station_ds = bilinear_extract_stations(yearly_ds, stations_dict)
    
    # 5. 提取特征矩阵
    print("📊 正在组装深度学习特征张量...")
    arrays = [station_ds[feat].values for feat in FEATURES]
    # np.stack 后形状为 (Time, Station, Features)
    feature_matrix = np.stack(arrays, axis=-1) 
    # Transpose 置换为 (Station, Time, Features)
    final_matrix = feature_matrix.transpose(1, 0, 2)
    
    # 6. 保存为 Numpy 文件，供 PyTorch 直接读取
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"{region_name}_{year}_matrix.npy")
    np.save(save_path, final_matrix)
    
    print(f"🎉 成功！矩阵已保存至: {save_path}")
    print(f"📐 形状: {final_matrix.shape} -> ({num_stations}个站, {final_matrix.shape[1]}小时, 8个特征)\n")

if __name__ == '__main__':
    # 一键跑通五大区域！
    for region in ["South_China", "North_China", "East_China", "Southwest_China", "Northwest_China"]:
        process_region(region, year="2021")
