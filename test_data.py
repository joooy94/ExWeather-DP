import xarray as xr
import numpy as np
import zipfile
from pathlib import Path
import shutil

# 1. 指定你刚刚下载好的 01月 文件路径
file_path = "./era5_data/ERA5_South_China_2021_01.nc"

def open_era5_dataset(path: str) -> xr.Dataset:
    """
    CDS 在同一次请求里包含 instant/accum 变量时，
    可能返回 zip（即使文件后缀写成 .nc）。
    这里统一做兼容：若是 zip，先解压并合并两个 nc。
    """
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

    datasets = [
        xr.open_dataset(extract_dir / Path(name).name)
        for name in nc_members
    ]
    return xr.merge(datasets, compat="override")


# 2. 使用 xarray 加载数据 (非常快，懒加载机制)
ds = open_era5_dataset(file_path)

# 打印一下看看长什么样
print("✅ 原始数据概览：")
print(ds)

# 3. 核心降维魔法：把 [Time, Lat, Lon] 的空间网格，对地理维度求平均，压扁成纯时间序列
# 这就是我们讨论的 [time: point] 架构的起点
ds_1d = ds.mean(dim=['latitude', 'longitude'])

# 4. 提取我们最关心的特征，转换成 numpy 数组
# 注意：cdsapi 下载的变量名有时和你在代码里请求的名字略有缩写差异
# 这里按你请求的 8 个变量合并成 [Time, 8]
feature_vars = ["t2m", "tp", "d2m", "tcwv", "msl", "u10", "v10", "ssrd"]
missing_vars = [v for v in feature_vars if v not in ds_1d.data_vars]
if missing_vars:
    raise KeyError(f"缺少变量: {missing_vars}，当前可用变量: {list(ds_1d.data_vars)}")

# 把它们拼成特征矩阵 [Time, Features]
feature_matrix = np.column_stack([ds_1d[v].values for v in feature_vars])

print("\n🚀 降维后的特征矩阵形状:", feature_matrix.shape)
# 预期输出应该是 (744, 8)  --> 因为 1月份有 31 天 * 24 小时 = 744 个时间步，我们提取了 8 个特征
print("特征顺序:", feature_vars)

print("\n第一天每小时的 8 维特征（前3个小时示例）:")
print(feature_matrix[:3])
