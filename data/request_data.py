import cdsapi
import os

def download_regional_era5_monthly(year="2021", output_dir="./era5_data"):
    # 初始化 CDS 客户端
    c = cdsapi.Client()
    os.makedirs(output_dir, exist_ok=True)

    variables = [
        '2m_temperature', 'total_precipitation', 
        '2m_dewpoint_temperature', 'total_column_water_vapour', 
        'mean_sea_level_pressure', '10m_u_component_of_wind', 
        '10m_v_component_of_wind', 'surface_solar_radiation_downwards'
    ]

    # 完整更新后的五大区域
    regions = {
        "South_China":     [26, 105, 18, 118], 
        "East_China":      [35, 114, 25, 123], 
        "North_China":     [43, 110, 35, 120],
        "Southwest_China": [36,  78, 21, 111],  # 涵盖西藏、四川、重庆、云南、贵州
        "Northwest_China": [50,  73, 31, 112]   # 涵盖新疆、青海、甘肃、宁夏、陕西
    }

    days = [str(i).zfill(2) for i in range(1, 32)]
    times = [f"{str(i).zfill(2)}:00" for i in range(24)]

    print(f"🚀 开始化整为零，按月排队下载 {year} 年数据...")

    # 先遍历区域，再遍历月份
    for region_name, bounding_box in regions.items():
        print(f"\n================ 开始处理 {region_name} ================")
        
        region_dir = os.path.join(output_dir, region_name)
        os.makedirs(region_dir, exist_ok=True)
        
        for month in range(1, 13):
            month_str = str(month).zfill(2)
            output_file = os.path.join(region_dir, f"ERA5_{region_name}_{year}_{month_str}.nc")
            
            # 断点续传机制：如果这个月下好了，直接跳过
            if os.path.exists(output_file):
                print(f"✅ {region_name} {month_str}月 已存在，跳过。")
                continue
                
            print(f"⏳ 正在排队请求 {region_name} {month_str}月 数据...")
            
            try:
                c.retrieve(
                    'reanalysis-era5-single-levels',
                    {
                        'product_type': 'reanalysis',
                        'format': 'netcdf',
                        'variable': variables,
                        'year': year,
                        'month': month_str, 
                        'day': days,        
                        'time': times,
                        'area': bounding_box, 
                    },
                    output_file
                )
                print(f"🎉 {region_name} {month_str}月 下载完成！")
            except Exception as e:
                print(f"❌ {region_name} {month_str}月 下载失败，错误信息: {e}")

if __name__ == '__main__':
    download_regional_era5_monthly(year="2021")