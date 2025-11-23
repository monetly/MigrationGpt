import numpy as np
from geopy.distance import geodesic

def calculate_nsd(df):
    """
    计算相对于第一点的位移 (NSD)
    """
    start_point = (df.iloc[0]['location-lat'], df.iloc[0]['location-long'])
    nsd_list = []
    
    for index, row in df.iterrows():
        current_point = (row['location-lat'], row['location-long'])
        # 计算距离 (km)
        dist = geodesic(start_point, current_point).kilometers
        nsd_list.append(dist ** 2)
    
    return nsd_list

import pandas as pd
import numpy as np

# 计算两点间的 haversine 距离（单位 km）
def haversine(lon1, lat1, lon2, lat2):
    R = 6371.0  # 地球半径 km
    lon1, lat1, lon2, lat2 = map(np.radians, [lon1, lat1, lon2, lat2])
    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

def extract_migration_segments(df, threshold_km=50, window=7):
    """
    基于滑动窗口的迁徙片段提取
    """
    df = df.sort_values("datetime").reset_index(drop=True)

    # 1. 计算相邻点的 step length
    df["step_km"] = haversine(
        df["location-long"].shift(),
        df["location-lat"].shift(),
        df["location-long"],
        df["location-lat"]
    )
    df["step_km"] = df["step_km"].fillna(0)

    # 2. 按天聚合总位移
    df["date"] = df["datetime"].dt.date
    daily_move = df.groupby("date")["step_km"].sum().reset_index()

    # 3. 滑动窗口判断迁徙状态
    daily_move["migrating"] = (
        daily_move["step_km"].rolling(window, min_periods=1)
        .apply(lambda x: all(x > threshold_km), raw=True)
        .astype(bool)
    )

    # 4. 合并回原始数据
    df = df.merge(daily_move[["date", "migrating"]], on="date", how="left")

    # 5. 只保留迁徙片段
    migration_df = df[df["migrating"]].reset_index(drop=True)

    return migration_df

# def extract_migration_segments(df, threshold_km=50, window=7):
#     """
#     简单的基于滑动窗口的迁徙提取逻辑
#     """
#     # 1. 计算相邻点的距离 (Step Length)
#     # 这里简化处理，实际可以使用滑动窗口平滑 NSD
#     # 如果鸟在连续 N 天内，每天位移都超过 threshold，视为迁徙开始
    
#     # 为了 Transformer，我们其实不需要切得特别特别精准
#     # 只要去掉明显的长期停滞（繁殖地/越冬地）即可
    
#     # 这里的逻辑是：只保留那些正在“赶路”的序列
#     # 你也可以保留整年数据，但是添加一个 token 标识状态，
#     # 但针对 PNAS，单独提取 "Migration Only" 数据集训练效果最好
    
#     pass 
#     # (具体实现需要结合滑动窗口，建议使用简单的位移阈值切分)