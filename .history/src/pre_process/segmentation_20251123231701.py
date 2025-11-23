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