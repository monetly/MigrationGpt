import pandas as pd
from datetime import timedelta
import numpy as np

def clean(groups:dict):
    clean_groups = {}
    for bird_id, df in groups.items():
        # 1. 数据清洗 (保持原样)
        df = df.dropna(subset=["datetime", "location-long", "location-lat"])
        df = df.sort_values("datetime").reset_index(drop=True)
        
        if len(df) == 0:
            clean_groups[bird_id] = df
            continue
        clean_groups[bird_id]=df
    
    return clean_groups

def resample(cleaned_groups:dict,interval_hours=2):
    resample_groups = {}
    interval_ns = interval_hours * 3600 * 1_000_000_000 

    for bird_id, df in cleaned_groupsgroups.items():
        # 1. 数据清洗 (保持原样)
        df = df.dropna(subset=["datetime", "location-long", "location-lat"])
        df = df.sort_values("datetime").reset_index(drop=True)
        
        if len(df) == 0:
            resample_groups[bird_id] = df
            continue

        # 2. 获取 datetime 列的底层 numpy 数组 (这是提速的关键)
        # 转换为 int64 (纳秒) 方便比较
        times = df["datetime"].values.astype(np.int64)
        
        # 3. 在 Numpy 数组上通过布尔索引标记要保留的行
        keep_mask = np.zeros(len(times), dtype=bool)
        
        if len(times) > 0:
            last_kept_time = times[0]
            keep_mask[0] = True # 保留第一条
            
            # 使用 range 循环 numpy 数组
            for i in range(1, len(times)):
                current_time = times[i]
                if current_time - last_kept_time >= interval_ns:
                    keep_mask[i] = True
                    last_kept_time = current_time

        # 4. 使用 mask 一次性筛选 DataFrame
        resample_groups[bird_id] = df[keep_mask].reset_index(drop=True)

    return resample_groups

def clean_and_resample(groups:dict, interval_hours=2):
    resample_groups = {}
    
    # 预先计算间隔的纳秒数 (Pandas/Numpy 时间戳底层通常是 ns)
    # 注意：根据你的 pandas 版本，timedelta 可能需要转为 total_seconds 或 np.timedelta64
    interval_ns = interval_hours * 3600 * 1_000_000_000 

    for bird_id, df in groups.items():
        # 1. 数据清洗 (保持原样)
        df = df.dropna(subset=["datetime", "location-long", "location-lat"])
        df = df.sort_values("datetime").reset_index(drop=True)
        
        if len(df) == 0:
            resample_groups[bird_id] = df
            continue

        # 2. 获取 datetime 列的底层 numpy 数组 (这是提速的关键)
        # 转换为 int64 (纳秒) 方便比较
        times = df["datetime"].values.astype(np.int64)
        
        # 3. 在 Numpy 数组上通过布尔索引标记要保留的行
        keep_mask = np.zeros(len(times), dtype=bool)
        
        if len(times) > 0:
            last_kept_time = times[0]
            keep_mask[0] = True # 保留第一条
            
            # 使用 range 循环 numpy 数组
            for i in range(1, len(times)):
                current_time = times[i]
                if current_time - last_kept_time >= interval_ns:
                    keep_mask[i] = True
                    last_kept_time = current_time

        # 4. 使用 mask 一次性筛选 DataFrame
        resample_groups[bird_id] = df[keep_mask].reset_index(drop=True)

    return resample_groups