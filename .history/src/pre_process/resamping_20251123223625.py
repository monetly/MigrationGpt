import pandas as pd
from datetime import timedelta

# def clean_and_resample(groups, freq_hours=2):
#     resampled_groups = {}

#     for bird_id, df in groups.items():
#         # 1. 删除任何缺失行
#         df = df.dropna(subset=["datetime", "location-long", "location-lat"])

#         # 2. 时间排序
#         df = df.sort_values("datetime").reset_index(drop=True)

#         # 3. 设为 index 用于重采样
#         df = df.set_index("datetime")

#         # 4. 原始数据的时间序列
#         orig_times = df.index

#         # 5. 构造重采样时间点
#         start_t = orig_times.min().ceil(freq=f"{freq_hours}H")
#         end_t   = orig_times.max().floor(freq=f"{freq_hours}H")
#         resample_times = pd.date_range(start=start_t, end=end_t, freq=f"{freq_hours}H")

#         # 6. 为每个重采样时刻找“最近的原始点”（不插值）
#         #    若最近点距离超过 freq/2 → 跳过
#         half_window = timedelta(hours=freq_hours) / 2
#         rows = []

#         for t in resample_times:
#             # 找到最接近 t 的原始时间点
#             nearest_idx = orig_times.get_indexer([t], method='nearest')[0]
#             nearest_time = orig_times[nearest_idx]

#             if abs(nearest_time - t) <= half_window:
#                 row = df.loc[nearest_time]
#                 rows.append({
#                     "datetime": t,
#                     "location-long": row["location-long"],
#                     "location-lat": row["location-lat"]
#                 })
#             # 否则跳过（不输出该时间点）

#         # 输出为新 df
#         new_df = pd.DataFrame(rows)

#         resampled_groups[bird_id] = new_df.reset_index(drop=True)

#     return resampled_groups
import pandas as pd
from datetime import timedelta

def clean_and_resample(groups, freq_hours=2):
    resampled_groups = {}

    for bird_id, df in groups.items():
        # 1. 删除任何缺失行
        df = df.dropna(subset=["datetime", "location-long", "location-lat"])

        # 2. 时间排序
        df = df.sort_values("datetime").reset_index(drop=True)

        # 3. 设为 index
        df = df.set_index("datetime")

        # 4. 修复重复 index —— 保留最后一条记录
        if not df.index.is_unique:
            df = df[~df.index.duplicated(keep='last')]

        orig_times = df.index

        # 如果只有一个点，无法重采样
        if len(orig_times) <= 1:
            resampled_groups[bird_id] = df.reset_index()
            continue

        # 5. 重采样目标时间点
        start_t = orig_times.min().ceil(freq=f"{freq_hours}H")
        end_t   = orig_times.max().floor(freq=f"{freq_hours}H")

        resample_times = pd.date_range(start=start_t, end=end_t, freq=f"{freq_hours}H")

        half_window = timedelta(hours=freq_hours) / 2
        rows = []

        for t in resample_times:
            # nearest 查询现在不会报错
            nearest_idx = orig_times.get_indexer([t], method='nearest')[0]
            nearest_time = orig_times[nearest_idx]

            if abs(nearest_time - t) <= half_window:
                row = df.loc[nearest_time]
                rows.append({
                    "datetime": t,
                    "location-long": row["location-long"],
                    "location-lat": row["location-lat"]
                })

        new_df = pd.DataFrame(rows)
        resampled_groups[bird_id] = new_df.reset_index(drop=True)

    return resampled_groups
