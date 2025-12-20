from datetime import timedelta

import pandas as pd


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
