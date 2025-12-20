from datetime import timedelta

import pandas as pd


def clean(df):
    """
    清洗单个 DataFrame：
    1. 删除缺失行
    2. 按时间排序
    3. 设置 datetime 为索引
    """
    df = df.dropna(subset=["datetime", "location-long", "location-lat"])
    df = df.sort_values("datetime").reset_index(drop=True)
    df = df.set_index("datetime")
    return df


def resample(df, freq_hours=2):
    """
    对清洗后的 DataFrame 进行重采样：
    - 构造重采样时间点
    - 为每个时间点找到最近的原始点（不插值）
    - 若最近点距离超过 freq/2，则跳过
    """
    orig_times = df.index

    # 构造重采样时间点
    start_t = orig_times.min().ceil(freq=f"{freq_hours}H")
    end_t   = orig_times.max().floor(freq=f"{freq_hours}H")
    resample_times = pd.date_range(start=start_t, end=end_t, freq=f"{freq_hours}H")

    half_window = timedelta(hours=freq_hours) / 2
    rows = []

    for t in resample_times:
        nearest_idx = orig_times.get_indexer([t], method='nearest')[0]
        nearest_time = orig_times[nearest_idx]

        if abs(nearest_time - t) <= half_window:
            row = df.loc[nearest_time]
            rows.append({
                "datetime": t,
                "location-long": row["location-long"],
                "location-lat": row["location-lat"]
            })

    return pd.DataFrame(rows).reset_index(drop=True)


def clean_and_resample(groups, freq_hours=2):
    """
    对多个 bird_id 的 DataFrame 执行清洗和重采样
    """
    resampled_groups = {}
    for bird_id, df in groups.items():
        df_clean = clean(df)
        df_resampled = resample(df_clean, freq_hours=freq_hours)
        resampled_groups[bird_id] = df_resampled
    return resampled_groups
