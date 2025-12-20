import numpy as np
import polars as pl


def clean_and_resample(groups: dict, interval_hours: int = 2) -> dict:
    """Polars implementation of the provided pandas clean_and_resample logic."""
    resample_groups: dict = {}
    interval_ns = interval_hours * 3600 * 1_000_000_000

    for bird_id, df in groups.items():
        df_clean = df.drop_nulls(["datetime", "location-long", "location-lat"]).sort(
            "datetime"
        )

        if df_clean.height == 0:
            resample_groups[bird_id] = df_clean
            continue

        times = (
            df_clean["datetime"]
            .to_numpy()
            .astype("datetime64[ns]")
            .astype(np.int64)
        )

        keep_mask = np.zeros(len(times), dtype=bool)

        if len(times) > 0:
            last_kept_time = times[0]
            keep_mask[0] = True

            for i in range(1, len(times)):
                current_time = times[i]
                if current_time - last_kept_time >= interval_ns:
                    keep_mask[i] = True
                    last_kept_time = current_time

        mask_series = pl.Series("_keep_mask", keep_mask)
        df_filtered = (
            df_clean.with_columns(mask_series)
            .filter(pl.col("_keep_mask"))
            .drop("_keep_mask")
        )

        resample_groups[bird_id] = df_filtered

    return resample_groups


def resample_dataframe(df: pl.DataFrame, interval_hours: int = 2) -> pl.DataFrame:
    if df.is_empty():
        return df

    groups = df.partition_by(
        "individual-local-identifier",
        as_dict=True,
        maintain_order=True,
    )

    resampled_dict = clean_and_resample(groups, interval_hours=interval_hours)

    frames: list[pl.DataFrame] = []
    for bird_id, group_df in resampled_dict.items():
        if group_df is None or group_df.is_empty():
            continue
        if "individual-local-identifier" not in group_df.columns:
            group_df = group_df.with_columns(
                pl.lit(bird_id).alias("individual-local-identifier")
            )
        frames.append(group_df)

    if not frames:
        return pl.DataFrame(schema=df.schema)

    return pl.concat(frames, how="vertical").sort(
        ["individual-local-identifier", "datetime"]
    )
