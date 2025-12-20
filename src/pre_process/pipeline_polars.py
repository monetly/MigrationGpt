"""Polars pipeline mirroring the provided pandas clean_and_resample logic."""

from __future__ import annotations

import polars as pl

from .resamping_polars import clean_and_resample


def load_source_dataset(csv_path: str) -> pl.DataFrame:
    """Load the CSV export and ensure a Polars datetime column is available."""
    df = pl.read_csv(csv_path)

    if df.schema.get("datetime") == pl.Utf8:
        df = df.with_columns(
            pl.col("datetime").str.strptime(pl.Datetime, strict=False)
        )
    elif "timestamp" in df.columns and "datetime" not in df.columns:
        df = df.with_columns(
            pl.col("timestamp")
            .str.strptime(pl.Datetime, strict=False)
            .alias("datetime")
        )

    return df


def resample_dataset(df: pl.DataFrame, interval_hours: int = 2) -> pl.DataFrame:
    """Group the dataset by bird id and apply the clean_and_resample logic."""
    if df.is_empty():
        return df

    groups = df.partition_by(
        "individual-local-identifier",
        as_dict=True,
        maintain_order=True,
    )

    resampled = clean_and_resample(groups, interval_hours=interval_hours)

    frames: list[pl.DataFrame] = []
    for bird_id, group_df in resampled.items():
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


def run_pipeline(csv_path: str, interval_hours: int = 2) -> pl.DataFrame:
    """Load the CSV file and return the cleaned, resampled Polars DataFrame."""
    df = load_source_dataset(csv_path)
    return resample_dataset(df, interval_hours=interval_hours)
