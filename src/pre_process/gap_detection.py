"""Gap detection and trajectory segmentation utilities.

This module handles:
- Detection of trajectory gaps (time intervals > threshold)
- Insertion of gap tokens
- Splitting trajectories into continuous segments
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import polars as pl

# Default gap threshold (hours)
DEFAULT_GAP_THRESHOLD_HOURS = 6.0


@dataclass
class GapInfo:
    """Information about a detected gap in a trajectory."""

    bird_id: str
    gap_start_time: datetime
    gap_end_time: datetime
    gap_hours: float
    gap_token: str
    row_index: int


def get_gap_token_for_duration(hours: float) -> str:
    """Get the appropriate gap token for a given duration.

    Gap buckets:
    - GAP_6H:  6 < Δt ≤ 12
    - GAP_12H: 12 < Δt ≤ 24
    - GAP_24H: 24 < Δt ≤ 48
    - GAP_48H: 48 < Δt ≤ 96
    - GAP_96H: Δt > 96
    """
    if hours <= 6:
        return ""  # Not a gap
    elif hours <= 12:
        return "GAP_6H"
    elif hours <= 24:
        return "GAP_12H"
    elif hours <= 48:
        return "GAP_24H"
    elif hours <= 96:
        return "GAP_48H"
    else:
        return "GAP_96H"


def detect_gaps(
    df: pl.DataFrame,
    gap_threshold_hours: float = DEFAULT_GAP_THRESHOLD_HOURS,
) -> list[GapInfo]:
    """Detect all gaps in trajectory data.

    A gap is defined as a time interval between consecutive points
    that exceeds the threshold.

    Args:
        df: DataFrame with 'individual-local-identifier', 'datetime',
            and optionally 'delta_hours' columns
        gap_threshold_hours: Minimum hours to consider as a gap

    Returns:
        List of GapInfo objects for all detected gaps
    """
    gaps: list[GapInfo] = []

    if df.is_empty():
        return gaps

    # Ensure sorted by bird and time
    sorted_df = df.sort(["individual-local-identifier", "datetime"])

    # Compute delta_hours if not present
    if "delta_hours" not in sorted_df.columns:
        timestamp_ms = pl.col("datetime").dt.epoch("ms")
        delta_hours = (
            (timestamp_ms - timestamp_ms.shift(1).over("individual-local-identifier"))
            / 1000
            / 3600
        ).fill_null(0.0)
        sorted_df = sorted_df.with_columns(delta_hours.alias("delta_hours"))

    # Iterate through data to find gaps
    rows = sorted_df.to_dicts()
    prev_time: dict[str, datetime] = {}

    for idx, row in enumerate(rows):
        bird_id = str(row["individual-local-identifier"])
        current_time = row["datetime"]
        delta_hours = row.get("delta_hours", 0.0) or 0.0

        if delta_hours > gap_threshold_hours and bird_id in prev_time:
            gap_token = get_gap_token_for_duration(delta_hours)
            gaps.append(
                GapInfo(
                    bird_id=bird_id,
                    gap_start_time=prev_time[bird_id],
                    gap_end_time=current_time,
                    gap_hours=delta_hours,
                    gap_token=gap_token,
                    row_index=idx,
                )
            )

        prev_time[bird_id] = current_time

    return gaps


def add_gap_markers(
    df: pl.DataFrame,
    gap_threshold_hours: float = DEFAULT_GAP_THRESHOLD_HOURS,
) -> pl.DataFrame:
    """Add gap marker columns to the DataFrame.

    Adds columns:
    - is_gap: Boolean indicating if this row follows a gap
    - gap_token: The gap token to insert (empty string if no gap)
    - segment_id: Integer ID for each continuous segment

    Args:
        df: DataFrame with trajectory data
        gap_threshold_hours: Gap threshold in hours

    Returns:
        DataFrame with gap marker columns added
    """
    if df.is_empty():
        return df.with_columns(
            [
                pl.lit(False).alias("is_gap"),
                pl.lit("").alias("gap_token"),
                pl.lit(0).alias("segment_id"),
            ]
        )

    sorted_df = df.sort(["individual-local-identifier", "datetime"])

    # Compute delta_hours if not present
    if "delta_hours" not in sorted_df.columns:
        timestamp_ms = pl.col("datetime").dt.epoch("ms")
        delta_hours = (
            (timestamp_ms - timestamp_ms.shift(1).over("individual-local-identifier"))
            / 1000
            / 3600
        ).fill_null(0.0)
        sorted_df = sorted_df.with_columns(delta_hours.alias("delta_hours"))

    # Mark gaps
    is_gap = pl.col("delta_hours") > gap_threshold_hours

    # Compute gap tokens
    def _get_gap_token(dh: float | None) -> str:
        if dh is None:
            return ""
        return get_gap_token_for_duration(dh)

    gap_token_expr = pl.col("delta_hours").map_elements(
        _get_gap_token, return_dtype=pl.Utf8
    )

    # Compute segment IDs (cumulative sum of gaps within each bird)
    # First row of each bird starts a new segment
    is_first_of_bird = (
        pl.col("individual-local-identifier")
        != pl.col("individual-local-identifier").shift(1)
    ).fill_null(True)

    # Segment boundary = first of bird OR gap
    is_segment_start = is_first_of_bird | is_gap
    segment_id = is_segment_start.cum_sum().over("individual-local-identifier") - 1

    result = sorted_df.with_columns(
        [
            is_gap.alias("is_gap"),
            pl.when(is_gap)
            .then(gap_token_expr)
            .otherwise(pl.lit(""))
            .alias("gap_token"),
            segment_id.alias("segment_id"),
        ]
    )

    return result


def split_into_segments(
    df: pl.DataFrame,
    gap_threshold_hours: float = DEFAULT_GAP_THRESHOLD_HOURS,
) -> dict[tuple[str, int], pl.DataFrame]:
    """Split trajectory data into continuous segments.

    Each segment is a continuous portion of trajectory without gaps.

    Args:
        df: DataFrame with trajectory data
        gap_threshold_hours: Gap threshold in hours

    Returns:
        Dict mapping (bird_id, segment_id) to segment DataFrame
    """
    # Add gap markers if not present
    if "segment_id" not in df.columns:
        df = add_gap_markers(df, gap_threshold_hours)

    segments: dict[tuple[str, int], pl.DataFrame] = {}

    # Partition by bird and segment
    for (bird_id, seg_id), group in df.group_by(
        ["individual-local-identifier", "segment_id"],
        maintain_order=True,
    ):
        segments[(str(bird_id), int(seg_id))] = group

    return segments


def get_segment_statistics(
    df: pl.DataFrame,
    gap_threshold_hours: float = DEFAULT_GAP_THRESHOLD_HOURS,
) -> pl.DataFrame:
    """Compute statistics about trajectory segments.

    Returns DataFrame with columns:
    - bird_id: Bird identifier
    - segment_id: Segment number
    - num_points: Number of points in segment
    - duration_hours: Duration of segment in hours
    - start_time: First timestamp
    - end_time: Last timestamp
    """
    if "segment_id" not in df.columns:
        df = add_gap_markers(df, gap_threshold_hours)

    stats = (
        df.group_by(["individual-local-identifier", "segment_id"])
        .agg(
            [
                pl.len().alias("num_points"),
                pl.col("datetime").min().alias("start_time"),
                pl.col("datetime").max().alias("end_time"),
            ]
        )
        .with_columns(
            [
                ((pl.col("end_time") - pl.col("start_time")).dt.total_hours()).alias(
                    "duration_hours"
                )
            ]
        )
        .rename({"individual-local-identifier": "bird_id"})
        .sort(["bird_id", "segment_id"])
    )

    return stats


# ============================================================================
# Exports
# ============================================================================

__all__ = [
    "GapInfo",
    "get_gap_token_for_duration",
    "detect_gaps",
    "add_gap_markers",
    "split_into_segments",
    "get_segment_statistics",
    "DEFAULT_GAP_THRESHOLD_HOURS",
]
