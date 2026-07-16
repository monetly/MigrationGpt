"""Generate artificial gaps in trajectories for imputation tests."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl


@dataclass
class GapConfig:
    """Configuration for gap generation."""

    gap_days: int = 7
    num_gaps_per_bird: int = 3
    min_context_before: int = 7  # days
    min_context_after: int = 7  # days
    seed: int = 42


def generate_trajectory_gaps(
    df: pl.DataFrame,
    config: GapConfig | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Generate artificial gaps in trajectories for imputation evaluation.

    Creates test samples by:
    1. Selecting random segments from each bird's trajectory
    2. Removing consecutive points for gap_days duration
    3. Keeping surrounding context for model input

    Args:
        df: Input trajectory DataFrame with columns: bird_id, timestamp, lat, lon
        config: Gap generation configuration

    Returns:
        Tuple of:
            - gap_metadata: DataFrame with gap information
              (bird_id, gap_id, start/end timestamps)
            - test_data: DataFrame with gaps removed for testing
    """
    if config is None:
        config = GapConfig()

    np.random.seed(config.seed)

    # Ensure sorted
    df = df.sort(["bird_id", "timestamp"])

    gap_records = []
    bird_gaps = {}  # Store which rows to remove per bird

    for bird_id, bird_df in df.group_by("bird_id"):
        bird_id = bird_id[0]
        bird_df = bird_df.sort("timestamp")
        rows = bird_df.to_dicts()

        n_points = len(rows)

        # Calculate minimum safe range for gap insertion
        min_context_points_before = (
            config.min_context_before * 12
        )  # ~12 points per day at 2h interval
        min_context_points_after = config.min_context_after * 12
        gap_points = config.gap_days * 12

        min_total_points = (
            min_context_points_before + gap_points + min_context_points_after
        )

        if n_points < min_total_points:
            print(
                f"Skipping {bird_id}: insufficient points "
                f"({n_points} < {min_total_points})"
            )
            continue

        # Valid range for gap start
        valid_start_min = min_context_points_before
        valid_start_max = n_points - gap_points - min_context_points_after

        if valid_start_max <= valid_start_min:
            print(f"Skipping {bird_id}: no valid gap range")
            continue

        # Generate multiple gaps for this bird
        bird_gap_indices = []

        for gap_idx in range(config.num_gaps_per_bird):
            # Random gap start
            gap_start_idx = np.random.randint(valid_start_min, valid_start_max)
            gap_end_idx = min(
                gap_start_idx + gap_points, n_points - min_context_points_after
            )

            # Check overlap with existing gaps
            overlaps = False
            for existing_start, existing_end in bird_gap_indices:
                if not (gap_end_idx <= existing_start or gap_start_idx >= existing_end):
                    overlaps = True
                    break

            if overlaps:
                # Try to find non-overlapping position
                max_attempts = 50
                for _ in range(max_attempts):
                    gap_start_idx = np.random.randint(valid_start_min, valid_start_max)
                    gap_end_idx = min(
                        gap_start_idx + gap_points, n_points - min_context_points_after
                    )

                    overlaps = False
                    for existing_start, existing_end in bird_gap_indices:
                        if not (
                            gap_end_idx <= existing_start
                            or gap_start_idx >= existing_end
                        ):
                            overlaps = True
                            break

                    if not overlaps:
                        break

                if overlaps:
                    print(
                        f"Could not find non-overlapping gap for {bird_id}, "
                        f"gap {gap_idx}"
                    )
                    continue

            bird_gap_indices.append((gap_start_idx, gap_end_idx))

            # Store gap metadata
            gap_records.append(
                {
                    "bird_id": bird_id,
                    "gap_id": f"{bird_id}_gap{gap_idx}",
                    "gap_start_idx": gap_start_idx,
                    "gap_end_idx": gap_end_idx,
                    "gap_start_time": rows[gap_start_idx]["timestamp"],
                    "gap_end_time": rows[gap_end_idx - 1]["timestamp"],
                    "context_before_start_idx": gap_start_idx
                    - min_context_points_before,
                    "context_after_end_idx": gap_end_idx + min_context_points_after,
                    "n_removed_points": gap_end_idx - gap_start_idx,
                }
            )

        # Store gap indices for this bird
        if bird_gap_indices:
            bird_gaps[bird_id] = bird_gap_indices

    # Create gap metadata DataFrame
    gap_metadata = pl.DataFrame(gap_records)

    print(f"\nGenerated {len(gap_records)} gaps across {len(bird_gaps)} birds")
    print(
        f"Average removed points per gap: {gap_metadata['n_removed_points'].mean():.1f}"
    )

    # Create test data with gaps removed
    # We'll add a column marking removed rows
    df = df.with_columns([pl.lit(False).alias("is_gap")])

    # Mark gap rows
    for bird_id, gap_indices_list in bird_gaps.items():
        bird_mask = pl.col("bird_id") == bird_id

        for gap_start_idx, gap_end_idx in gap_indices_list:
            # Get timestamps for this gap
            bird_df_sorted = df.filter(bird_mask).sort("timestamp")
            bird_rows = bird_df_sorted.to_dicts()

            if gap_end_idx <= len(bird_rows):
                gap_start_time = bird_rows[gap_start_idx]["timestamp"]
                gap_end_time = bird_rows[gap_end_idx - 1]["timestamp"]

                # Mark rows in this gap
                gap_row_mask = (
                    bird_mask
                    & (pl.col("timestamp") >= gap_start_time)
                    & (pl.col("timestamp") <= gap_end_time)
                )

                df = df.with_columns(
                    [
                        pl.when(gap_row_mask)
                        .then(True)
                        .otherwise(pl.col("is_gap"))
                        .alias("is_gap")
                    ]
                )

    return gap_metadata, df


def save_gap_data(
    gap_metadata: pl.DataFrame,
    df_with_gaps: pl.DataFrame,
    output_dir: str | Path,
):
    """Save gap data for imputation experiments.

    Args:
        gap_metadata: Gap information DataFrame
        df_with_gaps: Trajectory data with gap markers
        output_dir: Output directory
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save gap metadata
    gap_metadata.write_csv(output_dir / "gap_metadata.csv")
    gap_metadata.write_parquet(output_dir / "gap_metadata.parquet")

    # Save trajectory data with gaps marked
    df_with_gaps.write_csv(output_dir / "trajectories_with_gaps.csv")
    df_with_gaps.write_parquet(output_dir / "trajectories_with_gaps.parquet")

    # Also save ground truth (gap points only) for evaluation
    ground_truth = df_with_gaps.filter(pl.col("is_gap"))
    ground_truth.write_csv(output_dir / "ground_truth_gaps.csv")
    ground_truth.write_parquet(output_dir / "ground_truth_gaps.parquet")

    # Save data without gaps (for model input)
    df_no_gaps = df_with_gaps.filter(~pl.col("is_gap")).drop("is_gap")
    df_no_gaps.write_csv(output_dir / "trajectories_no_gaps.csv")
    df_no_gaps.write_parquet(output_dir / "trajectories_no_gaps.parquet")

    print(f"\nSaved gap data to {output_dir}:")
    print(f"  - gap_metadata.csv: {len(gap_metadata)} gaps")
    print(f"  - ground_truth_gaps.csv: {len(ground_truth)} removed points")
    print(f"  - trajectories_no_gaps.csv: {len(df_no_gaps)} remaining points")
