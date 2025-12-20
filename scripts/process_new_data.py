#!/usr/bin/env python3
"""Process new trajectory data files into training-ready format.

This script provides a single entry point for processing new data files
that have the same format as the data in data/ directory.

Supports both CSV and Parquet input files.
Uses the fast Polars-based resampling logic from src/pre_process/resamping_polars.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from src.models.encoding import (
    HybridEncodingConfig,
    TelemetryFeatureEngineer,
)
from src.models.tokenizer_utils import collect_h3_vocabulary, save_h3_vocabulary
from src.pre_process.resamping_polars import resample_dataframe


def load_data_file(file_path: str | Path) -> pl.DataFrame:
    """Load a single data file (CSV or Parquet) with proper datetime handling."""
    file_path = Path(file_path)

    if file_path.suffix == ".parquet":
        df = pl.read_parquet(file_path)
    else:
        df = pl.read_csv(
            file_path,
            infer_schema_length=100000,
            ignore_errors=True,
        )

    # Ensure datetime column exists
    if df.schema.get("datetime") == pl.Utf8:
        df = df.with_columns(
            pl.col("datetime").str.strptime(pl.Datetime, strict=False)
        )
    elif "timestamp" in df.columns and "datetime" not in df.columns:
        df = df.with_columns(
            pl.col("timestamp").str.strptime(pl.Datetime, strict=False).alias("datetime")
        )

    return df


def process_data_file(
    file_path: str | Path,
    interval_hours: int = 2,
    encoding_config: HybridEncodingConfig | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Load, resample, and engineer features for a single data file.
    
    Returns:
        tuple: (resampled_df, feature_df)
    """
    file_path = Path(file_path)
    print(f"Loading: {file_path.name}")

    # Load data
    raw_df = load_data_file(file_path)
    print(f"  Raw records: {raw_df.height:,}")

    # Resample using the fast Polars implementation
    resampled_df = resample_dataframe(raw_df, interval_hours=interval_hours)
    print(f"  After resampling ({interval_hours}h interval): {resampled_df.height:,}")

    # Feature engineering
    engineer = TelemetryFeatureEngineer(encoding_config or HybridEncodingConfig())
    feature_df = engineer.transform(resampled_df)
    print(f"  Features engineered: {feature_df.width} columns")

    return resampled_df, feature_df


def process_directory(
    input_dir: str | Path,
    interval_hours: int = 2,
    encoding_config: HybridEncodingConfig | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Process all data files in a directory.
    
    Supports both CSV and Parquet files. Skips non-data files.
    
    Returns:
        tuple: (combined_resampled_df, combined_feature_df)
    """
    input_path = Path(input_dir)

    # Find all data files (CSV and Parquet)
    data_files = list(input_path.glob("*.csv")) + list(input_path.glob("*.parquet"))

    if not data_files:
        data_files = list(input_path.rglob("*.csv")) + list(input_path.rglob("*.parquet"))

    # Filter out non-trajectory files (like bird_durations.csv)
    data_files = [
        f for f in data_files
        if not f.name.startswith("bird_durations")
        and "processed" not in f.name.lower()
    ]

    if not data_files:
        raise FileNotFoundError(f"No data files found in {input_dir}")

    print(f"Found {len(data_files)} data file(s)")

    resampled_frames: list[pl.DataFrame] = []
    feature_frames: list[pl.DataFrame] = []

    for data_file in data_files:
        try:
            resampled_df, feature_df = process_data_file(
                data_file,
                interval_hours=interval_hours,
                encoding_config=encoding_config,
            )

            # Add source file column
            resampled_df = resampled_df.with_columns(
                pl.lit(data_file.name).alias("source_file")
            )
            feature_df = feature_df.with_columns(
                pl.lit(data_file.name).alias("source_file")
            )

            resampled_frames.append(resampled_df)
            feature_frames.append(feature_df)
        except Exception as e:
            print(f"  WARNING: Skipping {data_file.name}: {e}")
            continue

    if not resampled_frames:
        raise ValueError("No valid data files could be processed")

    # Combine all frames
    combined_resampled = pl.concat(resampled_frames, how="vertical").sort(
        ["individual-local-identifier", "datetime"]
    )
    combined_features = pl.concat(feature_frames, how="vertical").sort(
        ["individual-local-identifier", "datetime"]
    )

    return combined_resampled, combined_features


def process_parquet_directly(
    parquet_path: str | Path,
    interval_hours: int = 2,
    encoding_config: HybridEncodingConfig | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Process a Parquet file directly (already filtered, just needs resampling).
    
    Returns:
        tuple: (resampled_df, feature_df)
    """
    parquet_path = Path(parquet_path)
    print(f"Loading Parquet: {parquet_path.name}")

    # Load data
    raw_df = pl.read_parquet(parquet_path)
    print(f"  Raw records: {raw_df.height:,}")
    print(f"  Birds: {raw_df['individual-local-identifier'].n_unique()}")

    # Ensure datetime column
    if "datetime" not in raw_df.columns and "timestamp" in raw_df.columns:
        raw_df = raw_df.with_columns(
            pl.col("timestamp").str.strptime(pl.Datetime, strict=False).alias("datetime")
        )

    # Resample using the fast Polars implementation
    resampled_df = resample_dataframe(raw_df, interval_hours=interval_hours)
    print(f"  After resampling ({interval_hours}h interval): {resampled_df.height:,}")

    # Feature engineering
    engineer = TelemetryFeatureEngineer(encoding_config or HybridEncodingConfig())
    feature_df = engineer.transform(resampled_df)
    print(f"  Features engineered: {feature_df.width} columns")

    return resampled_df, feature_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Process trajectory data files into training-ready format."
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Input file (CSV/Parquet) or directory containing data files.",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output directory for processed data.",
    )
    parser.add_argument(
        "--interval-hours",
        type=int,
        default=2,
        help="Resampling interval in hours (default: 2).",
    )
    parser.add_argument(
        "--h3-resolution",
        type=int,
        default=6,
        help="H3 grid resolution (default: 6).",
    )
    parser.add_argument(
        "--save-vocabulary",
        action="store_true",
        help="Save H3 vocabulary to output directory.",
    )
    parser.add_argument(
        "--format",
        choices=["parquet", "csv"],
        default="parquet",
        help="Output format (default: parquet).",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Configure encoding
    encoding_config = HybridEncodingConfig(h3_resolution=args.h3_resolution)

    # Process input
    print(f"Processing data from: {input_path}")
    print(f"Resampling interval: {args.interval_hours}h")
    print(f"H3 resolution: {args.h3_resolution}")
    print("-" * 50)

    if input_path.is_file():
        if input_path.suffix == ".parquet":
            resampled_df, feature_df = process_parquet_directly(
                input_path,
                interval_hours=args.interval_hours,
                encoding_config=encoding_config,
            )
        else:
            resampled_df, feature_df = process_data_file(
                input_path,
                interval_hours=args.interval_hours,
                encoding_config=encoding_config,
            )
    else:
        # Check if there's a processed.parquet in the directory
        processed_parquet = input_path / "processed.parquet"
        if processed_parquet.exists():
            resampled_df, feature_df = process_parquet_directly(
                processed_parquet,
                interval_hours=args.interval_hours,
                encoding_config=encoding_config,
            )
        else:
            resampled_df, feature_df = process_directory(
                input_path,
                interval_hours=args.interval_hours,
                encoding_config=encoding_config,
            )

    # Summary
    print("-" * 50)
    print(f"Total resampled records: {resampled_df.height:,}")
    print(f"Total birds: {resampled_df['individual-local-identifier'].n_unique()}")

    # Save outputs
    if args.format == "parquet":
        resampled_path = output_dir / "resampled.parquet"
        features_path = output_dir / "features.parquet"
        resampled_df.write_parquet(resampled_path)
        feature_df.write_parquet(features_path)
    else:
        resampled_path = output_dir / "resampled.csv"
        features_path = output_dir / "features.csv"
        resampled_df.write_csv(resampled_path)
        feature_df.write_csv(features_path)

    print(f"\nSaved resampled data to: {resampled_path}")
    print(f"Saved engineered features to: {features_path}")

    # Optionally save H3 vocabulary
    if args.save_vocabulary:
        vocab_tokens = collect_h3_vocabulary(feature_df)
        vocab_path = output_dir / "h3_vocabulary.json"
        save_h3_vocabulary(vocab_tokens, vocab_path)
        print(f"Saved H3 vocabulary ({len(vocab_tokens)} tokens) to: {vocab_path}")


if __name__ == "__main__":
    main()
