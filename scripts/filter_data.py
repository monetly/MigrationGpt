#!/usr/bin/env python3
"""Filter trajectory data to keep only birds with recording duration > 5000 hours.

Uses streaming approach to avoid loading all data into memory at once.
Two-pass processing:
1. First pass: Calculate duration per bird (only load datetime and bird_id columns)
2. Second pass: Stream filter and write data for valid birds
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


def get_csv_files(data_dir: str | Path) -> list[Path]:
    """Get all CSV files from a directory."""
    data_path = Path(data_dir)
    csv_files = list(data_path.glob("*.csv"))

    if not csv_files:
        csv_files = list(data_path.rglob("*.csv"))

    if not csv_files:
        raise FileNotFoundError(f"No CSV files found in {data_dir}")

    return sorted(csv_files)


def calculate_bird_durations(csv_files: list[Path]) -> pl.DataFrame:
    """Calculate recording duration for each bird using lazy scanning.
    
    Only loads the datetime and bird_id columns to minimize memory usage.
    """
    duration_frames: list[pl.DataFrame] = []

    for csv_file in csv_files:
        print(f"  Scanning: {csv_file.name}")

        # Only read the columns we need for duration calculation
        df = pl.read_csv(
            csv_file,
            columns=["individual-local-identifier", "timestamp"],
            infer_schema_length=100000,
            ignore_errors=True,
        )

        # Parse timestamp to datetime
        if "timestamp" in df.columns:
            df = df.with_columns(
                pl.col("timestamp").str.strptime(pl.Datetime, strict=False).alias("datetime")
            ).drop("timestamp")

        # Calculate min/max datetime per bird in this file
        file_durations = (
            df.group_by("individual-local-identifier")
            .agg([
                pl.col("datetime").min().alias("min_datetime"),
                pl.col("datetime").max().alias("max_datetime"),
                pl.len().alias("record_count"),
            ])
        )

        duration_frames.append(file_durations)

        # Free memory
        del df

    # Combine and aggregate across all files
    combined = pl.concat(duration_frames, how="vertical")

    # Get global min/max per bird
    durations = (
        combined.group_by("individual-local-identifier")
        .agg([
            pl.col("min_datetime").min().alias("first_record"),
            pl.col("max_datetime").max().alias("last_record"),
            pl.col("record_count").sum().alias("record_count"),
        ])
        .with_columns(
            (
                (pl.col("last_record") - pl.col("first_record")).dt.total_hours()
            ).alias("duration_hours")
        )
        .sort("duration_hours", descending=True)
    )

    return durations


def stream_filter_and_write(
    csv_files: list[Path],
    valid_birds: list[str],
    output_path: Path,
) -> int:
    """Stream process each CSV file and write filtered data.
    
    Processes one file at a time to minimize memory usage.
    """
    total_records = 0
    first_file = True

    for csv_file in csv_files:
        print(f"  Processing: {csv_file.name}")

        # Read file
        df = pl.read_csv(
            csv_file,
            infer_schema_length=100000,
            ignore_errors=True,
        )

        # Ensure datetime column
        if df.schema.get("datetime") == pl.Utf8:
            df = df.with_columns(
                pl.col("datetime").str.strptime(pl.Datetime, strict=False)
            )
        elif "timestamp" in df.columns and "datetime" not in df.columns:
            df = df.with_columns(
                pl.col("timestamp").str.strptime(pl.Datetime, strict=False).alias("datetime")
            )

        # Filter to valid birds
        filtered = df.filter(
            pl.col("individual-local-identifier").is_in(valid_birds)
        )

        if not filtered.is_empty():
            total_records += filtered.height

            if first_file:
                # Write with schema for first file
                filtered.write_parquet(output_path)
                first_file = False
            else:
                # Append to existing file
                # Read existing, concat, and rewrite (Parquet doesn't support append)
                existing = pl.read_parquet(output_path)
                combined = pl.concat([existing, filtered], how="vertical")
                combined.write_parquet(output_path)
                del existing, combined

        # Free memory
        del df, filtered

    return total_records


def stream_filter_to_parquet(
    csv_files: list[Path],
    valid_birds: list[str],
    output_path: Path,
) -> int:
    """Stream process and write filtered data to a single Parquet file.
    
    Uses PyArrow ParquetWriter for incremental writes to avoid memory issues.
    """
    import pyarrow.parquet as pq

    total_records = 0
    writer = None
    output_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        for csv_file in csv_files:
            print(f"  Processing: {csv_file.name}")

            # Read file
            df = pl.read_csv(
                csv_file,
                infer_schema_length=100000,
                ignore_errors=True,
            )

            # Ensure datetime column
            if df.schema.get("datetime") == pl.Utf8:
                df = df.with_columns(
                    pl.col("datetime").str.strptime(pl.Datetime, strict=False)
                )
            elif "timestamp" in df.columns and "datetime" not in df.columns:
                df = df.with_columns(
                    pl.col("timestamp").str.strptime(pl.Datetime, strict=False).alias("datetime")
                )

            # Filter to valid birds
            filtered = df.filter(
                pl.col("individual-local-identifier").is_in(valid_birds)
            )

            if not filtered.is_empty():
                total_records += filtered.height

                # Convert to Arrow table
                arrow_table = filtered.to_arrow()

                if writer is None:
                    # Create writer with schema from first batch
                    writer = pq.ParquetWriter(str(output_path), arrow_table.schema)

                # Write this batch
                writer.write_table(arrow_table)
                print(f"    Wrote {filtered.height:,} records")

                del arrow_table

            # Free memory
            del df, filtered

    finally:
        if writer is not None:
            writer.close()

    return total_records


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Filter trajectory data by recording duration (memory-efficient streaming)."
    )
    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Input directory containing CSV files.",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output directory for filtered data.",
    )
    parser.add_argument(
        "--min-hours",
        type=float,
        default=5000.0,
        help="Minimum recording duration in hours (default: 5000).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show statistics without saving.",
    )
    parser.add_argument(
        "--show-durations",
        action="store_true",
        help="Show duration statistics for all birds.",
    )
    args = parser.parse_args()

    # Get CSV files
    print(f"Loading data from: {args.input}")
    csv_files = get_csv_files(args.input)
    print(f"Found {len(csv_files)} CSV files")

    # First pass: calculate durations (memory efficient)
    print("\nPass 1: Calculating bird durations...")
    durations = calculate_bird_durations(csv_files)

    if args.show_durations:
        print("\n=== Bird Recording Durations ===")
        print(durations)

    # Get valid birds
    valid_birds = durations.filter(
        pl.col("duration_hours") > args.min_hours
    )["individual-local-identifier"].to_list()

    total_birds = durations.height
    total_records = durations["record_count"].sum()
    valid_records = durations.filter(
        pl.col("duration_hours") > args.min_hours
    )["record_count"].sum()

    print("\nFiltering summary:")
    print(f"  Total birds: {total_birds}")
    print(f"  Birds with duration > {args.min_hours}h: {len(valid_birds)}")
    print(f"  Total records: {total_records:,}")
    print(f"  Records after filter: {valid_records:,}")

    if args.dry_run:
        print("\n[DRY RUN] No files saved.")
        return

    if not valid_birds:
        print(f"\nWARNING: No birds meet the threshold of {args.min_hours} hours!")
        return

    # Second pass: stream filter and write to single parquet file
    print("\nPass 2: Filtering and writing data...")
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "processed.parquet"
    records_written = stream_filter_to_parquet(csv_files, valid_birds, output_path)

    print(f"\nDone! Wrote {records_written:,} records to {output_path}")

    # Save duration statistics
    stats_path = output_dir / "bird_durations.csv"
    durations.write_csv(stats_path)
    print(f"Saved duration statistics to: {stats_path}")


if __name__ == "__main__":
    main()
