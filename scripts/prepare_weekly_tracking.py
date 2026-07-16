#!/usr/bin/env python3
"""Select one real tracking observation per bird and ISO week."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path_record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _read(path: Path) -> pl.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path, try_parse_dates=True, infer_schema_length=10000)


def _week_midpoint(timestamp: datetime) -> datetime:
    calendar = timestamp.isocalendar()
    monday = datetime.combine(
        datetime.fromisocalendar(calendar.year, calendar.week, 1).date(),
        datetime.min.time(),
    )
    return monday + timedelta(days=3, hours=12)


def select_weekly_observations(
    frame: pl.DataFrame,
    *,
    bird_column: str = "individual-local-identifier",
    timestamp_column: str = "timestamp",
    latitude_column: str = "location-lat",
    longitude_column: str = "location-long",
) -> pl.DataFrame:
    """Keep the real observation nearest each ISO week's midpoint."""
    required = {
        bird_column,
        timestamp_column,
        latitude_column,
        longitude_column,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"tracking table is missing columns: {sorted(missing)}")
    working = frame.with_row_index("__weekly_row_id").with_columns(
        pl.col(latitude_column).cast(pl.Float64, strict=False),
        pl.col(longitude_column).cast(pl.Float64, strict=False),
    )
    if working.schema[timestamp_column] in (pl.String, pl.Utf8):
        working = working.with_columns(
            pl.col(timestamp_column).str.to_datetime(strict=False)
        )
    working = working.drop_nulls(sorted(required)).sort(
        [bird_column, timestamp_column, "__weekly_row_id"]
    )
    if working.is_empty():
        raise ValueError("tracking table has no valid coordinate observations")

    selected_ids: list[int] = []
    for bird in working.partition_by(bird_column, maintain_order=True):
        best_by_week: dict[tuple[int, int], tuple[float, datetime, int]] = {}
        for row in bird.select(timestamp_column, "__weekly_row_id").iter_rows(
            named=True
        ):
            timestamp = row[timestamp_column]
            calendar = timestamp.isocalendar()
            key = (calendar.year, calendar.week)
            candidate = (
                abs((timestamp - _week_midpoint(timestamp)).total_seconds()),
                timestamp,
                int(row["__weekly_row_id"]),
            )
            if key not in best_by_week or candidate < best_by_week[key]:
                best_by_week[key] = candidate
        selected_ids.extend(value[2] for _, value in sorted(best_by_week.items()))

    selected = working.filter(pl.col("__weekly_row_id").is_in(selected_ids)).sort(
        [bird_column, timestamp_column]
    )
    timestamps = selected[timestamp_column].to_list()
    iso_year = [value.isocalendar().year for value in timestamps]
    iso_week = [value.isocalendar().week for value in timestamps]
    return selected.drop("__weekly_row_id").with_columns(
        pl.Series("iso_year", iso_year, dtype=pl.Int32),
        pl.Series("iso_week", iso_week, dtype=pl.Int16),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--bird-column", default="individual-local-identifier")
    parser.add_argument("--timestamp-column", default="timestamp")
    parser.add_argument("--latitude-column", default="location-lat")
    parser.add_argument("--longitude-column", default="location-long")
    args = parser.parse_args()

    input_path = Path(args.input_path)
    source = _read(input_path)
    weekly = select_weekly_observations(
        source,
        bird_column=args.bird_column,
        timestamp_column=args.timestamp_column,
        latitude_column=args.latitude_column,
        longitude_column=args.longitude_column,
    )
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        weekly.write_csv(output_path)
    else:
        weekly.write_parquet(output_path)

    counts = weekly.group_by(args.bird_column).len()["len"]
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "method": "nearest real observation to Thursday 12:00 in each ISO week",
        "interpolation": False,
        "input_rows": source.height,
        "output_rows": weekly.height,
        "birds": weekly[args.bird_column].n_unique(),
        "weeks_per_bird": {
            "minimum": int(counts.min()),
            "median": float(counts.median()),
            "maximum": int(counts.max()),
        },
        "arguments": vars(args),
        "input": _path_record(input_path),
        "artifact": _path_record(output_path),
    }
    manifest_path = output_path.with_suffix(output_path.suffix + ".provenance.json")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Selected {weekly.height:,} real weekly observations across "
        f"{manifest['birds']} birds to {output_path}"
    )


if __name__ == "__main__":
    main()
