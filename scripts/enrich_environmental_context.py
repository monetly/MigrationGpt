#!/usr/bin/env python3
"""Attach next-step S1/week environmental climatology to encoded trajectories."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import polars as pl

FEATURE_COLUMNS = (
    "env_temperature_c",
    "env_wind_east_ms",
    "env_wind_north_ms",
    "env_log_precipitation_mm_day",
)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--climatology-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--bird-column", default="individual-local-identifier")
    parser.add_argument("--timestamp-column", default="datetime")
    parser.add_argument("--coarse-column", default="spatial_coarse_id")
    args = parser.parse_args()

    data_path = Path(args.data_path)
    climatology_path = Path(args.climatology_path)
    frame = pl.read_parquet(data_path).sort([args.bird_column, args.timestamp_column])
    climate = pl.read_parquet(climatology_path)
    required = {"iso_week", "spatial_coarse_id", *FEATURE_COLUMNS}
    missing = required.difference(climate.columns)
    if missing:
        raise ValueError(f"climatology is missing columns: {sorted(missing)}")

    working = frame.with_row_index("__environment_row").with_columns(
        pl.col(args.timestamp_column)
        .shift(-1)
        .over(args.bird_column)
        .alias("__next_timestamp")
    )
    working = working.with_columns(
        pl.when(pl.col("__next_timestamp").is_null())
        .then(pl.col(args.timestamp_column) + timedelta(days=7))
        .otherwise(pl.col("__next_timestamp"))
        .dt.week()
        .clip(upper_bound=52)
        .alias("__environment_target_week")
    )
    lookup = climate.select(
        pl.col("spatial_coarse_id").alias(args.coarse_column),
        pl.col("iso_week").alias("__environment_target_week"),
        *FEATURE_COLUMNS,
    )
    enriched = (
        working.join(
            lookup,
            on=[args.coarse_column, "__environment_target_week"],
            how="left",
            validate="m:1",
        )
        .sort("__environment_row")
        .drop("__environment_row", "__next_timestamp", "__environment_target_week")
    )
    nulls = {name: enriched[name].null_count() for name in FEATURE_COLUMNS}
    if any(nulls.values()):
        raise RuntimeError(f"environment join left null values: {nulls}")
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.write_parquet(output_path)
    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "context_semantics": (
            "At token t, features are the historical climatology for the target "
            "ISO week at the current S1 source cell. No target coordinate, test "
            "label, or realized future weather is used."
        ),
        "feature_columns": list(FEATURE_COLUMNS),
        "rows": enriched.height,
        "birds": enriched[args.bird_column].n_unique(),
        "null_counts": nulls,
        "inputs": [_record(data_path), _record(climatology_path)],
        "artifact": _record(output_path),
        "arguments": vars(args),
    }
    output_path.with_suffix(output_path.suffix + ".provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved {enriched.height:,} environment-enriched rows to {output_path}")


if __name__ == "__main__":
    main()
