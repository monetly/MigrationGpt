#!/usr/bin/env python3
"""Download NASA POWER daily weather at every deterministic S1 cell center."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch

from src.models.kronos_spatial import KronosSpatialTokenizer
from src.models.trajectory_rollout import unit_sphere_to_latlon

API_URL = "https://power.larc.nasa.gov/api/temporal/daily/point"
PARAMETERS = ("T2M", "WS10M", "WD10M", "PRECTOTCORR")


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


def _cell_centers(model: KronosSpatialTokenizer) -> list[tuple[int, float, float]]:
    if not model.config.hierarchical_grid_geography:
        raise ValueError("environment download requires hierarchical grid tokenizer")
    vocabulary = model.config.subtoken_vocabulary_size
    coarse = torch.arange(vocabulary, dtype=torch.long).unsqueeze(0)
    fine = torch.zeros_like(coarse)
    sphere = model._decode_hierarchical_grid(coarse, fine, coarse_only=True)
    latitude, longitude = unit_sphere_to_latlon(sphere[0])
    return [
        (index, float(latitude[index]), float(longitude[index]))
        for index in range(vocabulary)
    ]


def _request_url(latitude: float, longitude: float, start: str, end: str) -> str:
    query = urllib.parse.urlencode(
        {
            "parameters": ",".join(PARAMETERS),
            "community": "AG",
            "longitude": f"{longitude:.6f}",
            "latitude": f"{latitude:.6f}",
            "start": start,
            "end": end,
            "format": "JSON",
            "time-standard": "UTC",
        }
    )
    return f"{API_URL}?{query}"


def _download_one(
    coarse_id: int,
    latitude: float,
    longitude: float,
    start: str,
    end: str,
    cache_dir: Path,
    retries: int,
) -> Path:
    output = cache_dir / f"s1_{coarse_id:03d}.json"
    if output.exists():
        payload = json.loads(output.read_text(encoding="utf-8"))
        if payload.get("properties", {}).get("parameter"):
            return output
    url = _request_url(latitude, longitude, start, end)
    error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            request = urllib.request.Request(
                url,
                headers={"User-Agent": "MigrationGpt-research/1.0"},
            )
            with urllib.request.urlopen(request, timeout=180) as response:
                payload = json.load(response)
            if payload.get("messages"):
                raise RuntimeError(f"NASA POWER returned: {payload['messages']}")
            output.write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8",
            )
            return output
        except Exception as caught:  # noqa: BLE001 - retry external service errors
            error = caught
            time.sleep(min(30.0, 2.0**attempt))
    raise RuntimeError(f"failed NASA POWER request for S1={coarse_id}") from error


def _parse_daily(
    paths: list[Path],
    centers: dict[int, tuple[float, float]],
) -> tuple[pl.DataFrame, dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    headers: list[dict[str, Any]] = []
    fill_values: set[float] = set()
    for path in paths:
        coarse_id = int(path.stem.split("_")[-1])
        payload = json.loads(path.read_text(encoding="utf-8"))
        header = payload["header"]
        headers.append(header)
        fill_value = float(header.get("fill_value", -999.0))
        fill_values.add(fill_value)
        parameters = payload["properties"]["parameter"]
        dates = sorted(parameters[PARAMETERS[0]])
        latitude, longitude = centers[coarse_id]
        for key in dates:
            values = {name: float(parameters[name][key]) for name in PARAMETERS}
            if any(value == fill_value for value in values.values()):
                continue
            wind_radians = math.radians(values["WD10M"])
            rows.append(
                {
                    "spatial_coarse_id": coarse_id,
                    "cell_latitude": latitude,
                    "cell_longitude": longitude,
                    "date": date.fromisoformat(f"{key[:4]}-{key[4:6]}-{key[6:8]}"),
                    "temperature_c": values["T2M"],
                    "wind_speed_ms": values["WS10M"],
                    "wind_direction_from_degrees": values["WD10M"],
                    "wind_east_ms": -values["WS10M"] * math.sin(wind_radians),
                    "wind_north_ms": -values["WS10M"] * math.cos(wind_radians),
                    "precipitation_mm_day": max(0.0, values["PRECTOTCORR"]),
                }
            )
    metadata = {
        "headers": sorted(
            {json.dumps(header, sort_keys=True): header for header in headers}.values(),
            key=lambda item: json.dumps(item, sort_keys=True),
        ),
        "fill_values": sorted(fill_values),
    }
    return pl.DataFrame(rows).sort(["spatial_coarse_id", "date"]), metadata


def _climatology(daily: pl.DataFrame) -> pl.DataFrame:
    return (
        daily.with_columns(
            pl.col("date").dt.week().clip(upper_bound=52).alias("iso_week")
        )
        .group_by("spatial_coarse_id", "iso_week")
        .agg(
            pl.col("cell_latitude").first(),
            pl.col("cell_longitude").first(),
            pl.col("temperature_c").mean().alias("env_temperature_c"),
            pl.col("wind_east_ms").mean().alias("env_wind_east_ms"),
            pl.col("wind_north_ms").mean().alias("env_wind_north_ms"),
            pl.col("precipitation_mm_day")
            .mean()
            .log1p()
            .alias("env_log_precipitation_mm_day"),
            pl.len().alias("climatology_days"),
        )
        .sort(["iso_week", "spatial_coarse_id"])
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--start", default="20030101")
    parser.add_argument("--end", default="20121231")
    parser.add_argument("--cache-dir", required=True)
    parser.add_argument("--daily-output-path", required=True)
    parser.add_argument("--climatology-output-path", required=True)
    parser.add_argument("--provenance-path", required=True)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--retries", type=int, default=4)
    args = parser.parse_args()
    if len(args.start) != 8 or len(args.end) != 8 or args.start > args.end:
        raise ValueError("start/end must be ordered YYYYMMDD values")
    if args.workers <= 0 or args.retries < 0:
        raise ValueError("workers must be positive and retries nonnegative")

    model = KronosSpatialTokenizer.from_pretrained(args.tokenizer_dir)
    centers = _cell_centers(model)
    center_lookup = {coarse: (lat, lon) for coarse, lat, lon in centers}
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                _download_one,
                coarse,
                latitude,
                longitude,
                args.start,
                args.end,
                cache_dir,
                args.retries,
            ): coarse
            for coarse, latitude, longitude in centers
        }
        for completed, future in enumerate(as_completed(futures), start=1):
            paths.append(future.result())
            if completed % 16 == 0 or completed == len(futures):
                print(f"downloaded/cached {completed}/{len(futures)} S1 cells")

    daily, response_metadata = _parse_daily(sorted(paths), center_lookup)
    climatology = _climatology(daily)
    expected = model.config.subtoken_vocabulary_size * 52
    if climatology.height != expected:
        raise RuntimeError(
            f"climatology requires {expected} week/S1 rows, got {climatology.height}"
        )
    daily_path = Path(args.daily_output_path)
    climatology_path = Path(args.climatology_output_path)
    daily_path.parent.mkdir(parents=True, exist_ok=True)
    climatology_path.parent.mkdir(parents=True, exist_ok=True)
    daily.write_parquet(daily_path)
    climatology.write_parquet(climatology_path)

    tokenizer_dir = Path(args.tokenizer_dir)
    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "dataset": "NASA POWER Source Native Resolution Daily Data",
        "api_url": API_URL,
        "parameters": list(PARAMETERS),
        "time_standard": "UTC",
        "date_range": {"start": args.start, "end": args.end},
        "spatial_sampling": "one request at every deterministic S1 coarse-cell center",
        "citation": {
            "project": "NASA Langley Research Center POWER Project",
            "accessed": datetime.now(timezone.utc).date().isoformat(),
            "documentation": "https://power.larc.nasa.gov/docs/services/api/temporal/daily/",
            "referencing": "https://power.larc.nasa.gov/docs/referencing/",
        },
        "response_metadata": response_metadata,
        "daily_rows": daily.height,
        "climatology_rows": climatology.height,
        "raw_cache": {
            "directory": str(cache_dir.resolve()),
            "files": len(paths),
            "aggregate_sha256": hashlib.sha256(
                "".join(_sha256(path) for path in sorted(paths)).encode()
            ).hexdigest(),
        },
        "tokenizer": [
            _path_record(tokenizer_dir / model.config_name),
            _path_record(tokenizer_dir / model.weights_name),
        ],
        "artifacts": [_path_record(daily_path), _path_record(climatology_path)],
        "arguments": vars(args),
    }
    provenance_path = Path(args.provenance_path)
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Saved {daily.height:,} daily rows and {climatology.height:,} climatology rows"
    )


if __name__ == "__main__":
    main()
