#!/usr/bin/env python3
"""Fit a leakage-safe two-level equal-area spatial tokenizer."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch

from src.models.kronos_spatial import (
    EARTH_RADIUS_KM,
    KronosSpatialTokenizer,
    KronosSpatialTokenizerConfig,
    latlon_to_unit_sphere,
)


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


def _read_frame(path: Path, max_rows: int | None) -> pl.DataFrame:
    if path.suffix.lower() == ".parquet":
        lazy = pl.scan_parquet(path)
        if max_rows is not None:
            lazy = lazy.limit(max_rows)
        return lazy.collect()
    frame = pl.read_csv(path, try_parse_dates=True)
    return frame if max_rows is None else frame.head(max_rows)


def _fit_bounds(
    latitude: torch.Tensor,
    longitude: torch.Tensor,
    padding_fraction: float,
) -> tuple[float, float, float, float]:
    latitude_coordinate = torch.sin(torch.deg2rad(latitude.double()))
    latitude_min = float(latitude_coordinate.min())
    latitude_max = float(latitude_coordinate.max())
    longitude_min = float(longitude.min())
    longitude_max = float(longitude.max())
    latitude_padding = (latitude_max - latitude_min) * padding_fraction
    longitude_padding = (longitude_max - longitude_min) * padding_fraction
    latitude_min = max(-1.0, latitude_min - latitude_padding)
    latitude_max = min(1.0, latitude_max + latitude_padding)
    longitude_min = max(-180.0, longitude_min - longitude_padding)
    longitude_max = min(180.0, longitude_max + longitude_padding)
    return (
        math.degrees(math.asin(latitude_min)),
        math.degrees(math.asin(latitude_max)),
        longitude_min,
        longitude_max,
    )


@torch.no_grad()
def _evaluate(
    frame: pl.DataFrame,
    model: KronosSpatialTokenizer,
    *,
    latitude_column: str,
    longitude_column: str,
) -> dict[str, Any]:
    latitude = torch.tensor(frame[latitude_column].to_numpy(), dtype=torch.float32)
    longitude = torch.tensor(frame[longitude_column].to_numpy(), dtype=torch.float32)
    sphere = latlon_to_unit_sphere(latitude, longitude)
    features = torch.zeros(latitude.shape[0], model.config.input_dim)
    features[:, :3] = sphere
    output = model(features.unsqueeze(0))
    fine_sphere = output.fine_reconstruction[0, :, :3]
    coarse_sphere = output.coarse_reconstruction[0, :, :3]
    fine_distance = (
        torch.acos((fine_sphere * sphere).sum(dim=-1).clamp(-1.0, 1.0))
        * EARTH_RADIUS_KM
    )
    coarse_distance = (
        torch.acos((coarse_sphere * sphere).sum(dim=-1).clamp(-1.0, 1.0))
        * EARTH_RADIUS_KM
    )
    joint = (
        output.coarse_ids[0] * model.config.subtoken_vocabulary_size
        + output.fine_ids[0]
    )
    _, counts = torch.unique(joint, return_counts=True)
    probabilities = counts.float() / counts.sum()
    entropy = float(-(probabilities * torch.log2(probabilities)).sum())
    clipped = (
        (latitude < model.config.grid_latitude_min)
        | (latitude > model.config.grid_latitude_max)
        | (longitude < model.config.grid_longitude_min)
        | (longitude > model.config.grid_longitude_max)
    )

    def distance_summary(values: torch.Tensor) -> dict[str, float]:
        return {
            "mean_km": float(values.mean()),
            "median_km": float(values.median()),
            "p90_km": float(torch.quantile(values, 0.9)),
            "p95_km": float(torch.quantile(values, 0.95)),
            "maximum_km": float(values.max()),
        }

    return {
        "observations": frame.height,
        "clipped_observations": int(clipped.sum()),
        "coarse_codes_used": int(torch.unique(output.coarse_ids).numel()),
        "fine_codes_used": int(torch.unique(output.fine_ids).numel()),
        "joint_codes_used": int(counts.numel()),
        "joint_entropy_bits": entropy,
        "effective_joint_states": 2.0**entropy,
        "coarse_reconstruction_error": distance_summary(coarse_distance),
        "fine_reconstruction_error": distance_summary(fine_distance),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--validation-bird-ids",
        nargs="+",
        required=True,
        help="Bird IDs excluded when fitting grid bounds.",
    )
    parser.add_argument("--bird-column", default="individual-local-identifier")
    parser.add_argument("--latitude-column", default="location-lat")
    parser.add_argument("--longitude-column", default="location-long")
    parser.add_argument("--padding-fraction", type=float, default=0.01)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()
    if args.padding_fraction < 0.0:
        raise ValueError("padding-fraction cannot be negative")

    data_path = Path(args.data_path)
    frame = _read_frame(data_path, args.max_rows)
    required = {args.bird_column, args.latitude_column, args.longitude_column}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Input is missing required columns: {sorted(missing)}")
    frame = frame.drop_nulls(sorted(required)).with_columns(
        pl.col(args.bird_column).cast(pl.String)
    )
    validation_ids = sorted(set(args.validation_bird_ids))
    validation = frame.filter(pl.col(args.bird_column).is_in(validation_ids))
    training = frame.filter(~pl.col(args.bird_column).is_in(validation_ids))
    if training.is_empty() or validation.is_empty():
        raise ValueError("training and validation partitions must both be non-empty")

    training_latitude = torch.tensor(
        training[args.latitude_column].to_numpy(), dtype=torch.float32
    )
    training_longitude = torch.tensor(
        training[args.longitude_column].to_numpy(), dtype=torch.float32
    )
    latitude_min, latitude_max, longitude_min, longitude_max = _fit_bounds(
        training_latitude,
        training_longitude,
        args.padding_fraction,
    )
    config = KronosSpatialTokenizerConfig(
        latent_bits=16,
        token_local_geography=True,
        hierarchical_grid_geography=True,
        coarse_geographic_fraction=0.2,
        grid_latitude_min=latitude_min,
        grid_latitude_max=latitude_max,
        grid_longitude_min=longitude_min,
        grid_longitude_max=longitude_max,
        grid_coarse_bins_per_axis=16,
        grid_fine_bins_per_axis=16,
    )
    model = KronosSpatialTokenizer(config).eval()

    output_dir = Path(args.output_dir)
    best_dir = model.save_pretrained(output_dir / "best")
    final_dir = output_dir / "final"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(best_dir, final_dir)

    total_bins = config.grid_coarse_bins_per_axis * config.grid_fine_bins_per_axis
    metrics = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "method": "fitted-equal-area-hierarchical-grid",
        "split_strategy": "explicit-bird-held-out",
        "validation_birds": validation_ids,
        "records": frame.height,
        "training_records": training.height,
        "validation_records": validation.height,
        "grid": {
            "latitude_parameterization": "sin(latitude)",
            "latitude_min_degrees": latitude_min,
            "latitude_max_degrees": latitude_max,
            "longitude_min_degrees": longitude_min,
            "longitude_max_degrees": longitude_max,
            "coarse_bins_per_axis": config.grid_coarse_bins_per_axis,
            "residual_bins_per_axis": config.grid_fine_bins_per_axis,
            "final_bins_per_axis": total_bins,
            "representable_joint_cells": total_bins**2,
            "padding_fraction": args.padding_fraction,
        },
        "training": _evaluate(
            training,
            model,
            latitude_column=args.latitude_column,
            longitude_column=args.longitude_column,
        ),
        "validation": _evaluate(
            validation,
            model,
            latitude_column=args.latitude_column,
            longitude_column=args.longitude_column,
        ),
        "all_data": _evaluate(
            frame,
            model,
            latitude_column=args.latitude_column,
            longitude_column=args.longitude_column,
        ),
        "arguments": vars(args),
        "data": _path_record(data_path),
        "best_checkpoint": [
            _path_record(best_dir / model.config_name),
            _path_record(best_dir / model.weights_name),
        ],
    }
    metrics_path = output_dir / "fitting_metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    validation_error = metrics["validation"]["fine_reconstruction_error"]
    print(
        f"Saved tokenizer to {best_dir}; "
        f"held-out mean={validation_error['mean_km']:.2f} "
        f"km, p95={validation_error['p95_km']:.2f} km; "
        f"joint codes={metrics['validation']['joint_codes_used']}"
    )


if __name__ == "__main__":
    main()
