#!/usr/bin/env python3
"""Calibrate BirdFlow grid mass to contextual S1 codes using training birds.

The spatial tokenizer is contextual: an observed trajectory point and a
length-one stationary grid prototype need not receive the same S1 code. This
script estimates a week-conditioned crosswalk P(S1 | grid cell, week) from
training-only encoded tracking observations, then integrates BirdFlow weekly
abundance and joint marginals through that crosswalk. Held-out bird IDs can be
explicitly excluded and are recorded in provenance.
"""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl
import torch

from scripts.project_birdflow_to_s1 import _read_birdflow_archive, write_table

EARTH_RADIUS_KM = 6371.0088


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


def _read_table(path: str | Path) -> pl.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path, try_parse_dates=True)


def _circular_week_distance(observed: np.ndarray, week: int) -> np.ndarray:
    delta = np.abs(observed - week)
    return np.minimum(delta, 52 - delta)


def _haversine_distances(
    grid_latitude: np.ndarray,
    grid_longitude: np.ndarray,
    observation_latitude: np.ndarray,
    observation_longitude: np.ndarray,
) -> np.ndarray:
    grid_latitude = np.deg2rad(grid_latitude)[:, None]
    grid_longitude = np.deg2rad(grid_longitude)[:, None]
    observation_latitude = np.deg2rad(observation_latitude)[None, :]
    observation_longitude = np.deg2rad(observation_longitude)[None, :]
    latitude_delta = observation_latitude - grid_latitude
    longitude_delta = observation_longitude - grid_longitude
    haversine = (
        np.sin(latitude_delta / 2.0) ** 2
        + np.cos(grid_latitude)
        * np.cos(observation_latitude)
        * np.sin(longitude_delta / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))


def build_weekly_crosswalk(
    grid_latitude: np.ndarray,
    grid_longitude: np.ndarray,
    observation_latitude: np.ndarray,
    observation_longitude: np.ndarray,
    observation_week: np.ndarray,
    observation_s1: np.ndarray,
    *,
    week_count: int = 52,
    vocabulary_size: int = 256,
    week_radius: int = 2,
    neighbors: int = 64,
    minimum_bandwidth_km: float = 100.0,
    grid_chunk_size: int = 64,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Estimate week-specific P(S1 | grid cell) with adaptive spatial kernels."""
    if not 0 <= week_radius < week_count // 2:
        raise ValueError("week_radius is outside the supported circular window")
    if neighbors <= 0 or minimum_bandwidth_km <= 0.0 or grid_chunk_size <= 0:
        raise ValueError("neighbors, bandwidth, and grid chunk size must be positive")
    arrays = (
        observation_latitude,
        observation_longitude,
        observation_week,
        observation_s1,
    )
    if any(np.asarray(array).ndim != 1 for array in arrays):
        raise ValueError("tracking observations must be one-dimensional arrays")
    if len({np.asarray(array).size for array in arrays}) != 1:
        raise ValueError("tracking observation arrays must have equal lengths")
    if observation_s1.size == 0:
        raise ValueError("at least one tracking observation is required")
    if np.any((observation_s1 < 0) | (observation_s1 >= vocabulary_size)):
        raise ValueError("tracking S1 codes are outside the configured vocabulary")

    crosswalk = np.zeros(
        (week_count, grid_latitude.size, vocabulary_size),
        dtype=np.float32,
    )
    observations_per_week: list[int] = []
    support_per_week: list[int] = []
    effective_neighbors: list[int] = []
    for week_index in range(week_count):
        week = week_index + 1
        selected = _circular_week_distance(observation_week, week) <= week_radius
        if not np.any(selected):
            raise ValueError(
                f"no crosswalk observations are available around week {week}"
            )
        selected_latitude = observation_latitude[selected]
        selected_longitude = observation_longitude[selected]
        selected_s1 = observation_s1[selected]
        neighbor_count = min(neighbors, selected_s1.size)
        observations_per_week.append(int(selected_s1.size))
        effective_neighbors.append(neighbor_count)
        for start in range(0, grid_latitude.size, grid_chunk_size):
            end = min(start + grid_chunk_size, grid_latitude.size)
            distances = _haversine_distances(
                grid_latitude[start:end],
                grid_longitude[start:end],
                selected_latitude,
                selected_longitude,
            )
            nearest = np.argpartition(
                distances,
                kth=neighbor_count - 1,
                axis=1,
            )[:, :neighbor_count]
            nearest_distances = np.take_along_axis(distances, nearest, axis=1)
            bandwidth = np.maximum(
                nearest_distances.max(axis=1, keepdims=True),
                minimum_bandwidth_km,
            )
            weights = np.exp(-0.5 * (nearest_distances / bandwidth) ** 2)
            weights /= weights.sum(axis=1, keepdims=True)
            for local_index in range(end - start):
                crosswalk[week_index, start + local_index] = np.bincount(
                    selected_s1[nearest[local_index]],
                    weights=weights[local_index],
                    minlength=vocabulary_size,
                ).astype(np.float32)
        row_totals = crosswalk[week_index].sum(axis=-1, keepdims=True)
        if np.any(row_totals <= 0.0):
            raise RuntimeError(f"week {week} crosswalk contains an empty grid row")
        crosswalk[week_index] /= row_totals
        support_per_week.append(
            int(np.count_nonzero(crosswalk[week_index].sum(axis=0) > 0.0))
        )
    return crosswalk, {
        "observations_per_week": {
            "min": min(observations_per_week),
            "max": max(observations_per_week),
        },
        "effective_neighbors": {
            "min": min(effective_neighbors),
            "max": max(effective_neighbors),
        },
        "s1_support_per_week": {
            "min": min(support_per_week),
            "max": max(support_per_week),
        },
    }


def project_archive_with_crosswalk(
    archive: dict[str, Any],
    crosswalk: np.ndarray,
    *,
    minimum_mass: float,
    device: str | torch.device,
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Integrate BirdFlow abundance and joint marginals through a crosswalk."""
    if minimum_mass < 0.0:
        raise ValueError("minimum_mass must be non-negative")
    week_count, _, vocabulary_size = crosswalk.shape
    species = str(archive["species"])
    abundance_rows: list[pl.DataFrame] = []
    transition_rows: list[pl.DataFrame] = []
    abundance_totals: list[float] = []
    transition_totals: list[float] = []
    device = torch.device(device)
    crosswalk_tensor = torch.from_numpy(crosswalk).to(device)
    dynamic_mask = archive["dynamic_mask"]
    for week_index in range(week_count):
        abundance = (
            torch.from_numpy(archive["abundance"][:, week_index]).float().to(device)
            @ crosswalk_tensor[week_index]
        )
        abundance = torch.where(abundance >= minimum_mass, abundance, 0.0)
        abundance /= abundance.sum().clamp_min(1e-12)
        abundance_numpy = abundance.cpu().numpy().astype(np.float64)
        active_codes = np.flatnonzero(abundance_numpy > 0.0)
        abundance_totals.append(float(abundance_numpy.sum()))
        abundance_rows.append(
            pl.DataFrame(
                {
                    "species": [species] * active_codes.size,
                    "week": np.full(active_codes.size, week_index + 1),
                    "spatial_coarse_id": active_codes,
                    "mass": abundance_numpy[active_codes],
                }
            )
        )

        destination_week = (week_index + 1) % week_count
        source_crosswalk = crosswalk_tensor[week_index][
            torch.from_numpy(dynamic_mask[:, week_index]).to(device)
        ]
        destination_crosswalk = crosswalk_tensor[destination_week][
            torch.from_numpy(dynamic_mask[:, destination_week]).to(device)
        ]
        joint = torch.from_numpy(archive["transitions"][week_index]).float().to(device)
        projected_joint = source_crosswalk.T @ joint @ destination_crosswalk
        projected_joint = torch.where(
            projected_joint >= minimum_mass,
            projected_joint,
            0.0,
        )
        projected_joint /= projected_joint.sum().clamp_min(1e-12)
        joint_numpy = projected_joint.cpu().numpy().astype(np.float64)
        source_codes, destination_codes = np.nonzero(joint_numpy > 0.0)
        transition_totals.append(float(joint_numpy.sum()))
        transition_rows.append(
            pl.DataFrame(
                {
                    "species": [species] * source_codes.size,
                    "week": np.full(source_codes.size, week_index + 1),
                    "source_coarse_id": source_codes,
                    "destination_coarse_id": destination_codes,
                    "mass": joint_numpy[source_codes, destination_codes],
                }
            )
        )
    abundance_frame = pl.concat(abundance_rows).sort(
        ["species", "week", "spatial_coarse_id"]
    )
    transition_frame = pl.concat(transition_rows).sort(
        ["species", "week", "source_coarse_id", "destination_coarse_id"]
    )
    return (
        abundance_frame,
        transition_frame,
        {
            "abundance_week_mass_range": [
                min(abundance_totals),
                max(abundance_totals),
            ],
            "transition_week_mass_range": [
                min(transition_totals),
                max(transition_totals),
            ],
            "abundance_rows": abundance_frame.height,
            "transition_rows": transition_frame.height,
            "abundance_s1_support": abundance_frame["spatial_coarse_id"].n_unique(),
            "transition_source_s1_support": transition_frame[
                "source_coarse_id"
            ].n_unique(),
            "transition_destination_s1_support": transition_frame[
                "destination_coarse_id"
            ].n_unique(),
            "vocabulary_size": vocabulary_size,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-path", required=True)
    parser.add_argument("--tracking-path", required=True)
    parser.add_argument("--abundance-output-path", required=True)
    parser.add_argument("--transition-output-path", required=True)
    parser.add_argument("--provenance-path", required=True)
    parser.add_argument("--exclude-bird-ids", nargs="*", default=[])
    parser.add_argument("--bird-column", default="individual-local-identifier")
    parser.add_argument("--latitude-column", default="location-lat")
    parser.add_argument("--longitude-column", default="location-long")
    parser.add_argument("--timestamp-column", default="datetime")
    parser.add_argument("--s1-column", default="spatial_coarse_id")
    parser.add_argument("--week-count", type=int, default=52)
    parser.add_argument("--vocabulary-size", type=int, default=256)
    parser.add_argument("--week-radius", type=int, default=2)
    parser.add_argument("--neighbors", type=int, default=64)
    parser.add_argument("--minimum-bandwidth-km", type=float, default=100.0)
    parser.add_argument("--minimum-mass", type=float, default=1e-12)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    archive = _read_birdflow_archive(args.archive_path, week_count=args.week_count)
    tracking = _read_table(args.tracking_path)
    required = {
        args.bird_column,
        args.latitude_column,
        args.longitude_column,
        args.timestamp_column,
        args.s1_column,
    }
    missing = required.difference(tracking.columns)
    if missing:
        raise ValueError(f"tracking data is missing columns: {sorted(missing)}")
    all_birds = set(str(value) for value in tracking[args.bird_column].unique())
    excluded = set(str(value) for value in args.exclude_bird_ids)
    unknown_exclusions = excluded.difference(all_birds)
    if unknown_exclusions:
        raise ValueError(f"excluded birds are absent: {sorted(unknown_exclusions)}")
    calibration = tracking.filter(
        ~pl.col(args.bird_column).cast(pl.String).is_in(excluded)
    )
    if excluded.intersection(
        str(value) for value in calibration[args.bird_column].unique()
    ):
        raise RuntimeError("held-out birds leaked into crosswalk calibration")
    if calibration.schema[args.timestamp_column] in (pl.String, pl.Utf8):
        calibration = calibration.with_columns(
            pl.col(args.timestamp_column).str.to_datetime(strict=False)
        )
    calibration = calibration.drop_nulls(sorted(required))
    weeks = np.asarray(
        calibration[args.timestamp_column].dt.week().to_numpy(),
        dtype=np.int64,
    )
    weeks = (weeks - 1) % args.week_count + 1
    crosswalk, crosswalk_qa = build_weekly_crosswalk(
        archive["latitude"],
        archive["longitude"],
        np.asarray(calibration[args.latitude_column].to_numpy(), dtype=np.float64),
        np.asarray(calibration[args.longitude_column].to_numpy(), dtype=np.float64),
        weeks,
        np.asarray(calibration[args.s1_column].to_numpy(), dtype=np.int64),
        week_count=args.week_count,
        vocabulary_size=args.vocabulary_size,
        week_radius=args.week_radius,
        neighbors=args.neighbors,
        minimum_bandwidth_km=args.minimum_bandwidth_km,
    )
    abundance, transitions, projection_qa = project_archive_with_crosswalk(
        archive,
        crosswalk,
        minimum_mass=args.minimum_mass,
        device=args.device,
    )
    abundance_output = write_table(abundance, args.abundance_output_path)
    transition_output = write_table(transitions, args.transition_output_path)
    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "method": "week-conditioned adaptive Gaussian P(S1 | grid cell)",
        "arguments": vars(args),
        "inputs": [
            _path_record(args.archive_path),
            _path_record(args.tracking_path),
        ],
        "calibration": {
            "rows": calibration.height,
            "birds": calibration[args.bird_column].n_unique(),
            "excluded_bird_ids": sorted(excluded),
            "excluded_rows": tracking.height - calibration.height,
        },
        "crosswalk_qa": crosswalk_qa,
        "projection_qa": projection_qa,
        "artifacts": [
            _path_record(abundance_output),
            _path_record(transition_output),
        ],
    }
    provenance_path = Path(args.provenance_path)
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        f"Calibrated {archive['species']} through {calibration.height:,} "
        f"training observations; abundance rows={abundance.height:,}, "
        f"transition rows={transitions.height:,}"
    )
    print(f"Saved provenance to {provenance_path}")


if __name__ == "__main__":
    main()
