#!/usr/bin/env python3
"""Project BirdFlow abundance and transition mass onto Kronos S1 codes.

Raster cells are encoded as independent, stationary spatial prototypes. This
keeps the projection deterministic and prevents arbitrary raster row/column IDs
from being confused with the learned S1 vocabulary. Source and destination
coordinates in transition tables are encoded separately before mass is summed.
"""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl
import torch

from src.models.kronos_spatial import (
    KronosSpatialTokenizer,
    build_spatial_features,
)


def read_table(path: str | Path) -> pl.DataFrame:
    """Read a CSV or Parquet table."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path)


def write_table(frame: pl.DataFrame, path: str | Path) -> Path:
    """Write a CSV or Parquet table based on the file suffix."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        frame.write_csv(path)
    else:
        frame.write_parquet(path)
    return path


def _require_columns(frame: pl.DataFrame, columns: Iterable[str], label: str) -> None:
    missing = set(columns).difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")


def _normalize_common_columns(
    frame: pl.DataFrame,
    *,
    species_column: str,
    week_column: str,
    label: str,
) -> pl.DataFrame:
    _require_columns(frame, (species_column, week_column), label)
    normalized = frame.with_columns(
        pl.col(species_column).cast(pl.String, strict=False),
        pl.col(week_column).cast(pl.Int64, strict=False),
    )
    for column in (species_column, week_column):
        if normalized[column].null_count():
            raise ValueError(f"{label} contains null or invalid {column!r} values")
    if normalized.filter(pl.col(species_column).str.len_chars() == 0).height:
        raise ValueError(f"{label} contains empty species names")
    return normalized


def validate_week_coverage(
    frame: pl.DataFrame,
    *,
    species_column: str = "species",
    week_column: str = "week",
    week_count: int = 52,
    allow_missing_weeks: bool = False,
    label: str = "input",
) -> None:
    """Validate week range and, unless allowed, complete per-species coverage."""
    if week_count <= 0:
        raise ValueError("week_count must be positive")
    frame = _normalize_common_columns(
        frame,
        species_column=species_column,
        week_column=week_column,
        label=label,
    )
    invalid = frame.filter(
        (pl.col(week_column) < 1) | (pl.col(week_column) > week_count)
    )
    if invalid.height:
        examples = invalid.select(species_column, week_column).head(8).to_dicts()
        raise ValueError(
            f"{label} weeks must be in [1, {week_count}]; examples: {examples}"
        )
    if allow_missing_weeks:
        return

    expected = set(range(1, week_count + 1))
    missing_messages: list[str] = []
    for group in frame.group_by(species_column, maintain_order=True):
        key, species_frame = group
        species = str(key[0] if isinstance(key, tuple) else key)
        observed = set(int(value) for value in species_frame[week_column].to_list())
        missing = sorted(expected.difference(observed))
        if missing:
            preview = ",".join(str(value) for value in missing[:8])
            suffix = "..." if len(missing) > 8 else ""
            missing_messages.append(f"{species}: {preview}{suffix}")
    if missing_messages:
        raise ValueError(
            f"{label} is missing weeks for {len(missing_messages)} species: "
            + "; ".join(missing_messages[:8])
        )


def _validated_numeric_values(
    frame: pl.DataFrame,
    columns: Iterable[str],
    *,
    label: str,
) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    columns = tuple(columns)
    _require_columns(frame, columns, label)
    normalized = frame.with_columns(
        *(pl.col(column).cast(pl.Float64, strict=False) for column in columns)
    )
    values: dict[str, np.ndarray] = {}
    for column in columns:
        if normalized[column].null_count():
            raise ValueError(f"{label} contains null or invalid {column!r} values")
        array = np.asarray(normalized[column].to_numpy(), dtype=np.float64)
        if not np.isfinite(array).all():
            raise ValueError(f"{label} contains non-finite {column!r} values")
        values[column] = array
    return normalized, values


def _validate_coordinates(
    latitude: np.ndarray,
    longitude: np.ndarray,
    *,
    label: str,
) -> None:
    if latitude.shape != longitude.shape:
        raise ValueError(f"{label} latitude and longitude shapes differ")
    if np.any((latitude < -90.0) | (latitude > 90.0)):
        raise ValueError(f"{label} latitude must be in [-90, 90]")
    if np.any((longitude < -180.0) | (longitude > 180.0)):
        raise ValueError(f"{label} longitude must be in [-180, 180]")


@torch.no_grad()
def encode_coordinates_to_s1(
    model: KronosSpatialTokenizer,
    latitude: np.ndarray,
    longitude: np.ndarray,
    *,
    batch_size: int = 8192,
    device: str | torch.device = "cpu",
) -> np.ndarray:
    """Encode coordinates as independent stationary prototypes in S1 space."""
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    latitude = np.asarray(latitude, dtype=np.float64)
    longitude = np.asarray(longitude, dtype=np.float64)
    _validate_coordinates(latitude, longitude, label="coordinates")
    if latitude.size == 0:
        return np.empty(0, dtype=np.int64)

    coordinates = np.column_stack((latitude, longitude))
    unique_coordinates, inverse = np.unique(
        coordinates,
        axis=0,
        return_inverse=True,
    )
    device = torch.device(device)
    model = model.to(device)
    model.eval()
    encoded = np.empty(unique_coordinates.shape[0], dtype=np.int64)
    for start in range(0, unique_coordinates.shape[0], batch_size):
        chunk = unique_coordinates[start : start + batch_size]
        lat = torch.from_numpy(chunk[:, 0]).float().to(device)
        lon = torch.from_numpy(chunk[:, 1]).float().to(device)
        if model.config.hierarchical_grid_geography:
            coarse_ids, _ = model.encode_latlon(lat, lon)
            encoded[start : start + chunk.shape[0]] = (
                coarse_ids.detach().cpu().numpy()
            )
        else:
            lat = lat.unsqueeze(-1)
            lon = lon.unsqueeze(-1)
            delta_hours = torch.zeros_like(lat)
            features = build_spatial_features(lat, lon, delta_hours)
            coarse_ids, _ = model.encode(features)
            encoded[start : start + chunk.shape[0]] = (
                coarse_ids[:, 0].detach().cpu().numpy()
            )
    return encoded[inverse]


def _mass_totals(
    frame: pl.DataFrame,
    *,
    group_columns: list[str],
    mass_column: str,
) -> dict[tuple[Any, ...], float]:
    grouped = frame.group_by(group_columns).agg(
        pl.col(mass_column).sum().alias("__total_mass")
    )
    return {
        tuple(row[column] for column in group_columns): float(row["__total_mass"])
        for row in grouped.iter_rows(named=True)
    }


def _assert_mass_conservation(
    before: dict[tuple[Any, ...], float],
    after: dict[tuple[Any, ...], float],
    *,
    label: str,
    relative_tolerance: float = 1e-9,
) -> None:
    if before.keys() != after.keys():
        raise RuntimeError(f"{label} projection changed species/week groups")
    failures: list[str] = []
    for key, expected in before.items():
        actual = after[key]
        tolerance = max(1e-12, abs(expected) * relative_tolerance)
        if abs(actual - expected) > tolerance:
            failures.append(f"{key}: {expected:.12g} -> {actual:.12g}")
    if failures:
        raise RuntimeError(
            f"{label} projection did not conserve mass: " + "; ".join(failures[:8])
        )


def project_abundance_frame(
    frame: pl.DataFrame,
    model: KronosSpatialTokenizer,
    *,
    species_column: str = "species",
    week_column: str = "week",
    latitude_column: str = "latitude",
    longitude_column: str = "longitude",
    mass_column: str = "mass",
    week_count: int = 52,
    allow_missing_weeks: bool = False,
    batch_size: int = 8192,
    device: str | torch.device = "cpu",
) -> pl.DataFrame:
    """Project a coordinate-level abundance table to S1 probability mass."""
    label = "abundance table"
    frame = _normalize_common_columns(
        frame,
        species_column=species_column,
        week_column=week_column,
        label=label,
    )
    frame, values = _validated_numeric_values(
        frame,
        (latitude_column, longitude_column, mass_column),
        label=label,
    )
    _validate_coordinates(
        values[latitude_column],
        values[longitude_column],
        label=label,
    )
    if np.any(values[mass_column] < 0.0):
        raise ValueError("abundance mass must be nonnegative")
    validate_week_coverage(
        frame,
        species_column=species_column,
        week_column=week_column,
        week_count=week_count,
        allow_missing_weeks=allow_missing_weeks,
        label=label,
    )
    before = _mass_totals(
        frame,
        group_columns=[species_column, week_column],
        mass_column=mass_column,
    )
    if any(total <= 0.0 for total in before.values()):
        raise ValueError("every abundance species/week needs positive total mass")

    coarse_ids = encode_coordinates_to_s1(
        model,
        values[latitude_column],
        values[longitude_column],
        batch_size=batch_size,
        device=device,
    )
    projected = (
        frame.with_columns(pl.Series("spatial_coarse_id", coarse_ids))
        .group_by([species_column, week_column, "spatial_coarse_id"])
        .agg(pl.col(mass_column).sum().alias("mass"))
        .select(
            pl.col(species_column).alias("species"),
            pl.col(week_column).alias("week"),
            "spatial_coarse_id",
            "mass",
        )
        .sort(["species", "week", "spatial_coarse_id"])
    )
    after = _mass_totals(
        projected,
        group_columns=["species", "week"],
        mass_column="mass",
    )
    canonical_before = {
        (str(key[0]), int(key[1])): value for key, value in before.items()
    }
    _assert_mass_conservation(canonical_before, after, label="abundance")
    return projected


def project_transition_frame(
    frame: pl.DataFrame,
    model: KronosSpatialTokenizer,
    *,
    species_column: str = "species",
    week_column: str = "week",
    source_latitude_column: str = "source_latitude",
    source_longitude_column: str = "source_longitude",
    destination_latitude_column: str = "destination_latitude",
    destination_longitude_column: str = "destination_longitude",
    mass_column: str = "mass",
    week_count: int = 52,
    allow_missing_weeks: bool = False,
    batch_size: int = 8192,
    device: str | torch.device = "cpu",
) -> pl.DataFrame:
    """Project coordinate-level BirdFlow transitions to S1-to-S1 mass."""
    label = "transition table"
    frame = _normalize_common_columns(
        frame,
        species_column=species_column,
        week_column=week_column,
        label=label,
    )
    coordinate_columns = (
        source_latitude_column,
        source_longitude_column,
        destination_latitude_column,
        destination_longitude_column,
    )
    frame, values = _validated_numeric_values(
        frame,
        (*coordinate_columns, mass_column),
        label=label,
    )
    _validate_coordinates(
        values[source_latitude_column],
        values[source_longitude_column],
        label="transition sources",
    )
    _validate_coordinates(
        values[destination_latitude_column],
        values[destination_longitude_column],
        label="transition destinations",
    )
    if np.any(values[mass_column] < 0.0):
        raise ValueError("transition mass must be nonnegative")
    validate_week_coverage(
        frame,
        species_column=species_column,
        week_column=week_column,
        week_count=week_count,
        allow_missing_weeks=allow_missing_weeks,
        label=label,
    )
    before = _mass_totals(
        frame,
        group_columns=[species_column, week_column],
        mass_column=mass_column,
    )
    if any(total <= 0.0 for total in before.values()):
        raise ValueError("every transition species/week needs positive total mass")

    source_ids = encode_coordinates_to_s1(
        model,
        values[source_latitude_column],
        values[source_longitude_column],
        batch_size=batch_size,
        device=device,
    )
    destination_ids = encode_coordinates_to_s1(
        model,
        values[destination_latitude_column],
        values[destination_longitude_column],
        batch_size=batch_size,
        device=device,
    )
    projected = (
        frame.with_columns(
            pl.Series("source_coarse_id", source_ids),
            pl.Series("destination_coarse_id", destination_ids),
        )
        .group_by(
            [
                species_column,
                week_column,
                "source_coarse_id",
                "destination_coarse_id",
            ]
        )
        .agg(pl.col(mass_column).sum().alias("mass"))
        .select(
            pl.col(species_column).alias("species"),
            pl.col(week_column).alias("week"),
            "source_coarse_id",
            "destination_coarse_id",
            "mass",
        )
        .sort(
            [
                "species",
                "week",
                "source_coarse_id",
                "destination_coarse_id",
            ]
        )
    )
    after = _mass_totals(
        projected,
        group_columns=["species", "week"],
        mass_column="mass",
    )
    canonical_before = {
        (str(key[0]), int(key[1])): value for key, value in before.items()
    }
    _assert_mass_conservation(canonical_before, after, label="transition")
    return projected


def _linear_unit_to_meters(crs: Any) -> float:
    factor = crs.linear_units_factor
    if isinstance(factor, tuple):
        factor = factor[1]
    return float(factor)


def project_abundance_raster_manifest(
    manifest: pl.DataFrame,
    model: KronosSpatialTokenizer,
    *,
    manifest_directory: str | Path,
    species_column: str = "species",
    week_column: str = "week",
    path_column: str = "path",
    band_column: str = "band",
    week_count: int = 52,
    allow_missing_weeks: bool = False,
    raster_value_semantics: str = "cell_mass",
    batch_size: int = 8192,
    device: str | torch.device = "cpu",
) -> pl.DataFrame:
    """Stream GeoTIFF abundance rasters and aggregate their mass by S1."""
    try:
        import rasterio
        from rasterio.transform import xy
        from rasterio.warp import transform as transform_coordinates
    except ImportError as exc:
        raise RuntimeError(
            "GeoTIFF projection requires rasterio; install project requirements"
        ) from exc

    label = "abundance raster manifest"
    manifest = _normalize_common_columns(
        manifest,
        species_column=species_column,
        week_column=week_column,
        label=label,
    )
    _require_columns(manifest, (path_column,), label)
    if band_column not in manifest.columns:
        manifest = manifest.with_columns(pl.lit(1).alias(band_column))
    manifest = manifest.with_columns(
        pl.col(path_column).cast(pl.String, strict=False),
        pl.col(band_column).cast(pl.Int64, strict=False),
    )
    for column in (path_column, band_column):
        if manifest[column].null_count():
            raise ValueError(f"{label} contains invalid {column!r} values")
    validate_week_coverage(
        manifest,
        species_column=species_column,
        week_column=week_column,
        week_count=week_count,
        allow_missing_weeks=allow_missing_weeks,
        label=label,
    )
    if raster_value_semantics not in {"cell_mass", "density"}:
        raise ValueError("raster_value_semantics must be cell_mass or density")

    base = Path(manifest_directory)
    vocabulary_size = model.config.subtoken_vocabulary_size
    projected_mass: defaultdict[tuple[str, int, int], float] = defaultdict(float)
    source_totals: defaultdict[tuple[str, int], float] = defaultdict(float)

    for row in manifest.iter_rows(named=True):
        species = str(row[species_column])
        week = int(row[week_column])
        raster_path = Path(str(row[path_column]))
        if not raster_path.is_absolute():
            raster_path = base / raster_path
        band = int(row[band_column])
        if not raster_path.is_file():
            raise FileNotFoundError(raster_path)
        with rasterio.open(raster_path) as dataset:
            if dataset.crs is None:
                raise ValueError(f"Raster has no CRS: {raster_path}")
            if not 1 <= band <= dataset.count:
                raise ValueError(
                    f"Band {band} is outside raster band count for {raster_path}"
                )
            cell_area = 1.0
            if raster_value_semantics == "density":
                if not dataset.crs.is_projected:
                    raise ValueError(
                        "density semantics requires a projected equal-area raster; "
                        f"got {dataset.crs} for {raster_path}"
                    )
                determinant = abs(
                    dataset.transform.a * dataset.transform.e
                    - dataset.transform.b * dataset.transform.d
                )
                cell_area = determinant * _linear_unit_to_meters(dataset.crs) ** 2

            for _, window in dataset.block_windows(band):
                masked = dataset.read(band, window=window, masked=True)
                data = np.asarray(masked.data, dtype=np.float64)
                valid = ~np.ma.getmaskarray(masked) & np.isfinite(data)
                if np.any(data[valid] < 0.0):
                    raise ValueError(f"Raster contains negative mass: {raster_path}")
                valid &= data > 0.0
                if not valid.any():
                    continue
                local_rows, local_columns = np.nonzero(valid)
                global_rows = local_rows + int(window.row_off)
                global_columns = local_columns + int(window.col_off)
                xs, ys = xy(
                    dataset.transform,
                    global_rows,
                    global_columns,
                    offset="center",
                )
                longitude, latitude = transform_coordinates(
                    dataset.crs,
                    "EPSG:4326",
                    xs,
                    ys,
                )
                masses = data[valid] * cell_area
                coarse_ids = encode_coordinates_to_s1(
                    model,
                    np.asarray(latitude),
                    np.asarray(longitude),
                    batch_size=batch_size,
                    device=device,
                )
                bins = np.bincount(
                    coarse_ids,
                    weights=masses,
                    minlength=vocabulary_size,
                )
                for coarse_id in np.flatnonzero(bins):
                    projected_mass[(species, week, int(coarse_id))] += float(
                        bins[coarse_id]
                    )
                source_totals[(species, week)] += float(masses.sum())

    if any(total <= 0.0 for total in source_totals.values()):
        raise ValueError("every abundance raster species/week needs positive mass")
    expected_groups = {
        (str(row[species_column]), int(row[week_column]))
        for row in manifest.iter_rows(named=True)
    }
    if set(source_totals) != expected_groups:
        missing = sorted(expected_groups.difference(source_totals))
        raise ValueError(f"abundance rasters have no positive mass for: {missing[:8]}")

    projected = pl.DataFrame(
        [
            {
                "species": species,
                "week": week,
                "spatial_coarse_id": coarse_id,
                "mass": mass,
            }
            for (species, week, coarse_id), mass in projected_mass.items()
        ],
        schema={
            "species": pl.String,
            "week": pl.Int64,
            "spatial_coarse_id": pl.Int64,
            "mass": pl.Float64,
        },
    ).sort(["species", "week", "spatial_coarse_id"])
    after = _mass_totals(
        projected,
        group_columns=["species", "week"],
        mass_column="mass",
    )
    _assert_mass_conservation(dict(source_totals), after, label="raster abundance")
    return projected


def _read_birdflow_archive(
    archive_path: str | Path,
    *,
    week_count: int,
) -> dict[str, Any]:
    """Load and validate a pickle-free archive exported from BirdFlowR."""
    archive_path = Path(archive_path)
    with np.load(archive_path, allow_pickle=False) as data:
        required = {
            "species",
            "latitude",
            "longitude",
            "dynamic_mask",
            "abundance",
            "metadata_json",
        }
        required.update(f"transition_{week:02d}" for week in range(1, week_count + 1))
        missing = required.difference(data.files)
        if missing:
            raise ValueError(
                f"BirdFlow archive is missing arrays: {sorted(missing)[:8]}"
            )
        species_values = np.asarray(data["species"])
        if species_values.shape != (1,):
            raise ValueError("BirdFlow archive must contain exactly one species")
        latitude = np.asarray(data["latitude"], dtype=np.float64)
        longitude = np.asarray(data["longitude"], dtype=np.float64)
        dynamic_mask = np.asarray(data["dynamic_mask"], dtype=bool)
        abundance = np.asarray(data["abundance"], dtype=np.float64)
        transitions = [
            np.asarray(data[f"transition_{week:02d}"], dtype=np.float64)
            for week in range(1, week_count + 1)
        ]
        metadata_raw = np.asarray(data["metadata_json"])

    if latitude.ndim != 1 or longitude.shape != latitude.shape:
        raise ValueError("BirdFlow archive coordinates must be equal-length vectors")
    _validate_coordinates(latitude, longitude, label="BirdFlow archive")
    expected_grid_shape = (latitude.size, week_count)
    if dynamic_mask.shape != expected_grid_shape:
        raise ValueError(
            "BirdFlow archive dynamic_mask must have shape "
            f"{expected_grid_shape}, got {dynamic_mask.shape}"
        )
    if abundance.shape != expected_grid_shape:
        raise ValueError(
            f"BirdFlow archive abundance must have shape {expected_grid_shape}"
        )
    if not np.isfinite(abundance).all() or np.any(abundance < 0.0):
        raise ValueError("BirdFlow archive abundance contains invalid mass")
    abundance_totals = abundance.sum(axis=0)
    if not np.allclose(abundance_totals, 1.0, rtol=1e-8, atol=1e-8):
        raise ValueError("Every BirdFlow archive abundance week must sum to 1")

    for source_week, transition in enumerate(transitions):
        destination_week = (source_week + 1) % week_count
        expected_shape = (
            int(dynamic_mask[:, source_week].sum()),
            int(dynamic_mask[:, destination_week].sum()),
        )
        if transition.shape != expected_shape:
            raise ValueError(
                f"transition_{source_week + 1:02d} has shape {transition.shape}, "
                f"expected {expected_shape}"
            )
        if not np.isfinite(transition).all() or np.any(transition < 0.0):
            raise ValueError(f"transition_{source_week + 1:02d} contains invalid mass")
        if not np.isclose(transition.sum(), 1.0, rtol=1e-5, atol=1e-5):
            raise ValueError(
                f"transition_{source_week + 1:02d} probability mass must sum to 1"
            )

    if metadata_raw.shape != (1,):
        raise ValueError("BirdFlow archive metadata_json must contain one value")
    try:
        metadata = json.loads(str(metadata_raw[0]))
    except json.JSONDecodeError as exc:
        raise ValueError("BirdFlow archive metadata_json is invalid") from exc
    if metadata.get("week_count") != week_count:
        raise ValueError("BirdFlow archive metadata week_count does not match")
    return {
        "species": str(species_values[0]),
        "latitude": latitude,
        "longitude": longitude,
        "dynamic_mask": dynamic_mask,
        "abundance": abundance,
        "transitions": transitions,
        "metadata": metadata,
    }


def project_birdflow_archive(
    archive_path: str | Path,
    model: KronosSpatialTokenizer,
    *,
    week_count: int = 52,
    batch_size: int = 8192,
    device: str | torch.device = "cpu",
) -> tuple[pl.DataFrame, pl.DataFrame, dict[str, Any]]:
    """Project official BirdFlow distributions and joint marginals to S1."""
    archive = _read_birdflow_archive(archive_path, week_count=week_count)
    coarse_ids = encode_coordinates_to_s1(
        model,
        archive["latitude"],
        archive["longitude"],
        batch_size=batch_size,
        device=device,
    )
    vocabulary_size = model.config.subtoken_vocabulary_size
    species = archive["species"]
    abundance_rows: list[dict[str, Any]] = []
    abundance_totals: list[float] = []
    for week_index in range(week_count):
        bins = np.bincount(
            coarse_ids,
            weights=archive["abundance"][:, week_index],
            minlength=vocabulary_size,
        )
        abundance_totals.append(float(bins.sum()))
        abundance_rows.extend(
            {
                "species": species,
                "week": week_index + 1,
                "spatial_coarse_id": int(coarse_id),
                "mass": float(bins[coarse_id]),
            }
            for coarse_id in np.flatnonzero(bins)
        )

    transition_rows: list[dict[str, Any]] = []
    transition_totals: list[float] = []
    dynamic_mask = archive["dynamic_mask"]
    for source_week in range(week_count):
        destination_week = (source_week + 1) % week_count
        source_ids = coarse_ids[dynamic_mask[:, source_week]]
        destination_ids = coarse_ids[dynamic_mask[:, destination_week]]
        joint = archive["transitions"][source_week]
        pair_ids = source_ids[:, None] * vocabulary_size + destination_ids[None, :]
        bins = np.bincount(
            pair_ids.reshape(-1),
            weights=joint.reshape(-1),
            minlength=vocabulary_size * vocabulary_size,
        ).reshape(vocabulary_size, vocabulary_size)
        transition_totals.append(float(bins.sum()))
        source_values, destination_values = np.nonzero(bins)
        transition_rows.extend(
            {
                "species": species,
                "week": source_week + 1,
                "source_coarse_id": int(source_id),
                "destination_coarse_id": int(destination_id),
                "mass": float(bins[source_id, destination_id]),
            }
            for source_id, destination_id in zip(
                source_values,
                destination_values,
                strict=True,
            )
        )

    abundance_frame = pl.DataFrame(
        abundance_rows,
        schema={
            "species": pl.String,
            "week": pl.Int64,
            "spatial_coarse_id": pl.Int64,
            "mass": pl.Float64,
        },
    ).sort(["species", "week", "spatial_coarse_id"])
    transition_frame = pl.DataFrame(
        transition_rows,
        schema={
            "species": pl.String,
            "week": pl.Int64,
            "source_coarse_id": pl.Int64,
            "destination_coarse_id": pl.Int64,
            "mass": pl.Float64,
        },
    ).sort(["species", "week", "source_coarse_id", "destination_coarse_id"])
    if not np.allclose(abundance_totals, 1.0, rtol=1e-8, atol=1e-8):
        raise RuntimeError("BirdFlow archive abundance projection lost mass")
    if not np.allclose(transition_totals, 1.0, rtol=1e-5, atol=1e-5):
        raise RuntimeError("BirdFlow archive transition projection lost mass")
    qa = {
        "source_cells": int(coarse_ids.size),
        "s1_codes_used": int(np.unique(coarse_ids).size),
        "abundance_week_mass_range": [
            min(abundance_totals),
            max(abundance_totals),
        ],
        "transition_week_mass_range": [
            min(transition_totals),
            max(transition_totals),
        ],
        "archive_metadata": archive["metadata"],
    }
    return abundance_frame, transition_frame, qa


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path_record(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _manifest_raster_paths(
    manifest_path: str | Path,
    *,
    path_column: str,
) -> list[Path]:
    manifest_path = Path(manifest_path)
    manifest = read_table(manifest_path)
    _require_columns(manifest, (path_column,), "abundance raster manifest")
    result: list[Path] = []
    for value in manifest[path_column].drop_nulls().to_list():
        path = Path(str(value))
        if not path.is_absolute():
            path = manifest_path.parent / path
        result.append(path)
    return sorted(set(path.resolve() for path in result))


def _resolve_device(value: str) -> str:
    if value == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Project coordinate tables, GeoTIFF manifests, or portable BirdFlow "
            "archives onto the frozen Kronos S1 vocabulary."
        )
    )
    abundance = parser.add_mutually_exclusive_group(required=True)
    abundance.add_argument("--abundance-grid-path")
    abundance.add_argument("--abundance-raster-manifest")
    abundance.add_argument("--birdflow-archive-path")
    parser.add_argument("--transition-grid-path", default=None)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--abundance-output-path", required=True)
    parser.add_argument("--transition-output-path", default=None)
    parser.add_argument("--provenance-path", default=None)
    parser.add_argument("--species-column", default="species")
    parser.add_argument("--week-column", default="week")
    parser.add_argument("--latitude-column", default="latitude")
    parser.add_argument("--longitude-column", default="longitude")
    parser.add_argument("--source-latitude-column", default="source_latitude")
    parser.add_argument("--source-longitude-column", default="source_longitude")
    parser.add_argument(
        "--destination-latitude-column",
        default="destination_latitude",
    )
    parser.add_argument(
        "--destination-longitude-column",
        default="destination_longitude",
    )
    parser.add_argument("--mass-column", default="mass")
    parser.add_argument("--raster-path-column", default="path")
    parser.add_argument("--raster-band-column", default="band")
    parser.add_argument(
        "--raster-value-semantics",
        choices=("cell_mass", "density"),
        default="cell_mass",
        help=(
            "cell_mass preserves raster values directly; density multiplies "
            "values by projected equal-area cell area in square meters"
        ),
    )
    parser.add_argument("--week-count", type=int, default=52)
    parser.add_argument("--allow-missing-weeks", action="store_true")
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    archive_mode = args.birdflow_archive_path is not None
    if archive_mode and args.transition_output_path is None:
        parser.error("--birdflow-archive-path requires --transition-output-path")
    if archive_mode and args.transition_grid_path is not None:
        parser.error(
            "--transition-grid-path cannot be combined with --birdflow-archive-path"
        )
    if not archive_mode and (
        (args.transition_grid_path is None) != (args.transition_output_path is None)
    ):
        parser.error(
            "--transition-grid-path and --transition-output-path must be "
            "provided together"
        )

    device = _resolve_device(args.device)
    tokenizer_dir = Path(args.tokenizer_dir)
    model = KronosSpatialTokenizer.from_pretrained(
        tokenizer_dir,
        map_location=device,
    )
    common: dict[str, Any] = {
        "species_column": args.species_column,
        "week_column": args.week_column,
        "week_count": args.week_count,
        "allow_missing_weeks": args.allow_missing_weeks,
        "batch_size": args.batch_size,
        "device": device,
    }

    transition_frame: pl.DataFrame | None = None
    archive_qa: dict[str, Any] | None = None
    if archive_mode:
        abundance_input = Path(args.birdflow_archive_path)
        abundance_frame, transition_frame, archive_qa = project_birdflow_archive(
            abundance_input,
            model,
            week_count=args.week_count,
            batch_size=args.batch_size,
            device=device,
        )
        raster_paths = []
        input_mode = "birdflow_archive"
    elif args.abundance_grid_path is not None:
        abundance_frame = project_abundance_frame(
            read_table(args.abundance_grid_path),
            model,
            latitude_column=args.latitude_column,
            longitude_column=args.longitude_column,
            mass_column=args.mass_column,
            **common,
        )
        abundance_input = Path(args.abundance_grid_path)
        raster_paths: list[Path] = []
        input_mode = "coordinate_table"
    else:
        abundance_input = Path(args.abundance_raster_manifest)
        abundance_frame = project_abundance_raster_manifest(
            read_table(abundance_input),
            model,
            manifest_directory=abundance_input.parent,
            path_column=args.raster_path_column,
            band_column=args.raster_band_column,
            raster_value_semantics=args.raster_value_semantics,
            **common,
        )
        raster_paths = _manifest_raster_paths(
            abundance_input,
            path_column=args.raster_path_column,
        )
        input_mode = "raster_manifest"

    abundance_output = write_table(abundance_frame, args.abundance_output_path)
    transition_output: Path | None = None
    if archive_mode and transition_frame is not None:
        transition_output = write_table(
            transition_frame,
            args.transition_output_path,
        )
    elif args.transition_grid_path is not None:
        transition_frame = project_transition_frame(
            read_table(args.transition_grid_path),
            model,
            source_latitude_column=args.source_latitude_column,
            source_longitude_column=args.source_longitude_column,
            destination_latitude_column=args.destination_latitude_column,
            destination_longitude_column=args.destination_longitude_column,
            mass_column=args.mass_column,
            **common,
        )
        transition_output = write_table(
            transition_frame,
            args.transition_output_path,
        )

    input_paths = [abundance_input.resolve(), *raster_paths]
    if args.transition_grid_path is not None:
        input_paths.append(Path(args.transition_grid_path).resolve())
    tokenizer_paths = [
        tokenizer_dir / model.config_name,
        tokenizer_dir / model.weights_name,
    ]
    artifacts = [_path_record(abundance_output)]
    if transition_output is not None:
        artifacts.append(_path_record(transition_output))
    encoding_assumption = (
        "Each coordinate is encoded by the strict deterministic geographic grid; "
        "S1 is a pure function of latitude/longitude and out-of-domain coordinates "
        "are rejected."
        if model.config.hierarchical_grid_geography
        else (
            "Each grid-cell center is encoded as a length-one stationary spatial "
            "prototype (delta_hours=0); transition endpoints are encoded "
            "independently."
        )
    )
    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "encoding_assumption": encoding_assumption,
        "input_mode": input_mode,
        "raster_value_semantics": args.raster_value_semantics,
        "week_count": args.week_count,
        "allow_missing_weeks": args.allow_missing_weeks,
        "s1_vocabulary_size": model.config.subtoken_vocabulary_size,
        "device": device,
        "inputs": [_path_record(path) for path in input_paths],
        "tokenizer": [_path_record(path) for path in tokenizer_paths],
        "artifacts": artifacts,
        "abundance_rows": abundance_frame.height,
        "transition_rows": 0 if transition_frame is None else transition_frame.height,
    }
    if archive_qa is not None:
        provenance["archive_qa"] = archive_qa
    provenance_path = (
        Path(args.provenance_path)
        if args.provenance_path is not None
        else abundance_output.with_suffix(abundance_output.suffix + ".provenance.json")
    )
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Projected abundance to {abundance_frame.height:,} S1 rows at "
        f"{abundance_output}"
    )
    if transition_output is not None and transition_frame is not None:
        print(
            f"Projected transitions to {transition_frame.height:,} S1 rows at "
            f"{transition_output}"
        )
    print(f"Saved projection provenance to {provenance_path}")


if __name__ == "__main__":
    main()
