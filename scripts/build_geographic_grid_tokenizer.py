#!/usr/bin/env python3
"""Build a deterministic geographic tokenizer from a tracking-free domain."""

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

import numpy as np
import torch

from src.models.kronos_spatial import (
    EARTH_RADIUS_KM,
    KronosSpatialTokenizer,
    KronosSpatialTokenizerConfig,
    latlon_to_unit_sphere,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _fit_equal_area_bounds(
    latitude: np.ndarray,
    longitude: np.ndarray,
    *,
    padding_fraction: float,
) -> tuple[float, float, float, float]:
    latitude_coordinate = np.sin(np.deg2rad(latitude.astype(np.float64)))
    latitude_span = float(latitude_coordinate.max() - latitude_coordinate.min())
    longitude_span = float(longitude.max() - longitude.min())
    latitude_min = max(
        -1.0,
        float(latitude_coordinate.min()) - latitude_span * padding_fraction,
    )
    latitude_max = min(
        1.0,
        float(latitude_coordinate.max()) + latitude_span * padding_fraction,
    )
    longitude_min = max(
        -180.0,
        float(longitude.min()) - longitude_span * padding_fraction,
    )
    longitude_max = min(
        180.0,
        float(longitude.max()) + longitude_span * padding_fraction,
    )
    return (
        math.degrees(math.asin(latitude_min)),
        math.degrees(math.asin(latitude_max)),
        longitude_min,
        longitude_max,
    )


@torch.no_grad()
def _contract_metrics(
    model: KronosSpatialTokenizer,
    latitude: np.ndarray,
    longitude: np.ndarray,
) -> dict[str, Any]:
    source_latitude = torch.from_numpy(latitude.astype(np.float64))
    source_longitude = torch.from_numpy(longitude.astype(np.float64))
    coarse_ids, fine_ids = model.encode_latlon(source_latitude, source_longitude)
    decoded_latitude, decoded_longitude = model.decode_latlon(coarse_ids, fine_ids)
    recovered_coarse, recovered_fine = model.encode_latlon(
        decoded_latitude, decoded_longitude
    )
    lat_lo, lat_hi, lon_lo, lon_hi = model.geographic_cell_bounds(coarse_ids, fine_ids)
    tolerance = 1e-5
    source_in_cell = (
        (source_latitude >= lat_lo - tolerance)
        & (source_latitude <= lat_hi + tolerance)
        & (source_longitude >= lon_lo - tolerance)
        & (source_longitude <= lon_hi + tolerance)
    )
    decoded_in_cell = (
        (decoded_latitude >= lat_lo - tolerance)
        & (decoded_latitude <= lat_hi + tolerance)
        & (decoded_longitude >= lon_lo - tolerance)
        & (decoded_longitude <= lon_hi + tolerance)
    )
    source_sphere = latlon_to_unit_sphere(
        source_latitude.double(), source_longitude.double()
    )
    decoded_sphere = latlon_to_unit_sphere(
        decoded_latitude.double(), decoded_longitude.double()
    )
    error_km = (
        torch.acos((source_sphere * decoded_sphere).sum(dim=-1).clamp(-1.0, 1.0))
        * EARTH_RADIUS_KM
    )
    center_error_bound_km = model.geographic_cell_center_error_bound_km(
        coarse_ids, fine_ids
    )
    diameter_km = model.geographic_cell_diameter_km(coarse_ids, fine_ids)
    round_trip = (recovered_coarse == coarse_ids) & (recovered_fine == fine_ids)
    within_error_bound = error_km <= center_error_bound_km + 1e-5
    joint_ids = coarse_ids * model.config.subtoken_vocabulary_size + fine_ids
    return {
        "coordinates": int(source_latitude.numel()),
        "unique_s1_codes": int(torch.unique(coarse_ids).numel()),
        "unique_joint_s1_s2_cells": int(torch.unique(joint_ids).numel()),
        "round_trip_mismatches": int((~round_trip).sum()),
        "source_outside_encoded_cell": int((~source_in_cell).sum()),
        "decoded_center_outside_encoded_cell": int((~decoded_in_cell).sum()),
        "cell_error_bound_violations": int((~within_error_bound).sum()),
        "reconstruction_error_km": {
            "mean": float(error_km.mean()),
            "p95": float(torch.quantile(error_km, 0.95)),
            "maximum": float(error_km.max()),
        },
        "represented_cell_center_error_bound_km": {
            "minimum": float(center_error_bound_km.min()),
            "median": float(center_error_bound_km.median()),
            "maximum": float(center_error_bound_km.max()),
        },
        "represented_cell_diameter_km": {
            "minimum": float(diameter_km.min()),
            "median": float(diameter_km.median()),
            "maximum": float(diameter_km.max()),
        },
    }


@torch.no_grad()
def _full_vocabulary_metrics(model: KronosSpatialTokenizer) -> dict[str, Any]:
    vocabulary_size = model.config.subtoken_vocabulary_size
    coarse_ids = torch.arange(vocabulary_size).repeat_interleave(vocabulary_size)
    fine_ids = torch.arange(vocabulary_size).repeat(vocabulary_size)
    latitude, longitude = model.decode_latlon(coarse_ids, fine_ids)
    recovered_coarse, recovered_fine = model.encode_latlon(latitude, longitude)
    lat_lo, lat_hi, lon_lo, lon_hi = model.geographic_cell_bounds(coarse_ids, fine_ids)
    center_in_cell = (
        (latitude >= lat_lo)
        & (latitude <= lat_hi)
        & (longitude >= lon_lo)
        & (longitude <= lon_hi)
    )
    center_error_bound_km = model.geographic_cell_center_error_bound_km(
        coarse_ids, fine_ids
    )
    diameter_km = model.geographic_cell_diameter_km(coarse_ids, fine_ids)
    total_bins = (
        model.config.grid_coarse_bins_per_axis * model.config.grid_fine_bins_per_axis
    )
    longitude_step_radians = math.radians(
        (model.config.grid_longitude_max - model.config.grid_longitude_min) / total_bins
    )
    latitude_coordinate_span = math.sin(
        math.radians(model.config.grid_latitude_max)
    ) - math.sin(math.radians(model.config.grid_latitude_min))
    fine_cell_area_km2 = (
        EARTH_RADIUS_KM**2
        * longitude_step_radians
        * latitude_coordinate_span
        / total_bins
    )
    return {
        "represented_s1_s2_cells": int(coarse_ids.numel()),
        "round_trip_mismatches": int(
            ((recovered_coarse != coarse_ids) | (recovered_fine != fine_ids)).sum()
        ),
        "decoded_centers_outside_cell": int((~center_in_cell).sum()),
        "fine_cell_area_km2": fine_cell_area_km2,
        "coarse_s1_cell_area_km2": fine_cell_area_km2
        * model.config.grid_fine_bins_per_axis**2,
        "fine_cell_center_error_bound_km": {
            "minimum": float(center_error_bound_km.min()),
            "median": float(center_error_bound_km.median()),
            "maximum": float(center_error_bound_km.max()),
        },
        "fine_cell_diameter_km": {
            "minimum": float(diameter_km.min()),
            "median": float(diameter_km.median()),
            "maximum": float(diameter_km.max()),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--domain-archive-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--latitude-array", default="latitude")
    parser.add_argument("--longitude-array", default="longitude")
    parser.add_argument("--padding-fraction", type=float, default=0.05)
    parser.add_argument("--domain-provenance-path", type=Path, default=None)
    parser.add_argument("--report-path", type=Path, default=None)
    args = parser.parse_args()
    if args.padding_fraction < 0.0:
        raise ValueError("padding-fraction cannot be negative")

    provenance_record: dict[str, Any] | None = None
    if args.domain_provenance_path is not None:
        provenance = json.loads(args.domain_provenance_path.read_text(encoding="utf-8"))
        artifact = provenance.get("artifact") or {}
        if artifact.get(
            "bytes"
        ) != args.domain_archive_path.stat().st_size or artifact.get(
            "sha256"
        ) != _sha256(args.domain_archive_path):
            raise RuntimeError("Domain archive does not match its upstream provenance")
        provenance_record = _record(args.domain_provenance_path)

    with np.load(args.domain_archive_path, allow_pickle=False) as archive:
        required = {args.latitude_array, args.longitude_array}
        missing = required.difference(archive.files)
        if missing:
            raise ValueError(f"Domain archive is missing arrays: {sorted(missing)}")
        latitude = np.asarray(archive[args.latitude_array], dtype=np.float64)
        longitude = np.asarray(archive[args.longitude_array], dtype=np.float64)
    if latitude.ndim != 1 or longitude.shape != latitude.shape or latitude.size == 0:
        raise ValueError("Domain latitude/longitude must be non-empty equal vectors")
    if not np.isfinite(latitude).all() or not np.isfinite(longitude).all():
        raise ValueError("Domain coordinates must be finite")
    if np.any((latitude < -90.0) | (latitude > 90.0)):
        raise ValueError("Domain latitude must be in [-90, 90]")
    if np.any((longitude < -180.0) | (longitude > 180.0)):
        raise ValueError("Domain longitude must be in [-180, 180]")

    bounds = _fit_equal_area_bounds(
        latitude,
        longitude,
        padding_fraction=args.padding_fraction,
    )
    config = KronosSpatialTokenizerConfig(
        latent_bits=16,
        token_local_geography=True,
        hierarchical_grid_geography=True,
        coarse_geographic_fraction=0.2,
        grid_latitude_min=bounds[0],
        grid_latitude_max=bounds[1],
        grid_longitude_min=bounds[2],
        grid_longitude_max=bounds[3],
        grid_coarse_bins_per_axis=16,
        grid_fine_bins_per_axis=16,
    )
    model = KronosSpatialTokenizer(config).eval()
    contract = _contract_metrics(model, latitude, longitude)
    full_vocabulary = _full_vocabulary_metrics(model)
    failure_keys = (
        "round_trip_mismatches",
        "source_outside_encoded_cell",
        "decoded_center_outside_encoded_cell",
        "cell_error_bound_violations",
    )
    failures = {key: contract[key] for key in failure_keys if contract[key]}
    for key in ("round_trip_mismatches", "decoded_centers_outside_cell"):
        if full_vocabulary[key]:
            failures[f"full_vocabulary_{key}"] = full_vocabulary[key]
    if failures:
        raise RuntimeError(f"Geographic tokenizer contract failed: {failures}")

    best_dir = model.save_pretrained(args.output_dir / "best")
    final_dir = args.output_dir / "final"
    if final_dir.exists():
        shutil.rmtree(final_dir)
    shutil.copytree(best_dir, final_dir)
    total_bins = config.grid_coarse_bins_per_axis * config.grid_fine_bins_per_axis
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_STRICT_GEOGRAPHIC_TOKENIZER_CONTRACT",
        "method": "deterministic_equal_area_hierarchical_grid",
        "scientific_role": (
            "The tokenizer domain is derived only from the tracking-free BirdFlow "
            "grid. No individual tracking coordinate fits its boundaries."
        ),
        "contract": {
            "location_only": True,
            "out_of_domain_policy": "error",
            "decoded_location": "represented_cell_center",
            "round_trip_ids_exact": True,
            "only_reconstruction_error": (
                "quantization within the fine cell represented by the complete "
                "(S1, S2) token pair"
            ),
        },
        "grid": {
            "latitude_parameterization": "sin(latitude)",
            "latitude_min_degrees": bounds[0],
            "latitude_max_degrees": bounds[1],
            "longitude_min_degrees": bounds[2],
            "longitude_max_degrees": bounds[3],
            "coarse_bins_per_axis": config.grid_coarse_bins_per_axis,
            "fine_bins_per_coarse_axis": config.grid_fine_bins_per_axis,
            "final_bins_per_axis": total_bins,
            "representable_joint_cells": total_bins**2,
            "domain_padding_fraction": args.padding_fraction,
        },
        "domain_contract_metrics": contract,
        "full_vocabulary_contract_metrics": full_vocabulary,
        "input": _record(args.domain_archive_path),
        "input_provenance": provenance_record,
        "artifacts": [
            _record(best_dir / model.config_name),
            _record(best_dir / model.weights_name),
        ],
        "arguments": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    output_path = args.output_dir / "geographic_tokenizer_contract.json"
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if args.report_path is not None:
        args.report_path.parent.mkdir(parents=True, exist_ok=True)
        args.report_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Saved strict geographic tokenizer to {best_dir}")


if __name__ == "__main__":
    main()
