#!/usr/bin/env python3
"""Export an official BirdFlowR model to a portable, pickle-free NPZ archive.

The exporter is intentionally separate from the PyTorch projection runtime.
It requires the optional ``rdata`` and ``pyproj`` packages, validates the
BirdFlow geometry and all weekly joint marginals, and records the source RDS
hash in a JSON sidecar. The resulting NPZ can be consumed with NumPy alone.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_OFFICIAL_MODEL_URL = (
    "https://birdflow-science.s3.amazonaws.com/collection/amewoo_prebreeding.Rds"
)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _scalar(value: Any, *, name: str) -> Any:
    array = np.asarray(value)
    if array.size != 1:
        raise ValueError(f"{name} must contain exactly one value")
    return array.reshape(-1)[0].item()


def _require_mapping(value: Any, *, name: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"{name} must be an R named list")
    return {str(key): item for key, item in value.items()}


def _require_keys(value: dict[str, Any], keys: set[str], *, name: str) -> None:
    missing = keys.difference(value)
    if missing:
        raise ValueError(f"{name} is missing fields: {sorted(missing)}")


def _require_alias(
    value: dict[str, Any],
    aliases: tuple[str, ...],
    *,
    name: str,
) -> Any:
    for alias in aliases:
        if alias in value:
            return value[alias]
    raise ValueError(f"{name} is missing aliases: {list(aliases)}")


def _validate_probability_array(
    value: Any,
    *,
    name: str,
    expected_shape: tuple[int, ...],
    total_tolerance: float = 1e-5,
) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.shape != expected_shape:
        raise ValueError(f"{name} has shape {array.shape}, expected {expected_shape}")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    if np.any(array < 0.0):
        raise ValueError(f"{name} contains negative probability mass")
    total = float(array.sum())
    if not np.isclose(total, 1.0, rtol=total_tolerance, atol=total_tolerance):
        raise ValueError(f"{name} probability mass sums to {total:.12g}, not 1")
    return array


def export_birdflow_rds(
    input_path: str | Path,
    output_path: str | Path,
    *,
    provenance_path: str | Path | None = None,
    official_model_url: str | None = DEFAULT_OFFICIAL_MODEL_URL,
) -> tuple[Path, Path]:
    """Validate and export a BirdFlowR RDS model to a portable NPZ archive."""
    try:
        import rdata
        from pyproj import CRS, Transformer
    except ImportError as exc:
        raise RuntimeError(
            "BirdFlow RDS export requires optional packages: pip install rdata pyproj"
        ) from exc

    input_path = Path(input_path).resolve()
    output_path = Path(output_path).resolve()
    if provenance_path is None:
        provenance_path = output_path.with_suffix(
            output_path.suffix + ".provenance.json"
        )
    provenance_path = Path(provenance_path).resolve()

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message='Missing constructor for R class "BirdFlow".*',
        )
        model = _require_mapping(rdata.read_rds(input_path), name="BirdFlow model")
    _require_keys(
        model,
        {"geom", "marginals", "distr", "dates", "species", "metadata"},
        name="BirdFlow model",
    )
    geom = _require_mapping(model["geom"], name="BirdFlow geometry")
    metadata = _require_mapping(model["metadata"], name="BirdFlow metadata")
    species = _require_mapping(model["species"], name="BirdFlow species")
    marginals = _require_mapping(model["marginals"], name="BirdFlow marginals")
    _require_keys(
        geom,
        {"nrow", "ncol", "res", "ext", "crs", "mask", "dynamic_mask"},
        name="BirdFlow geometry",
    )

    nrow = int(_scalar(geom["nrow"], name="geom$nrow"))
    ncol = int(_scalar(geom["ncol"], name="geom$ncol"))
    week_count = int(_scalar(metadata["n_timesteps"], name="metadata$n_timesteps"))
    n_active = int(_scalar(metadata["n_active"], name="metadata$n_active"))
    if week_count <= 0 or n_active <= 0 or nrow <= 0 or ncol <= 0:
        raise ValueError("BirdFlow dimensions must be positive")

    static_mask = np.asarray(geom["mask"], dtype=bool)
    dynamic_mask = np.asarray(geom["dynamic_mask"], dtype=bool)
    if static_mask.shape != (nrow, ncol):
        raise ValueError("BirdFlow static mask does not match nrow/ncol")
    if int(static_mask.sum()) != n_active:
        raise ValueError("BirdFlow static mask does not match n_active")
    if dynamic_mask.shape != (n_active, week_count):
        raise ValueError("BirdFlow dynamic mask has an unexpected shape")

    # BirdFlowR's i_to_rc() enumerates static-mask cells from the top-left and
    # fills rows first. np.argwhere uses the same row-major ordering.
    row_col = np.argwhere(static_mask)
    resolution = np.asarray(geom["res"], dtype=np.float64).reshape(-1)
    extent = np.asarray(geom["ext"], dtype=np.float64).reshape(-1)
    if resolution.shape != (2,) or extent.shape != (4,):
        raise ValueError("BirdFlow resolution or extent has an unexpected shape")
    xmin, _, _, ymax = extent
    x = xmin + (row_col[:, 1] + 0.5) * resolution[0]
    y = ymax - (row_col[:, 0] + 0.5) * resolution[1]
    source_crs = str(_scalar(geom["crs"], name="geom$crs"))
    transformer = Transformer.from_crs(
        CRS.from_wkt(source_crs),
        CRS.from_epsg(4326),
        always_xy=True,
    )
    longitude, latitude = transformer.transform(x, y)
    latitude = np.asarray(latitude, dtype=np.float64)
    longitude = np.asarray(longitude, dtype=np.float64)
    if not np.isfinite(latitude).all() or not np.isfinite(longitude).all():
        raise ValueError("BirdFlow cell centers could not be transformed to WGS84")
    if np.any((latitude < -90.0) | (latitude > 90.0)):
        raise ValueError("BirdFlow transformed latitude is outside [-90, 90]")
    if np.any((longitude < -180.0) | (longitude > 180.0)):
        raise ValueError("BirdFlow transformed longitude is outside [-180, 180]")

    abundance = np.asarray(model["distr"], dtype=np.float64)
    if abundance.shape != (n_active, week_count):
        raise ValueError("BirdFlow stored distribution has an unexpected shape")
    if not np.isfinite(abundance).all() or np.any(abundance < 0.0):
        raise ValueError("BirdFlow stored distribution contains invalid mass")
    abundance_totals = abundance.sum(axis=0)
    if not np.allclose(abundance_totals, 1.0, rtol=1e-8, atol=1e-8):
        raise ValueError("Every BirdFlow stored weekly distribution must sum to 1")

    arrays: dict[str, np.ndarray] = {
        "species": np.asarray(
            [str(_scalar(species["common_name"], name="species$common_name"))],
            dtype=np.str_,
        ),
        "species_code": np.asarray(
            [str(_scalar(species["species_code"], name="species$species_code"))],
            dtype=np.str_,
        ),
        "scientific_name": np.asarray(
            [
                str(
                    _scalar(
                        species["scientific_name"],
                        name="species$scientific_name",
                    )
                )
            ],
            dtype=np.str_,
        ),
        "latitude": latitude,
        "longitude": longitude,
        "dynamic_mask": dynamic_mask,
        "abundance": abundance,
    }
    joint_totals: list[float] = []
    for source_week in range(week_count):
        destination_week = (source_week + 1) % week_count
        marginal_name = f"M_{source_week + 1:02d}-{destination_week + 1:02d}"
        expected_shape = (
            int(dynamic_mask[:, source_week].sum()),
            int(dynamic_mask[:, destination_week].sum()),
        )
        marginal = _validate_probability_array(
            marginals.get(marginal_name),
            name=marginal_name,
            expected_shape=expected_shape,
        )
        arrays[f"transition_{source_week + 1:02d}"] = marginal
        joint_totals.append(float(marginal.sum()))

    dates = model["dates"]
    if not hasattr(dates, "columns") or "date" not in dates.columns:
        raise ValueError("BirdFlow dates table is missing the date column")
    date_values = np.asarray([str(value) for value in dates["date"].tolist()])
    if date_values.shape != (week_count,):
        raise ValueError("BirdFlow dates table does not match n_timesteps")
    arrays["dates"] = date_values

    archive_metadata = {
        "format": "birdflow-rds-portable-v1",
        "week_count": week_count,
        "n_active": n_active,
        "grid_shape": [nrow, ncol],
        "ebird_version_year": int(
            _scalar(metadata["ebird_version_year"], name="metadata$ebird_version_year")
        ),
        "birdflow_version": _scalar(
            metadata["birdflow_version"], name="metadata$birdflow_version"
        ),
        "birdflowr_version": str(
            _scalar(
                _require_alias(
                    metadata,
                    ("birdflowr_version", "birdFlowr_version"),
                    name="BirdFlow metadata",
                ),
                name="metadata$birdflowr_version",
            )
        ),
        "abundance_semantics": "normalized eBird-derived stored distribution",
        "transition_semantics": "BirdFlow forward joint marginal",
        "cell_order": "top-left, row-major over static mask",
        "source_crs_wkt": source_crs,
    }
    arrays["metadata_json"] = np.asarray(
        [json.dumps(archive_metadata, ensure_ascii=False, sort_keys=True)],
        dtype=np.str_,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **arrays)
    provenance: dict[str, Any] = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "format": archive_metadata["format"],
        "source": {
            "path": str(input_path),
            "bytes": input_path.stat().st_size,
            "sha256": _sha256(input_path),
        },
        "artifact": {
            "path": str(output_path),
            "bytes": output_path.stat().st_size,
            "sha256": _sha256(output_path),
        },
        "archive_metadata": archive_metadata,
        "week_abundance_mass_range": [
            float(abundance_totals.min()),
            float(abundance_totals.max()),
        ],
        "week_joint_mass_range": [min(joint_totals), max(joint_totals)],
    }
    if official_model_url is not None:
        provenance["official_model_url"] = official_model_url
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return output_path, provenance_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export an official BirdFlowR RDS model to portable NPZ."
    )
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--provenance-path", default=None)
    args = parser.parse_args()
    output_path, provenance_path = export_birdflow_rds(
        args.input_path,
        args.output_path,
        provenance_path=args.provenance_path,
    )
    print(f"Saved portable BirdFlow archive to {output_path}")
    print(f"Saved export provenance to {provenance_path}")


if __name__ == "__main__":
    main()
