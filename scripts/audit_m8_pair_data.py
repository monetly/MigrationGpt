#!/usr/bin/env python3
"""Audit a frozen Movebank and eBird pair before BirdFlow rebuilding."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from contextlib import ExitStack
from datetime import date
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl
import rasterio
from rasterio.warp import transform as transform_coordinates

from scripts.prepare_weekly_tracking import select_weekly_observations
from src.evaluation.tracking_data_quality import (
    audit_tracking_events,
    read_tracking_table,
)

DEFAULT_MOVEBANK_DIR = "data/external/movebank/bald_eagle_430263960"
DEFAULT_EBIRD_DIR = "data/external/ebirdst/2023/baleag"
DEFAULT_SCREENING_MANIFEST = "docs/research/M8_MOVEBANK_EBIRD_SCREENING.json"
DEFAULT_REPORT_PATH = "docs/research/M8_BALD_EAGLE_PAIR_AUDIT.json"
DEFAULT_WEEKLY_PATH = "data/derived/m8_bald_eagle_weekly.parquet"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _require_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return payload


def _empty_reference_events() -> pl.DataFrame:
    return pl.DataFrame(
        schema={
            "individual_local_identifier": pl.String,
            "timestamp": pl.String,
            "location_long": pl.Float64,
            "location_lat": pl.Float64,
        }
    )


def sanitize_tracking_report(report: dict[str, Any]) -> dict[str, Any]:
    """Remove individual-level values while preserving aggregate gate evidence."""
    weekly_rows = report["weekly_coverage"]
    weeks = [int(row["weeks"]) for row in weekly_rows]
    overlap_counts = {
        name: int(value["count"]) for name, value in report["reference_overlap"].items()
    }
    return {
        "eligibility": report["eligibility"],
        "independent_test_gate_passed": report["independent_test_gate_passed"],
        "release_cutoff": report["release_cutoff"],
        "release_cutoff_inclusive": report["release_cutoff_inclusive"],
        "thresholds": report["thresholds"],
        "missing_required_columns": report["missing_required_columns"],
        "quality": report["quality"],
        "time": report["time"],
        "birds": {
            "valid_unique": report["birds"]["valid_unique"],
            "post_release_unique": report["birds"]["post_release_unique"],
            "meeting_week_threshold": report["birds"]["meeting_week_threshold"],
        },
        "post_release": report["post_release"],
        "reference_overlap_counts": overlap_counts,
        "weekly_coverage": {
            "birds": len(weeks),
            "minimum_weeks": min(weeks) if weeks else 0,
            "median_weeks": float(np.median(weeks)) if weeks else 0.0,
            "maximum_weeks": max(weeks) if weeks else 0,
        },
    }


def _raster_profile(dataset: rasterio.io.DatasetReader) -> dict[str, Any]:
    nodata = dataset.nodata
    if isinstance(nodata, float) and not math.isfinite(nodata):
        nodata = str(nodata)
    return {
        "bands": dataset.count,
        "width": dataset.width,
        "height": dataset.height,
        "crs": dataset.crs.to_string() if dataset.crs else None,
        "transform": list(dataset.transform)[:6],
        "bounds": list(dataset.bounds),
        "dtype": dataset.dtypes[0],
        "nodata": nodata,
    }


def _event_support(
    events: pl.DataFrame,
    *,
    datasets: dict[str, rasterio.io.DatasetReader],
    arrays: dict[str, np.ma.MaskedArray],
) -> dict[str, Any]:
    median_dataset = datasets["median"]
    records = events.select(
        "individual-local-identifier",
        "timestamp",
        "location-long",
        "location-lat",
    ).to_dicts()
    if not records:
        return {
            "rows": 0,
            "supported_rows": 0,
            "unsupported_rows": 0,
            "support_rate": 0.0,
            "birds": 0,
            "birds_with_all_rows_supported": 0,
            "weekly_counts": [],
        }

    longitudes = [float(row["location-long"]) for row in records]
    latitudes = [float(row["location-lat"]) for row in records]
    if median_dataset.crs is None:
        transformed_x = longitudes
        transformed_y = latitudes
    else:
        transformed_x, transformed_y = transform_coordinates(
            "EPSG:4326",
            median_dataset.crs,
            longitudes,
            latitudes,
        )

    supported_by_bird: dict[str, list[bool]] = {}
    weekly_counts: dict[int, dict[str, int]] = {}
    supported_rows = 0
    for record, x_value, y_value in zip(
        records,
        transformed_x,
        transformed_y,
        strict=True,
    ):
        timestamp = record["timestamp"]
        week = int(timestamp.isocalendar().week)
        week_counts = weekly_counts.setdefault(
            week,
            {"rows": 0, "supported_rows": 0},
        )
        week_counts["rows"] += 1
        row_index, column_index = median_dataset.index(x_value, y_value)
        in_bounds = (
            0 <= row_index < median_dataset.height
            and 0 <= column_index < median_dataset.width
            and 1 <= week <= median_dataset.count
        )
        supported = False
        if in_bounds:
            band_index = week - 1
            values = [
                arrays[name][band_index, row_index, column_index]
                for name in ("lower", "median", "upper")
            ]
            supported = all(
                not np.ma.is_masked(value) and np.isfinite(float(value))
                for value in values
            )
        if supported:
            supported_rows += 1
            week_counts["supported_rows"] += 1
        bird = str(record["individual-local-identifier"])
        supported_by_bird.setdefault(bird, []).append(supported)

    return {
        "rows": len(records),
        "supported_rows": supported_rows,
        "unsupported_rows": len(records) - supported_rows,
        "support_rate": supported_rows / len(records),
        "birds": len(supported_by_bird),
        "birds_with_all_rows_supported": sum(
            all(values) for values in supported_by_bird.values()
        ),
        "weekly_counts": [
            {"iso_week": week, **weekly_counts[week]} for week in sorted(weekly_counts)
        ],
    }


def audit_raster_support(
    events: pl.DataFrame,
    *,
    lower_path: Path,
    median_path: Path,
    upper_path: Path,
) -> dict[str, Any]:
    """Validate the weekly uncertainty stack and event-level raster support."""
    paths = {
        "lower": lower_path,
        "median": median_path,
        "upper": upper_path,
    }
    with ExitStack() as stack:
        datasets = {
            name: stack.enter_context(rasterio.open(path))
            for name, path in paths.items()
        }
        profiles = {
            name: _raster_profile(dataset) for name, dataset in datasets.items()
        }
        median_profile = profiles["median"]
        grid_fields = ("bands", "width", "height", "crs", "transform")
        identical_grids = all(
            all(profile[field] == median_profile[field] for field in grid_fields)
            for profile in profiles.values()
        )
        arrays = {name: dataset.read(masked=True) for name, dataset in datasets.items()}
        combined_valid = np.ones(arrays["median"].shape, dtype=bool)
        for array in arrays.values():
            combined_valid &= ~np.ma.getmaskarray(array)
            combined_valid &= np.isfinite(np.ma.filled(array, np.nan))
        ordering_violations = int(
            np.count_nonzero(
                combined_valid
                & (
                    (
                        np.ma.filled(arrays["lower"], np.nan)
                        > np.ma.filled(arrays["median"], np.nan)
                    )
                    | (
                        np.ma.filled(arrays["median"], np.nan)
                        > np.ma.filled(arrays["upper"], np.nan)
                    )
                )
            )
        )
        event_support = _event_support(
            events,
            datasets=datasets,
            arrays=arrays,
        )
    return {
        "profiles": profiles,
        "checks": {
            "all_products_have_crs": all(
                profile["crs"] is not None for profile in profiles.values()
            ),
            "all_products_have_52_bands": all(
                profile["bands"] == 52 for profile in profiles.values()
            ),
            "identical_grids": identical_grids,
            "finite_ordered_cells": int(np.count_nonzero(combined_valid)),
            "lower_median_upper_ordering_violations": ordering_violations,
        },
        "candidate_event_support": event_support,
    }


def _weekly_artifact_record(frame: pl.DataFrame, path: Path) -> dict[str, Any]:
    frame.write_parquet(path)
    counts = frame.group_by("individual-local-identifier").len()["len"]
    return {
        **_path_record(path),
        "rows": frame.height,
        "birds": frame["individual-local-identifier"].n_unique(),
        "weeks_per_bird": {
            "minimum": int(counts.min()),
            "median": float(counts.median()),
            "maximum": int(counts.max()),
        },
        "method": "nearest real observation to Thursday 12:00 in each ISO week",
        "interpolation": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--movebank-dir", default=DEFAULT_MOVEBANK_DIR)
    parser.add_argument("--ebird-dir", default=DEFAULT_EBIRD_DIR)
    parser.add_argument(
        "--screening-manifest",
        default=DEFAULT_SCREENING_MANIFEST,
    )
    parser.add_argument("--report-path", default=DEFAULT_REPORT_PATH)
    parser.add_argument("--candidate-weekly-path", default=DEFAULT_WEEKLY_PATH)
    parser.add_argument("--study-id", default="430263960")
    parser.add_argument("--species-code", default="baleag")
    parser.add_argument(
        "--scientific-name",
        default="Haliaeetus leucocephalus",
    )
    parser.add_argument("--source-doi", default="10.5441/001/1.702")
    parser.add_argument(
        "--release-cutoff",
        type=date.fromisoformat,
        default=date.fromisoformat("2026-04-15"),
    )
    parser.add_argument("--minimum-birds", type=int, default=6)
    parser.add_argument("--minimum-weeks-per-bird", type=int, default=10)
    args = parser.parse_args()

    movebank_dir = Path(args.movebank_dir)
    ebird_dir = Path(args.ebird_dir)
    events_path = movebank_dir / "events.csv"
    movebank_manifest_path = movebank_dir / "download_manifest.json"
    ebird_manifest_path = ebird_dir / "download_manifest.json"
    required_paths = [
        events_path,
        movebank_manifest_path,
        ebird_manifest_path,
        ebird_dir / "config.json",
        ebird_dir / "weekly" / f"{args.species_code}_abundance_lower_27km_2023.tif",
        ebird_dir / "weekly" / f"{args.species_code}_abundance_median_27km_2023.tif",
        ebird_dir / "weekly" / f"{args.species_code}_abundance_upper_27km_2023.tif",
    ]
    missing_paths = [str(path) for path in required_paths if not path.exists()]
    if missing_paths:
        raise FileNotFoundError("Missing frozen inputs: " + ", ".join(missing_paths))

    movebank_manifest = _require_json(movebank_manifest_path)
    ebird_manifest = _require_json(ebird_manifest_path)
    study_access = movebank_manifest.get("study_access") or {}
    screening_manifest = _require_json(Path(args.screening_manifest))
    screening_row = next(
        (
            row
            for row in screening_manifest["candidate_results"]
            if str(row["study_id"]) == args.study_id
        ),
        None,
    )
    if screening_row is None:
        raise RuntimeError(f"Study {args.study_id} is absent from the M8 screen")

    events = read_tracking_table(str(events_path))
    taxon_column = "individual_taxon_canonical_name"
    if taxon_column not in events.columns:
        raise RuntimeError(f"Movebank events are missing {taxon_column}")
    target_events = events.filter(pl.col(taxon_column) == args.scientific_name)
    tracking_scope = {
        "downloaded_event_rows_all_taxa": events.height,
        "target_species_event_rows": target_events.height,
        "non_target_event_rows_excluded": events.height - target_events.height,
        "taxon_filter": args.scientific_name,
    }
    tracking = audit_tracking_events(
        target_events,
        _empty_reference_events(),
        release_cutoff=args.release_cutoff,
        release_cutoff_inclusive=True,
        minimum_birds=args.minimum_birds,
        minimum_weeks_per_bird=args.minimum_weeks_per_bird,
    )
    sanitized_tracking = sanitize_tracking_report(tracking.report)

    weekly = select_weekly_observations(tracking.candidate_events)
    weekly_path = Path(args.candidate_weekly_path)
    weekly_path.parent.mkdir(parents=True, exist_ok=True)
    weekly_record = _weekly_artifact_record(weekly, weekly_path)

    lower_path, median_path, upper_path = required_paths[-3:]
    raster_audit = audit_raster_support(
        tracking.candidate_events,
        lower_path=lower_path,
        median_path=median_path,
        upper_path=upper_path,
    )
    weekly_raster_audit = audit_raster_support(
        weekly,
        lower_path=lower_path,
        median_path=median_path,
        upper_path=upper_path,
    )["candidate_event_support"]
    raster_checks = raster_audit["checks"]
    event_support = raster_audit["candidate_event_support"]

    screening_reconciliation = {
        "expected_valid_event_rows": screening_row["valid_event_rows"],
        "downloaded_valid_unique_rows": sanitized_tracking["quality"][
            "valid_unique_rows"
        ],
        "expected_eligible_birds": screening_row["birds_meeting_week_threshold"],
        "downloaded_eligible_birds": sanitized_tracking["birds"][
            "meeting_week_threshold"
        ],
    }
    screening_reconciliation["matches"] = (
        screening_reconciliation["expected_valid_event_rows"]
        == screening_reconciliation["downloaded_valid_unique_rows"]
        and screening_reconciliation["expected_eligible_birds"]
        == screening_reconciliation["downloaded_eligible_birds"]
    )

    download_checks = {
        "movebank_status_downloaded": (movebank_manifest.get("status") == "DOWNLOADED"),
        "movebank_post_release_scope_frozen": (
            movebank_manifest.get("event_scope", {}).get("post_release_only") is True
            and movebank_manifest.get("birdflow_release_cutoff")
            == args.release_cutoff.isoformat()
        ),
        "movebank_download_access_confirmed": (
            study_access.get("i_can_see_data") is True
            and study_access.get("i_have_download_access") is True
            and study_access.get("there_are_data_which_i_cannot_see") is False
        ),
        "movebank_license_is_cc_by_nc": (
            study_access.get("license_type") == "CC_BY_NC"
        ),
        "ebird_status_downloaded": ebird_manifest.get("status") == "DOWNLOADED",
        "credentials_not_serialized": (
            movebank_manifest.get("authentication_serialized") is False
            and ebird_manifest.get("authentication_serialized") is False
        ),
    }
    quality_checks = {
        **download_checks,
        "tracking_gate_passed": tracking.report["independent_test_gate_passed"],
        "screening_reconciliation_matches": screening_reconciliation["matches"],
        "all_rasters_have_52_bands": raster_checks["all_products_have_52_bands"],
        "all_rasters_have_crs": raster_checks["all_products_have_crs"],
        "raster_grids_identical": raster_checks["identical_grids"],
        "uncertainty_ordering_valid": raster_checks[
            "lower_median_upper_ordering_violations"
        ]
        == 0,
        "all_candidate_events_have_raster_support": (
            event_support["supported_rows"] == event_support["rows"]
        ),
        "all_weekly_targets_have_raster_support": (
            weekly_raster_audit["supported_rows"] == weekly_raster_audit["rows"]
        ),
    }
    pair_status = (
        "READY_FOR_BIRDFLOW_REBUILD"
        if all(quality_checks.values())
        else "BLOCKED_DATA_QUALITY"
    )

    raw_movebank_files = {
        path.name: _path_record(path) for path in sorted(movebank_dir.glob("*.csv"))
    }
    raw_ebird_files = {path.name: _path_record(path) for path in required_paths[3:]}
    report = {
        "schema_version": 1,
        "status": pair_status,
        "paper_eligible": False,
        "paper_eligibility_note": (
            "The frozen pair can enter BirdFlow preprocessing only after all "
            "quality checks pass; paper eligibility still requires a rebuilt "
            "tracking-free prior, frozen tokenizer, and paired model evaluation."
        ),
        "pair": {
            "study_id": args.study_id,
            "species_code": args.species_code,
            "scientific_name": args.scientific_name,
            "movebank_doi": args.source_doi,
            "movebank_license": study_access.get("license_type"),
            "movebank_last_deployed_location": study_access.get(
                "timestamp_last_deployed_location"
            ),
            "ebirdst_doi": "10.2173/WZTW8903",
            "ebirdst_version_year": 2023,
            "release_cutoff": args.release_cutoff.isoformat(),
        },
        "quality_checks": quality_checks,
        "screening_reconciliation": screening_reconciliation,
        "tracking_scope": tracking_scope,
        "tracking": sanitized_tracking,
        "rasters": raster_audit,
        "weekly_target_raster_support": weekly_raster_audit,
        "candidate_weekly_artifact": weekly_record,
        "inputs": {
            "movebank_download_manifest": _path_record(movebank_manifest_path),
            "ebird_download_manifest": _path_record(ebird_manifest_path),
            "m8_screening_manifest": _path_record(Path(args.screening_manifest)),
            "movebank_files": raw_movebank_files,
            "ebird_files": raw_ebird_files,
        },
        "authentication_serialized": False,
    }
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"M8 Bald Eagle pair status: {pair_status}")
    print(f"Quality report written to {report_path}")


if __name__ == "__main__":
    main()
