from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import numpy as np
import polars as pl
import rasterio
from rasterio.transform import from_origin

from scripts.audit_m8_pair_data import (
    _raster_profile,
    audit_raster_support,
    sanitize_tracking_report,
)


def _write_raster(path: Path, value: float) -> None:
    data = np.full((52, 2, 2), value, dtype=np.float32)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=2,
        width=2,
        count=52,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(-110, 50, 10, 10),
        nodata=-9999,
    ) as dataset:
        dataset.write(data)


def test_tracking_summary_removes_individual_identifiers() -> None:
    report = {
        "eligibility": "ELIGIBLE_POST_RELEASE_CANDIDATE",
        "independent_test_gate_passed": True,
        "release_cutoff": "2026-04-15",
        "release_cutoff_inclusive": True,
        "thresholds": {},
        "missing_required_columns": [],
        "quality": {},
        "time": {},
        "birds": {
            "valid_unique": 1,
            "post_release_unique": 1,
            "meeting_week_threshold": 1,
            "eligible_identifiers": ["private-bird-id"],
        },
        "post_release": {},
        "reference_overlap": {
            "individual_identifiers": {
                "count": 0,
                "sample": ["private-bird-id"],
            }
        },
        "weekly_coverage": [
            {
                "individual-local-identifier": "private-bird-id",
                "weeks": 10,
            }
        ],
    }
    summary = sanitize_tracking_report(report)
    assert "private-bird-id" not in str(summary)
    assert summary["weekly_coverage"]["minimum_weeks"] == 10


def test_raster_audit_checks_order_and_event_support(tmp_path: Path) -> None:
    paths = {
        "lower": tmp_path / "lower.tif",
        "median": tmp_path / "median.tif",
        "upper": tmp_path / "upper.tif",
    }
    _write_raster(paths["lower"], 1.0)
    _write_raster(paths["median"], 2.0)
    _write_raster(paths["upper"], 3.0)
    events = pl.DataFrame(
        {
            "individual-local-identifier": ["bird-a"],
            "timestamp": [datetime(2026, 1, 5, 12)],
            "location-long": [-105.0],
            "location-lat": [45.0],
        }
    )
    audit = audit_raster_support(
        events,
        lower_path=paths["lower"],
        median_path=paths["median"],
        upper_path=paths["upper"],
    )
    assert audit["checks"]["all_products_have_52_bands"] is True
    assert audit["checks"]["all_products_have_crs"] is True
    assert audit["checks"]["identical_grids"] is True
    assert audit["checks"]["lower_median_upper_ordering_violations"] == 0
    assert audit["candidate_event_support"]["supported_rows"] == 1


def test_raster_audit_exposes_ordering_and_support_failures(tmp_path: Path) -> None:
    paths = {
        "lower": tmp_path / "lower.tif",
        "median": tmp_path / "median.tif",
        "upper": tmp_path / "upper.tif",
    }
    _write_raster(paths["lower"], 3.0)
    _write_raster(paths["median"], 2.0)
    _write_raster(paths["upper"], 1.0)
    events = pl.DataFrame(
        {
            "individual-local-identifier": ["bird-a"],
            "timestamp": [datetime(2026, 1, 5, 12)],
            "location-long": [20.0],
            "location-lat": [20.0],
        }
    )
    audit = audit_raster_support(
        events,
        lower_path=paths["lower"],
        median_path=paths["median"],
        upper_path=paths["upper"],
    )
    assert audit["checks"]["lower_median_upper_ordering_violations"] == 208
    assert audit["candidate_event_support"]["supported_rows"] == 0
    assert audit["candidate_event_support"]["unsupported_rows"] == 1


def test_nan_nodata_profile_is_strict_json_serializable(tmp_path: Path) -> None:
    path = tmp_path / "nan_nodata.tif"
    data = np.ones((1, 1, 1), dtype=np.float32)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=1,
        width=1,
        count=1,
        dtype="float32",
        crs="EPSG:4326",
        transform=from_origin(0, 1, 1, 1),
        nodata=np.nan,
    ) as dataset:
        dataset.write(data)
    with rasterio.open(path) as dataset:
        profile = _raster_profile(dataset)
    assert profile["nodata"] == "nan"
    json.dumps(profile, allow_nan=False)
