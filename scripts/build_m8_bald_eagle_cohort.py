#!/usr/bin/env python3
"""Build a physically isolated M8 Bald Eagle development/test cohort."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from src.evaluation.tracking_data_quality import (
    normalize_tracking_events,
    read_tracking_table,
)

STUDY_ID = "430263960"
SENSOR_TYPE_ID = "653"
SCIENTIFIC_NAME = "Haliaeetus leucocephalus"
SPECIES_CODE = "baleag"
DEVELOPMENT_CUTOFF = datetime(2026, 4, 15)
EXTERNAL_TEST_START = datetime(2026, 4, 16)
SPLIT_SEED = 20260718
EXPECTED_DOWNLOAD_FILES = {
    "deployment",
    "events",
    "individual",
    "sensor",
    "study",
    "study_attribute",
    "tag",
}
EXPECTED_PAIR_QUALITY_CHECKS = {
    "movebank_status_downloaded",
    "movebank_post_release_scope_frozen",
    "movebank_download_access_confirmed",
    "movebank_license_is_cc_by_nc",
    "ebird_status_downloaded",
    "credentials_not_serialized",
    "tracking_gate_passed",
    "screening_reconciliation_matches",
    "all_rasters_have_52_bands",
    "all_rasters_have_crs",
    "raster_grids_identical",
    "uncertainty_ordering_valid",
    "all_candidate_events_have_raster_support",
    "all_weekly_targets_have_raster_support",
}
PUBLIC_COLUMNS = (
    "event-id",
    "m8_observation_id",
    "individual-local-identifier",
    "trajectory-segment-id",
    "timestamp",
    "location-long",
    "location-lat",
    "iso_year",
    "iso_week",
    "birdflow_species",
    "cohort_role",
    "manipulation_group",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    try:
        display_path = str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        display_path = str(resolved)
    return {
        "path": display_path,
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return payload


def _verify_protocol(protocol: dict[str, Any]) -> dict[str, bool]:
    """Bind the frozen cohort protocol to the implementation constants."""
    firewall = protocol.get("data_firewall") or {}
    predictor = protocol.get("predictor") or {}
    checks = {
        "status_frozen_before_score": (
            protocol.get("status") == "FROZEN_BEFORE_FIRST_BALD_EAGLE_MODEL_SCORE"
        ),
        "study_id_matches": firewall.get("study_id") == STUDY_ID,
        "species_code_matches": firewall.get("species_code") == SPECIES_CODE,
        "scientific_name_matches": (firewall.get("scientific_name") == SCIENTIFIC_NAME),
        "development_cutoff_matches": (
            firewall.get("development_event_rule") == "timestamp < 2026-04-15T00:00:00Z"
        ),
        "quarantine_interval_matches": (
            firewall.get("quarantine_interval")
            == "[2026-04-15T00:00:00Z, 2026-04-16T00:00:00Z)"
        ),
        "external_test_start_matches": (
            firewall.get("external_test_event_rule")
            == "timestamp >= 2026-04-16T00:00:00Z"
        ),
        "minimum_week_gate_matches": (
            firewall.get("minimum_unique_iso_weeks_per_bird") == 10
        ),
        "minimum_training_birds_matches": (
            firewall.get("minimum_training_birds") == 12
        ),
        "minimum_calibration_birds_matches": (
            firewall.get("minimum_calibration_birds") == 4
        ),
        "calibration_fraction_matches": (firewall.get("calibration_fraction") == 0.2),
        "explicit_sequence_segmentation": (
            firewall.get("sequence_segmentation")
            == "Split each bird at every non-consecutive ISO-week adjacency; "
            "training windows may never cross a segment boundary."
        ),
        "training_test_file_access_forbidden": (
            firewall.get("training_process_may_read_external_test_file") is False
        ),
        "calibration_test_file_access_forbidden": (
            firewall.get("calibration_process_may_read_external_test_file") is False
        ),
        "nested_budgets_match": (
            predictor.get("nested_training_bird_budgets") == [4, 8, 12, 20]
        ),
        "nested_subset_seed_matches": (predictor.get("nested_subset_seed") == 20260720),
        "primary_scarcity_budget_matches": (
            predictor.get("primary_tracking_scarcity_budget_birds") == 4
        ),
    }
    if not all(checks.values()):
        failed = sorted(name for name, value in checks.items() if not value)
        raise RuntimeError(f"M8 protocol/implementation binding failed: {failed}")
    return checks


def _verify_pair_audit(
    pair_audit: dict[str, Any], *, current_movebank_manifest_sha256: str
) -> dict[str, bool]:
    """Require the frozen species-pair and raster QA gates exactly."""
    pair = pair_audit.get("pair") or {}
    quality = pair_audit.get("quality_checks") or {}
    weekly = pair_audit.get("candidate_weekly_artifact") or {}
    support = pair_audit.get("weekly_target_raster_support") or {}
    recorded_manifest = (pair_audit.get("inputs") or {}).get(
        "movebank_download_manifest"
    ) or {}
    checks = {
        "status_ready_for_rebuild": (
            pair_audit.get("status") == "READY_FOR_BIRDFLOW_REBUILD"
        ),
        "quality_check_keys_exact": (set(quality) == EXPECTED_PAIR_QUALITY_CHECKS),
        "all_quality_checks_passed": (
            set(quality) == EXPECTED_PAIR_QUALITY_CHECKS
            and all(value is True for value in quality.values())
        ),
        "study_id_matches": str(pair.get("study_id")) == STUDY_ID,
        "species_code_matches": pair.get("species_code") == SPECIES_CODE,
        "scientific_name_matches": pair.get("scientific_name") == SCIENTIFIC_NAME,
        "ebird_year_matches": pair.get("ebirdst_version_year") == 2023,
        "release_cutoff_matches": pair.get("release_cutoff") == "2026-04-15",
        "license_matches": pair.get("movebank_license") == "CC_BY_NC",
        "movebank_manifest_hash_matches": (
            recorded_manifest.get("sha256") == current_movebank_manifest_sha256
        ),
        "weekly_rows_match": weekly.get("rows") == 86,
        "weekly_birds_match": weekly.get("birds") == 7,
        "weekly_raster_support_complete": (
            support.get("rows") == 86
            and support.get("supported_rows") == 86
            and support.get("unsupported_rows") == 0
            and support.get("support_rate") == 1.0
            and support.get("birds_with_all_rows_supported") == 7
        ),
    }
    if not all(checks.values()):
        failed = sorted(name for name, value in checks.items() if not value)
        raise RuntimeError(f"M8 pair/raster audit gate failed: {failed}")
    return checks


def pseudonymize_bird_id(raw_bird_id: str) -> str:
    """Return the frozen deterministic M8 pseudonym for one individual."""
    payload = f"{STUDY_ID}::{raw_bird_id.strip()}".encode()
    return "m8-" + hashlib.sha256(payload).hexdigest()[:16]


def stable_observation_id(
    bird_pseudonym: str,
    timestamp: datetime,
    latitude: float,
    longitude: float,
) -> str:
    """Return a stable non-identifying key for one selected observation."""
    payload = "|".join(
        (
            bird_pseudonym,
            timestamp.isoformat(timespec="microseconds"),
            f"{latitude:.8f}",
            f"{longitude:.8f}",
        )
    )
    return "m8o-" + hashlib.sha256(payload.encode()).hexdigest()[:24]


def split_development_birds(
    raw_bird_ids: list[str],
    *,
    calibration_fraction: float,
    minimum_calibration_birds: int,
    minimum_training_birds: int,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Assign train/calibration roles using identifiers and a frozen hash only."""
    birds = sorted(set(str(value) for value in raw_bird_ids))
    if not 0.0 < calibration_fraction < 1.0:
        raise ValueError("calibration_fraction must be within (0, 1)")
    calibration_count = max(
        minimum_calibration_birds,
        math.ceil(calibration_fraction * len(birds)),
    )
    if len(birds) - calibration_count < minimum_training_birds:
        raise RuntimeError(
            "Insufficient development birds for the frozen train/calibration gate"
        )
    ranked = sorted(
        birds,
        key=lambda bird: (
            hashlib.sha256(f"{seed}::{bird}".encode()).hexdigest(),
            bird,
        ),
    )
    calibration = sorted(ranked[:calibration_count])
    training = sorted(ranked[calibration_count:])
    if set(training).intersection(calibration):
        raise RuntimeError("Development split roles overlap")
    return training, calibration


def nested_training_subsets(
    raw_bird_ids: list[str], *, budgets: list[int], seed: int
) -> dict[str, list[str]]:
    """Create frozen nested identifier-only training subsets."""
    birds = sorted(set(str(value) for value in raw_bird_ids))
    normalized = sorted(set(int(value) for value in budgets))
    if not normalized or normalized[0] <= 0 or normalized[-1] != len(birds):
        raise ValueError("Nested budgets must be positive and end at all birds")
    ranked = sorted(
        birds,
        key=lambda bird: (
            hashlib.sha256(f"{seed}::{bird}".encode()).hexdigest(),
            bird,
        ),
    )
    return {str(budget): sorted(ranked[:budget]) for budget in normalized}


def _week_midpoint(timestamp: datetime) -> datetime:
    calendar = timestamp.isocalendar()
    monday = datetime.combine(
        datetime.fromisocalendar(calendar.year, calendar.week, 1).date(),
        datetime.min.time(),
    )
    return monday + timedelta(days=3, hours=12)


def select_m8_weekly_observations(frame: pl.DataFrame) -> pl.DataFrame:
    """Select a row-order-invariant real observation nearest Thursday noon."""
    required = {
        "event-id",
        "individual-local-identifier",
        "timestamp",
        "location-long",
        "location-lat",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing weekly selection columns: {sorted(missing)}")
    working = frame.with_row_index("__weekly-row").sort(
        [
            "individual-local-identifier",
            "timestamp",
            "event-id",
            "location-long",
            "location-lat",
        ]
    )
    selected_rows: list[int] = []
    for bird in working.partition_by(
        "individual-local-identifier", maintain_order=True
    ):
        best: dict[tuple[int, int], tuple[Any, ...]] = {}
        for row in bird.select(
            "timestamp",
            "event-id",
            "location-long",
            "location-lat",
            "__weekly-row",
        ).iter_rows(named=True):
            timestamp = row["timestamp"]
            calendar = timestamp.isocalendar()
            key = (calendar.year, calendar.week)
            candidate = (
                abs((timestamp - _week_midpoint(timestamp)).total_seconds()),
                timestamp,
                str(row["event-id"]),
                float(row["location-long"]),
                float(row["location-lat"]),
                int(row["__weekly-row"]),
            )
            if key not in best or candidate < best[key]:
                best[key] = candidate
        selected_rows.extend(value[-1] for _, value in sorted(best.items()))
    selected = working.filter(pl.col("__weekly-row").is_in(selected_rows)).sort(
        ["individual-local-identifier", "timestamp", "event-id"]
    )
    timestamps = selected["timestamp"].to_list()
    return selected.drop("__weekly-row").with_columns(
        pl.Series(
            "iso_year",
            [value.isocalendar().year for value in timestamps],
            dtype=pl.Int32,
        ),
        pl.Series(
            "iso_week",
            [value.isocalendar().week for value in timestamps],
            dtype=pl.Int16,
        ),
    )


def add_consecutive_week_segments(frame: pl.DataFrame) -> pl.DataFrame:
    """Assign stable within-bird segments that never cross a missing ISO week."""
    working = frame.with_row_index("__segment-row").sort(
        ["individual-local-identifier", "timestamp", "event-id"]
    )
    segment_by_row: dict[int, int] = {}
    for bird in working.partition_by(
        "individual-local-identifier", maintain_order=True
    ):
        segment_index = 0
        previous_monday: datetime | None = None
        for row in bird.select("iso_year", "iso_week", "__segment-row").iter_rows(
            named=True
        ):
            monday = datetime.fromisocalendar(
                int(row["iso_year"]), int(row["iso_week"]), 1
            )
            if previous_monday is not None and (monday - previous_monday).days != 7:
                segment_index += 1
            segment_by_row[int(row["__segment-row"])] = segment_index
            previous_monday = monday
    return (
        working.with_columns(
            pl.col("__segment-row")
            .replace_strict(segment_by_row)
            .cast(pl.Int32)
            .alias("__segment-index")
        )
        .drop("__segment-row")
        .sort(["individual-local-identifier", "timestamp", "event-id"])
    )


def _valid_event_expression() -> pl.Expr:
    return (
        pl.col("individual-local-identifier").is_not_null()
        & pl.col("tag-local-identifier").is_not_null()
        & pl.col("event-id").is_not_null()
        & pl.col("timestamp").is_not_null()
        & pl.col("location-long").is_between(-180.0, 180.0, closed="both")
        & pl.col("location-lat").is_between(-90.0, 90.0, closed="both")
        & pl.col("visible").fill_null(True)
        & (pl.col("study-id") == STUDY_ID)
        & (pl.col("sensor-type-id") == SENSOR_TYPE_ID)
    )


def _normalize_target_events(path: Path) -> tuple[pl.DataFrame, dict[str, Any]]:
    raw = read_tracking_table(str(path))
    normalized, missing = normalize_tracking_events(raw)
    if missing:
        raise RuntimeError(f"Movebank events lack required columns: {missing}")
    target = normalized.filter(
        pl.col("individual-taxon-canonical-name") == SCIENTIFIC_NAME
    )
    invalid_timestamp_rows = target.filter(pl.col("timestamp").is_null()).height
    invalid_longitude_rows = target.filter(
        pl.col("location-long").is_null()
        | ~pl.col("location-long").is_between(-180.0, 180.0, closed="both")
    ).height
    invalid_latitude_rows = target.filter(
        pl.col("location-lat").is_null()
        | ~pl.col("location-lat").is_between(-90.0, 90.0, closed="both")
    ).height
    not_visible_rows = target.filter(
        pl.col("visible").eq(False).fill_null(False)
    ).height
    wrong_study_rows = target.filter(pl.col("study-id") != STUDY_ID).height
    wrong_sensor_rows = target.filter(pl.col("sensor-type-id") != SENSOR_TYPE_ID).height
    coordinate_rows = target.filter(
        pl.col("timestamp").is_not_null()
        & pl.col("location-long").is_between(-180.0, 180.0, closed="both")
        & pl.col("location-lat").is_between(-90.0, 90.0, closed="both")
    )
    missing_identifiers = coordinate_rows.filter(
        pl.col("individual-local-identifier").is_null()
        | pl.col("tag-local-identifier").is_null()
        | pl.col("event-id").is_null()
    ).height
    if missing_identifiers:
        raise RuntimeError(
            "Target-species coordinate rows lack bird, tag, or event identifiers"
        )
    valid = target.filter(_valid_event_expression())
    event_conflicts = (
        valid.group_by("event-id")
        .agg(
            pl.struct(
                "individual-local-identifier",
                "tag-local-identifier",
                "timestamp",
                "location-long",
                "location-lat",
            )
            .n_unique()
            .alias("variants")
        )
        .filter(pl.col("variants") > 1)
    )
    if event_conflicts.height:
        raise RuntimeError("A Movebank event ID maps to conflicting content")
    coordinate_conflicts = (
        valid.group_by("individual-local-identifier", "timestamp")
        .agg(
            pl.struct("location-long", "location-lat")
            .n_unique()
            .alias("coordinate_variants")
        )
        .filter(pl.col("coordinate_variants") > 1)
    )
    if coordinate_conflicts.height:
        raise RuntimeError("A bird timestamp maps to conflicting coordinates")
    event_deduplicated = valid.unique(
        subset=["event-id"], keep="first", maintain_order=True
    )
    deduplicated = event_deduplicated.unique(
        subset=[
            "individual-local-identifier",
            "timestamp",
            "location-long",
            "location-lat",
        ],
        keep="first",
        maintain_order=True,
    ).sort(["individual-local-identifier", "timestamp", "event-id"])
    profile = {
        "input_rows_all_taxa": raw.height,
        "target_species_rows": target.height,
        "valid_rows_before_deduplication": valid.height,
        "valid_unique_rows": deduplicated.height,
        "valid_unique_birds": deduplicated["individual-local-identifier"].n_unique(),
        "exact_duplicate_rows_removed": valid.height - deduplicated.height,
        "missing_identifier_coordinate_rows": missing_identifiers,
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "invalid_longitude_rows": invalid_longitude_rows,
        "invalid_latitude_rows": invalid_latitude_rows,
        "not_visible_rows": not_visible_rows,
        "wrong_study_rows": wrong_study_rows,
        "wrong_sensor_rows": wrong_sensor_rows,
        "event_id_conflicts": event_conflicts.height,
        "bird_timestamp_coordinate_conflicts": coordinate_conflicts.height,
        "minimum_timestamp": deduplicated["timestamp"].min().isoformat(),
        "maximum_timestamp": deduplicated["timestamp"].max().isoformat(),
    }
    return deduplicated.drop("__source-row"), profile


def _deployment_table(path: Path) -> pl.DataFrame:
    frame = pl.read_csv(path, infer_schema_length=10000, try_parse_dates=False)
    required = {
        "id",
        "local_identifier",
        "manipulation_type",
        "timestamp_start",
        "timestamp_end",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"Deployment table lacks columns: {sorted(missing)}")
    deployments = (
        frame.select(sorted(required))
        .with_columns(
            pl.col("id").cast(pl.String).alias("deployment-id"),
            pl.col("local_identifier")
            .cast(pl.String)
            .str.strip_chars()
            .alias("__deployment-key"),
            pl.col("manipulation_type")
            .cast(pl.String)
            .str.strip_chars()
            .str.to_lowercase()
            .alias("manipulation_group"),
            pl.col("timestamp_start")
            .cast(pl.String)
            .str.replace(r"(?:Z| UTC)$", "")
            .str.to_datetime(strict=False)
            .alias("__deployment-start"),
            pl.col("timestamp_end")
            .cast(pl.String)
            .str.replace(r"(?:Z| UTC)$", "")
            .str.to_datetime(strict=False)
            .alias("__deployment-end"),
        )
        .select(
            "deployment-id",
            "__deployment-key",
            "manipulation_group",
            "__deployment-start",
            "__deployment-end",
        )
    )
    duplicates = (
        deployments.group_by("__deployment-key").len().filter(pl.col("len") > 1)
    )
    if duplicates.height:
        raise RuntimeError("Deployment local identifiers are not one-to-one")
    if deployments["manipulation_group"].null_count():
        raise RuntimeError("Deployment manipulation type cannot be null")
    values = set(deployments["manipulation_group"].drop_nulls().to_list())
    if not values.issubset({"none", "reintroduction"}):
        raise RuntimeError(f"Unexpected manipulation types: {sorted(values)}")
    return deployments


def attach_deployment_metadata(
    events: pl.DataFrame, deployments: pl.DataFrame
) -> pl.DataFrame:
    """Map each event to exactly one deployment using the frozen compound key."""
    joined = (
        events.with_columns(
            (
                pl.col("tag-local-identifier")
                + pl.lit("_")
                + pl.col("individual-local-identifier")
            ).alias("__deployment-key")
        )
        .join(deployments, on="__deployment-key", how="left")
        .with_columns(
            (
                pl.col("deployment-id").is_not_null()
                & (
                    pl.col("__deployment-start").is_null()
                    | (pl.col("timestamp") >= pl.col("__deployment-start"))
                )
                & (
                    pl.col("__deployment-end").is_null()
                    | (pl.col("timestamp") <= pl.col("__deployment-end"))
                )
            ).alias("__deployment-valid")
        )
    )
    if joined.height != events.height:
        raise RuntimeError("Deployment join changed the event row count")
    if joined.filter(~pl.col("__deployment-valid")).height:
        raise RuntimeError("Events lack a unique temporally valid deployment")
    mixed = (
        joined.group_by("individual-local-identifier")
        .agg(pl.col("manipulation_group").n_unique().alias("groups"))
        .filter(pl.col("groups") != 1)
    )
    if mixed.height:
        raise RuntimeError("An individual maps to mixed manipulation groups")
    return joined.drop(
        "__deployment-key",
        "__deployment-start",
        "__deployment-end",
        "__deployment-valid",
    )


def _weekly_profile(frame: pl.DataFrame) -> dict[str, Any]:
    counts = frame.group_by("individual-local-identifier").len()["len"]
    adjacent_pairs = 0
    consecutive_pairs = 0
    for bird in frame.sort(["individual-local-identifier", "timestamp"]).partition_by(
        "individual-local-identifier", maintain_order=True
    ):
        iso_values = bird.select("iso_year", "iso_week").iter_rows()
        mondays = [
            datetime.fromisocalendar(int(year), int(week), 1)
            for year, week in iso_values
        ]
        for left, right in zip(mondays[:-1], mondays[1:], strict=True):
            adjacent_pairs += 1
            consecutive_pairs += (right - left).days == 7
    return {
        "rows": frame.height,
        "birds": frame["individual-local-identifier"].n_unique(),
        "weeks_per_bird": {
            "minimum": int(counts.min()),
            "median": float(counts.median()),
            "maximum": int(counts.max()),
        },
        "adjacent_week_pairs": adjacent_pairs,
        "consecutive_week_pairs": consecutive_pairs,
        "nonconsecutive_week_pairs": adjacent_pairs - consecutive_pairs,
        "interpolation": False,
    }


def trajectory_window_count(
    point_count: int,
    *,
    sequence_length: int,
    stride: int,
    min_sequence_length: int,
) -> int:
    """Mirror the predictor dataset's deterministic window-count contract."""
    if point_count < min_sequence_length + 1:
        return 0
    max_start = point_count - min_sequence_length - 1
    starts = list(range(0, max(max_start + 1, 0), stride))
    tail_start = max(0, point_count - sequence_length - 1)
    if tail_start not in starts:
        starts.append(tail_start)
    return sum(
        min(start + sequence_length + 1, point_count) - start - 1 >= min_sequence_length
        for start in set(starts)
    )


def training_budget_profile(
    public_development: pl.DataFrame,
    pseudonymous_bird_ids: list[str],
    *,
    sequence_length: int,
    stride: int,
    min_sequence_length: int,
) -> dict[str, int]:
    """Summarize whether every nominal training bird yields safe windows."""
    subset = public_development.filter(
        (pl.col("cohort_role") == "training")
        & pl.col("individual-local-identifier").is_in(pseudonymous_bird_ids)
    )
    lengths = subset.group_by(
        "individual-local-identifier", "trajectory-segment-id"
    ).len()
    usable = lengths.filter(pl.col("len") >= min_sequence_length + 1)
    windows = sum(
        trajectory_window_count(
            int(length),
            sequence_length=sequence_length,
            stride=stride,
            min_sequence_length=min_sequence_length,
        )
        for length in lengths["len"].to_list()
    )
    return {
        "birds": subset["individual-local-identifier"].n_unique(),
        "rows": subset.height,
        "segments": lengths.height,
        "usable_segments": usable.height,
        "birds_with_usable_windows": usable["individual-local-identifier"].n_unique(),
        "predictor_windows": windows,
    }


def segment_contract(frame: pl.DataFrame) -> dict[str, int | bool]:
    """Prove every segment is consecutive and every missing week starts one."""
    if "__segment-index" not in frame.columns:
        raise ValueError("Segmented frame lacks __segment-index")
    invalid_within_segment_pairs = 0
    for segment in frame.sort(
        ["individual-local-identifier", "timestamp"]
    ).partition_by(
        "individual-local-identifier", "__segment-index", maintain_order=True
    ):
        mondays = [
            datetime.fromisocalendar(int(year), int(week), 1)
            for year, week in segment.select("iso_year", "iso_week").iter_rows()
        ]
        invalid_within_segment_pairs += sum(
            (right - left).days != 7
            for left, right in zip(mondays[:-1], mondays[1:], strict=True)
        )
    weekly = _weekly_profile(frame)
    actual_segments = (
        frame.select("individual-local-identifier", "__segment-index").unique().height
    )
    expected_segments = weekly["birds"] + weekly["nonconsecutive_week_pairs"]
    return {
        "actual_segments": actual_segments,
        "expected_segments": expected_segments,
        "invalid_within_segment_pairs": invalid_within_segment_pairs,
        "passed": (
            invalid_within_segment_pairs == 0 and actual_segments == expected_segments
        ),
    }


def _string_leaves(value: Any) -> set[str]:
    if isinstance(value, str):
        return {value}
    if isinstance(value, dict):
        return set().union(*(_string_leaves(item) for item in value.values()))
    if isinstance(value, list):
        return set().union(*(_string_leaves(item) for item in value))
    return set()


def _canonical_weekly(frame: pl.DataFrame) -> pl.DataFrame:
    columns = [
        "event-id",
        "individual-local-identifier",
        "tag-local-identifier",
        "timestamp",
        "location-long",
        "location-lat",
        "iso_year",
        "iso_week",
    ]
    return (
        frame.select(columns)
        .with_columns(
            pl.col("event-id").cast(pl.String),
            pl.col("individual-local-identifier").cast(pl.String),
            pl.col("tag-local-identifier").cast(pl.String),
            pl.col("timestamp").cast(pl.Datetime("us")),
            pl.col("location-long").cast(pl.Float64),
            pl.col("location-lat").cast(pl.Float64),
            pl.col("iso_year").cast(pl.Int32),
            pl.col("iso_week").cast(pl.Int16),
        )
        .sort(["individual-local-identifier", "timestamp", "event-id"])
    )


def _set_digest(values: set[str] | list[str]) -> str:
    payload = "\n".join(sorted(str(value) for value in values)).encode()
    return hashlib.sha256(payload).hexdigest()


def _overlap_count(left: pl.DataFrame, right: pl.DataFrame, columns: list[str]) -> int:
    return (
        left.select(columns)
        .unique()
        .join(
            right.select(columns).unique(),
            on=columns,
            how="inner",
        )
        .height
    )


def _public_frame(
    frame: pl.DataFrame,
    roles: dict[str, str],
) -> pl.DataFrame:
    raw_birds = frame["individual-local-identifier"].unique().to_list()
    pseudonyms = {bird: pseudonymize_bird_id(str(bird)) for bird in raw_birds}
    if len(set(pseudonyms.values())) != len(pseudonyms):
        raise RuntimeError("M8 bird pseudonym collision")
    public = frame.with_columns(
        pl.col("individual-local-identifier")
        .replace_strict(pseudonyms)
        .alias("individual-local-identifier")
    )
    public = public.with_columns(
        pl.col("individual-local-identifier")
        .replace_strict({pseudonyms[bird]: roles[str(bird)] for bird in raw_birds})
        .alias("cohort_role"),
        pl.lit(SPECIES_CODE).alias("birdflow_species"),
    )
    segment_ids = [
        (f"{row['individual-local-identifier']}-seg{int(row['__segment-index']):03d}")
        for row in public.select(
            "individual-local-identifier", "__segment-index"
        ).iter_rows(named=True)
    ]
    observation_ids = [
        stable_observation_id(
            str(row["individual-local-identifier"]),
            row["timestamp"],
            float(row["location-lat"]),
            float(row["location-long"]),
        )
        for row in public.select(
            "individual-local-identifier",
            "timestamp",
            "location-lat",
            "location-long",
        ).iter_rows(named=True)
    ]
    return (
        public.with_columns(
            pl.Series("m8_observation_id", observation_ids, dtype=pl.String),
            pl.Series("trajectory-segment-id", segment_ids, dtype=pl.String),
        )
        .with_columns(pl.col("m8_observation_id").alias("event-id"))
        .select(list(PUBLIC_COLUMNS))
        .sort(["individual-local-identifier", "timestamp"])
    )


def _verify_download_manifest(
    manifest: dict[str, Any],
    directory: Path,
    *,
    post_release_only: bool,
) -> dict[str, bool]:
    files = manifest.get("files") or {}
    file_keys_exact = set(files) == EXPECTED_DOWNLOAD_FILES
    file_hashes_match = file_keys_exact
    file_bytes_match = file_keys_exact
    for name in EXPECTED_DOWNLOAD_FILES:
        record = files.get(name) or {}
        path = directory / f"{name}.csv"
        if not path.is_file() or _sha256(path) != record.get("sha256"):
            file_hashes_match = False
        if (
            not path.is_file()
            or not isinstance(record.get("bytes"), int)
            or path.stat().st_size != record.get("bytes")
        ):
            file_bytes_match = False
    access = manifest.get("study_access") or {}
    checks = {
        "status_downloaded": manifest.get("status") == "DOWNLOADED",
        "event_scope_matches": (
            manifest.get("event_scope", {}).get("post_release_only")
            is post_release_only
        ),
        "study_id_matches": str(manifest.get("study_id")) == STUDY_ID,
        "sensor_type_matches": str(manifest.get("sensor_type_id")) == SENSOR_TYPE_ID,
        "license_is_cc_by_nc": access.get("license_type") == "CC_BY_NC",
        "authentication_not_serialized": (
            manifest.get("authentication_serialized") is False
        ),
        "manifest_file_keys_exact": file_keys_exact,
        "manifest_file_bytes_match": file_bytes_match,
        "manifest_file_hashes_match": file_hashes_match,
    }
    scope = manifest.get("event_scope") or {}
    if post_release_only:
        checks["frozen_scope_start_matches"] = (
            scope.get("timestamp_start") == "20260415000000000"
        )
        checks["release_cutoff_matches"] = (
            manifest.get("birdflow_release_cutoff") == "2026-04-15"
        )
    else:
        checks["full_scope_start_matches"] = (
            scope.get("timestamp_start") == "20180101000000000"
        )
        checks["full_scope_end_matches"] = (
            scope.get("timestamp_end_exclusive") == "20260719000000000"
        )
        checks["full_scope_chunk_days_match"] = scope.get("chunk_days") == 180
        chunks = manifest.get("event_chunks") or []
        checks["full_scope_chunk_count_matches"] = len(chunks) == 18
        chunk_hashes_match = True
        expected_names = [f"events_{index:04d}.csv" for index in range(18)]
        actual_names: list[str] = []
        for record in chunks:
            name = Path(record["path"]).name
            path = directory / "event_chunks" / name
            actual_names.append(name)
            if (
                not path.is_file()
                or path.stat().st_size != int(record["bytes"])
                or _sha256(path) != record["sha256"]
            ):
                chunk_hashes_match = False
        checks["full_scope_chunk_names_match"] = actual_names == expected_names
        checks["full_scope_chunk_hashes_match"] = chunk_hashes_match
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full-dir",
        type=Path,
        default=Path("data/external/movebank/bald_eagle_430263960_full"),
    )
    parser.add_argument(
        "--frozen-dir",
        type=Path,
        default=Path("data/external/movebank/bald_eagle_430263960"),
    )
    parser.add_argument(
        "--frozen-weekly",
        type=Path,
        default=Path("data/derived/m8_bald_eagle_weekly.parquet"),
    )
    parser.add_argument(
        "--pair-audit",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_PAIR_AUDIT.json"),
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/m8_bald_eagle_paper_protocol.json"),
    )
    parser.add_argument(
        "--development-output",
        type=Path,
        default=Path("data/derived/m8_bald_eagle_development_weekly.parquet"),
    )
    parser.add_argument(
        "--test-output",
        type=Path,
        default=Path("data/derived/m8_bald_eagle_external_test_weekly.parquet"),
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_COHORT_AUDIT.json"),
    )
    args = parser.parse_args()

    required_paths = [
        args.full_dir / "events.csv",
        args.full_dir / "deployment.csv",
        args.full_dir / "individual.csv",
        args.full_dir / "tag.csv",
        args.full_dir / "study.csv",
        args.full_dir / "download_manifest.json",
        args.frozen_dir / "events.csv",
        args.frozen_dir / "deployment.csv",
        args.frozen_dir / "individual.csv",
        args.frozen_dir / "tag.csv",
        args.frozen_dir / "study.csv",
        args.frozen_dir / "download_manifest.json",
        args.frozen_weekly,
        args.pair_audit,
        args.protocol,
    ]
    missing = [str(path) for path in required_paths if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing M8 cohort inputs: " + ", ".join(missing))

    protocol = _load_json(args.protocol)
    protocol_binding_checks = _verify_protocol(protocol)
    firewall = protocol["data_firewall"]
    full_manifest = _load_json(args.full_dir / "download_manifest.json")
    frozen_manifest = _load_json(args.frozen_dir / "download_manifest.json")
    provenance_checks = {
        "full": _verify_download_manifest(
            full_manifest, args.full_dir, post_release_only=False
        ),
        "frozen_test": _verify_download_manifest(
            frozen_manifest, args.frozen_dir, post_release_only=True
        ),
    }
    if not all(
        value for checks in provenance_checks.values() for value in checks.values()
    ):
        raise RuntimeError("Movebank download provenance gate failed")
    if frozen_manifest.get("birdflow_release_cutoff") != "2026-04-15":
        raise RuntimeError("Frozen test release cutoff changed")

    pair_audit = _load_json(args.pair_audit)
    pair_audit_checks = _verify_pair_audit(
        pair_audit,
        current_movebank_manifest_sha256=_sha256(
            args.frozen_dir / "download_manifest.json"
        ),
    )
    expected_weekly_hash = pair_audit["candidate_weekly_artifact"]["sha256"]
    if _sha256(args.frozen_weekly) != expected_weekly_hash:
        raise RuntimeError("Frozen M8 weekly test artifact hash changed")

    full_events, full_profile = _normalize_target_events(args.full_dir / "events.csv")
    frozen_events, frozen_profile = _normalize_target_events(
        args.frozen_dir / "events.csv"
    )
    active_birds = set(frozen_events["individual-local-identifier"].unique().to_list())
    active_tags = set(frozen_events["tag-local-identifier"].unique().to_list())

    test_source = frozen_events.filter(pl.col("timestamp") >= EXTERNAL_TEST_START)
    test_coverage = (
        test_source.with_columns(
            pl.col("timestamp").dt.iso_year().alias("iso_year"),
            pl.col("timestamp").dt.week().alias("iso_week"),
        )
        .select("individual-local-identifier", "iso_year", "iso_week")
        .unique()
        .group_by("individual-local-identifier")
        .len()
    )
    eligible_test_birds = set(
        test_coverage.filter(
            pl.col("len") >= int(firewall["minimum_unique_iso_weeks_per_bird"])
        )["individual-local-identifier"].to_list()
    )
    test_events = test_source.filter(
        pl.col("individual-local-identifier").is_in(eligible_test_birds)
    )
    recomputed_test_weekly = select_m8_weekly_observations(test_events)
    if recomputed_test_weekly.filter(pl.col("iso_week") == 53).height:
        raise RuntimeError("Frozen external test contains ISO week 53")
    frozen_weekly = pl.read_parquet(args.frozen_weekly)
    test_reconciliation_exact = _canonical_weekly(recomputed_test_weekly).equals(
        _canonical_weekly(frozen_weekly)
    )
    if not test_reconciliation_exact:
        raise RuntimeError("Recomputed external test differs from frozen weekly data")
    recomputed_test_weekly = add_consecutive_week_segments(recomputed_test_weekly)
    test_segment_contract = segment_contract(recomputed_test_weekly)
    if not test_segment_contract["passed"]:
        raise RuntimeError("External-test segment contract failed")

    full_deployments = _deployment_table(args.full_dir / "deployment.csv")
    frozen_deployments = _deployment_table(args.frozen_dir / "deployment.csv")
    recomputed_test_weekly = attach_deployment_metadata(
        recomputed_test_weekly, frozen_deployments
    )
    test_profile = _weekly_profile(recomputed_test_weekly)
    test_groups = {
        group: int(count)
        for group, count in recomputed_test_weekly.select(
            "individual-local-identifier", "manipulation_group"
        )
        .unique()
        .group_by("manipulation_group")
        .len()
        .sort("manipulation_group")
        .iter_rows()
    }
    expected_test = {
        "birds": 7,
        "rows": 86,
        "minimum": 10,
        "median": 12.0,
        "maximum": 14,
        "consecutive_pairs": 79,
        "groups": {"none": 4, "reintroduction": 3},
    }
    if (
        test_profile["birds"] != expected_test["birds"]
        or test_profile["rows"] != expected_test["rows"]
        or test_profile["weeks_per_bird"]["minimum"] != expected_test["minimum"]
        or test_profile["weeks_per_bird"]["median"] != expected_test["median"]
        or test_profile["weeks_per_bird"]["maximum"] != expected_test["maximum"]
        or test_profile["consecutive_week_pairs"] != expected_test["consecutive_pairs"]
        or test_groups != expected_test["groups"]
    ):
        raise RuntimeError("External test golden regression changed")

    tag_contaminated_birds = set(
        full_events.filter(pl.col("tag-local-identifier").is_in(active_tags))[
            "individual-local-identifier"
        ].unique()
    )
    excluded_birds = active_birds.union(tag_contaminated_birds)
    development_events = full_events.filter(
        (pl.col("timestamp") < DEVELOPMENT_CUTOFF)
        & ~pl.col("individual-local-identifier").is_in(excluded_birds)
    )
    development_events = attach_deployment_metadata(
        development_events, full_deployments
    )
    test_deployment_ids = set(
        recomputed_test_weekly["deployment-id"].unique().to_list()
    )
    overlap_checks = {
        "bird_ids": _overlap_count(
            development_events,
            recomputed_test_weekly,
            ["individual-local-identifier"],
        ),
        "tag_ids": _overlap_count(
            development_events,
            recomputed_test_weekly,
            ["tag-local-identifier"],
        ),
        "event_ids": _overlap_count(
            development_events,
            test_events,
            ["event-id"],
        ),
        "exact_timestamp_coordinates": _overlap_count(
            development_events,
            test_events,
            ["timestamp", "location-long", "location-lat"],
        ),
        "deployment_ids": len(
            set(development_events["deployment-id"].unique().to_list()).intersection(
                test_deployment_ids
            )
        ),
        "development_rows_at_or_after_cutoff": development_events.filter(
            pl.col("timestamp") >= DEVELOPMENT_CUTOFF
        ).height,
    }
    if any(overlap_checks.values()):
        raise RuntimeError(f"M8 whole-bird firewall failed: {overlap_checks}")

    development_weekly = select_m8_weekly_observations(development_events)
    development_week_53_rows = development_weekly.filter(
        pl.col("iso_week") == 53
    ).height
    development_weekly = development_weekly.filter(pl.col("iso_week") != 53)
    development_coverage = (
        development_weekly.group_by("individual-local-identifier")
        .len()
        .filter(pl.col("len") >= int(firewall["minimum_unique_iso_weeks_per_bird"]))
    )
    eligible_development_birds = sorted(
        development_coverage["individual-local-identifier"].to_list()
    )
    development_weekly = development_weekly.filter(
        pl.col("individual-local-identifier").is_in(eligible_development_birds)
    )
    development_weekly = add_consecutive_week_segments(development_weekly)
    development_segment_contract = segment_contract(development_weekly)
    if not development_segment_contract["passed"]:
        raise RuntimeError("Development segment contract failed")
    training, calibration = split_development_birds(
        eligible_development_birds,
        calibration_fraction=float(firewall["calibration_fraction"]),
        minimum_calibration_birds=int(firewall["minimum_calibration_birds"]),
        minimum_training_birds=int(firewall["minimum_training_birds"]),
        seed=SPLIT_SEED,
    )
    subset_budgets = [
        int(value) for value in protocol["predictor"]["nested_training_bird_budgets"]
    ]
    nested_subsets = nested_training_subsets(
        training,
        budgets=subset_budgets,
        seed=int(protocol["predictor"]["nested_subset_seed"]),
    )
    roles = {
        **{bird: "training" for bird in training},
        **{bird: "calibration" for bird in calibration},
    }
    test_roles = {bird: "external_test" for bird in eligible_test_birds}

    public_development = _public_frame(development_weekly, roles)
    public_test = _public_frame(recomputed_test_weekly, test_roles)
    if set(public_development["individual-local-identifier"]).intersection(
        public_test["individual-local-identifier"]
    ):
        raise RuntimeError("Pseudonymous development/test roles overlap")
    output_schema_exact = (
        tuple(public_development.columns) == PUBLIC_COLUMNS
        and tuple(public_test.columns) == PUBLIC_COLUMNS
    )
    observation_ids_unique = (
        public_development["m8_observation_id"].n_unique() == public_development.height
        and public_test["m8_observation_id"].n_unique() == public_test.height
        and not set(public_development["m8_observation_id"]).intersection(
            set(public_test["m8_observation_id"])
        )
    )
    public_bird_ids = [
        *public_development["individual-local-identifier"].to_list(),
        *public_test["individual-local-identifier"].to_list(),
    ]
    public_observation_ids = [
        *public_development["m8_observation_id"].to_list(),
        *public_test["m8_observation_id"].to_list(),
    ]
    identifier_prefixes_valid = (
        all(str(value).startswith("m8-") for value in public_bird_ids)
        and all(str(value).startswith("m8o-") for value in public_observation_ids)
        and public_development["event-id"].equals(
            public_development["m8_observation_id"]
        )
        and public_test["event-id"].equals(public_test["m8_observation_id"])
    )
    predictor = protocol["predictor"]
    budget_profiles = {
        str(budget): training_budget_profile(
            public_development,
            [pseudonymize_bird_id(bird) for bird in nested_subsets[str(budget)]],
            sequence_length=int(predictor["sequence_length"]),
            stride=int(predictor["stride"]),
            min_sequence_length=int(predictor["min_sequence_length"]),
        )
        for budget in subset_budgets
    }
    expected_budget_profiles = predictor["expected_training_budget_profiles"]
    if budget_profiles != expected_budget_profiles:
        raise RuntimeError(
            f"Frozen M8 training-budget window profile changed: {budget_profiles}"
        )
    args.development_output.parent.mkdir(parents=True, exist_ok=True)
    args.test_output.parent.mkdir(parents=True, exist_ok=True)
    public_development.write_parquet(args.development_output)
    public_test.write_parquet(args.test_output)

    manipulation_by_role = (
        pl.concat([public_development, public_test], how="vertical")
        .select(
            "individual-local-identifier",
            "cohort_role",
            "manipulation_group",
        )
        .unique()
        .group_by("cohort_role", "manipulation_group")
        .len()
        .sort(["cohort_role", "manipulation_group"])
        .to_dicts()
    )
    hard_gates = {
        "download_provenance_passed": True,
        "frozen_weekly_hash_matches": True,
        "test_weekly_recomputation_exact": test_reconciliation_exact,
        "test_golden_regression_matches": True,
        "whole_bird_tag_event_spatiotemporal_deployment_overlap_zero": (
            not any(overlap_checks.values())
        ),
        "development_week_53_removed": True,
        "external_test_week_53_zero": True,
        "training_windows_have_explicit_consecutive_week_segments": (
            development_segment_contract["passed"] is True
            and test_segment_contract["passed"] is True
        ),
        "minimum_training_birds_met": (
            len(training) >= int(firewall["minimum_training_birds"])
        ),
        "minimum_calibration_birds_met": (
            len(calibration) >= int(firewall["minimum_calibration_birds"])
        ),
        "tracking_scarcity_budgets_are_nested": all(
            set(nested_subsets[str(left)]).issubset(nested_subsets[str(right)])
            for left, right in zip(subset_budgets[:-1], subset_budgets[1:], strict=True)
        ),
        "every_nominal_training_bird_has_usable_windows": all(
            profile["birds"] == int(budget)
            and profile["birds_with_usable_windows"] == int(budget)
            and profile["predictor_windows"] > 0
            for budget, profile in budget_profiles.items()
        ),
        "training_budget_profiles_match_frozen_golden": (
            budget_profiles == expected_budget_profiles
        ),
        "raw_identifiers_removed_from_outputs": (
            "tag-local-identifier" not in public_development.columns
            and "tag-local-identifier" not in public_test.columns
        ),
        "output_schema_exact": output_schema_exact,
        "observation_ids_globally_unique": observation_ids_unique,
        "identifier_prefixes_and_event_alias_valid": identifier_prefixes_valid,
        "performance_labels_scored": False,
    }
    if not all(
        value for key, value in hard_gates.items() if key != "performance_labels_scored"
    ):
        raise RuntimeError("M8 cohort hard gate failed")

    report = {
        "schema_version": 1,
        "milestone": "M8",
        "status": "READY_FOR_BIRDFLOW_REBUILD_AND_METHOD_FREEZE",
        "paper_eligible": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "protocol": {
            "study_id": STUDY_ID,
            "species_code": SPECIES_CODE,
            "scientific_name": SCIENTIFIC_NAME,
            "development_cutoff": DEVELOPMENT_CUTOFF.isoformat() + "Z",
            "external_test_start": EXTERNAL_TEST_START.isoformat() + "Z",
            "weekly_rule": (
                "nearest real observation to Thursday 12:00 UTC; stable "
                "timestamp/event/coordinate tie break; no interpolation"
            ),
            "sequence_segmentation": (
                "new trajectory segment at every non-consecutive ISO week"
            ),
            "primary_estimand": protocol["inference"]["primary_endpoint"],
            "claim_scope": protocol["claim_boundary"]["primary_claim_scope"],
            "general_wild_claim_allowed": False,
        },
        "provenance_checks": provenance_checks,
        "protocol_binding_checks": protocol_binding_checks,
        "pair_audit_checks": pair_audit_checks,
        "source_profiles": {
            "full_history": full_profile,
            "frozen_post_release": frozen_profile,
        },
        "test_lock": {
            "active_birds_excluded_from_development": len(active_birds),
            "eligible_external_test_birds": len(eligible_test_birds),
            "bird_set_digest": _set_digest(eligible_test_birds),
            "weekly": test_profile,
            "manipulation_groups": test_groups,
            "frozen_recomputation_exact": test_reconciliation_exact,
            "performance_labels_scored": False,
        },
        "development_firewall": {
            "events_before_weekly_selection": development_events.height,
            "birds_before_weekly_gate": development_events[
                "individual-local-identifier"
            ].n_unique(),
            "post_release_active_birds_excluded": len(active_birds),
            "tag_contaminated_birds_excluded": len(tag_contaminated_birds),
            "overlap_counts": overlap_checks,
        },
        "weekly_profile": {
            "development": _weekly_profile(development_weekly),
            "external_test": test_profile,
            "development_week_53_rows_removed": development_week_53_rows,
            "development_segments": public_development[
                "trajectory-segment-id"
            ].n_unique(),
            "external_test_segments": public_test["trajectory-segment-id"].n_unique(),
            "development_segment_contract": development_segment_contract,
            "external_test_segment_contract": test_segment_contract,
        },
        "split": {
            "seed": SPLIT_SEED,
            "selection_features": ["raw individual identifier"],
            "coordinates_used": False,
            "manipulation_used": False,
            "token_labels_used": False,
            "training_birds": len(training),
            "calibration_birds": len(calibration),
            "external_test_birds": len(eligible_test_birds),
            "training_set_digest": _set_digest(
                {pseudonymize_bird_id(bird) for bird in training}
            ),
            "calibration_set_digest": _set_digest(
                {pseudonymize_bird_id(bird) for bird in calibration}
            ),
            "external_test_set_digest": _set_digest(
                {pseudonymize_bird_id(bird) for bird in eligible_test_birds}
            ),
            "nested_training_subsets": {
                budget: {
                    "birds": len(birds),
                    "pseudonymous_bird_ids": sorted(
                        pseudonymize_bird_id(bird) for bird in birds
                    ),
                    "pseudonymous_set_digest": _set_digest(
                        {pseudonymize_bird_id(bird) for bird in birds}
                    ),
                }
                for budget, birds in nested_subsets.items()
            },
            "training_budget_profiles": budget_profiles,
        },
        "manipulation": {
            "counts_by_role_and_group": manipulation_by_role,
            "primary_population": "all frozen eligible study birds",
            "metadata_recorded_non_manipulated_test_birds": test_groups["none"],
            "sensitivity_only": True,
            "wild_population_confirmatory_claim_allowed": False,
        },
        "hard_gates": hard_gates,
        "generation": {
            "cohort_script": _record(Path(__file__)),
            "tracking_quality_module": _record(
                PROJECT_ROOT / "src/evaluation/tracking_data_quality.py"
            ),
            "protocol": _record(args.protocol),
            "python": platform.python_version(),
            "polars": pl.__version__,
        },
        "inputs": [_record(path) for path in required_paths],
        "artifacts": {
            "development": {
                **_record(args.development_output),
                "rows": public_development.height,
                "birds": public_development["individual-local-identifier"].n_unique(),
                "contains_external_test": False,
            },
            "external_test": {
                **_record(args.test_output),
                "rows": public_test.height,
                "birds": public_test["individual-local-identifier"].n_unique(),
                "training_process_access_allowed": False,
            },
        },
        "privacy": {
            "deterministic_pseudonyms": True,
            "raw_to_pseudonym_mapping_serialized": False,
            "raw_bird_tag_event_identifiers_in_outputs": False,
            "credentials_serialized": False,
        },
    }
    content_identity = hashlib.sha256(
        json.dumps(
            {key: value for key, value in report.items() if key != "created_at"},
            ensure_ascii=False,
            sort_keys=True,
            allow_nan=False,
        ).encode()
    ).hexdigest()
    report["content_identity_sha256_excluding_created_at"] = content_identity
    serialized = (
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    raw_birds = set(full_events["individual-local-identifier"].to_list())
    if any(str(bird) in serialized for bird in raw_birds):
        raise RuntimeError("Raw bird identifier leaked into public cohort report")
    raw_identifiers = {
        *raw_birds,
        *full_events["tag-local-identifier"].to_list(),
        *full_events["event-id"].to_list(),
        *full_deployments["deployment-id"].to_list(),
    }
    exact_leaks = {str(value) for value in raw_identifiers}.intersection(
        _string_leaves(report)
    )
    if exact_leaks:
        raise RuntimeError("Raw tracking identifier leaked into cohort report")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(serialized, encoding="utf-8")
    print(
        "M8 cohort ready: "
        f"{len(training)} train / {len(calibration)} calibration / "
        f"{len(eligible_test_birds)} external test birds"
    )
    print(f"Audit written to {args.report}")


if __name__ == "__main__":
    main()
