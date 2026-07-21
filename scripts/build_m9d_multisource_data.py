#!/usr/bin/env python3
"""Build source-only M9d trajectory artifacts under the frozen admission rules."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from scripts.build_m8_bald_eagle_cohort import (
    add_consecutive_week_segments,
    segment_contract,
)
from scripts.prepare_weekly_tracking import select_weekly_observations
from src.models.kronos_spatial import KronosSpatialTokenizer
from src.models.kronos_spatial_data import encode_spatial_dataframe
from src.models.trajectory_prediction_data import TrajectoryPredictionDataset


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _require_record(expected: dict[str, Any]) -> Path:
    path = PROJECT_ROOT / expected["path"]
    actual = _record(path)
    if actual["bytes"] != expected["bytes"] or actual["sha256"] != expected["sha256"]:
        raise RuntimeError(f"Frozen source input changed: {expected['path']}")
    return path


def _false_or_null(name: str) -> pl.Expr:
    return (
        pl.col(name)
        .cast(pl.String, strict=False)
        .str.to_lowercase()
        .fill_null("false")
        .eq("false")
    )


def filter_tracking_events(
    frame: pl.DataFrame, *, scientific_name: str
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Apply frozen event filters and return inspectable exclusion counts."""
    required = {
        "event-id",
        "visible",
        "timestamp",
        "location-long",
        "location-lat",
        "individual-taxon-canonical-name",
        "individual-local-identifier",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"raw source is missing columns: {sorted(missing)}")
    flags = [
        name
        for name in (
            "algorithm-marked-outlier",
            "import-marked-outlier",
            "manually-marked-outlier",
        )
        if name in frame.columns
    ]
    target = frame.filter(pl.col("individual-taxon-canonical-name") == scientific_name)
    visible = target.filter(pl.col("visible").fill_null(False))
    complete = visible.drop_nulls(
        [
            "timestamp",
            "location-long",
            "location-lat",
            "individual-local-identifier",
        ]
    )
    geodetic = complete.filter(
        pl.col("location-lat").is_between(-90.0, 90.0, closed="both")
        & pl.col("location-long").is_between(-180.0, 180.0, closed="both")
    )
    filtered = geodetic.filter(
        pl.all_horizontal([_false_or_null(name) for name in flags])
    )
    report = {
        "raw_rows": frame.height,
        "duplicate_event_id_rows": frame.height - frame["event-id"].n_unique(),
        "non_target_species_rows": frame.height - target.height,
        "target_species_rows": target.height,
        "invisible_or_null_rows": target.height - visible.height,
        "required_null_rows": visible.height - complete.height,
        "invalid_geodetic_rows": complete.height - geodetic.height,
        "outlier_flagged_rows": geodetic.height - filtered.height,
        "accepted_event_rows": filtered.height,
        "accepted_birds": filtered["individual-local-identifier"].n_unique(),
    }
    return filtered, report


def _validation_birds(
    usable_birds: list[str], *, source_key: str, salt: str
) -> list[str]:
    count = min(10, max(2, math.floor(0.2 * len(usable_birds))))
    if len(usable_birds) - count < 2:
        raise RuntimeError(f"Source {source_key} has too few usable training birds")
    return sorted(
        usable_birds,
        key=lambda bird: hashlib.sha256(
            f"{salt}{source_key}::{bird}".encode()
        ).hexdigest(),
    )[:count]


def _pseudonym(raw_id: object, *, source_key: str, salt: str) -> str:
    digest = hashlib.sha256(
        f"{salt}{source_key}::{str(raw_id).strip()}".encode()
    ).hexdigest()
    return f"m9d-{source_key}-{digest[:16]}"


def _dataset(frame: pl.DataFrame) -> TrajectoryPredictionDataset:
    return TrajectoryPredictionDataset(
        frame,
        sequence_length=64,
        stride=32,
        min_sequence_length=4,
        sequence_group_column="trajectory-segment-id",
    )


def _transition_set(frame: pl.DataFrame) -> set[tuple[int, int, int, int]]:
    values: set[tuple[int, int, int, int]] = set()
    for segment in frame.partition_by("trajectory-segment-id"):
        ordered = segment.sort("timestamp")
        coarse = [int(value) for value in ordered["spatial_coarse_id"].to_list()]
        fine = [int(value) for value in ordered["spatial_fine_id"].to_list()]
        values.update(
            (coarse[index], fine[index], coarse[index + 1], fine[index + 1])
            for index in range(len(coarse) - 1)
        )
    return values


def build_source(
    protocol: dict[str, Any], source: dict[str, Any], tokenizer: KronosSpatialTokenizer
) -> tuple[pl.DataFrame, dict[str, Any]]:
    raw_path = _require_record(source["raw_gps"])
    _require_record(source["readme"])
    _require_record(source["reference_data"])
    selected_columns = [
        "event-id",
        "visible",
        "timestamp",
        "location-long",
        "location-lat",
        "algorithm-marked-outlier",
        "import-marked-outlier",
        "manually-marked-outlier",
        "individual-taxon-canonical-name",
        "tag-local-identifier",
        "individual-local-identifier",
        "study-name",
    ]
    schema_names = (
        pl.scan_csv(raw_path, infer_schema_length=10000).collect_schema().names()
    )
    raw = pl.read_csv(
        raw_path,
        columns=[name for name in selected_columns if name in schema_names],
        infer_schema_length=10000,
        try_parse_dates=True,
    )
    accepted, quality = filter_tracking_events(
        raw, scientific_name=str(source["scientific_name"])
    )
    weekly = select_weekly_observations(accepted)
    domain = protocol["tokenizer_domain"]
    in_domain = weekly.filter(
        pl.col("location-lat").is_between(
            float(domain["latitude_min"]),
            float(domain["latitude_max"]),
            closed="both",
        )
        & pl.col("location-long").is_between(
            float(domain["longitude_min"]),
            float(domain["longitude_max"]),
            closed="both",
        )
    )
    domain_dropped = weekly.height - in_domain.height
    week_53_rows = in_domain.filter(pl.col("iso_week") == 53).height
    segmented = add_consecutive_week_segments(
        in_domain.filter(pl.col("iso_week") != 53)
    )
    contract = segment_contract(segmented)
    if contract["passed"] is not True:
        raise RuntimeError(f"Source {source['key']} failed segment contract")
    source_key = str(source["key"])
    processing = protocol["source_processing"]
    raw_ids = segmented["individual-local-identifier"].to_list()
    segmented = segmented.with_columns(
        pl.Series(
            "individual-local-identifier",
            [
                _pseudonym(
                    value,
                    source_key=source_key,
                    salt=str(processing["pseudonym_salt"]),
                )
                for value in raw_ids
            ],
            dtype=pl.String,
        )
    ).with_columns(
        pl.concat_str(
            pl.col("individual-local-identifier"),
            pl.lit("-seg"),
            pl.col("__segment-index").cast(pl.String).str.pad_start(3, "0"),
        ).alias("trajectory-segment-id")
    )
    lengths = segmented.group_by(
        "individual-local-identifier", "trajectory-segment-id"
    ).len()
    usable = sorted(
        str(value)
        for value in lengths.filter(
            pl.col("len") >= int(processing["minimum_sequence_points"])
        )["individual-local-identifier"]
        .unique()
        .to_list()
    )
    validation = _validation_birds(
        usable,
        source_key=source_key,
        salt=str(processing["validation_rank_salt"]),
    )
    segmented = segmented.with_columns(
        pl.when(pl.col("individual-local-identifier").is_in(validation))
        .then(pl.lit("validation"))
        .otherwise(pl.lit("training"))
        .alias("pretraining_role"),
        pl.lit(source_key).alias("source_species_key"),
    )
    encoded = encode_spatial_dataframe(segmented, tokenizer, device="cpu")
    output = encoded.select(
        "individual-local-identifier",
        "trajectory-segment-id",
        "timestamp",
        "location-long",
        "location-lat",
        "iso_year",
        "iso_week",
        "individual-taxon-canonical-name",
        "source_species_key",
        "pretraining_role",
        "datetime",
        "spatial_coarse_id",
        "spatial_fine_id",
    ).sort("individual-local-identifier", "timestamp")
    training = output.filter(pl.col("pretraining_role") == "training")
    validation_frame = output.filter(pl.col("pretraining_role") == "validation")
    lengths = output.group_by(
        "individual-local-identifier", "trajectory-segment-id"
    ).len()
    usable_lengths = lengths.filter(
        pl.col("len") >= int(processing["minimum_sequence_points"])
    )
    profile = {
        **quality,
        "weekly_rows_before_domain": weekly.height,
        "tokenizer_out_of_domain_weekly_rows": domain_dropped,
        "week_53_rows_dropped": week_53_rows,
        "rows": output.height,
        "birds": output["individual-local-identifier"].n_unique(),
        "segments": lengths.height,
        "usable_segments": usable_lengths.height,
        "usable_birds": usable_lengths["individual-local-identifier"].n_unique(),
        "validation_birds": len(validation),
        "training_windows": len(_dataset(training)),
        "validation_windows": len(_dataset(validation_frame)),
        "total_windows": len(_dataset(output)),
        "unique_s1": output["spatial_coarse_id"].n_unique(),
        "unique_s2": output["spatial_fine_id"].n_unique(),
        "unique_joint": output.select("spatial_coarse_id", "spatial_fine_id")
        .unique()
        .height,
        "unique_transitions": len(_transition_set(output)),
    }
    return output, {"profile": profile, "segment_contract": contract}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", default="configs/m9d_source_admission_protocol.json"
    )
    parser.add_argument(
        "--report-path", default="docs/research/M9D_SOURCE_ADMISSION_AUDIT.json"
    )
    args = parser.parse_args()
    protocol_path = PROJECT_ROOT / args.protocol
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != "FROZEN_BEFORE_M9D_SOURCE_TOKENIZATION":
        raise RuntimeError("M9d source admission protocol is not frozen")
    tokenizer = KronosSpatialTokenizer.from_pretrained(
        PROJECT_ROOT / protocol["tokenizer_directory"], map_location="cpu"
    )
    target = pl.read_parquet(PROJECT_ROOT / protocol["target_development_tokens"])
    target_s1 = set(int(value) for value in target["spatial_coarse_id"].unique())
    target_s2 = set(int(value) for value in target["spatial_fine_id"].unique())
    target_joint = set(
        (int(coarse), int(fine))
        for coarse, fine in target.select("spatial_coarse_id", "spatial_fine_id")
        .unique()
        .iter_rows()
    )
    target_transitions = _transition_set(target)
    source_reports = []
    for source in protocol["sources"]:
        output, audit = build_source(protocol, source, tokenizer)
        output_path = PROJECT_ROOT / source["output_path"]
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output.write_parquet(output_path)
        source_s1 = set(int(value) for value in output["spatial_coarse_id"].unique())
        source_s2 = set(int(value) for value in output["spatial_fine_id"].unique())
        source_joint = set(
            (int(coarse), int(fine))
            for coarse, fine in output.select("spatial_coarse_id", "spatial_fine_id")
            .unique()
            .iter_rows()
        )
        source_transitions = _transition_set(output)
        source_reports.append(
            {
                "key": source["key"],
                "registry_id": source["registry_id"],
                "scientific_name": source["scientific_name"],
                "doi": source["doi"],
                "license_evidence": source["license_evidence"],
                **audit,
                "target_compatibility": {
                    "s1_overlap": len(source_s1 & target_s1),
                    "s2_overlap": len(source_s2 & target_s2),
                    "joint_overlap": len(source_joint & target_joint),
                    "transition_overlap": len(source_transitions & target_transitions),
                },
                "inputs": [
                    _record(_require_record(source["raw_gps"])),
                    _record(_require_record(source["readme"])),
                    _record(_require_record(source["reference_data"])),
                ],
                "artifact": _record(output_path),
            }
        )
        print(
            f"{source['key']}: rows={output.height}, "
            f"windows={audit['profile']['total_windows']}",
            flush=True,
        )
    report = {
        "schema_version": 1,
        "milestone": "M9d-source-admission",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_TWO_ADDITIONAL_SOURCE_SPECIES",
        "target_external_opened": False,
        "target_external_scored": False,
        "protocol": _record(protocol_path),
        "sources": source_reports,
    }
    report_path = PROJECT_ROOT / args.report_path
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"M9d source admission PASS: {len(source_reports)} new species")


if __name__ == "__main__":
    main()
