#!/usr/bin/env python3
"""Build the frozen M9b American Woodcock pretraining artifact."""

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

import polars as pl

from scripts.build_m8_bald_eagle_cohort import (
    add_consecutive_week_segments,
    segment_contract,
)
from src.models.kronos_spatial import KronosSpatialTokenizer
from src.models.kronos_spatial_data import encode_spatial_dataframe
from src.models.trajectory_prediction_data import TrajectoryPredictionDataset


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _load_protocol(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("status") != "FROZEN_BEFORE_FIRST_M9B_TARGET_MODEL_SCORE":
        raise RuntimeError("M9b protocol is not frozen before target scoring")
    return payload


def _require_record(expected: dict[str, Any]) -> Path:
    path = PROJECT_ROOT / expected["path"]
    actual = _record(path)
    if actual["bytes"] != expected["bytes"] or actual["sha256"] != expected["sha256"]:
        raise RuntimeError(f"Frozen input changed: {expected['path']}")
    return path


def pseudonymize_source_bird(raw_id: object, *, salt: str) -> str:
    """Return a stable one-way M9b source-bird identifier."""
    digest = hashlib.sha256(f"{salt}{str(raw_id).strip()}".encode()).hexdigest()
    return "m9b-" + digest[:16]


def validation_birds(
    usable_birds: list[str], *, count: int, rank_salt: str
) -> list[str]:
    """Select source validation birds using identifiers only."""
    if count <= 0 or count >= len(usable_birds):
        raise ValueError("validation bird count must leave usable training birds")
    return sorted(
        usable_birds,
        key=lambda bird: hashlib.sha256(f"{rank_salt}{bird}".encode()).hexdigest(),
    )[:count]


def _set_digest(values: list[str]) -> str:
    return hashlib.sha256("\n".join(sorted(values)).encode()).hexdigest()


def _dataset(
    frame: pl.DataFrame,
    protocol: dict[str, Any],
) -> TrajectoryPredictionDataset:
    predictor = protocol["experiment"]["pretraining"]
    return TrajectoryPredictionDataset(
        frame,
        sequence_length=int(predictor["sequence_length"]),
        stride=int(predictor["stride"]),
        min_sequence_length=int(predictor["min_sequence_length"]),
        sequence_group_column="trajectory-segment-id",
    )


def _profile(
    frame: pl.DataFrame,
    *,
    protocol: dict[str, Any],
    input_rows: int,
    week_53_rows: int,
) -> dict[str, int]:
    minimum_points = (
        int(protocol["experiment"]["pretraining"]["min_sequence_length"]) + 1
    )
    lengths = frame.group_by(
        "individual-local-identifier", "trajectory-segment-id"
    ).len()
    usable = lengths.filter(pl.col("len") >= minimum_points)
    training = frame.filter(pl.col("pretraining_role") == "training")
    validation = frame.filter(pl.col("pretraining_role") == "validation")
    return {
        "input_rows": input_rows,
        "week_53_rows_dropped": week_53_rows,
        "rows": frame.height,
        "birds": frame["individual-local-identifier"].n_unique(),
        "segments": lengths.height,
        "usable_segments": usable.height,
        "birds_with_usable_segments": usable[
            "individual-local-identifier"
        ].n_unique(),
        "predictor_windows": len(_dataset(frame, protocol)),
        "training_rows": training.height,
        "training_birds": training["individual-local-identifier"].n_unique(),
        "training_windows": len(_dataset(training, protocol)),
        "validation_rows": validation.height,
        "validation_birds": validation["individual-local-identifier"].n_unique(),
        "validation_windows": len(_dataset(validation, protocol)),
        "unique_s1": frame["spatial_coarse_id"].n_unique(),
        "unique_s2": frame["spatial_fine_id"].n_unique(),
        "unique_joint_s1_s2": frame.select(
            "spatial_coarse_id", "spatial_fine_id"
        ).unique().height,
    }


def build(protocol_path: Path, output_path: Path, report_path: Path) -> dict[str, Any]:
    """Build and validate the source-only M9b pretraining table."""
    protocol = _load_protocol(protocol_path)
    source = protocol["source_data"]
    tokenizer_spec = protocol["tokenizer"]
    source_path = _require_record(source["weekly_input"])
    _require_record(tokenizer_spec["config"])
    _require_record(tokenizer_spec["weights"])

    frame = pl.read_parquet(source_path)
    input_rows = frame.height
    required = {
        "individual-local-identifier",
        "individual-taxon-canonical-name",
        "timestamp",
        "location-lat",
        "location-long",
        "iso_year",
        "iso_week",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"M9b source is missing columns: {sorted(missing)}")
    species = set(
        str(value)
        for value in frame["individual-taxon-canonical-name"]
        .drop_nulls()
        .unique()
        .to_list()
    )
    if species != {source["scientific_name"]}:
        raise RuntimeError(f"Unexpected M9b source species: {sorted(species)}")
    target_species = protocol["target_data_firewall"]["target_scientific_name"]
    if target_species in species:
        raise RuntimeError("Target Bald Eagle species leaked into source pretraining")
    nulls = {
        name: frame[name].null_count()
        for name in required
        if frame[name].null_count() > 0
    }
    if nulls:
        raise RuntimeError(f"M9b source contains required-field nulls: {nulls}")

    week_53_rows = frame.filter(pl.col("iso_week") == 53).height
    frame = frame.filter(pl.col("iso_week") != 53)
    segmented = add_consecutive_week_segments(frame)
    contract = segment_contract(segmented)
    if contract["passed"] is not True:
        raise RuntimeError("M9b consecutive-week segment contract failed")

    raw_ids = segmented["individual-local-identifier"].to_list()
    pseudonyms = [
        pseudonymize_source_bird(value, salt=str(source["pseudonym_salt"]))
        for value in raw_ids
    ]
    segmented = segmented.with_columns(
        pl.Series("individual-local-identifier", pseudonyms, dtype=pl.String)
    ).with_columns(
        pl.concat_str(
            (
                pl.col("individual-local-identifier"),
                pl.lit("-seg"),
                pl.col("__segment-index").cast(pl.String).str.pad_start(3, "0"),
            )
        ).alias("trajectory-segment-id")
    )

    minimum_points = (
        int(protocol["experiment"]["pretraining"]["min_sequence_length"]) + 1
    )
    usable = (
        segmented.group_by(
            "individual-local-identifier", "trajectory-segment-id"
        )
        .len()
        .filter(pl.col("len") >= minimum_points)["individual-local-identifier"]
        .unique()
        .to_list()
    )
    selected_validation = validation_birds(
        [str(value) for value in usable],
        count=int(source["validation_usable_birds"]),
        rank_salt=str(source["validation_rank_salt"]),
    )
    if _set_digest(selected_validation) != source["validation_bird_set_digest"]:
        raise RuntimeError("Frozen source validation-bird digest changed")
    segmented = segmented.with_columns(
        pl.when(pl.col("individual-local-identifier").is_in(selected_validation))
        .then(pl.lit("validation"))
        .otherwise(pl.lit("training"))
        .alias("pretraining_role")
    )

    tokenizer = KronosSpatialTokenizer.from_pretrained(
        PROJECT_ROOT / tokenizer_spec["directory"], map_location="cpu"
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
        "pretraining_role",
        "datetime",
        "spatial_coarse_id",
        "spatial_fine_id",
    ).sort("individual-local-identifier", "timestamp")
    profile = _profile(
        output,
        protocol=protocol,
        input_rows=input_rows,
        week_53_rows=week_53_rows,
    )
    if profile != source["expected_profile"]:
        raise RuntimeError(
            "M9b source profile changed: "
            f"expected={source['expected_profile']}, observed={profile}"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.write_parquet(output_path)
    report = {
        "schema_version": 1,
        "milestone": "M9b",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_SOURCE_ONLY_PRETRAINING_FIREWALL",
        "source_species": source["scientific_name"],
        "target_species_absent": target_species not in species,
        "external_test_opened": False,
        "week_53_policy": source["week_53_policy"],
        "segment_contract": contract,
        "validation_bird_count": len(selected_validation),
        "validation_bird_set_digest": _set_digest(selected_validation),
        "profile": profile,
        "coordinate_range": {
            "latitude": [
                float(output["location-lat"].min()),
                float(output["location-lat"].max()),
            ],
            "longitude": [
                float(output["location-long"].min()),
                float(output["location-long"].max()),
            ],
        },
        "inputs": [
            _record(protocol_path),
            _record(source_path),
            _record(PROJECT_ROOT / tokenizer_spec["config"]["path"]),
            _record(PROJECT_ROOT / tokenizer_spec["weights"]["path"]),
        ],
        "artifact": _record(output_path),
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    stats_path = output_path.with_suffix(output_path.suffix + ".stats.json")
    stats_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="configs/m9b_cross_species_pretraining_protocol.json",
    )
    parser.add_argument(
        "--output-path",
        default="data/derived/m9b_amewoo_baleag_tokenizer_pretraining.parquet",
    )
    parser.add_argument(
        "--report-path",
        default="docs/research/M9B_CROSS_SPECIES_PRETRAINING_AUDIT.json",
    )
    args = parser.parse_args()
    report = build(
        PROJECT_ROOT / args.protocol,
        PROJECT_ROOT / args.output_path,
        PROJECT_ROOT / args.report_path,
    )
    print(
        f"Built {report['profile']['rows']:,} M9b rows with "
        f"{report['profile']['predictor_windows']} windows; firewall PASS"
    )


if __name__ == "__main__":
    main()
