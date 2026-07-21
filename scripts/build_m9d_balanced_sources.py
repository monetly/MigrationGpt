#!/usr/bin/env python3
"""Build frozen species-balanced M9d single- and multi-source artifacts."""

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
        raise RuntimeError(f"Frozen balanced-source input changed: {expected['path']}")
    return path


def _windows(frame: pl.DataFrame) -> int:
    return len(
        TrajectoryPredictionDataset(
            frame,
            sequence_length=64,
            stride=32,
            min_sequence_length=4,
            sequence_group_column="trajectory-segment-id",
        )
    )


def select_segments_to_window_cap(
    frame: pl.DataFrame,
    *,
    source_key: str,
    role: str,
    cap: int,
    salt: str,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Select whole deterministic segments whose predictor windows exactly hit cap."""
    role_frame = frame.filter(pl.col("pretraining_role") == role)
    segments = []
    for segment in role_frame.partition_by("trajectory-segment-id"):
        segment_id = str(segment["trajectory-segment-id"][0])
        windows = _windows(segment)
        if windows:
            rank = hashlib.sha256(
                f"{salt}{source_key}::{role}::{segment_id}".encode()
            ).hexdigest()
            segments.append((rank, segment_id, windows))
    selected: list[str] = []
    total = 0
    for _, segment_id, windows in sorted(segments):
        if total + windows <= cap:
            selected.append(segment_id)
            total += windows
        if total == cap:
            break
    if total != cap:
        raise RuntimeError(
            f"Could not meet exact {source_key}/{role} window cap {cap}; got {total}"
        )
    output = role_frame.filter(pl.col("trajectory-segment-id").is_in(selected))
    observed = _windows(output)
    if observed != cap:
        raise RuntimeError("Combined selected-segment window count changed")
    return output, {
        "role": role,
        "window_cap": cap,
        "observed_windows": observed,
        "selected_segments": len(selected),
        "selected_birds": output["individual-local-identifier"].n_unique(),
        "segment_set_digest": hashlib.sha256(
            "\n".join(sorted(selected)).encode()
        ).hexdigest(),
    }


def _normalized_source(frame: pl.DataFrame, source_key: str) -> pl.DataFrame:
    if "source_species_key" not in frame.columns:
        frame = frame.with_columns(pl.lit(source_key).alias("source_species_key"))
    columns = [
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
    ]
    return frame.select(columns)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", default="configs/m9d_multisource_balance_protocol.json"
    )
    parser.add_argument(
        "--report-path", default="docs/research/M9D_BALANCED_SOURCE_AUDIT.json"
    )
    args = parser.parse_args()
    protocol_path = PROJECT_ROOT / args.protocol
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != (
        "FROZEN_AFTER_SOURCE_ONLY_FEASIBILITY_AMENDMENT_BEFORE_TARGET_SCORE"
    ):
        raise RuntimeError("M9d balance protocol is not frozen")
    _require_record(protocol["inputs"]["source_admission_audit"])
    sources = {
        key: _normalized_source(pl.read_parquet(_require_record(expected)), key)
        for key, expected in protocol["inputs"].items()
        if key != "source_admission_audit"
    }
    standard = protocol["standard_per_species_caps"]
    size_matched = protocol["size_matched_per_species_caps"]
    salt = str(protocol["segment_rank_salt"])
    cache: dict[tuple[str, str, int], tuple[pl.DataFrame, dict[str, Any]]] = {}

    def selected(
        source_key: str, role: str, cap: int
    ) -> tuple[pl.DataFrame, dict[str, Any]]:
        cache_key = (source_key, role, cap)
        if cache_key not in cache:
            cache[cache_key] = select_segments_to_window_cap(
                sources[source_key],
                source_key=source_key,
                role=role,
                cap=cap,
                salt=salt,
            )
        return cache[cache_key]

    output_dir = PROJECT_ROOT / protocol["output_directory"]
    output_dir.mkdir(parents=True, exist_ok=True)
    arm_reports = []
    for arm, source_keys in protocol["arms"].items():
        caps = size_matched if arm == "all_three_size_matched" else standard
        pieces = []
        selection = []
        for source_key in source_keys:
            for role, cap_name in (
                ("training", "training_windows"),
                ("validation", "validation_windows"),
            ):
                piece, audit = selected(source_key, role, int(caps[cap_name]))
                pieces.append(piece)
                selection.append({"source": source_key, **audit})
        artifact = pl.concat(pieces, how="vertical").sort(
            "source_species_key", "individual-local-identifier", "timestamp"
        )
        if (
            artifact.select(
                "source_species_key", "individual-local-identifier", "pretraining_role"
            )
            .unique()
            .height
            != artifact.select(
                "source_species_key", "individual-local-identifier", "pretraining_role"
            )
            .unique()
            .height
        ):
            raise RuntimeError("Unexpected role uniqueness failure")
        output_path = output_dir / f"{arm}.parquet"
        artifact.write_parquet(output_path)
        training = artifact.filter(pl.col("pretraining_role") == "training")
        validation = artifact.filter(pl.col("pretraining_role") == "validation")
        arm_reports.append(
            {
                "arm": arm,
                "source_species": source_keys,
                "selection": selection,
                "profile": {
                    "rows": artifact.height,
                    "birds": artifact.select(
                        "source_species_key", "individual-local-identifier"
                    )
                    .unique()
                    .height,
                    "segments": artifact["trajectory-segment-id"].n_unique(),
                    "training_windows": _windows(training),
                    "validation_windows": _windows(validation),
                    "total_windows": _windows(artifact),
                    "unique_s1": artifact["spatial_coarse_id"].n_unique(),
                    "unique_s2": artifact["spatial_fine_id"].n_unique(),
                    "unique_joint": artifact.select(
                        "spatial_coarse_id", "spatial_fine_id"
                    )
                    .unique()
                    .height,
                },
                "artifact": _record(output_path),
            }
        )
        print(
            f"{arm}: train={_windows(training)}, validation={_windows(validation)}",
            flush=True,
        )
    report = {
        "schema_version": 1,
        "milestone": "M9d-source-balance",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_EXACT_SPECIES_WINDOW_BALANCE",
        "target_scores_opened": False,
        "external_target_data_opened": False,
        "protocol": _record(protocol_path),
        "arms": arm_reports,
    }
    report_path = PROJECT_ROOT / args.report_path
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
