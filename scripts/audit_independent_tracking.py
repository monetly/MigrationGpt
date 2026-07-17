#!/usr/bin/env python3
"""Audit a tracking cohort before it can become an independent M7 test set."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from scripts.prepare_weekly_tracking import select_weekly_observations
from src.evaluation.tracking_data_quality import (
    MINIMUM_ELIGIBLE_BIRDS,
    MINIMUM_WEEKS_PER_BIRD,
    RELEASE_CUTOFF,
    audit_tracking_events,
    read_tracking_table,
)

DEFAULT_DRYAD_EVENTS = (
    "data/external/dryad/amwo_flight_altitudes/amwo_flight_altitudes.csv"
)
DEFAULT_DRYAD_README = (
    "data/external/dryad/amwo_flight_altitudes/README_source.md"
)
DEFAULT_DRYAD_DOI = "10.5061/dryad.2fqz6130t"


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


def _write_frame(frame: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        frame.write_csv(path)
    else:
        frame.write_parquet(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events-path",
        default=DEFAULT_DRYAD_EVENTS,
    )
    parser.add_argument(
        "--source-readme-path",
        default=DEFAULT_DRYAD_README,
    )
    parser.add_argument(
        "--source-doi",
        default=DEFAULT_DRYAD_DOI,
    )
    parser.add_argument(
        "--source-license",
        default="CC0-1.0",
    )
    parser.add_argument(
        "--reference-path",
        default=(
            "data/external/birdflow/tracking/american_woodcock/"
            "USGS_Woodcock_Migration-argos.csv"
        ),
    )
    parser.add_argument(
        "--report-path",
        default="results/paper/m7/independent_tracking_quality.json",
    )
    parser.add_argument(
        "--candidate-weekly-path",
        default="data/derived/m7_independent_amewoo_weekly.parquet",
    )
    parser.add_argument(
        "--release-cutoff", type=date.fromisoformat, default=RELEASE_CUTOFF
    )
    parser.add_argument(
        "--minimum-birds", type=int, default=MINIMUM_ELIGIBLE_BIRDS
    )
    parser.add_argument(
        "--minimum-weeks-per-bird",
        type=int,
        default=MINIMUM_WEEKS_PER_BIRD,
    )
    args = parser.parse_args()

    events_path = Path(args.events_path)
    source_readme_path = Path(args.source_readme_path)
    reference_path = Path(args.reference_path)
    if not events_path.exists():
        raise FileNotFoundError(
            f"Candidate events are missing: {events_path}. Download the CSV "
            f"and README from https://doi.org/{args.source_doi} first."
        )
    if not source_readme_path.exists():
        raise FileNotFoundError(
            f"Source README is missing: {source_readme_path}. Preserve it "
            "beside the candidate CSV before auditing."
        )
    if not reference_path.exists():
        raise FileNotFoundError(f"Reference events are missing: {reference_path}")

    events = read_tracking_table(str(events_path))
    reference = read_tracking_table(str(reference_path))
    audit = audit_tracking_events(
        events,
        reference,
        release_cutoff=args.release_cutoff,
        minimum_birds=args.minimum_birds,
        minimum_weeks_per_bird=args.minimum_weeks_per_bird,
    )
    report = audit.report
    report["source"] = {
        "dataset_id": "DRYAD-AMEWOO-FLIGHT-2025",
        "doi": args.source_doi,
        "license": args.source_license,
        "timestamp_timezone": "UTC",
        "coordinate_fields_used": ["ID", "time", "lon", "lat"],
        "selection_scope": (
            "GPS locations published for a flight-altitude analysis; this is "
            "not asserted to be a complete, unbiased telemetry event stream"
        ),
        "derived_state_fields_used_as_prediction_labels": False,
    }
    report["inputs"] = {
        "candidate_events": _path_record(events_path),
        "source_readme": _path_record(source_readme_path),
        "birdflow_tuning_reference": _path_record(reference_path),
    }
    report["implementation"] = {
        "audit_script": _path_record(Path(__file__)),
        "tracking_quality_module": _path_record(
            PROJECT_ROOT / "src/evaluation/tracking_data_quality.py"
        ),
        "weekly_selection_script": _path_record(
            PROJECT_ROOT / "scripts/prepare_weekly_tracking.py"
        ),
    }

    candidate_path = Path(args.candidate_weekly_path)
    if report["eligibility"] == "ELIGIBLE_POST_RELEASE_CANDIDATE":
        weekly = select_weekly_observations(audit.candidate_events)
        _write_frame(weekly, candidate_path)
        counts = weekly.group_by("individual-local-identifier").len()["len"]
        report["candidate_weekly_artifact"] = {
            **_path_record(candidate_path),
            "rows": weekly.height,
            "birds": weekly["individual-local-identifier"].n_unique(),
            "weeks_per_bird": {
                "minimum": int(counts.min()),
                "median": float(counts.median()),
                "maximum": int(counts.max()),
            },
            "method": (
                "nearest real observation to Thursday 12:00 in each ISO week"
            ),
            "interpolation": False,
        }
    else:
        report["candidate_weekly_artifact"] = None
        report["stale_candidate_weekly_path_exists"] = candidate_path.exists()

    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"M7 tracking eligibility: {report['eligibility']}")
    print(f"Quality report written to {report_path}")
    if report["independent_test_gate_passed"]:
        print(f"Weekly candidate written to {candidate_path}")
    else:
        print("No candidate artifact was written; resolve the reported gate first.")


if __name__ == "__main__":
    main()
