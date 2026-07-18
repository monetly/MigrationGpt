#!/usr/bin/env python3
"""Freeze the posthoc M7b benchmark while preserving the original split/gaps."""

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

from scripts.build_m7_token_benchmark import stable_observation_ids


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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m7b_token_experiment.json"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/research/M7B_TOKEN_BENCHMARK.json"),
    )
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    parent_path = Path(config["parent_benchmark"])
    parent = json.loads(parent_path.read_text(encoding="utf-8"))
    data_path = Path(config["data_path"])
    prior_path = Path(config["birdflow_prior"])
    tokenizer_dir = Path(config["tokenizer_dir"])
    preflight_path = Path(config["preflight"])
    selection_path = Path(config["prior_selection"])
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    selection = json.loads(selection_path.read_text(encoding="utf-8"))

    if config["status"] != "POSTHOC_EXPLORATORY_DESIGN_NOT_CONFIRMATORY":
        raise RuntimeError("M7b experiment role is not frozen as posthoc")
    if not preflight["ready_for_predictor_training"]:
        raise RuntimeError("M7b preflight is not ready for predictor training")
    if preflight["confirmatory_use_allowed"]:
        raise RuntimeError("M7b cannot be promoted to confirmatory use")
    if preflight["external_test_labels_scored"]:
        raise RuntimeError("M7b preflight scored exposed external labels")
    if selection["external_test_labels_used"]:
        raise RuntimeError("M7b prior selection used exposed external labels")
    if selection["output_prior"]["sha256"] != _sha256(prior_path):
        raise RuntimeError("M7b selected prior hash does not match experiment prior")

    frame = pl.read_parquet(data_path)
    frame = frame.with_columns(stable_observation_ids(frame))
    event_ids = set(frame["m7_observation_id"].to_list())
    missing_events = sorted(
        {
            str(event_id)
            for gap in parent["continuous_gap_masks"]
            for event_id in gap["hidden_event_ids"]
        }.difference(event_ids)
    )
    if missing_events:
        raise RuntimeError(f"M7b data is missing frozen gap events: {missing_events}")
    split_ids = {
        role: {str(value) for value in parent["split"][role]}
        for role in (
            "training_bird_ids",
            "calibration_bird_ids",
            "external_test_bird_ids",
        )
    }
    if any(
        split_ids[left].intersection(split_ids[right])
        for left, right in (
            ("training_bird_ids", "calibration_bird_ids"),
            ("training_bird_ids", "external_test_bird_ids"),
            ("calibration_bird_ids", "external_test_bird_ids"),
        )
    ):
        raise RuntimeError("Frozen bird roles overlap")

    payload = {
        "schema_version": 1,
        "milestone": "M7b",
        "status": "POSTHOC_EXPLORATORY_DESIGN_FROZEN_NOT_TRAINED",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scientific_role": (
            "Engineering regression of the corrected geographic-token and "
            "smoothed-prior interface; not a new confirmatory hypothesis test."
        ),
        "primary_descriptive_endpoint": "external-gap S1 token NLL",
        "secondary_descriptive_endpoints": parent["secondary_endpoints"],
        "parent_benchmark": _record(parent_path),
        "inputs": [
            _record(args.config),
            _record(data_path),
            _record(prior_path),
            _record(tokenizer_dir / "spatial_tokenizer_config.json"),
            _record(tokenizer_dir / "spatial_tokenizer.pt"),
            _record(preflight_path),
            _record(selection_path),
        ],
        "split_design": parent["split_design"],
        "split": parent["split"],
        "gap_design": parent["gap_design"],
        "continuous_gap_masks": parent["continuous_gap_masks"],
        "training_seeds": parent["training_seeds"],
        "experiment_matrix": parent["experiment_matrix"],
        "paired_initialization_rule": parent["paired_initialization_rule"],
        "model_comparison": parent["model_comparison"],
        "analysis_rule": (
            "Report paired seed and bird-bootstrap effects descriptively. The "
            "exposed external labels cannot tune checkpoints, temperatures, prior "
            "scale, smoothing, or any method choice."
        ),
        "confirmatory_success_rule": None,
        "inference_boundary": config["inference_boundary"],
        "scope_limit": parent["scope_limit"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Saved frozen posthoc M7b benchmark to {args.output}")


if __name__ == "__main__":
    main()
