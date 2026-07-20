#!/usr/bin/env python3
"""Freeze the M8 external gap masks and 40-run paired experiment matrix."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from src.models.sparse_observation import build_fixed_gaps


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


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/m8_bald_eagle_paper_protocol.json"),
    )
    parser.add_argument(
        "--cohort-audit",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_COHORT_AUDIT.json"),
    )
    parser.add_argument(
        "--preflight",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_METHOD_PREFLIGHT.json"),
    )
    parser.add_argument(
        "--external-test-tokens",
        type=Path,
        default=Path("data/derived/m8_bald_eagle_external_test_tokens.parquet"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_TOKEN_BENCHMARK.json"),
    )
    args = parser.parse_args()

    protocol = _load(args.protocol)
    cohort = _load(args.cohort_audit)
    preflight = _load(args.preflight)
    if protocol.get("status") != "FROZEN_BEFORE_FIRST_BALD_EAGLE_MODEL_SCORE":
        raise RuntimeError("M8 protocol is not frozen before scoring")
    if preflight.get("status") != "PASS_READY_FOR_METHOD_FREEZE_COMMIT":
        raise RuntimeError("M8 method preflight has not passed")
    if preflight["test_seal"]["artifact"]["sha256"] != _sha256(
        args.external_test_tokens
    ):
        raise RuntimeError("External test token artifact changed after preflight")
    if preflight["hard_gates"]["performance_labels_scored"] is not False:
        raise RuntimeError("External performance labels were already scored")

    frame = pl.read_parquet(args.external_test_tokens).sort(
        ["individual-local-identifier", "timestamp"]
    )
    if set(frame["cohort_role"].unique().to_list()) != {"external_test"}:
        raise RuntimeError("Benchmark input is not external-test-only")
    if frame["individual-local-identifier"].n_unique() != 7:
        raise RuntimeError("Expected exactly seven external test birds")
    if frame["trajectory-segment-id"].n_unique() != 7:
        raise RuntimeError("Every external bird must have one consecutive segment")

    benchmark = protocol["external_benchmark"]
    gaps = build_fixed_gaps(
        frame,
        gap_steps=[int(value) for value in benchmark["gap_steps"]],
        gaps_per_bird=int(benchmark["gaps_per_bird_per_horizon"]),
        seed=int(benchmark["mask_seed"]),
        event_id_column="m8_observation_id",
    )
    counts = Counter((gap.bird_id, gap.gap_steps) for gap in gaps)
    expected_keys = {
        (str(bird), int(horizon))
        for bird in frame["individual-local-identifier"].unique().to_list()
        for horizon in benchmark["gap_steps"]
    }
    if set(counts) != expected_keys or set(counts.values()) != {1}:
        raise RuntimeError("M8 gap matrix is incomplete or duplicated")
    event_ids = set(frame["m8_observation_id"].to_list())
    if any(set(gap.hidden_event_ids).difference(event_ids) for gap in gaps):
        raise RuntimeError("Frozen gap contains an unknown event")

    masks = [
        {
            "bird_id": gap.bird_id,
            "gap_steps": gap.gap_steps,
            "left_anchor_index": gap.left_anchor_index,
            "first_hidden_index": gap.first_hidden_index,
            "last_hidden_index": gap.last_hidden_index,
            "right_anchor_index": gap.right_anchor_index,
            "hidden_event_ids": list(gap.hidden_event_ids),
        }
        for gap in gaps
    ]
    budgets = [
        int(value) for value in protocol["predictor"]["nested_training_bird_budgets"]
    ]
    seeds = [int(value) for value in protocol["predictor"]["training_seeds"]]
    arms = ["observation_only", "tracking_free_birdflow"]
    matrix = [
        {"budget_birds": budget, "training_seed": seed, "model": arm}
        for budget in budgets
        for seed in seeds
        for arm in arms
    ]
    if len(matrix) != int(protocol["predictor"]["expected_checkpoint_count"]):
        raise RuntimeError("Frozen M8 checkpoint matrix count changed")

    payload = {
        "schema_version": 1,
        "milestone": "M8",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_BEFORE_TRAINING_AND_EXTERNAL_SCORING",
        "paper_eligible": False,
        "primary_endpoint": protocol["inference"]["primary_endpoint"],
        "training_seeds": seeds,
        "nested_training_subsets": cohort["split"]["nested_training_subsets"],
        "calibration_profile": protocol["predictor"]["expected_calibration_profile"],
        "experiment_matrix": matrix,
        "expected_checkpoint_count": len(matrix),
        "paired_initialization_rule": protocol["predictor"]["paired_initialization"],
        "checkpoint_selection_metric": protocol["predictor"][
            "checkpoint_selection_metric"
        ],
        "checkpoint_tie_break": protocol["predictor"]["checkpoint_tie_break"],
        "temperature_calibration": protocol["predictor"]["temperature_calibration"],
        "gap_design": {
            **benchmark,
            "birds": 7,
            "gaps": len(masks),
            "hidden_scores_per_bird_per_seed": sum(
                int(value) for value in benchmark["gap_steps"]
            ),
        },
        "continuous_gap_masks": masks,
        "analysis": protocol["inference"],
        "test_seal": {
            "artifact": _record(args.external_test_tokens),
            "performance_labels_scored": False,
            "training_process_access_allowed": False,
            "coordinates_serialized_in_benchmark": False,
            "token_values_serialized_in_benchmark": False,
        },
        "inputs": [
            _record(args.protocol),
            _record(args.cohort_audit),
            _record(args.preflight),
        ],
        "hard_gates": {
            "seven_external_birds": True,
            "one_consecutive_segment_per_bird": True,
            "four_horizons_per_bird": True,
            "twenty_eight_gaps": len(masks) == 28,
            "fifteen_hidden_scores_per_bird_seed": (
                sum(int(value) for value in benchmark["gap_steps"]) == 15
            ),
            "forty_paired_checkpoints": len(matrix) == 40,
            "external_performance_labels_scored": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Frozen {len(masks)} M8 gaps and {len(matrix)} runs to {args.output}")


if __name__ == "__main__":
    main()
