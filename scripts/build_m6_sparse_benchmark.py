#!/usr/bin/env python3
"""Freeze nested training subsets and sparse-observation masks for M6."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from src.models.sparse_observation import (
    build_fixed_gaps,
    nested_bird_subsets,
    sparse_observation_indices,
    validate_split_roles,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path_record(path: Path) -> dict[str, object]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _git(*arguments: str) -> str:
    return subprocess.check_output(
        ["git", *arguments], cwd=PROJECT_ROOT, text=True
    ).strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--m5-manifest", default="docs/research/M5_ARTIFACT_MANIFEST.json"
    )
    parser.add_argument(
        "--data-path", default="data/derived/amewoo_weekly_hierarchical_grid.parquet"
    )
    parser.add_argument(
        "--output-path", default="docs/research/M6_SPARSE_BENCHMARK.json"
    )
    parser.add_argument(
        "--fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0]
    )
    parser.add_argument(
        "--training-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46]
    )
    parser.add_argument("--mask-seed", type=int, default=20260717)
    parser.add_argument("--gap-steps", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--gaps-per-bird", type=int, default=1)
    parser.add_argument(
        "--retention-fractions", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0]
    )
    args = parser.parse_args()

    m5_path = Path(args.m5_manifest)
    data_path = Path(args.data_path)
    m5 = json.loads(m5_path.read_text(encoding="utf-8"))
    split = m5["split"]
    training_birds = split["training_bird_ids"]
    calibration_birds = split["calibration_bird_ids"]
    test_birds = split["external_test_bird_ids"]
    validate_split_roles(training_birds, calibration_birds, test_birds)

    frame = pl.read_parquet(data_path).with_columns(
        pl.col("individual-local-identifier").cast(pl.String)
    )
    available = set(frame["individual-local-identifier"].unique().to_list())
    missing_test = set(test_birds).difference(available)
    if missing_test:
        raise ValueError(
            f"External test birds missing from encoded data: {missing_test}"
        )
    test_frame = frame.filter(pl.col("individual-local-identifier").is_in(test_birds))

    subsets = {
        str(seed): {
            fraction: list(birds)
            for fraction, birds in nested_bird_subsets(
                training_birds, args.fractions, seed=seed
            ).items()
        }
        for seed in args.training_seeds
    }
    gaps = build_fixed_gaps(
        test_frame,
        gap_steps=args.gap_steps,
        gaps_per_bird=args.gaps_per_bird,
        seed=args.mask_seed,
    )
    retention_masks: dict[str, dict[str, list[str]]] = {}
    for group in test_frame.sort(
        ["individual-local-identifier", "timestamp"]
    ).partition_by("individual-local-identifier", maintain_order=True):
        bird_id = str(group["individual-local-identifier"][0])
        event_ids = [str(value) for value in group["event-id"].to_list()]
        retention_masks[bird_id] = {}
        for fraction in args.retention_fractions:
            indices = sparse_observation_indices(
                len(event_ids),
                fraction,
                seed=args.mask_seed + int(fraction * 1000) + len(bird_id),
            )
            retention_masks[bird_id][f"{fraction:.2f}"] = [
                event_ids[index] for index in indices
            ]

    matrix = [
        {
            "training_seed": seed,
            "training_fraction": f"{fraction:.2f}",
            "model": model,
        }
        for seed in args.training_seeds
        for fraction in sorted(set(args.fractions))
        for model in ("observation_only", "birdflow_log_prior_residual")
    ]
    manifest = {
        "milestone": "M6",
        "status": "DESIGN_FROZEN_NOT_TRAINED",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scientific_question": (
            "Does BirdFlow improve spatial-token prediction as individual tracking "
            "training data become scarcer and observation gaps become longer?"
        ),
        "primary_endpoint": "external-test S1 token NLL",
        "source_commit": _git("rev-parse", "HEAD"),
        "git_dirty_at_generation": bool(_git("status", "--porcelain")),
        "inputs": [_path_record(m5_path), _path_record(data_path)],
        "split": {
            "training_bird_ids": training_birds,
            "calibration_bird_ids": calibration_birds,
            "external_test_bird_ids": test_birds,
            "pairwise_overlap": [],
        },
        "nested_training_subsets": subsets,
        "continuous_gap_masks": [asdict(gap) for gap in gaps],
        "retained_observation_event_ids": retention_masks,
        "experiment_matrix": matrix,
        "model_comparison": {
            "treatment": "birdflow_log_prior_residual",
            "control": "observation_only",
            "birdflow_only": "reported as a population reference, not the main control",
        },
        "success_rule": {
            "minimum": (
                "At 10% or 25% training birds, paired bird-level bootstrap 95% CI "
                "for S1 NLL improvement excludes zero and at least 4/5 seeds agree."
            ),
            "strong": (
                "BirdFlow gain increases as training fraction decreases or gap length "
                "increases without worsening calibration."
            ),
        },
        "independence_caveat": (
            "Before paper claims, verify whether external-test tracking records "
            "or their "
            "source were used to tune the official BirdFlow archive."
        ),
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"Saved {len(matrix)} experiments, {len(gaps)} fixed gaps, and "
        f"{len(test_birds)} external-test birds to {output_path}"
    )


if __name__ == "__main__":
    main()
