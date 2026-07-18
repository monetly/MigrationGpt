#!/usr/bin/env python3
"""Freeze M7 bird roles, continuous gaps, and paired training seeds."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from src.models.sparse_observation import build_fixed_gaps, validate_split_roles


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


def _git(*arguments: str) -> str:
    return subprocess.check_output(
        ["git", *arguments], cwd=PROJECT_ROOT, text=True
    ).strip()


def _stable_rank(seed: int, bird_id: str) -> str:
    return hashlib.sha256(f"{seed}::{bird_id}".encode()).hexdigest()


def _allocate_proportionally(
    sizes: dict[str, int], total: int, *, reserve: int
) -> dict[str, int]:
    """Allocate a fixed total by largest remainder without emptying a stratum."""
    eligible = {key: value for key, value in sizes.items() if value > reserve}
    if total < 0 or total > sum(value - reserve for value in eligible.values()):
        raise ValueError("Requested stratified allocation is infeasible")
    if total == 0:
        return {key: 0 for key in sizes}
    denominator = sum(eligible.values())
    raw = {key: total * value / denominator for key, value in eligible.items()}
    result = {key: min(int(raw[key]), sizes[key] - reserve) for key in eligible}
    remaining = total - sum(result.values())
    order = sorted(
        eligible,
        key=lambda key: (-(raw[key] - int(raw[key])), key),
    )
    while remaining:
        progressed = False
        for key in order:
            if result[key] < sizes[key] - reserve:
                result[key] += 1
                remaining -= 1
                progressed = True
                if remaining == 0:
                    break
        if not progressed:
            raise RuntimeError("Unable to finish stratified allocation")
    return {key: result.get(key, 0) for key in sizes}


def stratified_bird_split(
    bird_ids: list[str],
    *,
    training_count: int,
    calibration_count: int,
    test_count: int,
    seed: int,
) -> tuple[list[str], list[str], list[str]]:
    """Split birds by capture-prefix strata using identifiers only."""
    birds = sorted(set(str(value) for value in bird_ids))
    if training_count + calibration_count + test_count != len(birds):
        raise ValueError("Role counts must consume every unique bird")
    strata: dict[str, list[str]] = defaultdict(list)
    for bird_id in birds:
        strata[bird_id.split("-", 1)[0]].append(bird_id)
    ordered = {
        key: sorted(values, key=lambda value: _stable_rank(seed, value))
        for key, values in sorted(strata.items())
    }
    sizes = {key: len(values) for key, values in ordered.items()}
    test_quota = _allocate_proportionally(sizes, test_count, reserve=2)
    remaining_sizes = {key: sizes[key] - test_quota[key] for key in ordered}
    calibration_quota = _allocate_proportionally(
        remaining_sizes, calibration_count, reserve=1
    )
    training: list[str] = []
    calibration: list[str] = []
    test: list[str] = []
    for key, values in ordered.items():
        test_end = test_quota[key]
        calibration_end = test_end + calibration_quota[key]
        test.extend(values[:test_end])
        calibration.extend(values[test_end:calibration_end])
        training.extend(values[calibration_end:])
    roles = (sorted(training), sorted(calibration), sorted(test))
    if tuple(map(len, roles)) != (training_count, calibration_count, test_count):
        raise RuntimeError("Stratified split produced the wrong role counts")
    validate_split_roles(*roles)
    return roles


def stable_observation_ids(frame: pl.DataFrame) -> pl.Series:
    """Create non-identifying stable keys from exact observed event fields."""
    required = {
        "individual-local-identifier",
        "timestamp",
        "location-lat",
        "location-long",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing observation-key columns: {sorted(missing)}")
    values: list[str] = []
    for row in frame.select(sorted(required)).iter_rows(named=True):
        timestamp = row["timestamp"]
        payload = "|".join(
            (
                str(row["individual-local-identifier"]),
                timestamp.isoformat(),
                f"{float(row['location-lat']):.8f}",
                f"{float(row['location-long']):.8f}",
            )
        )
        values.append("dryad-" + hashlib.sha256(payload.encode()).hexdigest()[:24])
    return pl.Series("m7_observation_id", values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path", default="data/derived/m7_independent_amewoo_tokens.parquet"
    )
    parser.add_argument(
        "--audit-path", default="docs/research/M7_DRYAD_TRACKING_AUDIT.json"
    )
    parser.add_argument(
        "--tokenizer-dir", default="results/paper/m2/amewoo_kronos_tokenizer/best"
    )
    parser.add_argument(
        "--birdflow-prior", default="data/derived/birdflow_loo_s1_prior.npz"
    )
    parser.add_argument(
        "--output-path", default="docs/research/M7_TOKEN_BENCHMARK.json"
    )
    parser.add_argument("--training-count", type=int, default=40)
    parser.add_argument("--calibration-count", type=int, default=8)
    parser.add_argument("--test-count", type=int, default=8)
    parser.add_argument("--split-seed", type=int, default=20260718)
    parser.add_argument("--mask-seed", type=int, default=20260719)
    parser.add_argument(
        "--training-seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46]
    )
    parser.add_argument("--gap-steps", type=int, nargs="+", default=[1, 2, 4, 8])
    args = parser.parse_args()

    data_path = Path(args.data_path)
    audit_path = Path(args.audit_path)
    tokenizer_dir = Path(args.tokenizer_dir)
    prior_path = Path(args.birdflow_prior)
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if not audit.get("independent_test_gate_passed"):
        raise RuntimeError("M7 independent-test gate is not passed")

    frame = pl.read_parquet(data_path).with_columns(
        pl.col("individual-local-identifier").cast(pl.String)
    )
    required = {
        "spatial_coarse_id",
        "spatial_fine_id",
        "birdflow_species",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Encoded M7 data are missing: {sorted(missing)}")
    birds = sorted(frame["individual-local-identifier"].unique().to_list())
    eligible = sorted(str(value) for value in audit["birds"]["eligible_identifiers"])
    if birds != eligible:
        raise RuntimeError("Encoded birds disagree with the frozen eligible cohort")
    training, calibration, test = stratified_bird_split(
        birds,
        training_count=args.training_count,
        calibration_count=args.calibration_count,
        test_count=args.test_count,
        seed=args.split_seed,
    )

    frame = frame.with_columns(stable_observation_ids(frame))
    test_frame = frame.filter(pl.col("individual-local-identifier").is_in(test))
    gaps = build_fixed_gaps(
        test_frame,
        gap_steps=args.gap_steps,
        gaps_per_bird=1,
        seed=args.mask_seed,
        event_id_column="m7_observation_id",
    )
    expected = {
        (bird_id, gap_steps) for bird_id in test for gap_steps in args.gap_steps
    }
    observed = {(gap.bird_id, gap.gap_steps) for gap in gaps}
    if observed != expected:
        raise RuntimeError("Not every external-test bird supports every frozen gap")

    matrix = [
        {"training_seed": seed, "model": model}
        for seed in args.training_seeds
        for model in ("observation_only", "tracking_free_birdflow")
    ]
    output = {
        "schema_version": 1,
        "milestone": "M7",
        "status": "DESIGN_FROZEN_NOT_TRAINED",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "scientific_question": (
            "Does a tracking-free BirdFlow population prior improve token-level "
            "prediction when independent individual tracking observations are scarce?"
        ),
        "primary_endpoint": "external-gap S1 token NLL",
        "secondary_endpoints": [
            "S1 Top-1 accuracy",
            "S1 Brier score",
            "S1 ECE-15",
            "1/2/4/8-step horizon effects",
        ],
        "source_commit": _git("rev-parse", "HEAD"),
        "git_dirty_at_generation": bool(_git("status", "--porcelain")),
        "inputs": [
            _record(data_path),
            _record(audit_path),
            _record(tokenizer_dir / "spatial_tokenizer_config.json"),
            _record(tokenizer_dir / "spatial_tokenizer.pt"),
            _record(prior_path),
        ],
        "split_design": {
            "unit": "bird",
            "stratification": "capture-region identifier prefix",
            "selection_features": ["bird identifier", "capture-region prefix"],
            "tracking_labels_used": False,
            "split_seed": args.split_seed,
        },
        "split": {
            "training_bird_ids": training,
            "calibration_bird_ids": calibration,
            "external_test_bird_ids": test,
            "pairwise_overlap": [],
        },
        "gap_design": {
            "mask_seed": args.mask_seed,
            "gap_steps": sorted(set(args.gap_steps)),
            "gaps_per_bird_per_horizon": 1,
            "right_anchor_excluded_from_scoring_prefix": True,
            "teacher_forcing": (
                "Only earlier hidden tokens required by the autoregressive "
                "factorization are supplied when scoring a multi-step gap."
            ),
        },
        "continuous_gap_masks": [asdict(gap) for gap in gaps],
        "training_seeds": args.training_seeds,
        "experiment_matrix": matrix,
        "paired_initialization_rule": (
            "For each seed, all shape-compatible control parameters are copied "
            "exactly into the treatment initialization before either model trains."
        ),
        "model_comparison": {
            "control": "observation_only",
            "treatment": "tracking_free_birdflow",
        },
        "inference_rule": (
            "Average frozen-seed predictions and use paired bird-level bootstrap; "
            "test labels cannot tune checkpoints, temperatures, prior scale, or "
            "methods."
        ),
        "success_rule": {
            "primary": (
                "95% paired bird-bootstrap CI for control minus treatment S1 NLL "
                "is above zero"
            ),
            "guardrails": {
                "S1 Top-1 treatment-minus-control lower CI": ">= -0.02",
                "S1 Brier treatment-minus-control upper CI": "<= 0.02",
                "S1 ECE-15 treatment-minus-control upper CI": "<= 0.02",
            },
        },
        "scope_limit": (
            "The Dryad flight-altitude analysis subset is not a complete unbiased "
            "telemetry stream; inference is limited to its observed migration sampling."
        ),
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Frozen M7 roles {len(training)}/{len(calibration)}/{len(test)}, "
        f"{len(gaps)} gaps, and {len(matrix)} paired experiments to {output_path}"
    )


if __name__ == "__main__":
    main()
