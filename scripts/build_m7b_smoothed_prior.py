#!/usr/bin/env python3
"""Select and build the M7b nonzero BirdFlow prior without external labels."""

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

import numpy as np
import polars as pl
import torch

from scripts.audit_m7_prior_support import _score_indices, _summarize_scores
from src.models.birdflow import BirdFlowPrior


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


def _select_background_mixture(
    observed_zero_rate: float,
    candidates: list[float],
) -> float:
    """Conservatively round the observed unsupported fraction upward."""
    if not 0.0 <= observed_zero_rate < 1.0:
        raise ValueError("observed_zero_rate must be in [0, 1)")
    if not candidates:
        raise ValueError("background mixture candidates cannot be empty")
    ordered = sorted(float(value) for value in candidates)
    if any(not 0.0 < value < 1.0 for value in ordered):
        raise ValueError("background mixture candidates must be in (0, 1)")
    if len(set(ordered)) != len(ordered):
        raise ValueError("background mixture candidates must be unique")
    for candidate in ordered:
        if candidate >= observed_zero_rate:
            return candidate
    raise ValueError(
        "No background mixture candidate covers the observed zero-support rate"
    )


def _uniform_mixture(values: torch.Tensor, mixture: float) -> torch.Tensor:
    """Mix normalized categorical rows with a uniform background."""
    if not 0.0 < mixture < 1.0:
        raise ValueError("mixture must be in (0, 1)")
    if values.ndim < 1 or values.shape[-1] <= 1:
        raise ValueError("values must end in a categorical vocabulary axis")
    normalized = values.float().clamp_min(0.0)
    normalized = normalized / normalized.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    floor = mixture / normalized.shape[-1]
    smoothed = (1.0 - mixture) * normalized + floor
    return smoothed / smoothed.sum(dim=-1, keepdim=True)


def _bounded_fusion_scale(
    *,
    mixture: float,
    vocabulary_size: int,
    base_scale: float,
    maximum_logit_range: float,
) -> tuple[float, float]:
    """Bound the largest possible relative log-prior contribution."""
    if vocabulary_size <= 1:
        raise ValueError("vocabulary_size must be greater than one")
    if base_scale <= 0.0 or maximum_logit_range <= 0.0:
        raise ValueError("fusion scales and guardrails must be positive")
    floor = mixture / vocabulary_size
    ceiling = 1.0 - mixture + floor
    log_probability_range = math.log(ceiling / floor)
    selected = min(base_scale, maximum_logit_range / log_probability_range)
    return selected, selected * log_probability_range


def _scores_by_role(
    frame: pl.DataFrame,
    benchmark: dict[str, Any],
    prior: BirdFlowPrior,
) -> dict[str, Any]:
    groups = {
        str(group["individual-local-identifier"][0]): group
        for group in frame.partition_by(
            "individual-local-identifier", maintain_order=True
        )
    }
    role_keys = {
        "training": "training_bird_ids",
        "calibration": "calibration_bird_ids",
    }
    output: dict[str, Any] = {}
    for role, split_key in role_keys.items():
        bird_ids = [str(value) for value in benchmark["split"][split_key]]
        missing = sorted(set(bird_ids).difference(groups))
        if missing:
            raise ValueError(f"Selection frame is missing {role} birds: {missing}")
        items = [
            _score_indices(
                groups[bird_id], list(range(1, groups[bird_id].height)), prior
            )
            for bird_id in bird_ids
        ]
        output[role] = _summarize_scores(items)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m7b_prior_smoothing.json"),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    benchmark_path = Path(config["benchmark"])
    data_path = Path(config["data_path"])
    raw_prior_path = Path(config["raw_prior"])
    output_prior_path = Path(config["output_prior"])
    output_path = args.output or Path(config["output"])
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))

    role_to_key = {
        "training": "training_bird_ids",
        "calibration": "calibration_bird_ids",
    }
    selection_roles = [str(value) for value in config["selection_roles"]]
    if selection_roles != ["training", "calibration"]:
        raise ValueError("M7b selection roles must be training and calibration only")
    development_ids = [
        str(bird_id)
        for role in selection_roles
        for bird_id in benchmark["split"][role_to_key[role]]
    ]
    external_ids = {
        str(value) for value in benchmark["split"]["external_test_bird_ids"]
    }
    if set(development_ids).intersection(external_ids):
        raise RuntimeError("Development and external-test birds overlap")

    bird_column = str(config["bird_id_column"])
    frame = (
        pl.scan_parquet(data_path)
        .filter(pl.col(bird_column).cast(pl.String).is_in(development_ids))
        .collect()
        .with_columns(pl.col(bird_column).cast(pl.String))
        .sort([bird_column, "timestamp"])
    )
    observed_ids = set(frame[bird_column].unique().to_list())
    if observed_ids != set(development_ids):
        raise RuntimeError("Filtered selection frame does not match frozen roles")
    if observed_ids.intersection(external_ids):
        raise RuntimeError("External-test labels entered the selection frame")

    raw_prior = BirdFlowPrior.from_npz(raw_prior_path)
    raw_scores = _scores_by_role(frame, benchmark, raw_prior)
    raw_zero_rates = {
        role: (
            metrics["coarse_prior_target_probability"]["exact_zero_count"]
            / metrics["transitions"]
        )
        for role, metrics in raw_scores.items()
    }
    maximum_zero_rate = max(raw_zero_rates.values())
    mixture = _select_background_mixture(
        maximum_zero_rate,
        [float(value) for value in config["background_mixture_candidates"]],
    )
    fusion_scale, actual_logit_range = _bounded_fusion_scale(
        mixture=mixture,
        vocabulary_size=raw_prior.vocabulary_size,
        base_scale=float(config["base_birdflow_prior_scale"]),
        maximum_logit_range=float(config["maximum_prior_logit_range"]),
    )

    abundance = _uniform_mixture(raw_prior.abundance, mixture)
    transitions = (
        None
        if raw_prior.transitions is None
        else _uniform_mixture(raw_prior.transitions, mixture)
    )
    output_arrays: dict[str, np.ndarray] = {
        "species": np.asarray(raw_prior.species, dtype=np.str_),
        "abundance": abundance.numpy().astype(np.float32, copy=False),
        "uniform_background_mixture": np.asarray(mixture, dtype=np.float64),
        "fixed_birdflow_prior_scale": np.asarray(fusion_scale, dtype=np.float64),
    }
    if transitions is not None:
        output_arrays["transitions"] = transitions.numpy().astype(
            np.float32, copy=False
        )
    output_prior_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_prior_path, **output_arrays)

    smoothed_prior = BirdFlowPrior.from_npz(output_prior_path)
    smoothed_scores = _scores_by_role(frame, benchmark, smoothed_prior)
    threshold = float(config["support_gate_probability"])
    support_violations = {
        role: metrics["coarse_prior_target_probability"][
            "at_or_below_1e-12_count"
        ]
        for role, metrics in smoothed_scores.items()
    }
    if threshold != 1e-12:
        raise ValueError("Current score audit requires support_gate_probability=1e-12")
    if any(support_violations.values()):
        raise RuntimeError(
            f"Smoothed prior still has support gaps: {support_violations}"
        )

    payload = {
        "schema_version": 1,
        "milestone": str(config["milestone"]),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_DEVELOPMENT_ONLY_SMOOTHING_SELECTION",
        "confirmatory_use_allowed": False,
        "ready_for_geographic_preflight": True,
        "selection_policy": config["selection_policy"],
        "selection_roles": selection_roles,
        "external_test_labels_used": False,
        "development_birds": len(development_ids),
        "development_rows": frame.height,
        "raw_exact_zero_target_rates": raw_zero_rates,
        "maximum_raw_exact_zero_target_rate": maximum_zero_rate,
        "background_mixture_candidates": config["background_mixture_candidates"],
        "selected_uniform_background_mixture": mixture,
        "minimum_probability_floor": mixture / raw_prior.vocabulary_size,
        "fusion": {
            "policy": (
                "Use the architecture default weak log-prior scale, reduced only "
                "if required by the predeclared maximum relative logit range."
            ),
            "base_scale": float(config["base_birdflow_prior_scale"]),
            "selected_fixed_scale": fusion_scale,
            "maximum_allowed_logit_range": float(
                config["maximum_prior_logit_range"]
            ),
            "actual_maximum_logit_range": actual_logit_range,
        },
        "raw_support_by_role": raw_scores,
        "smoothed_support_by_role": smoothed_scores,
        "support_gate_zero_counts": support_violations,
        "inference_boundary": config["inference_boundary"],
        "inputs": [
            _record(args.config),
            _record(benchmark_path),
            _record(data_path),
            _record(raw_prior_path),
        ],
        "output_prior": _record(output_prior_path),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    print(f"Saved smoothed prior to {output_prior_path}")
    print(f"Saved selection report to {output_path}")


if __name__ == "__main__":
    main()
