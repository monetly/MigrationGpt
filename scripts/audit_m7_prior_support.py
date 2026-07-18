#!/usr/bin/env python3
"""Diagnose M7 BirdFlow support and tokenizer-interface compatibility."""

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

import numpy as np
import polars as pl
import torch

from scripts.project_birdflow_to_s1 import encode_coordinates_to_s1
from src.models.birdflow import BirdFlowPrior
from src.models.kronos_spatial import KronosSpatialTokenizer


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


def _probability_summary(probabilities: np.ndarray) -> dict[str, Any]:
    probabilities = np.asarray(probabilities, dtype=np.float64)
    return {
        "count": int(probabilities.size),
        "exact_zero_count": int((probabilities == 0.0).sum()),
        "at_or_below_1e-12_count": int((probabilities <= 1e-12).sum()),
        "below_1e-6_count": int((probabilities < 1e-6).sum()),
        "minimum": float(probabilities.min()),
        "median": float(np.median(probabilities)),
        "mean": float(probabilities.mean()),
        "maximum": float(probabilities.max()),
        "clipped_nll_mean": float(-np.log(np.clip(probabilities, 1e-12, None)).mean()),
    }


def _score_indices(
    group: pl.DataFrame,
    target_indices: list[int],
    prior: BirdFlowPrior,
) -> dict[str, Any]:
    source_indices = [index - 1 for index in target_indices]
    source_weeks = torch.tensor(
        [group["timestamp"][index].isocalendar().week for index in source_indices]
    )
    target_weeks = torch.tensor(
        [group["timestamp"][index].isocalendar().week for index in target_indices]
    )
    source_codes = torch.tensor(
        [int(group["spatial_coarse_id"][index]) for index in source_indices]
    )
    target_codes = torch.tensor(
        [int(group["spatial_coarse_id"][index]) for index in target_indices]
    )
    species = str(group["birdflow_species"][0])
    context = prior.sequence_context(species, source_weeks, target_weeks, source_codes)
    row = torch.arange(target_codes.numel())
    mixture_probability = context.coarse_prior[row, target_codes].numpy()
    abundance_probability = context.population_target[row, target_codes].numpy()
    return {
        "mixture_probability": mixture_probability,
        "abundance_probability": abundance_probability,
        "prior_top1_correct": (
            context.coarse_prior.argmax(dim=-1) == target_codes
        ).numpy(),
        "target_codes": target_codes.numpy(),
    }


def _summarize_scores(items: list[dict[str, Any]]) -> dict[str, Any]:
    mixture = np.concatenate([item["mixture_probability"] for item in items])
    abundance = np.concatenate([item["abundance_probability"] for item in items])
    top1 = np.concatenate([item["prior_top1_correct"] for item in items])
    codes = np.concatenate([item["target_codes"] for item in items])
    return {
        "transitions": int(mixture.size),
        "unique_target_codes": int(np.unique(codes).size),
        "coarse_prior_target_probability": _probability_summary(mixture),
        "abundance_target_probability": _probability_summary(abundance),
        "prior_top1_accuracy": float(top1.mean()),
    }


def _diagnostic_status(
    *,
    contextual_encoding: bool,
    same_coordinate_agreement: float,
    role_scores: dict[str, Any],
) -> tuple[str, str]:
    """Classify whether the projected prior targets the scored token variable."""
    all_target_probabilities_zero = all(
        values["coarse_prior_target_probability"]["exact_zero_count"]
        == values["transitions"]
        for values in role_scores.values()
    )
    interface_mismatch = contextual_encoding and same_coordinate_agreement < 1.0
    if interface_mismatch and all_target_probabilities_zero:
        return (
            "FAIL_PRIOR_TOKEN_INTERFACE_MISMATCH",
            "The frozen tokenizer is context-dependent, but BirdFlow coordinates "
            "were projected as independent one-token stationary prototypes. The "
            "resulting prior assigns zero mass to every observed adjacent-transition "
            "target across training, calibration, and external-test birds.",
        )
    if interface_mismatch:
        return (
            "WARN_PRIOR_TOKEN_INTERFACE_MISMATCH",
            "The frozen tokenizer is context-dependent, but BirdFlow coordinates "
            "were projected as independent one-token stationary prototypes. The "
            "projection and scored token variables are not guaranteed to agree.",
        )
    return (
        "PASS_TOKEN_INTERFACE_COMPATIBLE",
        "The BirdFlow projection and tracking observations use the same "
        "coordinate-local token interface.",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/m7_token_experiment.json")
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/research/M7_PRIOR_SUPPORT_AUDIT.json"),
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    benchmark_path = Path(config["benchmark"])
    data_path = Path(config["data_path"])
    prior_path = Path(config["birdflow_prior"])
    tokenizer_dir = Path(config["tokenizer_dir"])
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    frame = pl.read_parquet(data_path).sort(
        ["individual-local-identifier", "timestamp"]
    )
    prior = BirdFlowPrior.from_npz(prior_path)

    groups = {
        str(group["individual-local-identifier"][0]): group
        for group in frame.partition_by(
            "individual-local-identifier", maintain_order=True
        )
    }
    role_scores: dict[str, Any] = {}
    role_keys = {
        "training": "training_bird_ids",
        "calibration": "calibration_bird_ids",
        "external_test": "external_test_bird_ids",
    }
    for role, key in role_keys.items():
        items = [
            _score_indices(
                groups[bird_id], list(range(1, groups[bird_id].height)), prior
            )
            for bird_id in benchmark["split"][key]
        ]
        role_scores[role] = _summarize_scores(items)

    frozen_items: list[dict[str, Any]] = []
    for gap in benchmark["continuous_gap_masks"]:
        group = groups[str(gap["bird_id"])]
        frozen_items.append(
            _score_indices(
                group,
                list(
                    range(
                        int(gap["first_hidden_index"]),
                        int(gap["last_hidden_index"]) + 1,
                    )
                ),
                prior,
            )
        )

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = KronosSpatialTokenizer.from_pretrained(
        tokenizer_dir, map_location=device_name
    )
    stationary_ids = encode_coordinates_to_s1(
        tokenizer,
        frame["location-lat"].to_numpy(),
        frame["location-long"].to_numpy(),
        device=device_name,
    )
    contextual_ids = frame["spatial_coarse_id"].to_numpy()
    abundance = prior.abundance[0].numpy()
    positive = abundance > 0.0
    prior_union = np.flatnonzero(positive.any(axis=0))
    contextual_union = np.unique(contextual_ids)
    stationary_union = np.unique(stationary_ids)
    agreement = stationary_ids == contextual_ids
    contextual_encoding = not (
        tokenizer.config.token_local_geography
        or tokenizer.config.hierarchical_grid_geography
    )
    status, diagnosis = _diagnostic_status(
        contextual_encoding=contextual_encoding,
        same_coordinate_agreement=float(agreement.mean()),
        role_scores=role_scores,
    )

    output = {
        "schema_version": 1,
        "milestone": "M7",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "diagnosis": diagnosis,
        "tokenizer_interface": {
            "tracking_encoding": (
                "causal_prefix_last_token"
                if contextual_encoding
                else "coordinate_local"
            ),
            "birdflow_projection": "independent_stationary_one_token_prototype",
            "rows": frame.height,
            "contextual_unique_s1": int(contextual_union.size),
            "stationary_unique_s1": int(stationary_union.size),
            "same_coordinate_code_agreement": float(agreement.mean()),
            "same_coordinate_code_disagreement_rows": int((~agreement).sum()),
        },
        "prior_support": {
            "vocabulary_size": prior.vocabulary_size,
            "positive_codes_per_week_minimum": int(positive.sum(axis=1).min()),
            "positive_codes_per_week_maximum": int(positive.sum(axis=1).max()),
            "positive_code_union": int(prior_union.size),
            "contextual_code_union": int(contextual_union.size),
            "stationary_code_union": int(stationary_union.size),
            "contextual_codes_in_prior_union": int(
                np.intersect1d(contextual_union, prior_union).size
            ),
            "stationary_codes_in_prior_union": int(
                np.intersect1d(stationary_union, prior_union).size
            ),
        },
        "all_adjacent_transitions_by_role": role_scores,
        "frozen_external_gap_transitions": _summarize_scores(frozen_items),
        "interpretation_rule": (
            "This audit is post-run diagnosis only. It cannot justify selecting a "
            "new prior scale or method on the exposed M7 external-test labels."
        ),
        "required_remediation": (
            "Use a coordinate-local or fixed geographic tokenizer whose S1 is a "
            "pure function of location, freeze its BirdFlow projection on training/"
            "calibration data, and evaluate on a new untouched independent cohort."
        ),
        "inputs": [
            _record(args.config),
            _record(benchmark_path),
            _record(data_path),
            _record(prior_path),
            _record(tokenizer_dir / tokenizer.config_name),
            _record(tokenizer_dir / tokenizer.weights_name),
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
