#!/usr/bin/env python3
"""Summarize paired M6 BirdFlow gains with bird-level bootstrap intervals."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _interval(values: np.ndarray, confidence: float) -> tuple[float, float]:
    alpha = (1.0 - confidence) / 2.0
    return tuple(float(value) for value in np.quantile(values, [alpha, 1.0 - alpha]))


def _bootstrap(
    paired: list[dict[str, Any]], *, replicates: int, seed: int, confidence: float
) -> dict[str, Any]:
    bird_ids = sorted({str(row["bird_id"]) for row in paired})
    by_bird: dict[str, list[float]] = defaultdict(list)
    for row in paired:
        by_bird[str(row["bird_id"])].append(float(row["improvement"]))
    bird_effects = np.array(
        [np.mean(by_bird[bird_id]) for bird_id in bird_ids], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    draws = rng.choice(bird_effects, size=(replicates, len(bird_effects)), replace=True)
    bootstrap_means = draws.mean(axis=1)
    lower, upper = _interval(bootstrap_means, confidence)
    return {
        "bird_count": len(bird_ids),
        "mean_s1_nll_improvement": float(bird_effects.mean()),
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence_level": confidence,
        "bootstrap_replicates": replicates,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/m6_sparse_token_experiments.json", type=Path
    )
    parser.add_argument(
        "--output",
        default="results/paper/m6/formal_calibrated/paired_summary.json",
        type=Path,
    )
    args = parser.parse_args()
    config = json.loads((PROJECT_ROOT / args.config).read_text(encoding="utf-8"))
    root = PROJECT_ROOT / config["output_root"]
    inference = config["inference"]
    model_rows: dict[tuple[int, str, str, str, int], float] = {}
    aggregate_rows: list[dict[str, Any]] = []
    for path in root.glob("seed_*/fraction_*/*/token_evaluation.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for gap_steps, block in payload["aggregate_by_gap_steps"].items():
            aggregate_rows.append(
                {
                    "seed": int(payload["seed"]),
                    "training_fraction": f"{float(payload['training_fraction']):.2f}",
                    "model": str(payload["model_name"]),
                    "gap_steps": int(gap_steps),
                    **{
                        name: float(block["coarse"][name])
                        for name in (
                            "nll",
                            "top1_accuracy",
                            "brier_score",
                            "ece_15",
                        )
                    },
                }
            )
        for row in payload["per_bird_gap"]:
            key = (
                int(payload["seed"]),
                f"{float(payload['training_fraction']):.2f}",
                str(row["bird_id"]),
                str(payload["model_name"]),
                int(row["gap_steps"]),
            )
            model_rows[key] = float(row["coarse_nll"])

    paired: list[dict[str, Any]] = []
    base_keys = {
        (seed, fraction, bird, gap)
        for seed, fraction, bird, _, gap in model_rows
    }
    for seed, fraction, bird_id, gap_steps in sorted(base_keys):
        control_key = (seed, fraction, bird_id, "observation_only", gap_steps)
        treatment_key = (
            seed,
            fraction,
            bird_id,
            "birdflow_log_prior_residual",
            gap_steps,
        )
        if control_key not in model_rows or treatment_key not in model_rows:
            continue
        paired.append(
            {
                "seed": seed,
                "training_fraction": fraction,
                "bird_id": bird_id,
                "gap_steps": gap_steps,
                "control_s1_nll": model_rows[control_key],
                "treatment_s1_nll": model_rows[treatment_key],
                "improvement": model_rows[control_key] - model_rows[treatment_key],
            }
        )

    cells: dict[str, Any] = {}
    grouped: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for row in paired:
        grouped[(row["training_fraction"], row["gap_steps"])].append(row)
    for index, ((fraction, gap_steps), rows) in enumerate(sorted(grouped.items())):
        key = f"fraction_{fraction}_gap_{gap_steps}"
        cells[key] = _bootstrap(
            rows,
            replicates=int(inference["bootstrap_replicates"]),
            seed=int(inference["bootstrap_seed"]) + index,
            confidence=float(inference["confidence_level"]),
        )
        seed_means: dict[int, list[float]] = defaultdict(list)
        for row in rows:
            seed_means[int(row["seed"])].append(float(row["improvement"]))
        cells[key]["seed_mean_improvements"] = {
            str(seed): float(np.mean(values))
            for seed, values in sorted(seed_means.items())
        }
        cells[key]["positive_seed_count"] = int(
            sum(np.mean(values) > 0.0 for values in seed_means.values())
        )

    pooled_by_fraction: dict[str, Any] = {}
    fractions = sorted({row["training_fraction"] for row in paired})
    for index, fraction in enumerate(fractions):
        rows = [row for row in paired if row["training_fraction"] == fraction]
        pooled_by_fraction[fraction] = _bootstrap(
            rows,
            replicates=int(inference["bootstrap_replicates"]),
            seed=int(inference["bootstrap_seed"]) + 100 + index,
            confidence=float(inference["confidence_level"]),
        )

    effect_lookup = {
        (
            row["training_fraction"],
            row["gap_steps"],
            row["bird_id"],
            row["seed"],
        ): row["improvement"]
        for row in paired
    }
    sparsity_interaction: dict[str, Any] = {}
    for index, gap_steps in enumerate(sorted({row["gap_steps"] for row in paired})):
        interaction_rows: list[dict[str, Any]] = []
        bird_seed_keys = {
            (row["bird_id"], row["seed"])
            for row in paired
            if row["gap_steps"] == gap_steps
        }
        for bird_id, seed in sorted(bird_seed_keys):
            low = ("0.10", gap_steps, bird_id, seed)
            full = ("1.00", gap_steps, bird_id, seed)
            if low in effect_lookup and full in effect_lookup:
                interaction_rows.append(
                    {
                        "bird_id": bird_id,
                        "improvement": effect_lookup[low] - effect_lookup[full],
                    }
                )
        sparsity_interaction[str(gap_steps)] = _bootstrap(
            interaction_rows,
            replicates=int(inference["bootstrap_replicates"]),
            seed=int(inference["bootstrap_seed"]) + 200 + index,
            confidence=float(inference["confidence_level"]),
        )

    aggregate_groups: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(
        list
    )
    for row in aggregate_rows:
        aggregate_groups[
            (row["training_fraction"], row["gap_steps"], row["model"])
        ].append(row)
    model_metrics: dict[str, Any] = {}
    for (fraction, gap_steps, model), rows in sorted(aggregate_groups.items()):
        key = f"fraction_{fraction}_gap_{gap_steps}_{model}"
        model_metrics[key] = {
            "seed_count": len(rows),
            **{
                f"mean_{name}": float(np.mean([row[name] for row in rows]))
                for name in ("nll", "top1_accuracy", "brier_score", "ece_15")
            },
        }

    calibration_comparisons: dict[str, Any] = {}
    comparison_keys = {
        (row["training_fraction"], row["gap_steps"]) for row in aggregate_rows
    }
    for fraction, gap_steps in sorted(comparison_keys):
        prefix = f"fraction_{fraction}_gap_{gap_steps}"
        control = model_metrics[f"{prefix}_observation_only"]
        treatment = model_metrics[f"{prefix}_birdflow_log_prior_residual"]
        calibration_comparisons[prefix] = {
            "s1_nll_improvement": control["mean_nll"] - treatment["mean_nll"],
            "ece_change_treatment_minus_control": (
                treatment["mean_ece_15"] - control["mean_ece_15"]
            ),
            "brier_change_treatment_minus_control": (
                treatment["mean_brier_score"] - control["mean_brier_score"]
            ),
            "top1_change_treatment_minus_control": (
                treatment["mean_top1_accuracy"] - control["mean_top1_accuracy"]
            ),
        }

    output = PROJECT_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "milestone": "M6",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "effect_direction": "positive means BirdFlow residual has lower S1 NLL",
        "complete_pair_count": len(paired),
        "cells": cells,
        "pooled_by_fraction": pooled_by_fraction,
        "sparsity_interaction_10pct_minus_100pct": sparsity_interaction,
        "model_metrics": model_metrics,
        "calibration_comparisons": calibration_comparisons,
        "paired_rows": paired,
    }
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(cells, indent=2))
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
