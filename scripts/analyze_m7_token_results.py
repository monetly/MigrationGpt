#!/usr/bin/env python3
"""Recompute paired M7 metrics and bird-level bootstrap uncertainty."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np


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


def _metrics(rows: list[dict[str, Any]], *, bins: int = 15) -> dict[str, float]:
    if not rows:
        raise ValueError("Cannot compute metrics from no token rows")
    nll = np.asarray([row["nll"] for row in rows], dtype=np.float64)
    brier = np.asarray([row["brier_score"] for row in rows], dtype=np.float64)
    correct = np.asarray([row["correct"] for row in rows], dtype=np.float64)
    confidence = np.asarray([row["confidence"] for row in rows], dtype=np.float64)
    ece = 0.0
    boundaries = np.linspace(0.0, 1.0, bins + 1)
    for lower, upper in zip(boundaries[:-1], boundaries[1:], strict=True):
        selected = (confidence > lower) & (confidence <= upper)
        if selected.any():
            ece += float(selected.mean()) * abs(
                float(confidence[selected].mean() - correct[selected].mean())
            )
    return {
        "nll": float(nll.mean()),
        "top1_accuracy": float(correct.mean()),
        "brier_score": float(brier.mean()),
        "ece_15": ece,
    }


def _effects(
    control_rows: list[dict[str, Any]], treatment_rows: list[dict[str, Any]]
) -> dict[str, float]:
    control = _metrics(control_rows)
    treatment = _metrics(treatment_rows)
    return {
        "nll_improvement": control["nll"] - treatment["nll"],
        "top1_change": treatment["top1_accuracy"] - control["top1_accuracy"],
        "brier_change": treatment["brier_score"] - control["brier_score"],
        "ece_change": treatment["ece_15"] - control["ece_15"],
    }


def _key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (
        row["bird_id"],
        int(row["gap_steps"]),
        int(row["gap_token_offset"]),
        row["observation_id"],
        row["level"],
    )


def _bootstrap(
    control_rows: list[dict[str, Any]],
    treatment_rows: list[dict[str, Any]],
    *,
    replicates: int,
    seed: int,
    confidence_level: float,
) -> dict[str, dict[str, float]]:
    control_by_bird: dict[str, list[dict[str, Any]]] = {}
    treatment_by_bird: dict[str, list[dict[str, Any]]] = {}
    for row in control_rows:
        control_by_bird.setdefault(str(row["bird_id"]), []).append(row)
    for row in treatment_rows:
        treatment_by_bird.setdefault(str(row["bird_id"]), []).append(row)
    birds = sorted(control_by_bird)
    if birds != sorted(treatment_by_bird):
        raise RuntimeError("Control and treatment bootstrap birds differ")
    rng = np.random.default_rng(seed)
    samples = {
        name: np.empty(replicates) for name in _effects(control_rows, treatment_rows)
    }
    for replicate in range(replicates):
        selected = rng.choice(birds, size=len(birds), replace=True)
        sampled_control = [row for bird in selected for row in control_by_bird[bird]]
        sampled_treatment = [
            row for bird in selected for row in treatment_by_bird[bird]
        ]
        effect = _effects(sampled_control, sampled_treatment)
        for name, value in effect.items():
            samples[name][replicate] = value
    alpha = (1.0 - confidence_level) / 2.0
    point = _effects(control_rows, treatment_rows)
    return {
        name: {
            "estimate": point[name],
            "ci_lower": float(np.quantile(values, alpha)),
            "ci_upper": float(np.quantile(values, 1.0 - alpha)),
        }
        for name, values in samples.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/m7_token_experiment.json")
    )
    parser.add_argument("--run-manifest", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--csv-output", type=Path, default=None)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    output_root = Path(config["output_root"])
    manifest_path = args.run_manifest or output_root / "run_manifest.json"
    output_path = args.output or output_root / "paired_summary.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    evaluations: dict[tuple[int, str], dict[str, Any]] = {}
    input_records: list[dict[str, Any]] = []
    for item in manifest["experiments"]:
        path = Path(item["evaluation"]["path"])
        payload = json.loads(path.read_text(encoding="utf-8"))
        key = (int(item["training_seed"]), str(item["model"]))
        evaluations[key] = payload
        input_records.append(_record(path))

    benchmark_path = Path(config["benchmark"])
    expected_seeds = [
        int(seed)
        for seed in json.loads(benchmark_path.read_text(encoding="utf-8"))[
            "training_seeds"
        ]
    ]
    models = ("observation_only", "tracking_free_birdflow")
    missing = {(seed, model) for seed in expected_seeds for model in models}.difference(
        evaluations
    )
    if missing:
        raise RuntimeError(f"M7 experiment matrix is incomplete: {sorted(missing)}")

    combined: dict[str, list[dict[str, Any]]] = {model: [] for model in models}
    seed_effects: list[dict[str, Any]] = []
    for seed in expected_seeds:
        pair: dict[str, list[dict[str, Any]]] = {}
        for model in models:
            rows = [
                {**row, "seed": seed, "model": model}
                for row in evaluations[(seed, model)]["token_scores"]
                if row["level"] == "S1"
            ]
            pair[model] = rows
            combined[model].extend(rows)
        control_map = {_key(row): row for row in pair["observation_only"]}
        treatment_map = {_key(row): row for row in pair["tracking_free_birdflow"]}
        if control_map.keys() != treatment_map.keys():
            raise RuntimeError(f"Paired token keys differ for seed {seed}")
        if any(
            control_map[key]["target_id"] != treatment_map[key]["target_id"]
            for key in control_map
        ):
            raise RuntimeError(f"Paired targets differ for seed {seed}")
        seed_effects.append(
            {
                "seed": seed,
                **_effects(pair["observation_only"], pair["tracking_free_birdflow"]),
            }
        )

    inference = config["inference"]
    bootstrap_args = {
        "replicates": int(inference["bootstrap_replicates"]),
        "seed": int(inference["bootstrap_seed"]),
        "confidence_level": float(inference["confidence_level"]),
    }
    overall = _bootstrap(
        combined["observation_only"],
        combined["tracking_free_birdflow"],
        **bootstrap_args,
    )
    horizons: dict[str, Any] = {}
    for gap_steps in (1, 2, 4, 8):
        horizons[str(gap_steps)] = _bootstrap(
            [
                row
                for row in combined["observation_only"]
                if int(row["gap_steps"]) == gap_steps
            ],
            [
                row
                for row in combined["tracking_free_birdflow"]
                if int(row["gap_steps"]) == gap_steps
            ],
            **{**bootstrap_args, "seed": bootstrap_args["seed"] + gap_steps},
        )

    descriptive_only = bool(inference.get("descriptive_only", False))
    if descriptive_only:
        decision: dict[str, Any] = {
            "evaluated": False,
            "strong_claim_supported": None,
            "reason": (
                "The external cohort was exposed during M7; M7b effects are "
                "descriptive engineering regression results only."
            ),
        }
    else:
        material = float(inference["material_guardrail"])
        decision = {
            "evaluated": True,
            "primary_nll_improvement": (
                overall["nll_improvement"]["ci_lower"] > 0.0
            ),
            "top1_noninferior": overall["top1_change"]["ci_lower"] >= -material,
            "brier_noninferior": overall["brier_change"]["ci_upper"] <= material,
            "ece_noninferior": overall["ece_change"]["ci_upper"] <= material,
        }
        decision["strong_claim_supported"] = all(
            value for key, value in decision.items() if key != "evaluated"
        )
    payload = {
        "schema_version": 1,
        "milestone": str(config.get("milestone", "M7")),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "analysis": "paired bird-level bootstrap over frozen-seed S1 token scores",
        "metric_directions": {
            "nll_improvement": "control minus treatment; positive favors BirdFlow",
            "top1_change": "treatment minus control; positive favors BirdFlow",
            "brier_change": "treatment minus control; negative favors BirdFlow",
            "ece_change": "treatment minus control; negative favors BirdFlow",
        },
        "model_metrics": {model: _metrics(rows) for model, rows in combined.items()},
        "overall_paired_effects": overall,
        "paired_effects_by_gap_steps": horizons,
        "seed_effects": seed_effects,
        "seed_agreement": {
            "nll_improvement_positive": sum(
                row["nll_improvement"] > 0.0 for row in seed_effects
            ),
            "seed_count": len(seed_effects),
        },
        "decision": decision,
        "descriptive_only": descriptive_only,
        "bootstrap": bootstrap_args,
        "counts": {
            "birds": len({row["bird_id"] for row in combined["observation_only"]}),
            "seeds": len(expected_seeds),
            "control_s1_token_scores": len(combined["observation_only"]),
            "treatment_s1_token_scores": len(combined["tracking_free_birdflow"]),
        },
        "design_inputs": [
            _record(args.config),
            _record(benchmark_path),
            _record(manifest_path),
        ],
        "evaluation_inputs": input_records,
        "validation_checks": {
            "complete_matrix": True,
            "paired_token_keys_exact": True,
            "paired_targets_exact": True,
            "metrics_recomputed_from_token_scores": True,
        },
        "scope_limit": config.get(
            "inference_boundary",
            (
                "Inference applies to the post-release Dryad flight-altitude "
                "analysis subset and its observed migration sampling mechanism."
            ),
        ),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    csv_path = args.csv_output or output_path.with_name("paired_effects.csv")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=(
                "scope",
                "gap_steps",
                "metric",
                "estimate",
                "ci_lower",
                "ci_upper",
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        for metric, values in overall.items():
            writer.writerow(
                {"scope": "overall", "gap_steps": "all", "metric": metric, **values}
            )
        for gap_steps, effects in horizons.items():
            for metric, values in effects.items():
                writer.writerow(
                    {
                        "scope": "horizon",
                        "gap_steps": gap_steps,
                        "metric": metric,
                        **values,
                    }
                )
    print(json.dumps({"overall": overall, "decision": decision}, indent=2))
    print(f"Saved {output_path} and {csv_path}")


if __name__ == "__main__":
    main()
