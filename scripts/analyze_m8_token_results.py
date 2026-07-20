#!/usr/bin/env python3
"""Analyze the complete frozen M8 external token evaluation.

The confirmatory estimand is the equal-bird S1 NLL improvement at the
four-training-bird budget.  This script deliberately reconstructs the complete
expected token-key matrix from the frozen benchmark before computing anything.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

CONTROL = "observation_only"
TREATMENT = "tracking_free_birdflow"
LEVELS = ("S1", "S2")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _token_key(row: dict[str, Any], *, include_model: bool) -> tuple[Any, ...]:
    key = (
        int(row["budget_birds"]),
        int(row["training_seed"]),
        str(row["bird_id"]),
        int(row["gap_steps"]),
        int(row["gap_token_offset"]),
        str(row["observation_id"]),
        str(row["level"]),
    )
    if include_model:
        return (*key[:2], str(row["model"]), *key[2:])
    return key


def _expected_keys(benchmark: dict[str, Any]) -> set[tuple[Any, ...]]:
    matrix = benchmark["experiment_matrix"]
    experiments = {
        (
            int(item["budget_birds"]),
            int(item["training_seed"]),
            str(item["model"]),
        )
        for item in matrix
    }
    if len(experiments) != len(matrix):
        raise RuntimeError("Benchmark experiment matrix contains duplicates")
    expected: set[tuple[Any, ...]] = set()
    for budget, seed, model in experiments:
        for gap in benchmark["continuous_gap_masks"]:
            for offset, observation_id in enumerate(gap["hidden_event_ids"], start=1):
                for level in LEVELS:
                    expected.add(
                        (
                            budget,
                            seed,
                            model,
                            str(gap["bird_id"]),
                            int(gap["gap_steps"]),
                            offset,
                            str(observation_id),
                            level,
                        )
                    )
    return expected


def _validate_token_rows(
    evaluation: dict[str, Any], benchmark: dict[str, Any]
) -> list[dict[str, Any]]:
    if evaluation.get("milestone") != "M8":
        raise ValueError("Evaluation is not an M8 artifact")
    if evaluation.get("status") != "COMPLETE_ALL_40_CHECKPOINTS_SCORED":
        raise RuntimeError("External evaluation is not complete and frozen")
    rows = evaluation.get("token_scores")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Evaluation contains no token scores")

    expected = _expected_keys(benchmark)
    observed: set[tuple[Any, ...]] = set()
    paired: dict[tuple[Any, ...], dict[str, dict[str, Any]]] = defaultdict(dict)
    finite_fields = ("confidence", "target_probability", "nll", "brier_score")
    for row in rows:
        key = _token_key(row, include_model=True)
        if key in observed:
            raise ValueError(f"Duplicate token score key: {key}")
        observed.add(key)
        if row["level"] not in LEVELS:
            raise ValueError(f"Unsupported token level: {row['level']}")
        for field in finite_fields:
            value = float(row[field])
            if not math.isfinite(value):
                raise ValueError(f"Non-finite {field} for token key {key}")
        confidence = float(row["confidence"])
        target_probability = float(row["target_probability"])
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"Confidence outside [0, 1] for token key {key}")
        if not 0.0 <= target_probability <= 1.0:
            raise ValueError(f"Target probability outside [0, 1] for token key {key}")
        if float(row["nll"]) < 0.0 or float(row["brier_score"]) < 0.0:
            raise ValueError(f"Negative proper score for token key {key}")
        pair_key = _token_key(row, include_model=False)
        model = str(row["model"])
        if model not in (CONTROL, TREATMENT):
            raise ValueError(f"Unexpected model arm: {model}")
        paired[pair_key][model] = row

    missing = expected - observed
    extra = observed - expected
    if missing or extra:
        raise RuntimeError(
            "External token-key matrix differs from the frozen benchmark: "
            f"missing={len(missing)}, extra={len(extra)}"
        )
    for key, arms in paired.items():
        if set(arms) != {CONTROL, TREATMENT}:
            raise RuntimeError(f"Incomplete paired token key: {key}")
        control = arms[CONTROL]
        treatment = arms[TREATMENT]
        if int(control["target_id"]) != int(treatment["target_id"]):
            raise RuntimeError(f"Paired target mismatch: {key}")
        if str(control.get("manipulation_group")) != str(
            treatment.get("manipulation_group")
        ):
            raise RuntimeError(f"Paired manipulation metadata mismatch: {key}")

    experiment_count = len(benchmark["experiment_matrix"])
    if experiment_count != int(benchmark["expected_checkpoint_count"]):
        raise RuntimeError("Benchmark experiment count is internally inconsistent")
    if experiment_count != 40:
        raise RuntimeError("M8 requires exactly 40 frozen checkpoints")
    birds = {str(gap["bird_id"]) for gap in benchmark["continuous_gap_masks"]}
    if len(birds) != 7:
        raise RuntimeError("M8 requires exactly seven external birds")
    return rows


def _ece(rows: Sequence[dict[str, Any]], *, bins: int = 15) -> float:
    if not rows:
        raise ValueError("ECE requires at least one token")
    confidence = np.asarray([row["confidence"] for row in rows], dtype=np.float64)
    correct = np.asarray([row["correct"] for row in rows], dtype=np.float64)
    indices = np.minimum((confidence * bins).astype(np.int64), bins - 1)
    value = 0.0
    for index in range(bins):
        selected = indices == index
        if selected.any():
            value += float(selected.mean()) * abs(
                float(correct[selected].mean()) - float(confidence[selected].mean())
            )
    return value


def _metrics(rows: Sequence[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        raise ValueError("Metrics require at least one token")
    return {
        "nll": float(np.mean([row["nll"] for row in rows])),
        "top1_accuracy": float(np.mean([row["correct"] for row in rows])),
        "brier_score": float(np.mean([row["brier_score"] for row in rows])),
        "ece_15": _ece(rows, bins=15),
    }


def _effects(
    control: dict[str, float], treatment: dict[str, float]
) -> dict[str, float]:
    return {
        "nll_improvement": control["nll"] - treatment["nll"],
        "top1_change": treatment["top1_accuracy"] - control["top1_accuracy"],
        "brier_change": treatment["brier_score"] - control["brier_score"],
        "ece_change": treatment["ece_15"] - control["ece_15"],
    }


def _filter_level(
    rows: Iterable[dict[str, Any]],
    *,
    budget: int,
    level: str = "S1",
    horizon: int | None = None,
    birds: set[str] | None = None,
) -> list[dict[str, Any]]:
    return [
        row
        for row in rows
        if row["level"] == level
        and int(row["budget_birds"]) == budget
        and (horizon is None or int(row["gap_steps"]) == horizon)
        and (birds is None or str(row["bird_id"]) in birds)
    ]


def _group_arm_bird(
    rows: Sequence[dict[str, Any]],
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    grouped: dict[str, dict[str, list[dict[str, Any]]]] = {
        CONTROL: defaultdict(list),
        TREATMENT: defaultdict(list),
    }
    for row in rows:
        grouped[str(row["model"])][str(row["bird_id"])].append(row)
    if set(grouped[CONTROL]) != set(grouped[TREATMENT]):
        raise RuntimeError("Control and treatment birds differ")
    counts = {
        arm: {bird: len(values) for bird, values in by_bird.items()}
        for arm, by_bird in grouped.items()
    }
    if counts[CONTROL] != counts[TREATMENT]:
        raise RuntimeError("Control and treatment token counts differ by bird")
    if len(set(counts[CONTROL].values())) != 1:
        raise RuntimeError("Birds do not have equal token counts")
    return grouped


def _flatten_selected(
    by_bird: dict[str, list[dict[str, Any]]], selected: Sequence[str]
) -> list[dict[str, Any]]:
    return [row for bird in selected for row in by_bird[bird]]


def _bootstrap_effects(
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    replicate_indices: np.ndarray,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    birds = sorted(grouped[CONTROL])
    if replicate_indices.ndim != 2 or replicate_indices.shape[1] != len(birds):
        raise ValueError("Bootstrap index matrix has the wrong bird dimension")
    point_control = _metrics(_flatten_selected(grouped[CONTROL], birds))
    point_treatment = _metrics(_flatten_selected(grouped[TREATMENT], birds))
    point = _effects(point_control, point_treatment)
    distributions = {
        name: np.empty(replicate_indices.shape[0], dtype=np.float64) for name in point
    }
    for replicate, indices in enumerate(replicate_indices):
        selected = [birds[int(index)] for index in indices]
        control = _metrics(_flatten_selected(grouped[CONTROL], selected))
        treatment = _metrics(_flatten_selected(grouped[TREATMENT], selected))
        effect = _effects(control, treatment)
        for name, value in effect.items():
            distributions[name][replicate] = value
    estimates = {
        name: {
            "estimate": value,
            "ci_lower": float(np.quantile(distributions[name], 0.025, method="linear")),
            "ci_upper": float(np.quantile(distributions[name], 0.975, method="linear")),
        }
        for name, value in point.items()
    }
    return {
        "bird_count": len(birds),
        "tokens_per_bird_per_arm": len(grouped[CONTROL][birds[0]]),
        "control": point_control,
        "treatment": point_treatment,
        "effects": estimates,
    }, distributions


def _bird_effect_rows(
    grouped: dict[str, dict[str, list[dict[str, Any]]]],
    *,
    budget: int,
    scope: str,
    horizon: int | None,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for bird in sorted(grouped[CONTROL]):
        control_rows = grouped[CONTROL][bird]
        treatment_rows = grouped[TREATMENT][bird]
        control = _metrics(control_rows)
        treatment = _metrics(treatment_rows)
        metadata = {str(row.get("manipulation_group")) for row in control_rows}
        if len(metadata) != 1:
            raise RuntimeError(f"Manipulation metadata drifts within bird {bird}")
        output.append(
            {
                "scope": scope,
                "budget_birds": budget,
                "gap_steps": horizon,
                "bird_id": bird,
                "manipulation_group": metadata.pop(),
                "token_count_per_arm": len(control_rows),
                **_effects(control, treatment),
            }
        )
    return output


def _exact_sign_flip(values: Sequence[float]) -> dict[str, Any]:
    effects = np.asarray(values, dtype=np.float64)
    if effects.ndim != 1 or effects.size == 0 or not np.isfinite(effects).all():
        raise ValueError("Sign-flip effects must be a finite non-empty vector")
    observed = float(effects.mean())
    permuted = np.asarray(
        [
            float((effects * np.asarray(signs, dtype=np.float64)).mean())
            for signs in itertools.product((-1.0, 1.0), repeat=effects.size)
        ],
        dtype=np.float64,
    )
    tolerance = np.finfo(np.float64).eps * max(1.0, abs(observed)) * 16.0
    one_sided = float(np.mean(permuted >= observed - tolerance))
    two_sided = float(np.mean(np.abs(permuted) >= abs(observed) - tolerance))
    return {
        "bird_count": int(effects.size),
        "assignments": int(permuted.size),
        "statistic_mean_bird_nll_improvement": observed,
        "one_sided_p": one_sided,
        "two_sided_p": two_sided,
        "equality_included": True,
        "plus_one_correction": False,
    }


def _descriptive_manipulation(
    rows: Sequence[dict[str, Any]], *, budget: int
) -> dict[str, Any]:
    groups: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        groups[str(row.get("manipulation_group"))].add(str(row["bird_id"]))
    output: dict[str, Any] = {}
    for name, birds in sorted(groups.items()):
        selected = _filter_level(rows, budget=budget, birds=birds)
        grouped = _group_arm_bird(selected)
        control = _metrics(_flatten_selected(grouped[CONTROL], sorted(birds)))
        treatment = _metrics(_flatten_selected(grouped[TREATMENT], sorted(birds)))
        output[name] = {
            "bird_count": len(birds),
            "descriptive_only": True,
            "control": control,
            "treatment": treatment,
            "effects": _effects(control, treatment),
        }
    return output


def _write_csv(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "scope",
        "budget_birds",
        "gap_steps",
        "bird_id",
        "manipulation_group",
        "token_count_per_arm",
        "nll_improvement",
        "top1_change",
        "brier_change",
        "ece_change",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _format_effect(block: dict[str, Any], name: str) -> str:
    value = block["effects"][name]
    return f"{value['estimate']:.6f} [{value['ci_lower']:.6f}, {value['ci_upper']:.6f}]"


def _write_report(path: Path, payload: dict[str, Any]) -> None:
    primary = payload["primary"]
    decision = payload["confirmatory_decision"]
    lines = [
        "# M8 Bald Eagle frozen external token results",
        "",
        f"Status: **{payload['status']}**",
        "",
        (
            "Primary equal-bird S1 NLL improvement (control − BirdFlow) at the "
            f"4-bird training budget: {_format_effect(primary, 'nll_improvement')}."
        ),
        (
            "Exact one-sided sign-flip p-value: "
            f"{primary['exact_sign_flip']['one_sided_p']:.6f}; "
            f"two-sided: {primary['exact_sign_flip']['two_sided_p']:.6f}."
        ),
        "",
        "## Frozen confirmatory decision",
        "",
        f"Overall success rule passed: **{decision['all_frozen_criteria_passed']}**.",
        "",
        "| Criterion | Passed | Estimate and 95% percentile interval |",
        "|---|---:|---|",
    ]
    for name in (
        "primary",
        "top1_noninferiority",
        "brier_noninferiority",
        "ece_noninferiority",
    ):
        item = decision[name]
        lines.append(f"| {name} | {item['passed']} | {item['detail']} |")
    lines.extend(
        [
            "",
            "All four budgets, all four horizons, both model arms, and all outcomes "
            "are retained in the machine-readable JSON. Manipulation-group results "
            "are descriptive because the frozen cohort contains only seven birds.",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--benchmark", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--csv-output", type=Path, required=True)
    parser.add_argument("--report-output", type=Path, required=True)
    args = parser.parse_args()

    evaluation = json.loads(args.evaluation.read_text(encoding="utf-8"))
    benchmark = json.loads(args.benchmark.read_text(encoding="utf-8"))
    sealed_benchmark = evaluation.get("inputs", {}).get("benchmark", {})
    if sealed_benchmark.get("sha256") != _sha256(args.benchmark):
        raise RuntimeError("Evaluation was not produced from this frozen benchmark")
    rows = _validate_token_rows(evaluation, benchmark)
    inference = benchmark["analysis"]
    replicates = int(inference["cluster_bootstrap_replicates"])
    seed = int(inference["bootstrap_seed"])
    birds = sorted({str(row["bird_id"]) for row in rows})
    rng = np.random.default_rng(seed)
    replicate_indices = rng.integers(
        0, len(birds), size=(replicates, len(birds)), endpoint=False
    )

    budgets = sorted(
        {int(item["budget_birds"]) for item in benchmark["experiment_matrix"]}
    )
    horizons = sorted(
        {int(gap["gap_steps"]) for gap in benchmark["continuous_gap_masks"]}
    )
    all_bird_effects: list[dict[str, Any]] = []
    by_budget: dict[str, Any] = {}
    for budget in budgets:
        selected = _filter_level(rows, budget=budget)
        grouped = _group_arm_bird(selected)
        summary, _ = _bootstrap_effects(grouped, replicate_indices=replicate_indices)
        summary["descriptive_manipulation_groups"] = _descriptive_manipulation(
            selected, budget=budget
        )
        by_budget[str(budget)] = summary
        all_bird_effects.extend(
            _bird_effect_rows(
                grouped, budget=budget, scope="all_horizons", horizon=None
            )
        )

    primary_budget = 4
    primary = by_budget[str(primary_budget)]
    primary_birds = [
        row["nll_improvement"]
        for row in all_bird_effects
        if row["scope"] == "all_horizons" and int(row["budget_birds"]) == primary_budget
    ]
    primary["exact_sign_flip"] = _exact_sign_flip(primary_birds)

    by_horizon: dict[str, Any] = {}
    for horizon in horizons:
        selected = _filter_level(rows, budget=primary_budget, horizon=horizon)
        grouped = _group_arm_bird(selected)
        summary, _ = _bootstrap_effects(grouped, replicate_indices=replicate_indices)
        by_horizon[str(horizon)] = summary
        all_bird_effects.extend(
            _bird_effect_rows(
                grouped,
                budget=primary_budget,
                scope="horizon",
                horizon=horizon,
            )
        )

    material = float(inference["material_guardrail"])
    nll = primary["effects"]["nll_improvement"]
    top1 = primary["effects"]["top1_change"]
    brier = primary["effects"]["brier_change"]
    ece = primary["effects"]["ece_change"]
    exact = primary["exact_sign_flip"]
    decisions = {
        "primary": {
            "passed": bool(nll["estimate"] > 0.0 and exact["one_sided_p"] <= 0.05),
            "detail": (
                f"mean={nll['estimate']:.6f}; exact one-sided p="
                f"{exact['one_sided_p']:.6f}"
            ),
        },
        "top1_noninferiority": {
            "passed": bool(top1["ci_lower"] >= -material),
            "detail": _format_effect(primary, "top1_change"),
        },
        "brier_noninferiority": {
            "passed": bool(brier["ci_upper"] <= material),
            "detail": _format_effect(primary, "brier_change"),
        },
        "ece_noninferiority": {
            "passed": bool(ece["ci_upper"] <= material),
            "detail": _format_effect(primary, "ece_change"),
        },
    }
    decisions["all_frozen_criteria_passed"] = all(
        item["passed"] for item in decisions.values()
    )

    exploratory_s2_by_budget: dict[str, Any] = {}
    for budget in budgets:
        grouped = _group_arm_bird(_filter_level(rows, budget=budget, level="S2"))
        summary, _ = _bootstrap_effects(grouped, replicate_indices=replicate_indices)
        exploratory_s2_by_budget[str(budget)] = summary
    exploratory_s2_by_horizon: dict[str, Any] = {}
    for horizon in horizons:
        grouped = _group_arm_bird(
            _filter_level(rows, budget=primary_budget, level="S2", horizon=horizon)
        )
        summary, _ = _bootstrap_effects(grouped, replicate_indices=replicate_indices)
        exploratory_s2_by_horizon[str(horizon)] = summary

    payload = {
        "schema_version": 1,
        "milestone": "M8",
        "status": "COMPLETE_FROZEN_ANALYSIS",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "analysis_population": "S1 external token scores; seven birds weighted equally",
        "primary": primary,
        "secondary_by_training_budget": by_budget,
        "secondary_by_gap_steps_at_primary_budget": by_horizon,
        "exploratory_s2_by_training_budget": exploratory_s2_by_budget,
        "exploratory_s2_by_gap_steps_at_primary_budget": exploratory_s2_by_horizon,
        "confirmatory_decision": decisions,
        "bootstrap": {
            "replicates": replicates,
            "seed": seed,
            "cluster": "bird",
            "interval": "equal-tailed 2.5/97.5 percentile",
            "quantile_method": "linear",
            "same_resample_indices_used_for_all_budgets_and_horizons": True,
            "ece_recomputed_from_resampled_token_confidences_each_replicate": True,
        },
        "ece_definition": {
            "bins": 15,
            "edges": "equal-width [0,1]; [lower,upper), final bin includes 1",
            "weighting": "Tokens pooled after equal-size bird clusters are selected",
        },
        "paired_bird_effects": all_bird_effects,
        "all_outcomes_reported_regardless_of_direction": True,
        "inputs": {
            "evaluation": _record(args.evaluation),
            "benchmark": _record(args.benchmark),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    _write_csv(args.csv_output, all_bird_effects)
    _write_report(args.report_output, payload)
    print(json.dumps(decisions, indent=2))
    print(f"Saved {args.output}, {args.csv_output}, and {args.report_output}")


if __name__ == "__main__":
    main()
