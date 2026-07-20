from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from scripts.analyze_m8_token_results import (
    CONTROL,
    TREATMENT,
    _bootstrap_effects,
    _ece,
    _exact_sign_flip,
    _group_arm_bird,
    _validate_token_rows,
)


def _synthetic_m8() -> tuple[dict, dict]:
    birds = [f"m8-{index:016x}" for index in range(7)]
    gaps = []
    for bird_index, bird in enumerate(birds):
        for horizon in (1, 2, 4, 8):
            gaps.append(
                {
                    "bird_id": bird,
                    "gap_steps": horizon,
                    "hidden_event_ids": [
                        f"m8o-{bird_index}-{horizon}-{offset}"
                        for offset in range(horizon)
                    ],
                }
            )
    matrix = [
        {
            "budget_birds": budget,
            "training_seed": seed,
            "model": model,
        }
        for budget in (4, 8, 12, 20)
        for seed in (42, 43, 44, 45, 46)
        for model in (CONTROL, TREATMENT)
    ]
    benchmark = {
        "experiment_matrix": matrix,
        "expected_checkpoint_count": 40,
        "continuous_gap_masks": gaps,
    }
    rows = []
    for experiment in matrix:
        for gap in gaps:
            bird_index = birds.index(gap["bird_id"])
            for offset, observation_id in enumerate(gap["hidden_event_ids"], start=1):
                for level in ("S1", "S2"):
                    treatment = experiment["model"] == TREATMENT
                    probability = 0.6 if treatment else 0.5
                    rows.append(
                        {
                            **experiment,
                            "bird_id": gap["bird_id"],
                            "manipulation_group": (
                                "none" if bird_index < 4 else "reintroduction"
                            ),
                            "gap_steps": gap["gap_steps"],
                            "gap_token_offset": offset,
                            "observation_id": observation_id,
                            "level": level,
                            "target_id": bird_index,
                            "prediction_id": bird_index if treatment else 255,
                            "correct": treatment,
                            "confidence": probability,
                            "target_probability": probability,
                            "nll": -float(np.log(probability)),
                            "brier_score": 0.3 if treatment else 0.5,
                        }
                    )
    evaluation = {
        "milestone": "M8",
        "status": "COMPLETE_ALL_40_CHECKPOINTS_SCORED",
        "token_scores": rows,
    }
    return benchmark, evaluation


def test_complete_m8_matrix_has_8400_unique_token_scores() -> None:
    benchmark, evaluation = _synthetic_m8()
    rows = _validate_token_rows(evaluation, benchmark)
    assert len(rows) == 40 * 7 * 15 * 2


@pytest.mark.parametrize("failure", ["missing", "target_drift", "duplicate"])
def test_m8_matrix_fails_closed(failure: str) -> None:
    benchmark, evaluation = _synthetic_m8()
    if failure == "missing":
        evaluation["token_scores"].pop()
    elif failure == "target_drift":
        treatment = next(
            row for row in evaluation["token_scores"] if row["model"] == TREATMENT
        )
        treatment["target_id"] += 1
    else:
        evaluation["token_scores"].append(deepcopy(evaluation["token_scores"][0]))
    with pytest.raises((RuntimeError, ValueError)):
        _validate_token_rows(evaluation, benchmark)


def test_exact_seven_bird_sign_flip_enumerates_all_assignments() -> None:
    result = _exact_sign_flip([1.0] * 7)
    assert result["assignments"] == 128
    assert result["one_sided_p"] == pytest.approx(1 / 128)
    assert result["two_sided_p"] == pytest.approx(2 / 128)


def test_ece_is_recomputed_after_cluster_resampling() -> None:
    rows = []
    for model in (CONTROL, TREATMENT):
        for bird, correct in (("a", False), ("b", True)):
            rows.append(
                {
                    "model": model,
                    "bird_id": bird,
                    "confidence": 0.1,
                    "correct": correct,
                    "nll": 1.0,
                    "brier_score": 0.5,
                }
            )
    assert _ece(rows[:2]) == pytest.approx(0.4)
    grouped = _group_arm_bird(rows)
    summary, distributions = _bootstrap_effects(
        grouped,
        replicate_indices=np.asarray([[0, 0], [0, 1], [1, 1]]),
    )
    assert summary["control"]["ece_15"] == pytest.approx(0.4)
    assert distributions["ece_change"].tolist() == pytest.approx([0.0, 0.0, 0.0])
