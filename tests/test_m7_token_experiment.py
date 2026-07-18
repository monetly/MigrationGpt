from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from scripts.analyze_m7_token_results import _effects, _metrics
from scripts.build_m7_token_benchmark import (
    stable_observation_ids,
    stratified_bird_split,
)


def test_m7_split_is_deterministic_stratified_and_disjoint() -> None:
    birds = [f"LA-2024-{index:02d}" for index in range(26)]
    birds += [f"WV-2024-{index:02d}" for index in range(29)]
    birds += ["WI-2023-01"]
    first = stratified_bird_split(
        birds,
        training_count=40,
        calibration_count=8,
        test_count=8,
        seed=20260718,
    )
    second = stratified_bird_split(
        list(reversed(birds)),
        training_count=40,
        calibration_count=8,
        test_count=8,
        seed=20260718,
    )
    assert first == second
    training, calibration, test = first
    assert [len(role) for role in first] == [40, 8, 8]
    assert not set(training) & set(calibration)
    assert not set(training) & set(test)
    assert not set(calibration) & set(test)
    assert sum(value.startswith("LA-") for value in calibration) == 4
    assert sum(value.startswith("LA-") for value in test) == 4
    assert "WI-2023-01" in training


def test_stable_observation_ids_depend_on_exact_observation() -> None:
    start = datetime(2024, 1, 1, 12)
    frame = pl.DataFrame(
        {
            "individual-local-identifier": ["bird-1", "bird-1"],
            "timestamp": [start, start + timedelta(weeks=1)],
            "location-lat": [30.0, 31.0],
            "location-long": [-90.0, -89.0],
        }
    )
    first = stable_observation_ids(frame).to_list()
    second = stable_observation_ids(frame).to_list()
    assert first == second
    assert len(set(first)) == 2
    assert all(value.startswith("dryad-") for value in first)


def test_m7_metric_recomputation_and_effect_directions() -> None:
    control = [
        {
            "nll": 1.0,
            "brier_score": 0.8,
            "correct": False,
            "confidence": 0.6,
        },
        {
            "nll": 0.8,
            "brier_score": 0.6,
            "correct": True,
            "confidence": 0.7,
        },
    ]
    treatment = [
        {
            "nll": 0.5,
            "brier_score": 0.3,
            "correct": True,
            "confidence": 0.8,
        },
        {
            "nll": 0.4,
            "brier_score": 0.2,
            "correct": True,
            "confidence": 0.9,
        },
    ]
    assert _metrics(control)["nll"] == 0.9
    effects = _effects(control, treatment)
    assert effects["nll_improvement"] > 0.0
    assert effects["top1_change"] > 0.0
    assert effects["brier_change"] < 0.0
