from __future__ import annotations

import polars as pl

from scripts.run_m10_external_confirmation import (
    confirmation_gate,
    evaluation_chunks,
    exact_binomial_sign_test,
)


def test_evaluation_chunks_score_each_transition_once() -> None:
    frame = pl.DataFrame(
        {
            "trajectory-segment-id": ["a"] * 11 + ["b"] * 4,
            "timestamp": list(range(11)) + list(range(4)),
            "value": list(range(15)),
        }
    )
    chunked = evaluation_chunks(frame, sequence_length=4)
    transitions = sum(
        part.height - 1 for part in chunked.partition_by("m10-evaluation-chunk-id")
    )
    assert transitions == (11 - 1) + (4 - 1)
    assert chunked["m10-evaluation-chunk-id"].n_unique() == 4


def test_confirmation_gate_requires_primary_and_guardrails() -> None:
    summary = {
        "s1_nll": {"mean": 0.0},
        "s2_nll": {
            "mean": 0.1,
            "positive_birds": 8,
            "total_birds": 10,
            "bootstrap_95_ci": [0.01, 0.2],
            "paired_test": {"one_sided_positive_p": 0.02},
        },
        "joint_nll": {"mean": 0.1},
        "s2_top1": {"mean": 0.01},
    }
    gate = {
        "s2_exact_one_sided_sign_flip_p_max": 0.05,
        "minimum_positive_s2_bird_fraction": 0.6,
        "mean_s1_nll_improvement_floor": -0.01,
        "mean_s2_top1_change_floor": 0.0,
    }
    assert confirmation_gate(summary, gate)["passed"] is True
    summary["s2_nll"]["bootstrap_95_ci"][0] = -0.001
    assert confirmation_gate(summary, gate)["passed"] is False


def test_exact_binomial_sign_test_excludes_ties() -> None:
    result = exact_binomial_sign_test([1.0, 2.0, 3.0, 0.0, -1.0])
    assert result["positive"] == 3
    assert result["negative"] == 1
    assert result["ties"] == 1
    assert result["one_sided_positive_p"] == 5 / 16
