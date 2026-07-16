from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl
import pytest
import torch

from src.evaluation.token_metrics import (
    brier_score,
    expected_calibration_error,
    prediction_set_coverage,
    token_nll,
    topk_accuracy,
)
from src.models.sparse_observation import (
    build_fixed_gaps,
    nested_bird_subsets,
    sparse_observation_indices,
    validate_split_roles,
)
from src.models.trajectory_predictor import (
    HierarchicalTrajectoryPredictor,
    TrajectoryPredictorConfig,
)


def _frame() -> pl.DataFrame:
    start = datetime(2024, 1, 1)
    return pl.DataFrame(
        [
            {
                "event-id": bird * 100 + step,
                "individual-local-identifier": f"bird-{bird}",
                "timestamp": start + timedelta(weeks=step),
            }
            for bird in range(2)
            for step in range(12)
        ]
    )


def test_nested_subsets_are_deterministic_and_nested() -> None:
    birds = [f"bird-{index}" for index in range(20)]
    first = nested_bird_subsets(birds, seed=7)
    second = nested_bird_subsets(reversed(birds), seed=7)
    assert first == second
    sets = [set(first[key]) for key in ("0.10", "0.25", "0.50", "1.00")]
    assert [len(value) for value in sets] == [2, 5, 10, 20]
    assert sets[0] < sets[1] < sets[2] < sets[3]


def test_fixed_gaps_are_reproducible_and_have_two_anchors() -> None:
    first = build_fixed_gaps(_frame(), gap_steps=(1, 4, 8), seed=11)
    second = build_fixed_gaps(_frame(), gap_steps=(1, 4, 8), seed=11)
    assert first == second
    assert len(first) == 6
    for gap in first:
        assert gap.first_hidden_index == gap.left_anchor_index + 1
        assert gap.right_anchor_index == gap.last_hidden_index + 1
        assert len(gap.hidden_event_ids) == gap.gap_steps


def test_sparse_indices_keep_endpoints_and_split_roles_do_not_overlap() -> None:
    selected = sparse_observation_indices(20, 0.25, seed=9)
    assert len(selected) == 5
    assert selected[0] == 0 and selected[-1] == 19
    validate_split_roles(["a", "b"], ["c"], ["d"])
    with pytest.raises(ValueError, match="overlap"):
        validate_split_roles(["a"], ["b"], ["a"])


def test_token_metrics_reward_correct_calibrated_predictions() -> None:
    logits = torch.tensor([[[8.0, 0.0, 0.0], [0.0, 8.0, 0.0]]])
    targets = torch.tensor([[0, 1]])
    wrong = torch.tensor([[[0.0, 8.0, 0.0], [8.0, 0.0, 0.0]]])
    assert token_nll(logits, targets) < token_nll(wrong, targets)
    assert brier_score(logits, targets) < brier_score(wrong, targets)
    assert topk_accuracy(logits, targets, ks=(1, 2)) == {1: 1.0, 2: 1.0}
    assert expected_calibration_error(logits, targets) < 0.01
    assert prediction_set_coverage(logits, targets, 0.8) == 1.0


def test_fixed_log_prior_scale_is_exact_and_frozen() -> None:
    model = HierarchicalTrajectoryPredictor(
        TrajectoryPredictorConfig(
            coarse_vocabulary_size=3,
            fine_vocabulary_size=3,
            model_dim=8,
            num_layers=1,
            num_heads=2,
            feedforward_dim=16,
            max_sequence_length=2,
            birdflow_context_dim=4,
            use_birdflow_context=True,
            birdflow_prior_scale=1.0,
            learn_birdflow_prior_scale=False,
        )
    )
    with torch.no_grad():
        model.coarse_head.weight.zero_()
        model.coarse_head.bias.zero_()
    prior = torch.tensor([[[0.1, 0.2, 0.7]]])
    fused = model._coarse_logits(torch.zeros(1, 1, 8), prior)
    assert torch.allclose(fused.softmax(-1), prior, atol=1e-6)
    assert not model.birdflow_logit_scale_raw.requires_grad
