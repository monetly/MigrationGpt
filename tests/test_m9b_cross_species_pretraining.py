from __future__ import annotations

import hashlib
from pathlib import Path

import torch

from scripts.build_m9b_cross_species_pretraining import (
    pseudonymize_source_bird,
    validation_birds,
)
from scripts.run_m9b_cross_species_pretraining import (
    create_selective_initialization,
    development_gate,
)
from src.models.trajectory_predictor import (
    HierarchicalTrajectoryPredictor,
    TrajectoryPredictorConfig,
)


def test_source_pseudonym_and_validation_rank_are_identifier_only() -> None:
    first = pseudonymize_source_bird("bird-a", salt="source::")
    second = pseudonymize_source_bird("bird-b", salt="source::")
    assert first == pseudonymize_source_bird("bird-a", salt="source::")
    assert first != second
    assert first.startswith("m9b-")

    birds = [first, second, "m9b-third", "m9b-fourth"]
    expected = sorted(
        birds,
        key=lambda bird: hashlib.sha256(f"rank::{bird}".encode()).hexdigest(),
    )[:2]
    assert validation_birds(birds, count=2, rank_salt="rank::") == expected


def _model_config(*, birdflow: bool) -> TrajectoryPredictorConfig:
    return TrajectoryPredictorConfig(
        model_dim=16,
        num_layers=1,
        num_heads=4,
        feedforward_dim=32,
        dropout=0.0,
        max_sequence_length=8,
        birdflow_context_dim=5 if birdflow else 0,
        use_birdflow_context=birdflow,
        learn_birdflow_prior_scale=False,
    )


def test_selective_initialization_copies_only_whitelist(tmp_path: Path) -> None:
    torch.manual_seed(11)
    source = HierarchicalTrajectoryPredictor(_model_config(birdflow=False))
    torch.manual_seed(22)
    target = HierarchicalTrajectoryPredictor(_model_config(birdflow=True))
    source_dir = source.save_pretrained(tmp_path / "source")
    target_dir = target.save_pretrained(tmp_path / "target")
    output_dir = tmp_path / "output"
    copied_prefixes = [
        "fine_embedding.",
        "position_embedding.",
        "transformer.",
        "input_norm.",
        "output_norm.",
        "fine_condition_norm.",
        "fine_head.",
    ]
    protected_prefixes = [
        "coarse_embedding.",
        "coarse_head.",
        "next_coarse_embedding.",
        "birdflow_projection.",
        "birdflow_logit_scale_raw",
    ]

    manifest = create_selective_initialization(
        source_checkpoint=source_dir,
        m8_initialization=target_dir,
        output_dir=output_dir,
        copied_prefixes=copied_prefixes,
        protected_prefixes=protected_prefixes,
        seed=42,
    )
    result = HierarchicalTrajectoryPredictor.from_pretrained(output_dir).state_dict()
    source_state = source.state_dict()
    target_state = target.state_dict()
    copied = set(manifest["copied_tensor_names"])
    assert copied
    for name, value in result.items():
        if name in copied:
            assert torch.equal(value, source_state[name])
        else:
            assert torch.equal(value, target_state[name])
    assert manifest["unlisted_changed_tensors"] == []


def test_development_gate_enforces_primary_and_guardrails() -> None:
    gate = {
        "minimum_positive_birds": 4,
        "s1_nll_improvement_floor": -0.01,
        "s2_top1_change_floor": 0.0,
    }
    passing = [
        {
            "s2_nll_improvement": 0.02,
            "s1_nll_improvement": 0.0,
            "joint_nll_improvement": 0.02,
            "s2_top1_change": 0.01,
        }
        for _ in range(6)
    ]
    assert development_gate(passing, gate)["passed"] is True

    failing = [dict(row) for row in passing]
    for row in failing[3:]:
        row["s2_nll_improvement"] = -0.03
        row["joint_nll_improvement"] = -0.03
    result = development_gate(failing, gate)
    assert result["passed"] is False
    assert result["positive_birds"] == 3
    assert result["checks"]["minimum_positive_birds"] is False
