from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest
import torch

from scripts.build_m9_direct_s2_prior import project_fine_abundance
from scripts.calibrate_m9_direct_s2_prior import fit_beta
from src.models.birdflow_s2 import (
    BirdFlowFinePrior,
    apply_birdflow_fine_prior,
    sample_next_with_birdflow_fine_prior,
)
from src.models.kronos_spatial import (
    KronosSpatialTokenizer,
    KronosSpatialTokenizerConfig,
)
from src.models.trajectory_prediction_data import TrajectoryPredictionDataset
from src.models.trajectory_predictor import (
    HierarchicalTrajectoryPredictor,
    TrajectoryPredictorConfig,
)


def _fine_mass(*, weeks: int = 52, vocabulary: int = 4) -> torch.Tensor:
    values = torch.zeros(1, weeks, vocabulary, vocabulary)
    for week in range(weeks):
        for coarse in range(vocabulary):
            values[0, week, coarse, (coarse + week) % vocabulary] = 1.0 / vocabulary
    return values


def _frame() -> pl.DataFrame:
    start = datetime(2024, 1, 1)
    return pl.DataFrame(
        [
            {
                "individual-local-identifier": "bird-a",
                "individual-taxon-canonical-name": "Species alpha",
                "location-lat": 30.0 + step,
                "location-long": 110.0 + step,
                "datetime": start + timedelta(weeks=step),
                "spatial_coarse_id": step % 4,
                "spatial_fine_id": (2 * step) % 4,
            }
            for step in range(5)
        ]
    )


def test_fine_prior_normalizes_supported_rows_and_keeps_unsupported_uniform() -> None:
    values = torch.zeros(1, 2, 4, 4)
    values[0, :, 1, 2] = 1.0
    prior = BirdFlowFinePrior(
        ["Species alpha"],
        values,
        strict=True,
        uniform_background_mixture=0.05,
    )

    selected = prior.sequence_prior(
        "Species alpha",
        torch.tensor([1, 2]),
        torch.tensor([1, 0]),
    )
    assert selected.shape == (2, 4)
    assert selected[0, 2] == pytest.approx(0.9625)
    assert torch.allclose(selected[1], torch.full((4,), 0.25))
    assert torch.allclose(selected.sum(dim=-1), torch.ones(2))


def test_dataset_aligns_fine_prior_with_target_week_and_target_s1() -> None:
    fine_prior = BirdFlowFinePrior(
        ["Species alpha"],
        _fine_mass(),
        strict=True,
    )
    dataset = TrajectoryPredictionDataset(
        _frame(),
        sequence_length=4,
        stride=4,
        min_sequence_length=2,
        birdflow_fine_prior=fine_prior,
    )

    item = dataset[0]
    selected = item["birdflow_fine_prior"]
    assert isinstance(selected, torch.Tensor)
    assert selected.shape == (4, 4)
    # First target is S1=1 in ISO week 2 (zero-based week index 1), so S2=2.
    assert int(selected[0].argmax()) == 2
    assert float(selected[0, 2]) == pytest.approx(0.9625)


def test_beta_zero_is_exact_and_positive_beta_improves_matching_prior() -> None:
    logits = torch.zeros(6, 4, dtype=torch.float64)
    targets = torch.tensor([0, 1, 2, 0, 1, 2])
    priors = torch.full_like(logits, 0.05 / 4)
    priors[torch.arange(targets.numel()), targets] += 0.95
    bird_ids = ["a", "a", "a", "b", "b", "b"]

    assert apply_birdflow_fine_prior(logits, priors, 0.0) is logits
    fitted = fit_beta(
        logits,
        priors,
        targets,
        bird_ids,
        temperature=1.0,
    )
    assert 0.0 < fitted["beta"] <= 0.25
    assert fitted["equal_bird_s2_nll"] < fitted["beta_zero_nll"]


def test_rollout_helper_selects_prior_after_sampling_s1() -> None:
    model = HierarchicalTrajectoryPredictor(
        TrajectoryPredictorConfig(
            coarse_vocabulary_size=4,
            fine_vocabulary_size=4,
            model_dim=16,
            num_layers=1,
            num_heads=4,
            feedforward_dim=32,
            dropout=0.0,
            max_sequence_length=3,
        )
    ).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.coarse_head.bias[2] = 1.0

    conditionals = torch.full((1, 4, 4), 0.05 / 4)
    conditionals[0, 2, 3] += 0.95
    next_coarse, next_fine = sample_next_with_birdflow_fine_prior(
        model,
        torch.tensor([[0, 1, 1]]),
        torch.tensor([[0, 1, 1]]),
        conditionals,
        fine_prior_scale=0.25,
        top_k=1,
    )
    assert int(next_coarse) == 2
    assert int(next_fine) == 3


def test_projection_conserves_weekly_mass_in_joint_tokens() -> None:
    tokenizer = KronosSpatialTokenizer(
        KronosSpatialTokenizerConfig(
            latent_bits=4,
            token_local_geography=True,
            hierarchical_grid_geography=True,
            grid_coarse_bins_per_axis=2,
            grid_fine_bins_per_axis=2,
        )
    )
    archive = {
        "latitude": np.asarray([-45.0, 45.0]),
        "longitude": np.asarray([-90.0, 90.0]),
        "abundance": np.asarray([[0.7, 0.2], [0.3, 0.8]]),
    }
    projected, qa = project_fine_abundance(archive, tokenizer)

    assert projected.shape == (1, 2, 4, 4)
    assert np.allclose(projected.sum(axis=(-2, -1)), 1.0)
    assert qa["source_cells"] == 2
    assert qa["joint_codes_used"] == 2


def test_strict_fine_prior_rejects_invalid_weekly_mass() -> None:
    invalid = _fine_mass(weeks=2)
    invalid[0, 0] *= 0.5
    with pytest.raises(ValueError, match="sum to one"):
        BirdFlowFinePrior(["Species alpha"], invalid, strict=True)
