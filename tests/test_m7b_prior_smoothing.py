from __future__ import annotations

import math

import pytest
import torch

from scripts.build_m7b_smoothed_prior import (
    _bounded_fusion_scale,
    _select_background_mixture,
    _uniform_mixture,
)


def test_background_mixture_rounds_unsupported_rate_upward() -> None:
    candidates = [0.01, 0.02, 0.05, 0.1]
    assert _select_background_mixture(5 / 113, candidates) == 0.05
    assert _select_background_mixture(0.01, candidates) == 0.01
    with pytest.raises(ValueError, match="covers"):
        _select_background_mixture(0.2, candidates)


def test_uniform_mixture_removes_zeros_and_preserves_rows() -> None:
    values = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 2.0, 0.0]])
    smoothed = _uniform_mixture(values, 0.2)
    assert torch.allclose(smoothed.sum(dim=-1), torch.ones(2))
    assert torch.all(smoothed >= 0.05)
    assert torch.allclose(smoothed[0], torch.tensor([0.85, 0.05, 0.05, 0.05]))


def test_fusion_scale_respects_relative_logit_guardrail() -> None:
    scale, actual_range = _bounded_fusion_scale(
        mixture=0.05,
        vocabulary_size=256,
        base_scale=0.04858735157374206,
        maximum_logit_range=0.5,
    )
    expected_range = scale * math.log((0.95 + 0.05 / 256) / (0.05 / 256))
    assert scale == pytest.approx(0.04858735157374206)
    assert actual_range == pytest.approx(expected_range)
    assert actual_range <= 0.5
