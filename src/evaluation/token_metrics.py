"""Probability-aware metrics for hierarchical spatial-token prediction."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor
from torch.nn import functional as F


def token_nll(logits: Tensor, targets: Tensor, mask: Tensor | None = None) -> Tensor:
    """Mean token negative log likelihood over selected positions."""
    if logits.shape[:-1] != targets.shape:
        raise ValueError("targets must match the leading logits dimensions")
    losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="none"
    ).reshape_as(targets)
    if mask is None:
        return losses.mean()
    if mask.shape != targets.shape:
        raise ValueError("mask must match targets")
    weights = mask.to(losses.dtype)
    return (losses * weights).sum() / weights.sum().clamp_min(1.0)


def topk_accuracy(
    logits: Tensor,
    targets: Tensor,
    ks: Sequence[int] = (1, 5, 10),
    mask: Tensor | None = None,
) -> dict[int, float]:
    """Return masked Top-k accuracies for one token vocabulary."""
    if logits.shape[:-1] != targets.shape:
        raise ValueError("targets must match the leading logits dimensions")
    selected = (
        torch.ones_like(targets, dtype=torch.bool) if mask is None else mask.bool()
    )
    if selected.shape != targets.shape:
        raise ValueError("mask must match targets")
    denominator = int(selected.sum().item())
    if denominator == 0:
        return {int(k): float("nan") for k in ks}
    result: dict[int, float] = {}
    for k in ks:
        if k <= 0:
            raise ValueError("Top-k values must be positive")
        indices = logits.topk(min(int(k), logits.shape[-1]), dim=-1).indices
        correct = (indices == targets.unsqueeze(-1)).any(dim=-1) & selected
        result[int(k)] = float(correct.sum().item() / denominator)
    return result


def brier_score(logits: Tensor, targets: Tensor, mask: Tensor | None = None) -> Tensor:
    """Multiclass Brier score over selected positions."""
    probabilities = F.softmax(logits.float(), dim=-1)
    truth = F.one_hot(targets, num_classes=logits.shape[-1]).to(probabilities.dtype)
    per_token = ((probabilities - truth) ** 2).sum(dim=-1)
    if mask is None:
        return per_token.mean()
    weights = mask.to(per_token.dtype)
    return (per_token * weights).sum() / weights.sum().clamp_min(1.0)


def expected_calibration_error(
    logits: Tensor,
    targets: Tensor,
    *,
    bins: int = 10,
    mask: Tensor | None = None,
) -> Tensor:
    """Top-label expected calibration error."""
    if bins <= 1:
        raise ValueError("bins must be greater than one")
    probabilities = F.softmax(logits.float(), dim=-1)
    confidence, prediction = probabilities.max(dim=-1)
    selected = (
        torch.ones_like(targets, dtype=torch.bool) if mask is None else mask.bool()
    )
    confidence = confidence[selected]
    correct = (prediction[selected] == targets[selected]).float()
    if confidence.numel() == 0:
        return logits.sum() * 0.0
    edges = torch.linspace(0.0, 1.0, bins + 1, device=logits.device)
    error = logits.sum() * 0.0
    for index in range(bins):
        lower, upper = edges[index], edges[index + 1]
        in_bin = (confidence > lower) & (confidence <= upper)
        if index == 0:
            in_bin = (confidence >= lower) & (confidence <= upper)
        if torch.any(in_bin):
            error = (
                error
                + in_bin.float().mean()
                * (correct[in_bin].mean() - confidence[in_bin].mean()).abs()
            )
    return error


def prediction_set_coverage(
    logits: Tensor,
    targets: Tensor,
    mass: float,
    mask: Tensor | None = None,
) -> float:
    """Coverage of the descending-probability set reaching ``mass``."""
    if not 0.0 < mass <= 1.0:
        raise ValueError("mass must be within (0, 1]")
    probabilities = F.softmax(logits.float(), dim=-1)
    sorted_probabilities, sorted_indices = probabilities.sort(dim=-1, descending=True)
    included = sorted_probabilities.cumsum(dim=-1) - sorted_probabilities < mass
    target_rank = (sorted_indices == targets.unsqueeze(-1)).float().argmax(dim=-1)
    covered = included.gather(-1, target_rank.unsqueeze(-1)).squeeze(-1)
    selected = (
        torch.ones_like(targets, dtype=torch.bool) if mask is None else mask.bool()
    )
    if not torch.any(selected):
        return float("nan")
    return float(covered[selected].float().mean().item())


__all__ = [
    "brier_score",
    "expected_calibration_error",
    "prediction_set_coverage",
    "token_nll",
    "topk_accuracy",
]
