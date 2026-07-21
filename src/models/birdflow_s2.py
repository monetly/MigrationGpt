"""Additive BirdFlow prior support for Kronos S2 tokens.

This module deliberately leaves the frozen M8 ``BirdFlowPrior`` and
``HierarchicalTrajectoryPredictor`` interfaces unchanged.  It provides a
separate conditional fine-token prior and stateless logit/sampling helpers for
the M9 direct-S2 experiment.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from .trajectory_predictor import HierarchicalTrajectoryPredictor


class BirdFlowFinePrior:
    """Target-week BirdFlow abundance conditioned on a Kronos S1 token."""

    def __init__(
        self,
        species: list[str] | tuple[str, ...],
        fine_abundance: Tensor,
        *,
        strict: bool = False,
        uniform_background_mixture: float = 0.05,
        weekly_mass_tolerance: float = 1e-6,
    ) -> None:
        if fine_abundance.ndim == 3:
            fine_abundance = fine_abundance.unsqueeze(0)
        if fine_abundance.ndim != 4:
            raise ValueError(
                "fine_abundance must have shape [species, week, S1, S2]"
            )
        if len(species) != fine_abundance.shape[0]:
            raise ValueError("species names do not match fine_abundance")
        if len(set(species)) != len(species):
            raise ValueError("species names must be unique")
        if fine_abundance.shape[-2] != fine_abundance.shape[-1]:
            raise ValueError("S1 and S2 vocabulary sizes must match")
        if not 0.0 <= uniform_background_mixture < 1.0:
            raise ValueError("uniform_background_mixture must be in [0, 1)")
        if weekly_mass_tolerance <= 0.0:
            raise ValueError("weekly_mass_tolerance must be positive")

        values = fine_abundance.float()
        if strict:
            if not torch.isfinite(values).all():
                raise ValueError("fine_abundance contains non-finite values")
            if torch.any(values < 0.0):
                raise ValueError("fine_abundance contains negative values")
        else:
            values = torch.nan_to_num(
                values,
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            ).clamp_min(0.0)

        weekly_mass = values.sum(dim=(-2, -1))
        if torch.any(weekly_mass <= 0.0):
            raise ValueError("every species/week needs positive fine abundance mass")
        if strict and not torch.allclose(
            weekly_mass,
            torch.ones_like(weekly_mass),
            rtol=weekly_mass_tolerance,
            atol=weekly_mass_tolerance,
        ):
            raise ValueError("every strict fine_abundance week must sum to one")
        values = values / weekly_mass[..., None, None]

        coarse_mass = values.sum(dim=-1, keepdim=True)
        support = coarse_mass.squeeze(-1) > 0.0
        vocabulary_size = values.shape[-1]
        uniform = torch.full_like(values, 1.0 / vocabulary_size)
        conditional = torch.where(
            coarse_mass > 0.0,
            values / coarse_mass.clamp_min(1e-12),
            uniform,
        )
        mixture = float(uniform_background_mixture)
        conditional = (1.0 - mixture) * conditional + mixture * uniform
        conditional = conditional / conditional.sum(dim=-1, keepdim=True)

        self.species = tuple(str(item) for item in species)
        self._species_to_index = {
            name: index for index, name in enumerate(self.species)
        }
        self.strict = bool(strict)
        self.uniform_background_mixture = mixture
        self.conditional_abundance = conditional.cpu()
        self.support_mask = support.cpu()

    @property
    def week_count(self) -> int:
        return self.conditional_abundance.shape[1]

    @property
    def coarse_vocabulary_size(self) -> int:
        return self.conditional_abundance.shape[2]

    @property
    def fine_vocabulary_size(self) -> int:
        return self.conditional_abundance.shape[3]

    def species_index(self, species: str) -> int:
        try:
            return self._species_to_index[str(species)]
        except KeyError as error:
            choices = ", ".join(self.species[:5])
            raise KeyError(
                f"Species {species!r} is absent from BirdFlow fine prior; "
                f"available: {choices}"
            ) from error

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        strict: bool = False,
        uniform_background_mixture: float = 0.05,
        weekly_mass_tolerance: float = 1e-6,
    ) -> BirdFlowFinePrior:
        """Load a pickle-free M9 prior containing joint S1/S2 abundance."""
        with np.load(Path(path), allow_pickle=False) as data:
            required = {"species", "fine_abundance"}
            missing = required.difference(data.files)
            if missing:
                raise ValueError(
                    f"BirdFlow fine prior is missing arrays: {sorted(missing)}"
                )
            species = [str(item) for item in data["species"].tolist()]
            fine_abundance = torch.from_numpy(
                np.asarray(data["fine_abundance"], dtype=np.float32)
            )
        return cls(
            species,
            fine_abundance,
            strict=strict,
            uniform_background_mixture=uniform_background_mixture,
            weekly_mass_tolerance=weekly_mass_tolerance,
        )

    def sequence_prior(
        self,
        species: str,
        target_weeks: Tensor,
        target_coarse_ids: Tensor,
    ) -> Tensor:
        """Select ``P(S2 | target S1, target week)`` for a token sequence."""
        if target_weeks.shape != target_coarse_ids.shape:
            raise ValueError("target weeks and target S1 IDs must have the same shape")
        if torch.any(target_coarse_ids < 0) or torch.any(
            target_coarse_ids >= self.coarse_vocabulary_size
        ):
            raise ValueError("target S1 code is outside the fine-prior vocabulary")
        if self.strict:
            if not torch.isfinite(target_weeks).all():
                raise ValueError("target_weeks contains non-finite values")
            if torch.any(target_weeks != target_weeks.long()):
                raise ValueError("target_weeks must contain integer week numbers")
            if torch.any((target_weeks < 1) | (target_weeks > self.week_count)):
                raise ValueError(
                    f"target_weeks must be within [1, {self.week_count}]"
                )

        species_id = self.species_index(species)
        week_index = (target_weeks.long() - 1).remainder(self.week_count)
        coarse = target_coarse_ids.long()
        return self.conditional_abundance[species_id, week_index, coarse]

    def week_conditionals(self, species: str, target_week: int) -> Tensor:
        """Return all S1-conditioned S2 rows for one rollout target week."""
        if self.strict and not 1 <= int(target_week) <= self.week_count:
            raise ValueError(f"target_week must be within [1, {self.week_count}]")
        species_id = self.species_index(species)
        week_index = (int(target_week) - 1) % self.week_count
        return self.conditional_abundance[species_id, week_index]


def apply_birdflow_fine_prior(
    logits: Tensor,
    fine_prior: Tensor,
    scale: float | Tensor,
) -> Tensor:
    """Add a scaled log fine prior without changing the predictor weights."""
    if logits.shape != fine_prior.shape:
        raise ValueError("fine_prior must match fine logits")
    if not torch.isfinite(fine_prior).all() or torch.any(fine_prior < 0.0):
        raise ValueError("fine_prior must be finite and nonnegative")
    total = fine_prior.sum(dim=-1, keepdim=True)
    if torch.any(total <= 0.0):
        raise ValueError("fine_prior contains an all-zero row")
    if isinstance(scale, (float, int)):
        if not np.isfinite(scale) or scale < 0.0:
            raise ValueError("fine-prior scale must be finite and nonnegative")
        if float(scale) == 0.0:
            return logits
    scale_tensor = torch.as_tensor(scale, dtype=logits.dtype, device=logits.device)
    if not torch.isfinite(scale_tensor).all() or torch.any(scale_tensor < 0.0):
        raise ValueError("fine-prior scale must be finite and nonnegative")
    normalized = fine_prior.to(device=logits.device, dtype=logits.dtype) / total.to(
        device=logits.device,
        dtype=logits.dtype,
    )
    return logits + scale_tensor * normalized.log()


@torch.no_grad()
def sample_next_with_birdflow_fine_prior(
    predictor: HierarchicalTrajectoryPredictor,
    coarse_ids: Tensor,
    fine_ids: Tensor,
    birdflow_fine_conditionals: Tensor,
    *,
    fine_prior_scale: float,
    fine_temperature: float | None = None,
    padding_mask: Tensor | None = None,
    context: Tensor | None = None,
    birdflow_context: Tensor | None = None,
    birdflow_coarse_prior: Tensor | None = None,
    temperature: float = 1.0,
    top_k: int | None = None,
    generators: Sequence[torch.Generator] | None = None,
) -> tuple[Tensor, Tensor]:
    """Sample S1 first, then select its S2 prior without target-token access."""
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    resolved_fine_temperature = (
        predictor.config.fine_temperature
        if fine_temperature is None
        else float(fine_temperature)
    )
    if resolved_fine_temperature <= 0.0:
        raise ValueError("fine_temperature must be positive")
    batch_size = coarse_ids.shape[0]
    expected = (
        batch_size,
        predictor.config.coarse_vocabulary_size,
        predictor.config.fine_vocabulary_size,
    )
    if birdflow_fine_conditionals.shape != expected:
        raise ValueError(
            "birdflow_fine_conditionals must have shape "
            f"{expected}, got {tuple(birdflow_fine_conditionals.shape)}"
        )
    if padding_mask is None:
        padding_mask = torch.zeros_like(coarse_ids, dtype=torch.bool)

    hidden = predictor._encode_history(
        coarse_ids,
        fine_ids,
        padding_mask=padding_mask,
        context=context,
        birdflow_context=birdflow_context,
    )
    coarse_logits = predictor._coarse_logits(hidden, birdflow_coarse_prior)
    last_index = (~padding_mask).sum(dim=1).clamp_min(1) - 1
    batch_index = torch.arange(batch_size, device=coarse_ids.device)
    last_hidden = hidden[batch_index, last_index]
    last_coarse_logits = (
        predictor.calibrated_coarse_logits(coarse_logits[batch_index, last_index])
        / temperature
    )
    next_coarse = predictor._sample_logits(
        last_coarse_logits,
        top_k,
        generators=generators,
    )

    conditionals = birdflow_fine_conditionals.to(coarse_ids.device)
    selected_prior = conditionals[batch_index, next_coarse]
    fine_logits = predictor._fine_logits(last_hidden, next_coarse)
    fine_logits = apply_birdflow_fine_prior(
        fine_logits,
        selected_prior,
        fine_prior_scale,
    )
    fine_logits = fine_logits / resolved_fine_temperature / temperature
    next_fine = predictor._sample_logits(
        fine_logits,
        top_k,
        generators=generators,
    )
    return next_coarse, next_fine


__all__ = [
    "BirdFlowFinePrior",
    "apply_birdflow_fine_prior",
    "sample_next_with_birdflow_fine_prior",
]
