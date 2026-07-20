"""BirdFlow priors projected onto the learned Kronos S1 vocabulary.

Raw BirdFlow grid cells and learned S1 codes are different spaces. This module
therefore consumes priors only after abundance and transition mass have been
projected to S1. The companion ``prepare_birdflow_prior.py`` script defines the
long-table interchange format used to build the compact NPZ file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import Tensor


def _normalize(
    values: Tensor,
    dim: int,
    *,
    strict: bool = False,
    name: str = "probability tensor",
) -> Tensor:
    if strict:
        if not torch.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite values")
        if torch.any(values < 0.0):
            raise ValueError(f"{name} contains negative values")
        values = values.float()
        total = values.sum(dim=dim, keepdim=True)
        if torch.any(total <= 0.0):
            raise ValueError(f"{name} contains an all-zero categorical row")
        return values / total
    values = torch.nan_to_num(values.float(), nan=0.0, posinf=0.0, neginf=0.0)
    values = values.clamp_min(0.0)
    total = values.sum(dim=dim, keepdim=True)
    uniform = torch.full_like(values, 1.0 / values.shape[dim])
    return torch.where(total > 0.0, values / total.clamp_min(1e-12), uniform)


@dataclass
class BirdFlowSequenceContext:
    continuous: Tensor
    coarse_prior: Tensor
    population_target: Tensor
    population_group_ids: Tensor
    population_mask: Tensor
    flow_target: Tensor
    flow_group_ids: Tensor
    flow_mask: Tensor


class BirdFlowPrior:
    """Weekly abundance and transition distributions in Kronos S1 space."""

    context_dim = 4

    def __init__(
        self,
        species: list[str] | tuple[str, ...],
        abundance: Tensor,
        transitions: Tensor | None = None,
        *,
        strict: bool = False,
        transition_weight: float = 0.5,
    ) -> None:
        if abundance.ndim == 2:
            abundance = abundance.unsqueeze(0)
        if abundance.ndim != 3:
            raise ValueError("abundance must have shape [species, week, S1]")
        if len(species) != abundance.shape[0]:
            raise ValueError("species names do not match abundance tensor")
        if len(set(species)) != len(species):
            raise ValueError("species names must be unique")
        self.species = tuple(str(item) for item in species)
        self._species_to_index = {
            name: index for index, name in enumerate(self.species)
        }
        if not 0.0 <= transition_weight <= 1.0:
            raise ValueError("transition_weight must be in [0, 1]")
        self.strict = bool(strict)
        self.transition_weight = float(transition_weight)
        self.abundance = _normalize(
            abundance,
            dim=-1,
            strict=self.strict,
            name="abundance",
        ).cpu()

        if transitions is not None:
            if transitions.ndim == 3:
                transitions = transitions.unsqueeze(0)
            expected = (
                self.abundance.shape[0],
                self.abundance.shape[1],
                self.abundance.shape[2],
                self.abundance.shape[2],
            )
            if tuple(transitions.shape) != expected:
                raise ValueError(
                    "transitions must have shape "
                    f"{expected}, got {tuple(transitions.shape)}"
                )
            transitions = _normalize(
                transitions,
                dim=-1,
                strict=self.strict,
                name="transitions",
            ).cpu()
        self.transitions = transitions

    @property
    def week_count(self) -> int:
        return self.abundance.shape[1]

    @property
    def vocabulary_size(self) -> int:
        return self.abundance.shape[2]

    @property
    def has_transitions(self) -> bool:
        return self.transitions is not None

    def species_index(self, species: str) -> int:
        try:
            return self._species_to_index[str(species)]
        except KeyError as error:
            choices = ", ".join(self.species[:5])
            raise KeyError(
                f"Species {species!r} is absent from BirdFlow prior; "
                f"available: {choices}"
            ) from error

    @classmethod
    def from_npz(
        cls,
        path: str | Path,
        *,
        strict: bool = False,
        transition_weight: float = 0.5,
    ) -> BirdFlowPrior:
        """Load ``species``, ``abundance`` and optional ``transitions`` arrays."""
        with np.load(Path(path), allow_pickle=False) as data:
            required = {"species", "abundance"}
            missing = required.difference(data.files)
            if missing:
                raise ValueError(f"BirdFlow prior is missing arrays: {sorted(missing)}")
            species = [str(item) for item in data["species"].tolist()]
            abundance = torch.from_numpy(
                np.asarray(data["abundance"], dtype=np.float32)
            )
            transitions = None
            if "transitions" in data.files:
                transitions = torch.from_numpy(
                    np.asarray(data["transitions"], dtype=np.float32)
                )
        return cls(
            species,
            abundance,
            transitions,
            strict=strict,
            transition_weight=transition_weight,
        )

    def sequence_context(
        self,
        species: str,
        source_weeks: Tensor,
        target_weeks: Tensor,
        source_coarse_ids: Tensor,
    ) -> BirdFlowSequenceContext:
        """Build stage-two context and stage-three targets for one bird."""
        if source_weeks.shape != target_weeks.shape:
            raise ValueError("source_weeks and target_weeks must have the same shape")
        if source_coarse_ids.shape != source_weeks.shape:
            raise ValueError("source_coarse_ids must match week tensors")
        if torch.any(source_coarse_ids < 0) or torch.any(
            source_coarse_ids >= self.vocabulary_size
        ):
            raise ValueError("source S1 code is outside the BirdFlow vocabulary")

        if self.strict:
            for label, weeks in (
                ("source_weeks", source_weeks),
                ("target_weeks", target_weeks),
            ):
                if not torch.isfinite(weeks).all():
                    raise ValueError(f"{label} contains non-finite values")
                if torch.any(weeks != weeks.long()):
                    raise ValueError(f"{label} must contain integer week numbers")
                if torch.any((weeks < 1) | (weeks > self.week_count)):
                    raise ValueError(f"{label} must be within [1, {self.week_count}]")

        species_id = self.species_index(species)
        source_index = (source_weeks.long() - 1).remainder(self.week_count)
        target_index = (target_weeks.long() - 1).remainder(self.week_count)
        coarse = source_coarse_ids.long()
        source_abundance = self.abundance[species_id, source_index]
        target_abundance = self.abundance[species_id, target_index]
        row_index = torch.arange(coarse.shape[0])
        current_source_mass = source_abundance[row_index, coarse]
        current_target_mass = target_abundance[row_index, coarse]

        consecutive = target_index == (source_index + 1).remainder(self.week_count)
        if self.transitions is None:
            transition_rows = torch.full_like(
                target_abundance,
                1.0 / self.vocabulary_size,
            )
            entropy = torch.ones_like(current_source_mass)
            stay_probability = torch.zeros_like(current_source_mass)
            flow_mask = torch.zeros_like(consecutive)
            coarse_prior = target_abundance
        else:
            transition_rows = self.transitions[
                species_id,
                source_index,
                coarse,
            ]
            entropy = -(transition_rows * transition_rows.clamp_min(1e-12).log()).sum(
                dim=-1
            )
            entropy = entropy / np.log(self.vocabulary_size)
            stay_probability = transition_rows[row_index, coarse]
            flow_mask = consecutive
            mixture = (
                1.0 - self.transition_weight
            ) * target_abundance + self.transition_weight * transition_rows
            coarse_prior = torch.where(
                consecutive.unsqueeze(-1),
                mixture,
                target_abundance,
            )
            coarse_prior = _normalize(
                coarse_prior,
                dim=-1,
                strict=self.strict,
                name="coarse prior",
            )

        continuous = torch.stack(
            (
                current_source_mass.clamp_min(1e-12).log(),
                current_target_mass.clamp_min(1e-12).log(),
                entropy,
                stay_probability,
            ),
            dim=-1,
        )
        group_ids = species_id * self.week_count + target_index
        flow_group_ids = species_id * self.week_count + source_index
        return BirdFlowSequenceContext(
            continuous=continuous,
            coarse_prior=coarse_prior,
            population_target=target_abundance,
            population_group_ids=group_ids,
            population_mask=torch.ones_like(consecutive),
            flow_target=transition_rows,
            flow_group_ids=flow_group_ids,
            flow_mask=flow_mask,
        )


__all__ = ["BirdFlowPrior", "BirdFlowSequenceContext"]
