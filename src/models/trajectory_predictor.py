"""Hierarchical next-state model for Kronos S1/S2 migration codes.

The model keeps one focal bird per autoregressive sequence. BirdFlow enters as
an optional continuous context and a soft prior over the next coarse code. At
stage three, predictions from multiple birds that share a species/week group
are regularized against population abundance and transition distributions.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.nn import functional as F


@dataclass
class TrajectoryPredictorConfig:
    coarse_vocabulary_size: int = 256
    fine_vocabulary_size: int = 256
    model_dim: int = 256
    num_layers: int = 4
    num_heads: int = 8
    feedforward_dim: int = 1024
    dropout: float = 0.1
    max_sequence_length: int = 256
    context_dim: int = 0
    birdflow_context_dim: int = 0
    use_birdflow_context: bool = False
    use_gated_context: bool = False
    birdflow_prior_scale: float = 0.04858735157374206
    learn_birdflow_prior_scale: bool = True
    coarse_temperature: float = 1.0
    fine_temperature: float = 1.0

    def __post_init__(self) -> None:
        if self.coarse_vocabulary_size <= 1:
            raise ValueError("coarse_vocabulary_size must be greater than one")
        if self.fine_vocabulary_size <= 1:
            raise ValueError("fine_vocabulary_size must be greater than one")
        if self.model_dim % self.num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if self.max_sequence_length <= 0:
            raise ValueError("max_sequence_length must be positive")
        if self.context_dim < 0 or self.birdflow_context_dim < 0:
            raise ValueError("context dimensions cannot be negative")
        if self.use_birdflow_context and self.birdflow_context_dim == 0:
            raise ValueError(
                "birdflow_context_dim must be positive when BirdFlow is enabled"
            )
        if self.coarse_temperature <= 0.0 or self.fine_temperature <= 0.0:
            raise ValueError("calibration temperatures must be positive")
        if self.birdflow_prior_scale <= 0.0:
            raise ValueError("birdflow_prior_scale must be positive")


@dataclass
class TrajectoryPredictorOutput:
    loss: Tensor | None
    coarse_loss: Tensor | None
    fine_loss: Tensor | None
    population_loss: Tensor | None
    flow_loss: Tensor | None
    population_groups: int
    flow_groups: int
    coarse_logits: Tensor
    fine_logits: Tensor


def _masked_cross_entropy(
    logits: Tensor,
    target: Tensor,
    valid_mask: Tensor,
) -> Tensor:
    losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        target.reshape(-1),
        reduction="none",
    ).reshape_as(target)
    weights = valid_mask.to(losses.dtype)
    return (losses * weights).sum() / weights.sum().clamp_min(1.0)


def _masked_distribution_kl(
    logits: Tensor,
    target_distribution: Tensor,
    valid_mask: Tensor,
) -> Tensor:
    """KL(target || prediction), averaged over valid sequence positions."""
    target = target_distribution.float().clamp_min(0.0)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    per_position = F.kl_div(
        F.log_softmax(logits.float(), dim=-1),
        target,
        reduction="none",
    ).sum(dim=-1)
    weights = valid_mask.to(per_position.dtype)
    return (per_position * weights).sum() / weights.sum().clamp_min(1.0)


def grouped_population_kl(
    logits: Tensor,
    target_distribution: Tensor,
    group_ids: Tensor,
    valid_mask: Tensor,
    *,
    individual_ids: Tensor | None = None,
    min_group_size: int = 2,
) -> tuple[Tensor, int]:
    """Compare multi-bird aggregate predictions with species/week marginals."""
    if min_group_size < 2:
        raise ValueError("min_group_size must be at least two")
    if group_ids.shape != logits.shape[:2]:
        raise ValueError("group_ids must have shape [batch, time]")

    flat_valid = valid_mask.reshape(-1) & (group_ids.reshape(-1) >= 0)
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_target = target_distribution.reshape(-1, target_distribution.shape[-1])
    flat_groups = group_ids.reshape(-1)
    flat_individuals = (
        individual_ids.reshape(-1) if individual_ids is not None else None
    )
    if individual_ids is not None and individual_ids.shape != group_ids.shape:
        raise ValueError("individual_ids must have shape [batch, time]")
    losses: list[Tensor] = []
    for group_id in torch.unique(flat_groups[flat_valid]):
        selected = flat_valid & (flat_groups == group_id)
        group_size = int(selected.sum().item())
        if flat_individuals is not None:
            group_size = int(torch.unique(flat_individuals[selected]).numel())
        if group_size < min_group_size:
            continue
        predicted = F.softmax(flat_logits[selected].float(), dim=-1).mean(dim=0)
        target = flat_target[selected].float().clamp_min(0.0).mean(dim=0)
        target = target / target.sum().clamp_min(1e-12)
        losses.append(
            F.kl_div(predicted.clamp_min(1e-12).log(), target, reduction="sum")
        )
    if not losses:
        return logits.sum() * 0.0, 0
    return torch.stack(losses).mean(), len(losses)


def grouped_transition_flow_kl(
    logits: Tensor,
    source_ids: Tensor,
    target_rows: Tensor,
    group_ids: Tensor,
    valid_mask: Tensor,
    *,
    individual_ids: Tensor | None = None,
    min_group_size: int = 2,
) -> tuple[Tensor, int]:
    """Match aggregate multi-bird transition flow, not every individual bird.

    Within each species/source-week cohort, the observed source S1 and the
    predicted next-S1 distribution form an empirical joint flow matrix.  The
    BirdFlow conditional row for the same observed source forms the target
    matrix.  A cohort contributes only when it contains enough distinct birds.
    """
    if min_group_size < 2:
        raise ValueError("min_group_size must be at least two")
    expected = logits.shape[:2]
    for name, values in {
        "source_ids": source_ids,
        "group_ids": group_ids,
        "valid_mask": valid_mask,
    }.items():
        if values.shape != expected:
            raise ValueError(f"{name} must have shape [batch, time]")
    if target_rows.shape != logits.shape:
        raise ValueError("target_rows must match coarse logits")
    if individual_ids is not None and individual_ids.shape != expected:
        raise ValueError("individual_ids must have shape [batch, time]")

    flat_valid = valid_mask.reshape(-1) & (group_ids.reshape(-1) >= 0)
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_sources = source_ids.reshape(-1)
    flat_targets = target_rows.reshape(-1, target_rows.shape[-1])
    flat_groups = group_ids.reshape(-1)
    flat_individuals = (
        individual_ids.reshape(-1) if individual_ids is not None else None
    )
    vocabulary_size = logits.shape[-1]
    losses: list[Tensor] = []
    for group_id in torch.unique(flat_groups[flat_valid]):
        selected = flat_valid & (flat_groups == group_id)
        group_size = int(selected.sum().item())
        if flat_individuals is not None:
            group_size = int(torch.unique(flat_individuals[selected]).numel())
        if group_size < min_group_size:
            continue
        sources = flat_sources[selected]
        if torch.any(sources < 0) or torch.any(sources >= vocabulary_size):
            raise ValueError("source S1 is outside the configured vocabulary")
        predicted_rows = F.softmax(flat_logits[selected].float(), dim=-1)
        target = flat_targets[selected].float().clamp_min(0.0)
        target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        predicted_joint = torch.zeros(
            vocabulary_size,
            vocabulary_size,
            dtype=predicted_rows.dtype,
            device=predicted_rows.device,
        )
        target_joint = torch.zeros_like(predicted_joint)
        predicted_joint.index_add_(0, sources, predicted_rows)
        target_joint.index_add_(0, sources, target)
        predicted_joint = predicted_joint / predicted_joint.sum().clamp_min(1e-12)
        target_joint = target_joint / target_joint.sum().clamp_min(1e-12)
        support = target_joint > 0.0
        losses.append(
            (
                target_joint[support]
                * (
                    target_joint[support].clamp_min(1e-12).log()
                    - predicted_joint[support].clamp_min(1e-12).log()
                )
            ).sum()
        )
    if not losses:
        return logits.sum() * 0.0, 0
    return torch.stack(losses).mean(), len(losses)


class HierarchicalTrajectoryPredictor(nn.Module):
    """Causal Transformer that predicts next S1 then S2 for one focal bird."""

    config_name = "trajectory_predictor_config.json"
    weights_name = "trajectory_predictor.pt"

    def __init__(self, config: TrajectoryPredictorConfig | None = None) -> None:
        super().__init__()
        self.config = config or TrajectoryPredictorConfig()
        dim = self.config.model_dim
        self.coarse_embedding = nn.Embedding(
            self.config.coarse_vocabulary_size,
            dim,
        )
        self.fine_embedding = nn.Embedding(
            self.config.fine_vocabulary_size,
            dim,
        )
        self.position_embedding = nn.Embedding(
            self.config.max_sequence_length,
            dim,
        )
        self.context_projection = (
            nn.Linear(self.config.context_dim, dim)
            if self.config.context_dim > 0
            else None
        )
        self.context_logit_scale_raw = (
            nn.Parameter(torch.tensor(-3.0))
            if self.config.context_dim > 0 and self.config.use_gated_context
            else None
        )
        self.birdflow_projection = (
            nn.Linear(self.config.birdflow_context_dim, dim)
            if self.config.use_birdflow_context
            else None
        )
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=self.config.num_heads,
            dim_feedforward=self.config.feedforward_dim,
            dropout=self.config.dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer,
            num_layers=self.config.num_layers,
            enable_nested_tensor=False,
        )
        self.input_norm = nn.LayerNorm(dim)
        self.output_norm = nn.LayerNorm(dim)
        self.coarse_head = nn.Linear(dim, self.config.coarse_vocabulary_size)
        self.next_coarse_embedding = nn.Embedding(
            self.config.coarse_vocabulary_size,
            dim,
        )
        self.fine_condition_norm = nn.LayerNorm(dim)
        self.fine_head = nn.Linear(dim, self.config.fine_vocabulary_size)
        initial_scale = torch.tensor(self.config.birdflow_prior_scale)
        initial_raw = torch.log(torch.expm1(initial_scale))
        self.birdflow_logit_scale_raw = nn.Parameter(
            initial_raw,
            requires_grad=self.config.learn_birdflow_prior_scale,
        )

    def _validate_history(self, coarse_ids: Tensor, fine_ids: Tensor) -> None:
        if coarse_ids.ndim != 2 or fine_ids.shape != coarse_ids.shape:
            raise ValueError("coarse_ids and fine_ids must have shape [batch, time]")
        if coarse_ids.shape[1] > self.config.max_sequence_length:
            raise ValueError("sequence exceeds configured maximum length")

    def _encode_history(
        self,
        coarse_ids: Tensor,
        fine_ids: Tensor,
        *,
        padding_mask: Tensor | None,
        context: Tensor | None,
        birdflow_context: Tensor | None,
    ) -> Tensor:
        self._validate_history(coarse_ids, fine_ids)
        batch_size, sequence_length = coarse_ids.shape
        if padding_mask is None:
            padding_mask = torch.zeros_like(coarse_ids, dtype=torch.bool)
        if padding_mask.shape != coarse_ids.shape:
            raise ValueError("padding_mask must have shape [batch, time]")

        positions = torch.arange(sequence_length, device=coarse_ids.device)
        hidden = (
            self.coarse_embedding(coarse_ids)
            + self.fine_embedding(fine_ids)
            + self.position_embedding(positions).unsqueeze(0)
        )
        if self.context_projection is not None:
            if context is None or context.shape != (
                batch_size,
                sequence_length,
                self.config.context_dim,
            ):
                raise ValueError("context does not match configured context_dim")
            projected_context = self.context_projection(
                torch.nan_to_num(context.float())
            )
            if self.context_logit_scale_raw is not None:
                projected_context = (
                    F.softplus(self.context_logit_scale_raw) * projected_context
                )
            hidden = hidden + projected_context
        elif context is not None:
            raise ValueError("context was provided but context_dim is zero")

        if self.birdflow_projection is not None:
            if birdflow_context is None or birdflow_context.shape != (
                batch_size,
                sequence_length,
                self.config.birdflow_context_dim,
            ):
                raise ValueError(
                    "birdflow_context does not match configured BirdFlow dimension"
                )
            hidden = hidden + self.birdflow_projection(
                torch.nan_to_num(birdflow_context.float())
            )
        elif birdflow_context is not None:
            raise ValueError("BirdFlow context was provided but is disabled")

        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                device=coarse_ids.device,
                dtype=torch.bool,
            ),
            diagonal=1,
        )
        hidden = self.transformer(
            self.input_norm(hidden),
            mask=causal_mask,
            src_key_padding_mask=padding_mask,
        )
        return self.output_norm(hidden)

    def _coarse_logits(
        self,
        hidden: Tensor,
        birdflow_coarse_prior: Tensor | None,
    ) -> Tensor:
        logits = self.coarse_head(hidden)
        if birdflow_coarse_prior is not None:
            if not self.config.use_birdflow_context:
                raise ValueError("BirdFlow prior was provided but BirdFlow is disabled")
            if birdflow_coarse_prior.shape != logits.shape:
                raise ValueError("birdflow_coarse_prior must match coarse logits")
            prior = birdflow_coarse_prior.float().clamp_min(1e-12)
            prior = prior / prior.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            scale = F.softplus(self.birdflow_logit_scale_raw)
            logits = logits + scale * prior.log().to(logits.dtype)
        return logits

    def _fine_logits(self, hidden: Tensor, next_coarse_ids: Tensor) -> Tensor:
        conditioned = hidden + self.next_coarse_embedding(next_coarse_ids)
        return self.fine_head(self.fine_condition_norm(conditioned))

    def calibrated_coarse_logits(self, logits: Tensor) -> Tensor:
        """Apply the training-bird calibration temperature at inference."""
        return logits / self.config.coarse_temperature

    def calibrated_fine_logits(self, logits: Tensor) -> Tensor:
        """Apply the training-bird calibration temperature at inference."""
        return logits / self.config.fine_temperature

    def forward(
        self,
        coarse_ids: Tensor,
        fine_ids: Tensor,
        *,
        padding_mask: Tensor | None = None,
        context: Tensor | None = None,
        birdflow_context: Tensor | None = None,
        birdflow_coarse_prior: Tensor | None = None,
        coarse_targets: Tensor | None = None,
        fine_targets: Tensor | None = None,
        population_target_distribution: Tensor | None = None,
        population_group_ids: Tensor | None = None,
        population_individual_ids: Tensor | None = None,
        population_mask: Tensor | None = None,
        flow_target_distribution: Tensor | None = None,
        flow_group_ids: Tensor | None = None,
        flow_individual_ids: Tensor | None = None,
        flow_source_ids: Tensor | None = None,
        flow_mask: Tensor | None = None,
        population_loss_weight: float = 0.0,
        flow_loss_weight: float = 0.0,
        min_population_group_size: int = 2,
    ) -> TrajectoryPredictorOutput:
        """Run one of the three stages by selecting context and loss weights."""
        if padding_mask is None:
            padding_mask = torch.zeros_like(coarse_ids, dtype=torch.bool)
        hidden = self._encode_history(
            coarse_ids,
            fine_ids,
            padding_mask=padding_mask,
            context=context,
            birdflow_context=birdflow_context,
        )
        coarse_logits = self._coarse_logits(hidden, birdflow_coarse_prior)
        fine_condition = (
            coarse_targets
            if coarse_targets is not None
            else coarse_logits.detach().argmax(dim=-1)
        )
        fine_logits = self._fine_logits(hidden, fine_condition)

        coarse_loss: Tensor | None = None
        fine_loss: Tensor | None = None
        population_loss: Tensor | None = None
        flow_loss: Tensor | None = None
        total_loss: Tensor | None = None
        population_groups = 0
        flow_groups = 0
        valid_mask = ~padding_mask

        if (coarse_targets is None) != (fine_targets is None):
            raise ValueError(
                "coarse_targets and fine_targets must be provided together"
            )
        if coarse_targets is not None and fine_targets is not None:
            if coarse_targets.shape != coarse_ids.shape:
                raise ValueError("targets must have shape [batch, time]")
            coarse_loss = _masked_cross_entropy(
                coarse_logits,
                coarse_targets,
                valid_mask,
            )
            fine_loss = _masked_cross_entropy(fine_logits, fine_targets, valid_mask)
            total_loss = coarse_loss + fine_loss

        if population_loss_weight > 0.0:
            if population_target_distribution is None or population_group_ids is None:
                raise ValueError("population targets and group IDs are required")
            effective_mask = valid_mask
            if population_mask is not None:
                effective_mask = effective_mask & population_mask.bool()
            population_loss, population_groups = grouped_population_kl(
                coarse_logits,
                population_target_distribution,
                population_group_ids,
                effective_mask,
                individual_ids=population_individual_ids,
                min_group_size=min_population_group_size,
            )
            total_loss = (
                population_loss_weight * population_loss
                if total_loss is None
                else total_loss + population_loss_weight * population_loss
            )

        if flow_loss_weight > 0.0:
            required_flow = {
                "flow_target_distribution": flow_target_distribution,
                "flow_group_ids": flow_group_ids,
                "flow_source_ids": flow_source_ids,
            }
            missing_flow = [
                name for name, value in required_flow.items() if value is None
            ]
            if missing_flow:
                raise ValueError(f"missing grouped flow inputs: {missing_flow}")
            effective_mask = valid_mask
            if flow_mask is not None:
                effective_mask = effective_mask & flow_mask.bool()
            flow_loss, flow_groups = grouped_transition_flow_kl(
                coarse_logits,
                flow_source_ids,
                flow_target_distribution,
                flow_group_ids,
                effective_mask,
                individual_ids=flow_individual_ids,
                min_group_size=min_population_group_size,
            )
            total_loss = (
                flow_loss_weight * flow_loss
                if total_loss is None
                else total_loss + flow_loss_weight * flow_loss
            )

        return TrajectoryPredictorOutput(
            loss=total_loss,
            coarse_loss=coarse_loss,
            fine_loss=fine_loss,
            population_loss=population_loss,
            flow_loss=flow_loss,
            population_groups=population_groups,
            flow_groups=flow_groups,
            coarse_logits=coarse_logits,
            fine_logits=fine_logits,
        )

    @torch.no_grad()
    def sample_next(
        self,
        coarse_ids: Tensor,
        fine_ids: Tensor,
        *,
        padding_mask: Tensor | None = None,
        context: Tensor | None = None,
        birdflow_context: Tensor | None = None,
        birdflow_coarse_prior: Tensor | None = None,
        temperature: float = 1.0,
        top_k: int | None = None,
        generators: Sequence[torch.Generator] | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Sample next S1 and then S2 conditioned on the sampled S1.

        A generator per batch row lets batched Monte Carlo rollouts preserve
        independent, stable random streams regardless of rollout batch size.
        """
        if temperature <= 0.0:
            raise ValueError("temperature must be positive")
        if padding_mask is None:
            padding_mask = torch.zeros_like(coarse_ids, dtype=torch.bool)
        hidden = self._encode_history(
            coarse_ids,
            fine_ids,
            padding_mask=padding_mask,
            context=context,
            birdflow_context=birdflow_context,
        )
        coarse_logits = self._coarse_logits(hidden, birdflow_coarse_prior)
        last_index = (~padding_mask).sum(dim=1).clamp_min(1) - 1
        batch_index = torch.arange(coarse_ids.shape[0], device=coarse_ids.device)
        last_hidden = hidden[batch_index, last_index]
        last_coarse_logits = (
            self.calibrated_coarse_logits(coarse_logits[batch_index, last_index])
            / temperature
        )
        next_coarse = self._sample_logits(
            last_coarse_logits,
            top_k,
            generators=generators,
        )
        fine_logits = (
            self.calibrated_fine_logits(self._fine_logits(last_hidden, next_coarse))
            / temperature
        )
        next_fine = self._sample_logits(
            fine_logits,
            top_k,
            generators=generators,
        )
        return next_coarse, next_fine

    @staticmethod
    def _sample_logits(
        logits: Tensor,
        top_k: int | None,
        *,
        generators: Sequence[torch.Generator] | None = None,
    ) -> Tensor:
        indices: Tensor | None = None
        if top_k is not None:
            if top_k <= 0:
                raise ValueError("top_k must be positive")
            k = min(top_k, logits.shape[-1])
            values, indices = torch.topk(logits, k=k, dim=-1)
            probabilities = F.softmax(values, dim=-1)
        else:
            probabilities = F.softmax(logits, dim=-1)
        if generators is None:
            selected = torch.multinomial(probabilities, 1).squeeze(-1)
        else:
            if len(generators) != probabilities.shape[0]:
                raise ValueError("generators must match the logits batch size")
            selected = torch.stack(
                [
                    torch.multinomial(
                        probabilities[row],
                        1,
                        generator=generator,
                    ).squeeze(0)
                    for row, generator in enumerate(generators)
                ]
            )
        if indices is not None:
            return indices.gather(-1, selected.unsqueeze(-1)).squeeze(-1)
        return selected

    def save_pretrained(self, output_dir: str | Path) -> Path:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        (output_dir / self.config_name).write_text(
            json.dumps(asdict(self.config), indent=2),
            encoding="utf-8",
        )
        torch.save(self.state_dict(), output_dir / self.weights_name)
        return output_dir

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path,
        *,
        map_location: str | torch.device = "cpu",
    ) -> HierarchicalTrajectoryPredictor:
        model_dir = Path(model_dir)
        config = TrajectoryPredictorConfig(
            **json.loads((model_dir / cls.config_name).read_text(encoding="utf-8"))
        )
        model = cls(config)
        state_dict = torch.load(
            model_dir / cls.weights_name,
            map_location=map_location,
            weights_only=True,
        )
        model.load_state_dict(state_dict)
        return model


__all__ = [
    "TrajectoryPredictorConfig",
    "TrajectoryPredictorOutput",
    "HierarchicalTrajectoryPredictor",
    "grouped_population_kl",
    "grouped_transition_flow_kl",
]
