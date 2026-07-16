"""Leakage-safe Monte Carlo rollout for hierarchical migration trajectories."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

import torch
from torch import Tensor

from .birdflow import BirdFlowPrior
from .environment import WeeklyEnvironmentalClimatology
from .kronos_spatial import KronosSpatialTokenizer
from .trajectory_predictor import HierarchicalTrajectoryPredictor


@dataclass(frozen=True)
class TrajectoryRolloutConfig:
    """Sampling controls shared by every Monte Carlo trajectory."""

    steps: int = 52
    num_samples: int = 100
    step_hours: float = 24.0 * 7.0
    temperature: float = 1.0
    top_k: int | None = None
    seed: int = 42
    batch_size: int = 32

    def __post_init__(self) -> None:
        if self.steps <= 0:
            raise ValueError("steps must be positive")
        if self.num_samples <= 0:
            raise ValueError("num_samples must be positive")
        if not math.isfinite(self.step_hours) or self.step_hours <= 0.0:
            raise ValueError("step_hours must be finite and positive")
        if not math.isfinite(self.temperature) or self.temperature <= 0.0:
            raise ValueError("temperature must be finite and positive")
        if self.top_k is not None and self.top_k <= 0:
            raise ValueError("top_k must be positive")
        if self.seed < 0:
            raise ValueError("seed must be nonnegative")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")


@dataclass(frozen=True)
class TrajectoryRolloutResult:
    """Generated tokens and decoded coordinates for independent samples."""

    coarse_ids: Tensor
    fine_ids: Tensor
    latitude: Tensor
    longitude: Tensor
    timestamps: tuple[datetime, ...]
    sample_seeds: tuple[int, ...]

    @property
    def num_samples(self) -> int:
        return self.coarse_ids.shape[0]

    @property
    def steps(self) -> int:
        return self.coarse_ids.shape[1]


def unit_sphere_to_latlon(sphere: Tensor) -> tuple[Tensor, Tensor]:
    """Convert reconstructed xyz vectors to valid latitude/longitude degrees."""
    if sphere.shape[-1] != 3:
        raise ValueError("sphere must end with three xyz coordinates")
    norm = torch.linalg.vector_norm(sphere.float(), dim=-1, keepdim=True)
    if torch.any(norm <= 1e-12):
        raise ValueError("cannot decode a zero-length sphere vector")
    normalized = sphere.float() / norm
    latitude = torch.rad2deg(torch.asin(normalized[..., 2].clamp(-1.0, 1.0)))
    longitude = torch.rad2deg(torch.atan2(normalized[..., 1], normalized[..., 0]))
    return latitude, longitude


def _validate_timestamps(timestamps: Sequence[datetime], expected_length: int) -> None:
    if len(timestamps) != expected_length:
        raise ValueError("history_timestamps must match token history length")
    if any(not isinstance(value, datetime) for value in timestamps):
        raise TypeError("history_timestamps must contain datetime values")
    pairs = zip(timestamps, timestamps[1:], strict=False)
    if any(current <= previous for previous, current in pairs):
        raise ValueError("history_timestamps must be strictly increasing")


def _resolve_forecast_timestamps(
    history_timestamps: Sequence[datetime],
    forecast_timestamps: Sequence[datetime] | None,
    config: TrajectoryRolloutConfig,
) -> tuple[datetime, ...]:
    if forecast_timestamps is None:
        duration = timedelta(hours=config.step_hours)
        return tuple(
            history_timestamps[-1] + duration * (step + 1)
            for step in range(config.steps)
        )
    resolved = tuple(forecast_timestamps)
    if len(resolved) != config.steps:
        raise ValueError("forecast_timestamps must match config.steps")
    if any(not isinstance(value, datetime) for value in resolved):
        raise TypeError("forecast_timestamps must contain datetime values")
    combined = (history_timestamps[-1], *resolved)
    if any(
        current <= previous
        for previous, current in zip(combined, combined[1:], strict=False)
    ):
        raise ValueError(
            "forecast_timestamps must be strictly increasing and after history"
        )
    return resolved


def _validate_context(
    predictor: HierarchicalTrajectoryPredictor,
    history_length: int,
    steps: int,
    normalized_history_context: Tensor | None,
    normalized_future_context: Tensor | None,
    environment_climatology: WeeklyEnvironmentalClimatology | None,
    context_mean: Tensor | None,
    context_scale: Tensor | None,
) -> tuple[Tensor | None, Tensor | None]:
    context_dim = predictor.config.context_dim
    if context_dim == 0:
        if (
            normalized_history_context is not None
            or normalized_future_context is not None
            or environment_climatology is not None
        ):
            raise ValueError(
                "context tensors were provided but predictor context_dim is zero"
            )
        return None, None
    if normalized_history_context is None:
        raise ValueError("normalized history context is required by this predictor")
    expected_history = (history_length, context_dim)
    if tuple(normalized_history_context.shape) != expected_history:
        raise ValueError(
            f"normalized_history_context must have shape {expected_history}"
        )
    if environment_climatology is None:
        if normalized_future_context is None:
            raise ValueError(
                "future context or an environmental climatology is required"
            )
        expected_future = (steps, context_dim)
        if tuple(normalized_future_context.shape) != expected_future:
            raise ValueError(
                f"normalized_future_context must have shape {expected_future}"
            )
    else:
        if normalized_future_context is not None:
            raise ValueError(
                "future context cannot be combined with environmental climatology"
            )
        if environment_climatology.feature_dim != context_dim:
            raise ValueError("environment feature dimension does not match predictor")
        if context_mean is None or context_scale is None:
            raise ValueError("environment context mean and scale are required")
        if context_mean.numel() != context_dim or context_scale.numel() != context_dim:
            raise ValueError("environment normalization statistics do not match")
    return (
        torch.nan_to_num(normalized_history_context.float()).cpu(),
        (
            None
            if normalized_future_context is None
            else torch.nan_to_num(normalized_future_context.float()).cpu()
        ),
    )


def _validate_inputs(
    predictor: HierarchicalTrajectoryPredictor,
    tokenizer: KronosSpatialTokenizer,
    history_coarse_ids: Tensor,
    history_fine_ids: Tensor,
    history_timestamps: Sequence[datetime],
    species: str | None,
    birdflow_prior: BirdFlowPrior | None,
    config: TrajectoryRolloutConfig,
    normalized_history_context: Tensor | None,
    normalized_future_context: Tensor | None,
    environment_climatology: WeeklyEnvironmentalClimatology | None,
    context_mean: Tensor | None,
    context_scale: Tensor | None,
) -> tuple[Tensor, Tensor, Tensor | None, Tensor | None]:
    if (
        history_coarse_ids.ndim != 1
        or history_fine_ids.shape != history_coarse_ids.shape
    ):
        raise ValueError("history coarse/fine IDs must be equal-length 1D tensors")
    if history_coarse_ids.numel() == 0:
        raise ValueError("at least one history token is required")
    history_coarse_ids = history_coarse_ids.long().cpu()
    history_fine_ids = history_fine_ids.long().cpu()
    if torch.any(history_coarse_ids < 0) or torch.any(
        history_coarse_ids >= predictor.config.coarse_vocabulary_size
    ):
        raise ValueError("history S1 ID is outside predictor vocabulary")
    if torch.any(history_fine_ids < 0) or torch.any(
        history_fine_ids >= predictor.config.fine_vocabulary_size
    ):
        raise ValueError("history S2 ID is outside predictor vocabulary")
    tokenizer_vocabulary = tokenizer.config.subtoken_vocabulary_size
    if predictor.config.coarse_vocabulary_size != tokenizer_vocabulary:
        raise ValueError("predictor S1 vocabulary does not match spatial tokenizer")
    if predictor.config.fine_vocabulary_size != tokenizer_vocabulary:
        raise ValueError("predictor S2 vocabulary does not match spatial tokenizer")

    _validate_timestamps(history_timestamps, history_coarse_ids.numel())
    history_context, future_context = _validate_context(
        predictor,
        history_coarse_ids.numel(),
        config.steps,
        normalized_history_context,
        normalized_future_context,
        environment_climatology,
        context_mean,
        context_scale,
    )

    if predictor.config.use_birdflow_context:
        if birdflow_prior is None:
            raise ValueError("BirdFlow-enabled predictor requires birdflow_prior")
        if species is None or not str(species).strip():
            raise ValueError("BirdFlow-enabled predictor requires a species name")
        if birdflow_prior.context_dim != predictor.config.birdflow_context_dim:
            raise ValueError("BirdFlow context dimension does not match predictor")
        if birdflow_prior.vocabulary_size != predictor.config.coarse_vocabulary_size:
            raise ValueError("BirdFlow S1 vocabulary does not match predictor")
        birdflow_prior.species_index(str(species))
    elif birdflow_prior is not None:
        raise ValueError(
            "birdflow_prior was provided to a predictor that does not use it"
        )
    return history_coarse_ids, history_fine_ids, history_context, future_context


def _environment_context(
    climatology: WeeklyEnvironmentalClimatology,
    coarse_ids: Tensor,
    timestamp: datetime,
    *,
    mean: Tensor,
    scale: Tensor,
) -> Tensor:
    weeks = torch.full_like(
        coarse_ids,
        timestamp.isocalendar().week,
        dtype=torch.long,
    )
    raw = climatology.lookup(coarse_ids, weeks)
    return torch.nan_to_num((raw - mean.cpu()) / scale.cpu().clamp_min(1e-6))


def _birdflow_inputs(
    prior: BirdFlowPrior,
    species: str,
    coarse_ids: Tensor,
    timestamps: Sequence[datetime],
    next_timestamp: datetime,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    source_weeks = torch.tensor(
        [value.isocalendar().week for value in timestamps],
        dtype=torch.long,
    )
    target_weeks = torch.tensor(
        [
            *(value.isocalendar().week for value in timestamps[1:]),
            next_timestamp.isocalendar().week,
        ],
        dtype=torch.long,
    )
    context = prior.sequence_context(
        species,
        source_weeks,
        target_weeks,
        coarse_ids.cpu(),
    )
    return (
        context.continuous.unsqueeze(0).to(device),
        context.coarse_prior.unsqueeze(0).to(device),
    )


@torch.no_grad()
def _decode_latest_coordinate(
    tokenizer: KronosSpatialTokenizer,
    coarse_history: Tensor,
    fine_history: Tensor,
    *,
    device: torch.device,
) -> tuple[float, float]:
    window = min(coarse_history.numel(), tokenizer.config.max_sequence_length)
    reconstruction = tokenizer.decode_ids(
        coarse_history[-window:].unsqueeze(0).to(device),
        fine_history[-window:].unsqueeze(0).to(device),
    )
    latitude, longitude = unit_sphere_to_latlon(reconstruction[0, -1, :3])
    return float(latitude.cpu()), float(longitude.cpu())


@torch.no_grad()
def _decode_latest_coordinates(
    tokenizer: KronosSpatialTokenizer,
    coarse_history: Tensor,
    fine_history: Tensor,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Decode the newest coordinate for every Monte Carlo batch row."""
    window = min(coarse_history.shape[1], tokenizer.config.max_sequence_length)
    reconstruction = tokenizer.decode_ids(
        coarse_history[:, -window:].to(device),
        fine_history[:, -window:].to(device),
    )
    latitude, longitude = unit_sphere_to_latlon(reconstruction[:, -1, :3])
    return latitude.cpu(), longitude.cpu()


def _birdflow_inputs_batch(
    prior: BirdFlowPrior,
    species: str,
    coarse_ids: Tensor,
    timestamps: Sequence[datetime],
    next_timestamp: datetime,
    *,
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    """Build BirdFlow context for each independently generated history."""
    context_rows: list[Tensor] = []
    prior_rows: list[Tensor] = []
    for row in coarse_ids:
        context, coarse_prior = _birdflow_inputs(
            prior,
            species,
            row,
            timestamps,
            next_timestamp,
            device=device,
        )
        context_rows.append(context)
        prior_rows.append(coarse_prior)
    return torch.cat(context_rows, dim=0), torch.cat(prior_rows, dim=0)


@torch.no_grad()
def _rollout_single(
    predictor: HierarchicalTrajectoryPredictor,
    tokenizer: KronosSpatialTokenizer,
    history_coarse_ids: Tensor,
    history_fine_ids: Tensor,
    history_timestamps: Sequence[datetime],
    *,
    species: str | None,
    birdflow_prior: BirdFlowPrior | None,
    normalized_history_context: Tensor | None,
    normalized_future_context: Tensor | None,
    environment_climatology: WeeklyEnvironmentalClimatology | None,
    context_mean: Tensor | None,
    context_scale: Tensor | None,
    forecast_timestamps: Sequence[datetime],
    config: TrajectoryRolloutConfig,
    sample_seed: int,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, tuple[datetime, ...]]:
    coarse_history = history_coarse_ids.clone()
    fine_history = history_fine_ids.clone()
    timestamps = list(history_timestamps)
    context_history = (
        None
        if normalized_history_context is None
        else normalized_history_context.clone()
    )
    generated_coarse: list[int] = []
    generated_fine: list[int] = []
    generated_latitude: list[float] = []
    generated_longitude: list[float] = []
    generated_timestamps: list[datetime] = []

    cuda_devices: list[int] = []
    if device.type == "cuda":
        cuda_devices = [device.index if device.index is not None else 0]
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(sample_seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(sample_seed)
        for step in range(config.steps):
            next_timestamp = forecast_timestamps[step]
            window = min(coarse_history.numel(), predictor.config.max_sequence_length)
            coarse_input = coarse_history[-window:].unsqueeze(0).to(device)
            fine_input = fine_history[-window:].unsqueeze(0).to(device)
            context_input = None
            if context_history is not None:
                context_input = context_history[-window:].unsqueeze(0).to(device)

            birdflow_context = None
            birdflow_coarse_prior = None
            if birdflow_prior is not None:
                if species is None:
                    raise RuntimeError("validated species unexpectedly missing")
                birdflow_context, birdflow_coarse_prior = _birdflow_inputs(
                    birdflow_prior,
                    species,
                    coarse_history[-window:],
                    timestamps[-window:],
                    next_timestamp,
                    device=device,
                )

            next_coarse, next_fine = predictor.sample_next(
                coarse_input,
                fine_input,
                context=context_input,
                birdflow_context=birdflow_context,
                birdflow_coarse_prior=birdflow_coarse_prior,
                temperature=config.temperature,
                top_k=config.top_k,
            )
            coarse_value = int(next_coarse.item())
            fine_value = int(next_fine.item())
            coarse_history = torch.cat(
                (coarse_history, torch.tensor([coarse_value], dtype=torch.long))
            )
            fine_history = torch.cat(
                (fine_history, torch.tensor([fine_value], dtype=torch.long))
            )
            timestamps.append(next_timestamp)
            if context_history is not None:
                if environment_climatology is not None:
                    if context_mean is None or context_scale is None:
                        raise RuntimeError(
                            "environment statistics unexpectedly missing"
                        )
                    following_timestamp = (
                        forecast_timestamps[step + 1]
                        if step + 1 < len(forecast_timestamps)
                        else next_timestamp + timedelta(days=7)
                    )
                    appended_context = _environment_context(
                        environment_climatology,
                        torch.tensor([coarse_value]),
                        following_timestamp,
                        mean=context_mean,
                        scale=context_scale,
                    )
                else:
                    if normalized_future_context is None:
                        raise RuntimeError(
                            "validated future context unexpectedly missing"
                        )
                    appended_context = normalized_future_context[step : step + 1]
                context_history = torch.cat(
                    (context_history, appended_context),
                    dim=0,
                )

            latitude, longitude = _decode_latest_coordinate(
                tokenizer,
                coarse_history,
                fine_history,
                device=device,
            )
            generated_coarse.append(coarse_value)
            generated_fine.append(fine_value)
            generated_latitude.append(latitude)
            generated_longitude.append(longitude)
            generated_timestamps.append(next_timestamp)

    return (
        torch.tensor(generated_coarse, dtype=torch.long),
        torch.tensor(generated_fine, dtype=torch.long),
        torch.tensor(generated_latitude, dtype=torch.float32),
        torch.tensor(generated_longitude, dtype=torch.float32),
        tuple(generated_timestamps),
    )


@torch.no_grad()
def _rollout_batch(
    predictor: HierarchicalTrajectoryPredictor,
    tokenizer: KronosSpatialTokenizer,
    history_coarse_ids: Tensor,
    history_fine_ids: Tensor,
    history_timestamps: Sequence[datetime],
    *,
    species: str | None,
    birdflow_prior: BirdFlowPrior | None,
    normalized_history_context: Tensor | None,
    normalized_future_context: Tensor | None,
    environment_climatology: WeeklyEnvironmentalClimatology | None,
    context_mean: Tensor | None,
    context_scale: Tensor | None,
    forecast_timestamps: Sequence[datetime],
    config: TrajectoryRolloutConfig,
    sample_seeds: Sequence[int],
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor, tuple[datetime, ...]]:
    """Roll out one sample chunk with independent per-row RNG streams."""
    batch_size = len(sample_seeds)
    if batch_size == 0:
        raise ValueError("sample_seeds cannot be empty")
    coarse_history = history_coarse_ids.unsqueeze(0).repeat(batch_size, 1)
    fine_history = history_fine_ids.unsqueeze(0).repeat(batch_size, 1)
    timestamps = list(history_timestamps)
    context_history = (
        None
        if normalized_history_context is None
        else normalized_history_context.unsqueeze(0).repeat(batch_size, 1, 1)
    )
    generated_coarse: list[Tensor] = []
    generated_fine: list[Tensor] = []
    generated_latitude: list[Tensor] = []
    generated_longitude: list[Tensor] = []
    generated_timestamps: list[datetime] = []
    generators = [
        torch.Generator(device=device).manual_seed(seed) for seed in sample_seeds
    ]

    for step in range(config.steps):
        next_timestamp = forecast_timestamps[step]
        window = min(coarse_history.shape[1], predictor.config.max_sequence_length)
        coarse_input = coarse_history[:, -window:].to(device)
        fine_input = fine_history[:, -window:].to(device)
        context_input = None
        if context_history is not None:
            context_input = context_history[:, -window:].to(device)

        birdflow_context = None
        birdflow_coarse_prior = None
        if birdflow_prior is not None:
            if species is None:
                raise RuntimeError("validated species unexpectedly missing")
            birdflow_context, birdflow_coarse_prior = _birdflow_inputs_batch(
                birdflow_prior,
                species,
                coarse_history[:, -window:],
                timestamps[-window:],
                next_timestamp,
                device=device,
            )

        next_coarse, next_fine = predictor.sample_next(
            coarse_input,
            fine_input,
            context=context_input,
            birdflow_context=birdflow_context,
            birdflow_coarse_prior=birdflow_coarse_prior,
            temperature=config.temperature,
            top_k=config.top_k,
            generators=generators,
        )
        next_coarse = next_coarse.cpu()
        next_fine = next_fine.cpu()
        coarse_history = torch.cat((coarse_history, next_coarse[:, None]), dim=1)
        fine_history = torch.cat((fine_history, next_fine[:, None]), dim=1)
        timestamps.append(next_timestamp)
        if context_history is not None:
            if environment_climatology is not None:
                if context_mean is None or context_scale is None:
                    raise RuntimeError("environment statistics unexpectedly missing")
                following_timestamp = (
                    forecast_timestamps[step + 1]
                    if step + 1 < len(forecast_timestamps)
                    else next_timestamp + timedelta(days=7)
                )
                future_rows = _environment_context(
                    environment_climatology,
                    next_coarse,
                    following_timestamp,
                    mean=context_mean,
                    scale=context_scale,
                ).unsqueeze(1)
            else:
                if normalized_future_context is None:
                    raise RuntimeError("validated future context unexpectedly missing")
                future_row = normalized_future_context[step : step + 1]
                future_rows = future_row.unsqueeze(0).repeat(batch_size, 1, 1)
            context_history = torch.cat(
                (context_history, future_rows),
                dim=1,
            )

        latitude, longitude = _decode_latest_coordinates(
            tokenizer,
            coarse_history,
            fine_history,
            device=device,
        )
        generated_coarse.append(next_coarse)
        generated_fine.append(next_fine)
        generated_latitude.append(latitude)
        generated_longitude.append(longitude)
        generated_timestamps.append(next_timestamp)

    return (
        torch.stack(generated_coarse, dim=1),
        torch.stack(generated_fine, dim=1),
        torch.stack(generated_latitude, dim=1),
        torch.stack(generated_longitude, dim=1),
        tuple(generated_timestamps),
    )


@torch.no_grad()
def rollout_trajectories(
    predictor: HierarchicalTrajectoryPredictor,
    tokenizer: KronosSpatialTokenizer,
    history_coarse_ids: Tensor,
    history_fine_ids: Tensor,
    history_timestamps: Sequence[datetime],
    *,
    species: str | None = None,
    birdflow_prior: BirdFlowPrior | None = None,
    normalized_history_context: Tensor | None = None,
    normalized_future_context: Tensor | None = None,
    environment_climatology: WeeklyEnvironmentalClimatology | None = None,
    context_mean: Tensor | None = None,
    context_scale: Tensor | None = None,
    forecast_timestamps: Sequence[datetime] | None = None,
    config: TrajectoryRolloutConfig | None = None,
    device: str | torch.device = "cpu",
) -> TrajectoryRolloutResult:
    """Generate independently seeded paths without reading future target states.

    ``normalized_future_context`` may contain exogenous forecast values, but it
    is appended only after the token at that timestamp has been sampled. Thus a
    step can see past/generated source context and the calendar/BirdFlow prior
    for its next timestamp, never a future target token or coordinate.
    """
    config = config or TrajectoryRolloutConfig()
    _validate_timestamps(history_timestamps, history_coarse_ids.numel())
    forecast_timestamps = _resolve_forecast_timestamps(
        history_timestamps,
        forecast_timestamps,
        config,
    )
    (
        history_coarse_ids,
        history_fine_ids,
        normalized_history_context,
        normalized_future_context,
    ) = _validate_inputs(
        predictor,
        tokenizer,
        history_coarse_ids,
        history_fine_ids,
        history_timestamps,
        species,
        birdflow_prior,
        config,
        normalized_history_context,
        normalized_future_context,
        environment_climatology,
        context_mean,
        context_scale,
    )
    device = torch.device(device)
    predictor_training = predictor.training
    tokenizer_training = tokenizer.training
    predictor = predictor.to(device)
    tokenizer = tokenizer.to(device)
    predictor.eval()
    tokenizer.eval()

    coarse_samples: list[Tensor] = []
    fine_samples: list[Tensor] = []
    latitude_samples: list[Tensor] = []
    longitude_samples: list[Tensor] = []
    sample_seeds = [
        (config.seed + sample_index) % (2**63 - 1)
        for sample_index in range(config.num_samples)
    ]
    shared_timestamps: tuple[datetime, ...] | None = None
    try:
        for start in range(0, config.num_samples, config.batch_size):
            batch_seeds = sample_seeds[start : start + config.batch_size]
            coarse, fine, latitude, longitude, timestamps = _rollout_batch(
                predictor,
                tokenizer,
                history_coarse_ids,
                history_fine_ids,
                history_timestamps,
                species=species,
                birdflow_prior=birdflow_prior,
                normalized_history_context=normalized_history_context,
                normalized_future_context=normalized_future_context,
                environment_climatology=environment_climatology,
                context_mean=context_mean,
                context_scale=context_scale,
                forecast_timestamps=forecast_timestamps,
                config=config,
                sample_seeds=batch_seeds,
                device=device,
            )
            if shared_timestamps is None:
                shared_timestamps = timestamps
            elif timestamps != shared_timestamps:
                raise RuntimeError(
                    "Monte Carlo samples produced inconsistent timestamps"
                )
            coarse_samples.append(coarse)
            fine_samples.append(fine)
            latitude_samples.append(latitude)
            longitude_samples.append(longitude)
    finally:
        predictor.train(predictor_training)
        tokenizer.train(tokenizer_training)

    if shared_timestamps is None:
        raise RuntimeError("rollout produced no samples")
    return TrajectoryRolloutResult(
        coarse_ids=torch.cat(coarse_samples, dim=0),
        fine_ids=torch.cat(fine_samples, dim=0),
        latitude=torch.cat(latitude_samples, dim=0),
        longitude=torch.cat(longitude_samples, dim=0),
        timestamps=shared_timestamps,
        sample_seeds=tuple(sample_seeds),
    )


__all__ = [
    "TrajectoryRolloutConfig",
    "TrajectoryRolloutResult",
    "rollout_trajectories",
    "unit_sphere_to_latlon",
]
