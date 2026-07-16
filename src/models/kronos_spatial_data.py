"""Data utilities for training and applying the Kronos spatial tokenizer."""

from __future__ import annotations

import random
from dataclasses import dataclass

import polars as pl
import torch
from torch import Tensor
from torch.utils.data import Dataset

from .kronos_spatial import KronosSpatialTokenizer, build_spatial_features


@dataclass(frozen=True)
class TrajectoryColumns:
    """Column names used to construct trajectory features."""

    bird_id: str = "individual-local-identifier"
    latitude: str = "location-lat"
    longitude: str = "location-long"
    timestamp: str = "datetime"
    delta_hours: str = "delta_hours"
    coarse_id: str = "spatial_coarse_id"
    fine_id: str = "spatial_fine_id"


def prepare_trajectory_frame(
    frame: pl.DataFrame,
    columns: TrajectoryColumns | None = None,
) -> pl.DataFrame:
    """Validate, type-cast, sort, and add per-bird time differences."""
    columns = columns or TrajectoryColumns()
    if columns.timestamp not in frame.columns and "timestamp" in frame.columns:
        frame = frame.with_columns(pl.col("timestamp").alias(columns.timestamp))
    required = {
        columns.bird_id,
        columns.latitude,
        columns.longitude,
        columns.timestamp,
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    if frame.is_empty():
        return frame

    prepared = frame.with_row_index("__kronos_row_id").with_columns(
        pl.col(columns.latitude).cast(pl.Float64, strict=False),
        pl.col(columns.longitude).cast(pl.Float64, strict=False),
    )
    if prepared.schema[columns.timestamp] in (pl.String, pl.Utf8):
        prepared = prepared.with_columns(
            pl.col(columns.timestamp).str.to_datetime(strict=False)
        )
    prepared = prepared.drop_nulls(
        [columns.latitude, columns.longitude, columns.timestamp]
    ).sort([columns.bird_id, columns.timestamp])

    timestamp_ms = pl.col(columns.timestamp).dt.epoch("ms")
    delta_hours = (
        (timestamp_ms - timestamp_ms.shift(1).over(columns.bird_id)) / 3_600_000.0
    ).fill_null(0.0)
    return prepared.with_columns(delta_hours.alias(columns.delta_hours))


class SpatialTokenizerDataset(Dataset):
    """Fixed-length trajectory windows for spatial tokenizer pre-training."""

    def __init__(
        self,
        frame: pl.DataFrame,
        *,
        sequence_length: int = 256,
        stride: int = 128,
        min_sequence_length: int = 32,
        columns: TrajectoryColumns | None = None,
    ) -> None:
        if sequence_length <= 0:
            raise ValueError("sequence_length must be positive")
        if stride <= 0:
            raise ValueError("stride must be positive")
        if not 0 < min_sequence_length <= sequence_length:
            raise ValueError(
                "min_sequence_length must be between 1 and sequence_length"
            )

        self.columns = columns or TrajectoryColumns()
        self.sequence_length = sequence_length
        self._trajectories: list[Tensor] = []
        self._bird_ids: list[str] = []
        self._windows: list[tuple[int, int, int]] = []

        prepared = prepare_trajectory_frame(frame, self.columns)
        groups = prepared.partition_by(self.columns.bird_id, maintain_order=True)
        for group in groups:
            if group.is_empty():
                continue
            latitude = torch.tensor(
                group[self.columns.latitude].to_numpy(),
                dtype=torch.float32,
            )
            longitude = torch.tensor(
                group[self.columns.longitude].to_numpy(),
                dtype=torch.float32,
            )
            delta_hours = torch.tensor(
                group[self.columns.delta_hours].to_numpy(),
                dtype=torch.float32,
            )
            features = build_spatial_features(latitude, longitude, delta_hours)
            trajectory_index = len(self._trajectories)
            self._trajectories.append(features)
            self._bird_ids.append(str(group[self.columns.bird_id][0]))

            length = features.shape[0]
            starts = list(range(0, max(length - min_sequence_length + 1, 0), stride))
            tail_start = max(0, length - sequence_length)
            if length >= min_sequence_length and tail_start not in starts:
                starts.append(tail_start)
            for start in sorted(set(starts)):
                end = min(start + sequence_length, length)
                if end - start >= min_sequence_length:
                    self._windows.append((trajectory_index, start, end))

    def __len__(self) -> int:
        return len(self._windows)

    @property
    def window_bird_ids(self) -> tuple[str, ...]:
        """Bird identifier for every window, in dataset index order."""
        return tuple(
            self._bird_ids[trajectory_index] for trajectory_index, _, _ in self._windows
        )

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        trajectory_index, start, end = self._windows[index]
        values = self._trajectories[trajectory_index][start:end]
        valid_length = values.shape[0]
        features = torch.zeros(
            self.sequence_length,
            values.shape[-1],
            dtype=values.dtype,
        )
        features[:valid_length] = values
        padding_mask = torch.ones(self.sequence_length, dtype=torch.bool)
        padding_mask[:valid_length] = False
        return {
            "features": features,
            "padding_mask": padding_mask,
            "bird_id": self._bird_ids[trajectory_index],
        }


def split_window_indices_by_bird(
    dataset: SpatialTokenizerDataset,
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[int], list[int], tuple[str, ...]]:
    """Split windows while keeping every bird wholly in one partition."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between 0 and 1")
    birds = sorted(set(dataset.window_bird_ids))
    if len(birds) < 2:
        raise ValueError("bird-level validation requires at least two birds")
    random.Random(seed).shuffle(birds)
    validation_count = max(1, round(len(birds) * validation_fraction))
    validation_count = min(validation_count, len(birds) - 1)
    validation_birds = frozenset(birds[:validation_count])
    training_indices: list[int] = []
    validation_indices: list[int] = []
    for index, bird_id in enumerate(dataset.window_bird_ids):
        destination = (
            validation_indices if bird_id in validation_birds else training_indices
        )
        destination.append(index)
    if not training_indices or not validation_indices:
        raise RuntimeError("bird-level split produced an empty partition")
    return training_indices, validation_indices, tuple(sorted(validation_birds))


@torch.no_grad()
def fit_standardizer_from_dataset(
    model: KronosSpatialTokenizer,
    dataset: Dataset,
    *,
    max_windows: int | None = None,
) -> None:
    """Fit the model feature statistics without materializing all windows."""
    if len(dataset) == 0:
        raise ValueError("cannot fit standardizer on an empty dataset")
    count = 0
    feature_sum = torch.zeros(model.config.input_dim, dtype=torch.float64)
    feature_square_sum = torch.zeros_like(feature_sum)
    limit = len(dataset) if max_windows is None else min(len(dataset), max_windows)
    for index in range(limit):
        item = dataset[index]
        features = item["features"]
        padding_mask = item["padding_mask"]
        if not isinstance(features, Tensor) or not isinstance(padding_mask, Tensor):
            raise TypeError("dataset returned invalid feature tensors")
        valid_features = features[~padding_mask].double()
        feature_sum += valid_features.sum(dim=0)
        feature_square_sum += valid_features.square().sum(dim=0)
        count += valid_features.shape[0]
    if count == 0:
        raise ValueError("cannot fit standardizer without valid observations")
    mean = feature_sum / count
    variance = (feature_square_sum / count - mean.square()).clamp_min(1e-10)
    model.standardizer.mean.copy_(mean.float())
    model.standardizer.scale.copy_(variance.sqrt().float())
    model.standardizer.fitted.fill_(True)


@torch.no_grad()
def encode_spatial_dataframe(
    frame: pl.DataFrame,
    model: KronosSpatialTokenizer,
    *,
    columns: TrajectoryColumns | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 256,
) -> pl.DataFrame:
    """Append leakage-safe coarse/fine IDs while preserving row order.

    Contextual checkpoints encode every causal prefix and retain its final code.
    Token-local geography checkpoints encode rows directly because each code is
    a pure function of the current sphere coordinate and cannot depend on any
    past or future observation.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    columns = columns or TrajectoryColumns()
    if columns.timestamp not in frame.columns and "timestamp" in frame.columns:
        frame = frame.with_columns(pl.col("timestamp").alias(columns.timestamp))
    prepared = prepare_trajectory_frame(frame, columns)
    if prepared.height != frame.height:
        raise ValueError(
            "latitude, longitude, and datetime must be non-null for every row"
        )

    device = torch.device(device)
    model = model.to(device)
    model.eval()
    coarse_result = torch.empty(frame.height, dtype=torch.long)
    fine_result = torch.empty(frame.height, dtype=torch.long)

    groups = prepared.partition_by(columns.bird_id, maintain_order=True)
    max_length = model.config.max_sequence_length
    for group in groups:
        latitude = torch.tensor(
            group[columns.latitude].to_numpy(),
            dtype=torch.float32,
        )
        longitude = torch.tensor(
            group[columns.longitude].to_numpy(),
            dtype=torch.float32,
        )
        delta_hours = torch.tensor(
            group[columns.delta_hours].to_numpy(),
            dtype=torch.float32,
        )
        features = build_spatial_features(latitude, longitude, delta_hours)
        group_coarse = torch.empty(features.shape[0], dtype=torch.long)
        group_fine = torch.empty(features.shape[0], dtype=torch.long)
        if model.config.token_local_geography:
            for batch_start in range(0, features.shape[0], batch_size):
                batch_end = min(batch_start + batch_size, features.shape[0])
                coarse_ids, fine_ids = model.encode(
                    features[batch_start:batch_end].unsqueeze(0).to(device)
                )
                group_coarse[batch_start:batch_end] = coarse_ids[0].cpu()
                group_fine[batch_start:batch_end] = fine_ids[0].cpu()
            row_ids = torch.tensor(
                group["__kronos_row_id"].to_numpy(),
                dtype=torch.long,
            )
            coarse_result[row_ids] = group_coarse
            fine_result[row_ids] = group_fine
            continue

        for batch_start in range(0, features.shape[0], batch_size):
            batch_end = min(batch_start + batch_size, features.shape[0])
            prefix_indices = list(range(batch_start, batch_end))
            lengths = torch.tensor(
                [min(index + 1, max_length) for index in prefix_indices],
                dtype=torch.long,
            )
            batch_length = int(lengths.max().item())
            batch = torch.zeros(
                len(prefix_indices),
                batch_length,
                features.shape[-1],
                dtype=features.dtype,
            )
            padding_mask = torch.ones(
                len(prefix_indices), batch_length, dtype=torch.bool
            )
            for row_index, (prefix_index, length) in enumerate(
                zip(prefix_indices, lengths.tolist(), strict=True)
            ):
                start = prefix_index + 1 - length
                batch[row_index, :length] = features[start : prefix_index + 1]
                padding_mask[row_index, :length] = False
            coarse_ids, fine_ids = model.encode(
                batch.to(device),
                padding_mask.to(device),
            )
            last = lengths.to(device) - 1
            rows = torch.arange(len(prefix_indices), device=device)
            group_coarse[batch_start:batch_end] = coarse_ids[rows, last].cpu()
            group_fine[batch_start:batch_end] = fine_ids[rows, last].cpu()
        row_ids = torch.tensor(
            group["__kronos_row_id"].to_numpy(),
            dtype=torch.long,
        )
        coarse_result[row_ids] = group_coarse
        fine_result[row_ids] = group_fine

    return frame.with_columns(
        pl.Series(columns.coarse_id, coarse_result.numpy()),
        pl.Series(columns.fine_id, fine_result.numpy()),
    )


__all__ = [
    "TrajectoryColumns",
    "SpatialTokenizerDataset",
    "prepare_trajectory_frame",
    "split_window_indices_by_bird",
    "fit_standardizer_from_dataset",
    "encode_spatial_dataframe",
]
