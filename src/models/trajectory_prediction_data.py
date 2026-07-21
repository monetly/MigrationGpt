"""Datasets for focal-bird S1/S2 next-token prediction."""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import polars as pl
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler

from .birdflow import BirdFlowPrior
from .birdflow_s2 import BirdFlowFinePrior
from .kronos_spatial_data import TrajectoryColumns, prepare_trajectory_frame


@dataclass(frozen=True)
class PredictionColumns:
    trajectory: TrajectoryColumns = field(default_factory=TrajectoryColumns)
    species: str = "individual-taxon-canonical-name"


def fit_context_statistics(
    frame: pl.DataFrame,
    context_columns: Sequence[str],
) -> tuple[Tensor, Tensor]:
    """Fit continuous-context statistics on the training split only."""
    if not context_columns:
        return torch.empty(0), torch.empty(0)
    missing = set(context_columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing context columns: {sorted(missing)}")
    values = frame.select(
        [pl.col(name).cast(pl.Float64, strict=False) for name in context_columns]
    ).to_numpy()
    values = np.asarray(values, dtype=np.float64)
    mean = np.nanmean(values, axis=0)
    scale = np.nanstd(values, axis=0)
    mean = np.nan_to_num(mean, nan=0.0)
    scale = np.nan_to_num(scale, nan=1.0)
    scale[scale < 1e-6] = 1.0
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(
        scale,
        dtype=torch.float32,
    )


def grouped_trajectory_split(
    frame: pl.DataFrame,
    *,
    validation_fraction: float = 0.1,
    seed: int = 42,
    split_unit: Literal["bird", "bird_year"] = "bird",
    columns: PredictionColumns | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Split complete birds (or bird-years), never random trajectory points."""
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be between zero and one")
    columns = columns or PredictionColumns()
    bird_column = columns.trajectory.bird_id
    timestamp_column = columns.trajectory.timestamp
    if bird_column not in frame.columns:
        raise ValueError(f"Missing bird column: {bird_column}")

    working = frame
    if split_unit == "bird":
        working = working.with_columns(
            pl.col(bird_column).cast(pl.String).alias("__prediction_split_key")
        )
    elif split_unit == "bird_year":
        if timestamp_column not in working.columns:
            raise ValueError(f"Missing timestamp column: {timestamp_column}")
        if working.schema[timestamp_column] in (pl.String, pl.Utf8):
            working = working.with_columns(
                pl.col(timestamp_column).str.to_datetime(strict=False)
            )
        working = working.with_columns(
            pl.concat_str(
                (
                    pl.col(bird_column).cast(pl.String),
                    pl.lit("::"),
                    pl.col(timestamp_column).dt.year().cast(pl.String),
                )
            ).alias("__prediction_split_key")
        )
    else:
        raise ValueError(f"Unsupported split_unit: {split_unit}")

    keys = sorted(
        str(item)
        for item in working["__prediction_split_key"].drop_nulls().unique().to_list()
    )
    if len(keys) < 2:
        raise ValueError("At least two split groups are required")
    random.Random(seed).shuffle(keys)
    validation_count = max(1, round(len(keys) * validation_fraction))
    validation_count = min(validation_count, len(keys) - 1)
    validation_keys = set(keys[:validation_count])
    is_validation = pl.col("__prediction_split_key").is_in(validation_keys)
    validation = working.filter(is_validation).drop("__prediction_split_key")
    training = working.filter(~is_validation).drop("__prediction_split_key")
    return training, validation


class TrajectoryPredictionDataset(Dataset):
    """Fixed-size next-state windows, each within one sequence and one bird."""

    def __init__(
        self,
        frame: pl.DataFrame,
        *,
        sequence_length: int = 128,
        stride: int = 64,
        min_sequence_length: int = 8,
        context_columns: Sequence[str] = (),
        context_mean: Tensor | None = None,
        context_scale: Tensor | None = None,
        birdflow_prior: BirdFlowPrior | None = None,
        birdflow_fine_prior: BirdFlowFinePrior | None = None,
        columns: PredictionColumns | None = None,
        sequence_group_column: str | None = None,
    ) -> None:
        if sequence_length <= 0 or stride <= 0:
            raise ValueError("sequence_length and stride must be positive")
        if not 1 <= min_sequence_length <= sequence_length:
            raise ValueError("min_sequence_length must be within sequence length")
        self.sequence_length = sequence_length
        self.context_columns = tuple(context_columns)
        self.columns = columns or PredictionColumns()
        self.birdflow_prior = birdflow_prior
        self.birdflow_fine_prior = birdflow_fine_prior
        self.sequence_group_column = sequence_group_column
        trajectory_columns = self.columns.trajectory
        required = {
            trajectory_columns.coarse_id,
            trajectory_columns.fine_id,
        }
        if birdflow_prior is not None or birdflow_fine_prior is not None:
            required.add(self.columns.species)
        if sequence_group_column is not None:
            required.add(sequence_group_column)
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"Missing prediction columns: {sorted(missing)}")
        context_missing = set(self.context_columns).difference(frame.columns)
        if context_missing:
            raise ValueError(f"Missing context columns: {sorted(context_missing)}")

        if self.context_columns:
            if context_mean is None or context_scale is None:
                context_mean, context_scale = fit_context_statistics(
                    frame,
                    self.context_columns,
                )
            if context_mean.numel() != len(self.context_columns):
                raise ValueError("context_mean does not match context columns")
            if context_scale.numel() != len(self.context_columns):
                raise ValueError("context_scale does not match context columns")
            self.context_mean = context_mean.float()
            self.context_scale = context_scale.float().clamp_min(1e-6)
        else:
            self.context_mean = torch.empty(0)
            self.context_scale = torch.empty(0)

        prepared = prepare_trajectory_frame(frame, trajectory_columns)
        group_column = trajectory_columns.bird_id
        if sequence_group_column is not None:
            if prepared[sequence_group_column].null_count():
                raise ValueError("sequence group column cannot contain null values")
            mixed_groups = (
                prepared.group_by(sequence_group_column)
                .agg(pl.col(trajectory_columns.bird_id).n_unique().alias("bird_count"))
                .filter(pl.col("bird_count") != 1)
            )
            if mixed_groups.height:
                raise ValueError("Each sequence group must belong to exactly one bird")
            group_column = sequence_group_column
            timestamp_ms = pl.col(trajectory_columns.timestamp).dt.epoch("ms")
            prepared = prepared.sort(
                [group_column, trajectory_columns.timestamp]
            ).with_columns(
                (
                    (timestamp_ms - timestamp_ms.shift(1).over(group_column))
                    / 3_600_000.0
                )
                .fill_null(0.0)
                .alias(trajectory_columns.delta_hours)
            )
        bird_ids = sorted(
            str(value)
            for value in prepared[trajectory_columns.bird_id]
            .drop_nulls()
            .unique()
            .to_list()
        )
        bird_to_index = {bird_id: index for index, bird_id in enumerate(bird_ids)}
        self._trajectories: list[dict[str, Tensor | str]] = []
        self._windows: list[tuple[int, int, int]] = []
        self._window_primary_groups: list[int] = []
        self._window_trajectory_indices: list[int] = []
        for group in prepared.partition_by(
            group_column,
            maintain_order=True,
        ):
            if group.height < min_sequence_length + 1:
                continue
            group_bird_ids = group[trajectory_columns.bird_id].unique().to_list()
            if len(group_bird_ids) != 1:
                raise ValueError("Each prediction sequence must contain one bird")
            bird_id = str(group_bird_ids[0])
            coarse = torch.tensor(
                group[trajectory_columns.coarse_id].cast(pl.Int64).to_numpy(),
                dtype=torch.long,
            )
            fine = torch.tensor(
                group[trajectory_columns.fine_id].cast(pl.Int64).to_numpy(),
                dtype=torch.long,
            )
            trajectory: dict[str, Tensor | str] = {
                "coarse": coarse,
                "fine": fine,
                "bird_id": bird_id,
            }
            if self.context_columns:
                context_array = group.select(
                    [
                        pl.col(name).cast(pl.Float32, strict=False)
                        for name in self.context_columns
                    ]
                ).to_numpy()
                context = torch.tensor(context_array, dtype=torch.float32)
                context = torch.nan_to_num(
                    (context - self.context_mean) / self.context_scale
                )
                trajectory["context"] = context

            if birdflow_prior is not None or birdflow_fine_prior is not None:
                species_values = (
                    group[self.columns.species].drop_nulls().unique().to_list()
                )
                if len(species_values) != 1:
                    raise ValueError("Each focal-bird trajectory must have one species")
                species = str(species_values[0])
                weeks = torch.tensor(
                    group[trajectory_columns.timestamp].dt.week().to_numpy(),
                    dtype=torch.long,
                )
                trajectory["species"] = species
                trajectory["weeks"] = weeks

            trajectory_index = len(self._trajectories)
            self._trajectories.append(trajectory)
            point_count = coarse.shape[0]
            max_start = point_count - min_sequence_length - 1
            starts = list(range(0, max(max_start + 1, 0), stride))
            tail_start = max(0, point_count - sequence_length - 1)
            if tail_start not in starts:
                starts.append(tail_start)
            for start in sorted(set(starts)):
                end = min(start + sequence_length + 1, point_count)
                if end - start - 1 >= min_sequence_length:
                    self._windows.append((trajectory_index, start, end))
                    self._window_trajectory_indices.append(bird_to_index[bird_id])
                    if birdflow_prior is not None:
                        midpoint = start + (end - start - 1) // 2
                        weeks = trajectory["weeks"]
                        species = trajectory["species"]
                        if not isinstance(weeks, Tensor) or not isinstance(
                            species, str
                        ):
                            raise TypeError("Expected BirdFlow trajectory metadata")
                        target_week = int(weeks[midpoint + 1])
                        group_id = (
                            birdflow_prior.species_index(species)
                            * birdflow_prior.week_count
                            + (target_week - 1) % birdflow_prior.week_count
                        )
                        self._window_primary_groups.append(group_id)
                    else:
                        self._window_primary_groups.append(-1)

    @property
    def context_dim(self) -> int:
        return len(self.context_columns)

    def __len__(self) -> int:
        return len(self._windows)

    @property
    def window_primary_groups(self) -> tuple[int, ...]:
        return tuple(self._window_primary_groups)

    @property
    def window_trajectory_indices(self) -> tuple[int, ...]:
        return tuple(self._window_trajectory_indices)

    def __getitem__(self, index: int) -> dict[str, Tensor | str]:
        trajectory_index, start, end = self._windows[index]
        trajectory = self._trajectories[trajectory_index]
        valid_length = end - start - 1
        result: dict[str, Tensor | str] = {
            "coarse_ids": self._padded_long(
                trajectory["coarse"], start, end - 1, fill=0
            ),
            "fine_ids": self._padded_long(trajectory["fine"], start, end - 1, fill=0),
            "coarse_targets": self._padded_long(
                trajectory["coarse"], start + 1, end, fill=0
            ),
            "fine_targets": self._padded_long(
                trajectory["fine"], start + 1, end, fill=0
            ),
            "padding_mask": torch.arange(self.sequence_length) >= valid_length,
            "bird_id": trajectory["bird_id"],
        }
        if "context" in trajectory:
            result["context"] = self._padded_matrix(
                trajectory["context"],
                start,
                end - 1,
            )
        if self.birdflow_prior is not None:
            weeks = trajectory["weeks"]
            coarse = trajectory["coarse"]
            species = trajectory["species"]
            if not isinstance(weeks, Tensor) or not isinstance(coarse, Tensor):
                raise TypeError("Expected tensor BirdFlow inputs")
            if not isinstance(species, str):
                raise TypeError("Expected string species name")
            birdflow = self.birdflow_prior.sequence_context(
                species,
                weeks[start : end - 1],
                weeks[start + 1 : end],
                coarse[start : end - 1],
            )
            result["birdflow_context"] = self._pad_selected_matrix(birdflow.continuous)
            result["birdflow_coarse_prior"] = self._pad_selected_matrix(
                birdflow.coarse_prior
            )
            result["population_target_distribution"] = self._pad_selected_matrix(
                birdflow.population_target
            )
            result["flow_target_distribution"] = self._pad_selected_matrix(
                birdflow.flow_target
            )
            result["flow_group_ids"] = self._pad_selected_long(
                birdflow.flow_group_ids,
                fill=-1,
            )
            result["flow_source_ids"] = self._padded_long(
                trajectory["coarse"], start, end - 1, fill=0
            )
            result["population_group_ids"] = self._pad_selected_long(
                birdflow.population_group_ids,
                fill=-1,
            )
            individual_ids = torch.full(
                (self.sequence_length,),
                -1,
                dtype=torch.long,
            )
            individual_ids[:valid_length] = trajectory_index
            result["population_individual_ids"] = individual_ids
            result["flow_individual_ids"] = individual_ids.clone()
            result["population_mask"] = self._pad_selected_bool(
                birdflow.population_mask
            )
            result["flow_mask"] = self._pad_selected_bool(birdflow.flow_mask)
        if self.birdflow_fine_prior is not None:
            weeks = trajectory["weeks"]
            coarse = trajectory["coarse"]
            species = trajectory["species"]
            if not isinstance(weeks, Tensor) or not isinstance(coarse, Tensor):
                raise TypeError("Expected tensor BirdFlow fine-prior inputs")
            if not isinstance(species, str):
                raise TypeError("Expected string species name")
            fine_prior = self.birdflow_fine_prior.sequence_prior(
                species,
                weeks[start + 1 : end],
                coarse[start + 1 : end],
            )
            result["birdflow_fine_prior"] = self._pad_selected_matrix(fine_prior)
        return result

    def _padded_long(
        self,
        values: Tensor | str,
        start: int,
        end: int,
        *,
        fill: int,
    ) -> Tensor:
        if not isinstance(values, Tensor):
            raise TypeError("Expected tensor trajectory data")
        selected = values[start:end].long()
        output = torch.full((self.sequence_length,), fill, dtype=torch.long)
        output[: selected.shape[0]] = selected
        return output

    def _padded_bool(
        self,
        values: Tensor | str,
        start: int,
        end: int,
    ) -> Tensor:
        if not isinstance(values, Tensor):
            raise TypeError("Expected tensor trajectory data")
        selected = values[start:end].bool()
        output = torch.zeros(self.sequence_length, dtype=torch.bool)
        output[: selected.shape[0]] = selected
        return output

    def _pad_selected_long(self, selected: Tensor, *, fill: int) -> Tensor:
        output = torch.full((self.sequence_length,), fill, dtype=torch.long)
        output[: selected.shape[0]] = selected.long()
        return output

    def _pad_selected_bool(self, selected: Tensor) -> Tensor:
        output = torch.zeros(self.sequence_length, dtype=torch.bool)
        output[: selected.shape[0]] = selected.bool()
        return output

    def _pad_selected_matrix(self, selected: Tensor) -> Tensor:
        output = torch.zeros(
            self.sequence_length,
            selected.shape[-1],
            dtype=torch.float32,
        )
        output[: selected.shape[0]] = selected.float()
        return output

    def _padded_matrix(
        self,
        values: Tensor | str,
        start: int,
        end: int,
    ) -> Tensor:
        if not isinstance(values, Tensor):
            raise TypeError("Expected tensor trajectory data")
        selected = values[start:end].float()
        output = torch.zeros(
            self.sequence_length,
            selected.shape[-1],
            dtype=torch.float32,
        )
        output[: selected.shape[0]] = selected
        return output


class PopulationGroupBatchSampler(Sampler[list[int]]):
    """Batch windows by species/week while interleaving focal individuals."""

    def __init__(
        self,
        dataset: TrajectoryPredictionDataset,
        *,
        batch_size: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if any(group < 0 for group in dataset.window_primary_groups):
            raise ValueError("PopulationGroupBatchSampler requires BirdFlow groups")
        self.dataset = dataset
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.seed = seed
        self.epoch = 0
        self._groups: dict[int, list[int]] = {}
        for index, group_id in enumerate(dataset.window_primary_groups):
            self._groups.setdefault(group_id, []).append(index)

    def __len__(self) -> int:
        if self.drop_last:
            return sum(len(items) // self.batch_size for items in self._groups.values())
        return sum(
            (len(items) + self.batch_size - 1) // self.batch_size
            for items in self._groups.values()
        )

    def __iter__(self) -> Iterator[list[int]]:
        rng = random.Random(self.seed + self.epoch)
        self.epoch += 1
        group_ids = list(self._groups)
        if self.shuffle:
            rng.shuffle(group_ids)
        trajectory_ids = self.dataset.window_trajectory_indices
        for group_id in group_ids:
            per_bird: dict[int, list[int]] = {}
            for window_index in self._groups[group_id]:
                per_bird.setdefault(trajectory_ids[window_index], []).append(
                    window_index
                )
            buckets = list(per_bird.values())
            if self.shuffle:
                rng.shuffle(buckets)
                for bucket in buckets:
                    rng.shuffle(bucket)
            interleaved: list[int] = []
            while any(buckets):
                for bucket in buckets:
                    if bucket:
                        interleaved.append(bucket.pop())
            for start in range(0, len(interleaved), self.batch_size):
                batch = interleaved[start : start + self.batch_size]
                if len(batch) == self.batch_size or not self.drop_last:
                    yield batch


__all__ = [
    "PredictionColumns",
    "PopulationGroupBatchSampler",
    "TrajectoryPredictionDataset",
    "fit_context_statistics",
    "grouped_trajectory_split",
]
