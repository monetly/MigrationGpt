#!/usr/bin/env python3
"""Generate the frozen M4 weekly held-out comparison matrix."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl
import torch
from torch.nn import functional as F

from src.evaluation.trajectory_metrics import (
    assert_fair_prediction_targets,
    great_circle_distance_km,
)
from src.models.birdflow import BirdFlowPrior
from src.models.environment import WeeklyEnvironmentalClimatology
from src.models.kronos_spatial import KronosSpatialTokenizer
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor
from src.models.trajectory_rollout import (
    TrajectoryRolloutConfig,
    rollout_trajectories,
    unit_sphere_to_latlon,
)

BIRD_COLUMN = "individual-local-identifier"
TIME_COLUMN = "datetime"
LATITUDE_COLUMN = "location-lat"
LONGITUDE_COLUMN = "location-long"
COARSE_COLUMN = "spatial_coarse_id"
FINE_COLUMN = "spatial_fine_id"


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _load_metrics(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _week_start(value: datetime) -> datetime:
    calendar = value.isocalendar()
    return datetime.combine(
        datetime.fromisocalendar(calendar.year, calendar.week, 1).date(),
        datetime.min.time(),
    )


def _week_gap(source: datetime, target: datetime) -> int:
    return int((_week_start(target) - _week_start(source)).days // 7)


def _prepare_episodes(
    frame: pl.DataFrame,
    validation_ids: list[str],
    *,
    history_weeks: int,
    min_target_weeks: int,
    max_target_weeks: int,
) -> tuple[dict[str, tuple[pl.DataFrame, pl.DataFrame]], pl.DataFrame, pl.DataFrame]:
    episodes: dict[str, tuple[pl.DataFrame, pl.DataFrame]] = {}
    observations: list[dict[str, Any]] = []
    metadata: list[dict[str, Any]] = []
    for bird_id in validation_ids:
        bird = frame.filter(pl.col(BIRD_COLUMN).cast(pl.String) == bird_id).sort(
            TIME_COLUMN
        )
        available_targets = max(0, bird.height - history_weeks)
        target_count = min(max_target_weeks, available_targets)
        included = target_count >= min_target_weeks
        metadata.append(
            {
                "bird_id": bird_id,
                "observed_weeks": bird.height,
                "history_weeks": history_weeks if included else 0,
                "target_weeks": target_count if included else 0,
                "included": included,
                "exclusion_reason": (
                    None if included else "insufficient observed weekly targets"
                ),
            }
        )
        if not included:
            continue
        history = bird.head(history_weeks)
        targets = bird.slice(history_weeks, target_count)
        if any(
            _week_gap(previous, current) <= 0
            for previous, current in zip(
                [history[TIME_COLUMN][-1], *targets[TIME_COLUMN][:-1].to_list()],
                targets[TIME_COLUMN].to_list(),
                strict=True,
            )
        ):
            raise RuntimeError(f"episode {bird_id} does not advance by ISO week")
        episodes[bird_id] = (history, targets)
        for step, row in enumerate(targets.iter_rows(named=True), start=1):
            observations.append(
                {
                    "bird_id": bird_id,
                    "species": str(row["individual-taxon-canonical-name"]),
                    "step": step,
                    "timestamp": row[TIME_COLUMN],
                    "latitude": float(row[LATITUDE_COLUMN]),
                    "longitude": float(row[LONGITUDE_COLUMN]),
                    "spatial_coarse_id": int(row[COARSE_COLUMN]),
                    "spatial_fine_id": int(row[FINE_COLUMN]),
                }
            )
    if not episodes:
        raise ValueError("no validation bird has enough weekly targets")
    return episodes, pl.DataFrame(observations), pl.DataFrame(metadata)


def _initial_bearing_radians(
    latitude_a: float,
    longitude_a: float,
    latitude_b: float,
    longitude_b: float,
) -> float:
    lat_a = math.radians(latitude_a)
    lat_b = math.radians(latitude_b)
    delta_lon = math.radians(longitude_b - longitude_a)
    y = math.sin(delta_lon) * math.cos(lat_b)
    x = math.cos(lat_a) * math.sin(lat_b) - math.sin(lat_a) * math.cos(
        lat_b
    ) * math.cos(delta_lon)
    return math.atan2(y, x)


def _destination(
    latitude: float,
    longitude: float,
    bearing: float,
    distance_km: float,
) -> tuple[float, float]:
    angular = distance_km / 6371.0088
    lat = math.radians(latitude)
    lon = math.radians(longitude)
    target_lat = math.asin(
        math.sin(lat) * math.cos(angular)
        + math.cos(lat) * math.sin(angular) * math.cos(bearing)
    )
    target_lon = lon + math.atan2(
        math.sin(bearing) * math.sin(angular) * math.cos(lat),
        math.cos(angular) - math.sin(lat) * math.sin(target_lat),
    )
    longitude_degrees = (math.degrees(target_lon) + 180.0) % 360.0 - 180.0
    return math.degrees(target_lat), longitude_degrees


def _constant_velocity_predictions(
    episodes: dict[str, tuple[pl.DataFrame, pl.DataFrame]],
    *,
    num_samples: int,
    seed: int,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for bird_index, (bird_id, (history, targets)) in enumerate(episodes.items()):
        source = history.row(-2, named=True)
        anchor = history.row(-1, named=True)
        elapsed_days = (
            anchor[TIME_COLUMN] - source[TIME_COLUMN]
        ).total_seconds() / 86400.0
        distance = float(
            great_circle_distance_km(
                source[LATITUDE_COLUMN],
                source[LONGITUDE_COLUMN],
                anchor[LATITUDE_COLUMN],
                anchor[LONGITUDE_COLUMN],
            )
        )
        speed = distance / elapsed_days
        bearing = _initial_bearing_radians(
            source[LATITUDE_COLUMN],
            source[LONGITUDE_COLUMN],
            anchor[LATITUDE_COLUMN],
            anchor[LONGITUDE_COLUMN],
        )
        species = str(anchor["individual-taxon-canonical-name"])
        for sample_id in range(num_samples):
            for step, target in enumerate(targets.iter_rows(named=True), start=1):
                horizon_days = (
                    target[TIME_COLUMN] - anchor[TIME_COLUMN]
                ).total_seconds() / 86400.0
                latitude, longitude = _destination(
                    anchor[LATITUDE_COLUMN],
                    anchor[LONGITUDE_COLUMN],
                    bearing,
                    speed * horizon_days,
                )
                rows.append(
                    {
                        "bird_id": bird_id,
                        "species": species,
                        "sample_id": sample_id,
                        "sample_seed": seed + bird_index * num_samples + sample_id,
                        "step": step,
                        "timestamp": target[TIME_COLUMN],
                        "latitude": latitude,
                        "longitude": longitude,
                        "is_observed": False,
                    }
                )
    return pl.DataFrame(rows)


class WeeklyMarkovBaseline:
    """Training-only, week-conditioned S1 transition and S2 emission model."""

    def __init__(self, training: pl.DataFrame, vocabulary_size: int = 256) -> None:
        self.vocabulary_size = vocabulary_size
        shape = (52, vocabulary_size, vocabulary_size)
        self.transition = np.zeros(shape, dtype=np.float64)
        self.global_transition = np.zeros(shape[1:], dtype=np.float64)
        self.emission = np.zeros(shape, dtype=np.float64)
        self.global_emission = np.zeros(shape[1:], dtype=np.float64)
        self.weekly_coarse = np.zeros((52, vocabulary_size), dtype=np.float64)
        self.weekly_fine = np.zeros((52, vocabulary_size), dtype=np.float64)
        for bird in training.partition_by(BIRD_COLUMN, maintain_order=True):
            bird = bird.sort(TIME_COLUMN)
            for row in bird.iter_rows(named=True):
                week = (row[TIME_COLUMN].isocalendar().week - 1) % 52
                coarse = int(row[COARSE_COLUMN])
                fine = int(row[FINE_COLUMN])
                self.emission[week, coarse, fine] += 1.0
                self.global_emission[coarse, fine] += 1.0
                self.weekly_coarse[week, coarse] += 1.0
                self.weekly_fine[week, fine] += 1.0
            rows = bird.select(TIME_COLUMN, COARSE_COLUMN).to_dicts()
            for source, target in zip(rows, rows[1:], strict=False):
                if _week_gap(source[TIME_COLUMN], target[TIME_COLUMN]) != 1:
                    continue
                week = (target[TIME_COLUMN].isocalendar().week - 1) % 52
                source_id = int(source[COARSE_COLUMN])
                target_id = int(target[COARSE_COLUMN])
                self.transition[week, source_id, target_id] += 1.0
                self.global_transition[source_id, target_id] += 1.0

    @staticmethod
    def _normalized(values: np.ndarray) -> np.ndarray:
        total = float(values.sum())
        if total <= 0.0:
            return np.full(values.shape, 1.0 / values.size)
        return values / total

    def coarse_probabilities(self, week: int, source: int) -> np.ndarray:
        global_row = self._normalized(self.global_transition[source])
        weekly = self._normalized(self.weekly_coarse[week])
        values = self.transition[week, source] + global_row + weekly
        return self._normalized(values)

    def fine_probabilities(self, week: int, coarse: int) -> np.ndarray:
        global_row = self._normalized(self.global_emission[coarse])
        weekly = self._normalized(self.weekly_fine[week])
        values = self.emission[week, coarse] + global_row + weekly
        return self._normalized(values)


@torch.no_grad()
def _markov_predictions(
    baseline: WeeklyMarkovBaseline,
    tokenizer: KronosSpatialTokenizer,
    episodes: dict[str, tuple[pl.DataFrame, pl.DataFrame]],
    *,
    num_samples: int,
    seed: int,
    device: torch.device,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    tokenizer = tokenizer.to(device).eval()
    for bird_index, (bird_id, (history, targets)) in enumerate(episodes.items()):
        coarse_history = (
            torch.tensor(history[COARSE_COLUMN].to_numpy(), dtype=torch.long)
            .unsqueeze(0)
            .repeat(num_samples, 1)
        )
        fine_history = (
            torch.tensor(history[FINE_COLUMN].to_numpy(), dtype=torch.long)
            .unsqueeze(0)
            .repeat(num_samples, 1)
        )
        generators = [
            np.random.default_rng(seed + bird_index * num_samples + sample_id)
            for sample_id in range(num_samples)
        ]
        species = str(history["individual-taxon-canonical-name"][-1])
        for step, target in enumerate(targets.iter_rows(named=True), start=1):
            week = (target[TIME_COLUMN].isocalendar().week - 1) % 52
            next_coarse: list[int] = []
            next_fine: list[int] = []
            for sample_id, generator in enumerate(generators):
                source = int(coarse_history[sample_id, -1])
                coarse = int(
                    generator.choice(
                        baseline.vocabulary_size,
                        p=baseline.coarse_probabilities(week, source),
                    )
                )
                fine = int(
                    generator.choice(
                        baseline.vocabulary_size,
                        p=baseline.fine_probabilities(week, coarse),
                    )
                )
                next_coarse.append(coarse)
                next_fine.append(fine)
            coarse_tensor = torch.tensor(next_coarse, dtype=torch.long)
            fine_tensor = torch.tensor(next_fine, dtype=torch.long)
            coarse_history = torch.cat((coarse_history, coarse_tensor[:, None]), dim=1)
            fine_history = torch.cat((fine_history, fine_tensor[:, None]), dim=1)
            window = min(coarse_history.shape[1], tokenizer.config.max_sequence_length)
            decoded = tokenizer.decode_ids(
                coarse_history[:, -window:].to(device),
                fine_history[:, -window:].to(device),
            )
            latitude, longitude = unit_sphere_to_latlon(decoded[:, -1, :3])
            for sample_id in range(num_samples):
                rows.append(
                    {
                        "bird_id": bird_id,
                        "species": species,
                        "sample_id": sample_id,
                        "sample_seed": seed + bird_index * num_samples + sample_id,
                        "step": step,
                        "timestamp": target[TIME_COLUMN],
                        "spatial_coarse_id": next_coarse[sample_id],
                        "spatial_fine_id": next_fine[sample_id],
                        "latitude": float(latitude[sample_id].cpu()),
                        "longitude": float(longitude[sample_id].cpu()),
                        "is_observed": False,
                    }
                )
    return pl.DataFrame(rows)


class OfficialBirdFlowSampler:
    """Sampler over the original BirdFlow active grid and weekly joint marginals."""

    def __init__(self, archive_path: Path) -> None:
        with np.load(archive_path, allow_pickle=False) as data:
            self.latitude = np.asarray(data["latitude"], dtype=np.float64)
            self.longitude = np.asarray(data["longitude"], dtype=np.float64)
            self.dynamic_mask = np.asarray(data["dynamic_mask"], dtype=bool)
            self.abundance = np.asarray(data["abundance"], dtype=np.float64)
            self.transitions = [
                np.asarray(data[f"transition_{week:02d}"], dtype=np.float64)
                for week in range(1, 53)
            ]

    def nearest_active(self, latitude: float, longitude: float, week: int) -> int:
        active = np.flatnonzero(self.dynamic_mask[:, week])
        distance = great_circle_distance_km(
            self.latitude[active],
            self.longitude[active],
            latitude,
            longitude,
        )
        return int(active[int(np.argmin(distance))])

    def advance(
        self,
        cell: int,
        source_time: datetime,
        target_time: datetime,
        generator: np.random.Generator,
    ) -> int:
        gap = _week_gap(source_time, target_time)
        if gap <= 0:
            raise ValueError("BirdFlow target must be in a later ISO week")
        cursor = _week_start(source_time)
        for _ in range(gap):
            source_week = (cursor.isocalendar().week - 1) % 52
            target_week = (source_week + 1) % 52
            source_active = np.flatnonzero(self.dynamic_mask[:, source_week])
            target_active = np.flatnonzero(self.dynamic_mask[:, target_week])
            source_lookup = {value: index for index, value in enumerate(source_active)}
            if cell not in source_lookup:
                cell = self.nearest_active(
                    self.latitude[cell], self.longitude[cell], source_week
                )
            transition = self.transitions[source_week][source_lookup[cell]]
            mass = np.clip(transition, 0.0, None)
            if float(mass.sum()) <= 0.0:
                mass = np.clip(self.abundance[target_active, target_week], 0.0, None)
            mass = mass / mass.sum()
            cell = int(target_active[int(generator.choice(len(target_active), p=mass))])
            cursor += timedelta(days=7)
        return cell


def _birdflow_predictions(
    sampler: OfficialBirdFlowSampler,
    episodes: dict[str, tuple[pl.DataFrame, pl.DataFrame]],
    *,
    num_samples: int,
    seed: int,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for bird_index, (bird_id, (history, targets)) in enumerate(episodes.items()):
        anchor = history.row(-1, named=True)
        species = str(anchor["individual-taxon-canonical-name"])
        anchor_week = (anchor[TIME_COLUMN].isocalendar().week - 1) % 52
        for sample_id in range(num_samples):
            sample_seed = seed + bird_index * num_samples + sample_id
            generator = np.random.default_rng(sample_seed)
            cell = sampler.nearest_active(
                anchor[LATITUDE_COLUMN], anchor[LONGITUDE_COLUMN], anchor_week
            )
            previous_time = anchor[TIME_COLUMN]
            for step, target in enumerate(targets.iter_rows(named=True), start=1):
                cell = sampler.advance(
                    cell, previous_time, target[TIME_COLUMN], generator
                )
                rows.append(
                    {
                        "bird_id": bird_id,
                        "species": species,
                        "sample_id": sample_id,
                        "sample_seed": sample_seed,
                        "step": step,
                        "timestamp": target[TIME_COLUMN],
                        "latitude": float(sampler.latitude[cell]),
                        "longitude": float(sampler.longitude[cell]),
                        "birdflow_grid_cell": cell,
                        "is_observed": False,
                    }
                )
                previous_time = target[TIME_COLUMN]
    return pl.DataFrame(rows)


def _birdflow_inputs(
    prior: BirdFlowPrior,
    species: str,
    coarse_ids: torch.Tensor,
    timestamps: list[datetime],
    next_timestamp: datetime,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    source_weeks = torch.tensor(
        [value.isocalendar().week for value in timestamps], dtype=torch.long
    )
    target_weeks = torch.tensor(
        [
            *(value.isocalendar().week for value in timestamps[1:]),
            next_timestamp.isocalendar().week,
        ],
        dtype=torch.long,
    )
    context = prior.sequence_context(
        species, source_weeks, target_weeks, coarse_ids.cpu()
    )
    return context.continuous.unsqueeze(0).to(device), context.coarse_prior.unsqueeze(
        0
    ).to(device)


@torch.no_grad()
def _teacher_forced_scores(
    models: dict[str, HierarchicalTrajectoryPredictor],
    prior: BirdFlowPrior,
    episodes: dict[str, tuple[pl.DataFrame, pl.DataFrame]],
    model_metrics: dict[str, dict[str, Any]],
    *,
    device: torch.device,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for model_name, model in models.items():
        model = model.to(device).eval()
        context_columns = model_metrics[model_name].get("context_columns", [])
        context_mean = torch.tensor(
            model_metrics[model_name].get("context_mean", []), dtype=torch.float32
        )
        context_scale = torch.tensor(
            model_metrics[model_name].get("context_scale", []), dtype=torch.float32
        ).clamp_min(1e-6)
        for bird_id, (history, targets) in episodes.items():
            coarse = torch.tensor(history[COARSE_COLUMN].to_numpy(), dtype=torch.long)
            fine = torch.tensor(history[FINE_COLUMN].to_numpy(), dtype=torch.long)
            timestamps = list(history[TIME_COLUMN].to_list())
            species = str(history["birdflow_species"][-1])
            context_history = None
            if context_columns:
                context_history = torch.tensor(
                    history.select(context_columns).to_numpy(), dtype=torch.float32
                )
                context_history = torch.nan_to_num(
                    (context_history - context_mean) / context_scale
                )
            for step, target in enumerate(targets.iter_rows(named=True), start=1):
                window = min(coarse.numel(), model.config.max_sequence_length)
                coarse_input = coarse[-window:].unsqueeze(0).to(device)
                fine_input = fine[-window:].unsqueeze(0).to(device)
                birdflow_context = None
                birdflow_prior = None
                if model.config.use_birdflow_context:
                    birdflow_context, birdflow_prior = _birdflow_inputs(
                        prior,
                        species,
                        coarse[-window:],
                        timestamps[-window:],
                        target[TIME_COLUMN],
                        device,
                    )
                padding = torch.zeros_like(coarse_input, dtype=torch.bool)
                hidden = model._encode_history(
                    coarse_input,
                    fine_input,
                    padding_mask=padding,
                    context=(
                        None
                        if context_history is None
                        else context_history[-window:].unsqueeze(0).to(device)
                    ),
                    birdflow_context=birdflow_context,
                )
                coarse_logits = model.calibrated_coarse_logits(
                    model._coarse_logits(hidden, birdflow_prior)[0, -1]
                )
                target_coarse = torch.tensor(
                    [int(target[COARSE_COLUMN])], device=device
                )
                fine_logits = model.calibrated_fine_logits(
                    model._fine_logits(hidden[0, -1:].contiguous(), target_coarse)[0]
                )
                coarse_nll = -F.log_softmax(coarse_logits, dim=-1)[target_coarse[0]]
                target_fine = int(target[FINE_COLUMN])
                fine_nll = -F.log_softmax(fine_logits, dim=-1)[target_fine]
                rows.append(
                    {
                        "model": model_name,
                        "bird_id": bird_id,
                        "step": step,
                        "timestamp": target[TIME_COLUMN],
                        "coarse_nll": float(coarse_nll.cpu()),
                        "fine_nll": float(fine_nll.cpu()),
                        "joint_nll": float((coarse_nll + fine_nll).cpu()),
                    }
                )
                coarse = torch.cat((coarse, torch.tensor([int(target[COARSE_COLUMN])])))
                fine = torch.cat((fine, torch.tensor([target_fine])))
                timestamps.append(target[TIME_COLUMN])
                if context_history is not None:
                    next_context = torch.tensor(
                        [float(target[name]) for name in context_columns]
                    )
                    next_context = torch.nan_to_num(
                        (next_context - context_mean) / context_scale
                    )
                    context_history = torch.cat(
                        (context_history, next_context.unsqueeze(0)), dim=0
                    )
    return pl.DataFrame(rows)


def _model_predictions(
    model_name: str,
    model: HierarchicalTrajectoryPredictor,
    tokenizer: KronosSpatialTokenizer,
    prior: BirdFlowPrior,
    episodes: dict[str, tuple[pl.DataFrame, pl.DataFrame]],
    model_metrics: dict[str, Any],
    environment_climatology: WeeklyEnvironmentalClimatology | None,
    *,
    num_samples: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for bird_index, (bird_id, (history, targets)) in enumerate(episodes.items()):
        timestamps = list(history[TIME_COLUMN].to_list())
        target_timestamps = list(targets[TIME_COLUMN].to_list())
        use_prior = prior if model.config.use_birdflow_context else None
        context_columns = model_metrics.get("context_columns", [])
        context_mean = torch.tensor(
            model_metrics.get("context_mean", []), dtype=torch.float32
        )
        context_scale = torch.tensor(
            model_metrics.get("context_scale", []), dtype=torch.float32
        ).clamp_min(1e-6)
        normalized_history_context = None
        if context_columns:
            if environment_climatology is None:
                raise ValueError(
                    f"{model_name} requires context but no environment was supplied"
                )
            if tuple(context_columns) != environment_climatology.feature_names:
                raise ValueError("model/environment feature order differs")
            normalized_history_context = torch.tensor(
                history.select(context_columns).to_numpy(), dtype=torch.float32
            )
            normalized_history_context = torch.nan_to_num(
                (normalized_history_context - context_mean) / context_scale
            )
        rollout = rollout_trajectories(
            model,
            tokenizer,
            torch.tensor(history[COARSE_COLUMN].to_numpy(), dtype=torch.long),
            torch.tensor(history[FINE_COLUMN].to_numpy(), dtype=torch.long),
            timestamps,
            species=(str(history["birdflow_species"][-1]) if use_prior else None),
            birdflow_prior=use_prior,
            normalized_history_context=normalized_history_context,
            environment_climatology=(
                environment_climatology if context_columns else None
            ),
            context_mean=(context_mean if context_columns else None),
            context_scale=(context_scale if context_columns else None),
            forecast_timestamps=target_timestamps,
            config=TrajectoryRolloutConfig(
                steps=len(target_timestamps),
                num_samples=num_samples,
                seed=seed + bird_index * num_samples,
                batch_size=batch_size,
            ),
            device=device,
        )
        species = str(history["individual-taxon-canonical-name"][-1])
        for sample_id, sample_seed in enumerate(rollout.sample_seeds):
            for step_index, timestamp in enumerate(rollout.timestamps):
                rows.append(
                    {
                        "bird_id": bird_id,
                        "species": species,
                        "model": model_name,
                        "sample_id": sample_id,
                        "sample_seed": sample_seed,
                        "step": step_index + 1,
                        "timestamp": timestamp,
                        "spatial_coarse_id": int(
                            rollout.coarse_ids[sample_id, step_index]
                        ),
                        "spatial_fine_id": int(rollout.fine_ids[sample_id, step_index]),
                        "latitude": float(rollout.latitude[sample_id, step_index]),
                        "longitude": float(rollout.longitude[sample_id, step_index]),
                        "is_observed": False,
                    }
                )
    return pl.DataFrame(rows)


def _write(frame: pl.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)
    return path


def _teacher_summary(scores: pl.DataFrame) -> pl.DataFrame:
    by_bird = scores.group_by("model", "bird_id").agg(
        pl.col("joint_nll").mean().alias("bird_mean_joint_nll"),
        pl.len().alias("targets"),
    )
    return (
        by_bird.group_by("model")
        .agg(
            pl.col("bird_mean_joint_nll").mean().alias("mean_joint_nll"),
            pl.col("bird_mean_joint_nll").std().alias("bird_sd_joint_nll"),
            pl.col("bird_id").n_unique().alias("birds"),
            pl.col("targets").sum().alias("targets"),
        )
        .sort("model")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-path", default="data/derived/amewoo_weekly_kronos_causal.parquet"
    )
    parser.add_argument(
        "--model-root",
        default="results/paper/m3/amewoo_predictor_weekly_causal",
    )
    parser.add_argument(
        "--tokenizer-dir", default="results/paper/m2/amewoo_kronos_tokenizer/best"
    )
    parser.add_argument(
        "--birdflow-prior", default="data/derived/birdflow_weekly_causal_s1_prior.npz"
    )
    parser.add_argument(
        "--birdflow-archive",
        default="data/external/birdflow/models/amewoo_prebreeding_portable.npz",
    )
    parser.add_argument("--output-dir", default="results/paper/m4/weekly_heldout")
    parser.add_argument("--history-weeks", type=int, default=2)
    parser.add_argument("--min-target-weeks", type=int, default=2)
    parser.add_argument("--max-target-weeks", type=int, default=52)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--model-checkpoint-name",
        default="best",
        help="Predictor checkpoint subdirectory, for example best or calibrated.",
    )
    parser.add_argument("--environment-climatology", default=None)
    parser.add_argument(
        "--environment-feature-columns",
        nargs="*",
        default=[
            "env_temperature_c",
            "env_wind_east_ms",
            "env_wind_north_ms",
            "env_log_precipitation_mm_day",
        ],
    )
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()
    if args.history_weeks < 2:
        parser.error("--history-weeks must be at least 2")
    if args.min_target_weeks < 2 or args.max_target_weeks < args.min_target_weeks:
        parser.error("invalid target-week limits")
    if args.num_samples <= 0 or args.batch_size <= 0:
        parser.error("sampling counts must be positive")

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    data_path = Path(args.data_path)
    model_root = Path(args.model_root)
    tokenizer_dir = Path(args.tokenizer_dir)
    prior_path = Path(args.birdflow_prior)
    archive_path = Path(args.birdflow_archive)
    output_dir = Path(args.output_dir)
    prediction_dir = output_dir / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_paths = {
        name: model_root / name / "training_metrics.json"
        for name in ("stage_1", "stage_2", "stage_3")
    }
    metrics = {name: _load_metrics(path) for name, path in metrics_paths.items()}
    evaluation_key = (
        "test_bird_ids"
        if metrics["stage_1"].get("test_bird_ids")
        else "validation_bird_ids"
    )
    evaluation_ids = [str(value) for value in metrics["stage_1"][evaluation_key]]
    training_ids = [str(value) for value in metrics["stage_1"]["training_bird_ids"]]
    for name in ("stage_2", "stage_3"):
        if metrics[name].get(evaluation_key) != evaluation_ids:
            raise RuntimeError(f"{name} evaluation birds differ from stage_1")
    if set(training_ids).intersection(evaluation_ids):
        raise RuntimeError("training and evaluation birds overlap")

    frame = pl.read_parquet(data_path).sort([BIRD_COLUMN, TIME_COLUMN])
    episodes, observations, episode_table = _prepare_episodes(
        frame,
        evaluation_ids,
        history_weeks=args.history_weeks,
        min_target_weeks=args.min_target_weeks,
        max_target_weeks=args.max_target_weeks,
    )
    observation_path = _write(observations, output_dir / "observations.parquet")
    episode_path = _write(episode_table, output_dir / "episodes.parquet")

    tokenizer = KronosSpatialTokenizer.from_pretrained(
        tokenizer_dir, map_location=device
    )
    prior = BirdFlowPrior.from_npz(prior_path)
    environment_climatology = None
    if args.environment_climatology is not None:
        environment_climatology = WeeklyEnvironmentalClimatology.from_parquet(
            args.environment_climatology,
            feature_names=args.environment_feature_columns,
        )
    models = {
        name: HierarchicalTrajectoryPredictor.from_pretrained(
            model_root / name / args.model_checkpoint_name,
            map_location=device,
        )
        for name in ("stage_1", "stage_2", "stage_3")
    }

    predictions: dict[str, pl.DataFrame] = {}
    predictions["constant_velocity"] = _constant_velocity_predictions(
        episodes, num_samples=args.num_samples, seed=args.seed
    )
    training = frame.filter(pl.col(BIRD_COLUMN).cast(pl.String).is_in(training_ids))
    markov = WeeklyMarkovBaseline(training)
    predictions["markov"] = _markov_predictions(
        markov,
        tokenizer,
        episodes,
        num_samples=args.num_samples,
        seed=args.seed,
        device=device,
    )
    predictions["birdflow"] = _birdflow_predictions(
        OfficialBirdFlowSampler(archive_path),
        episodes,
        num_samples=args.num_samples,
        seed=args.seed,
    )
    for model_name, model in models.items():
        predictions[model_name] = _model_predictions(
            model_name,
            model,
            tokenizer,
            prior,
            episodes,
            metrics[model_name],
            environment_climatology,
            num_samples=args.num_samples,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
        )
    target_keys = assert_fair_prediction_targets(predictions)
    prediction_paths = {
        name: _write(frame, prediction_dir / f"{name}.parquet")
        for name, frame in predictions.items()
    }

    teacher_scores = _teacher_forced_scores(
        models,
        prior,
        episodes,
        metrics,
        device=device,
    )
    teacher_path = _write(teacher_scores, output_dir / "teacher_forced_scores.parquet")
    teacher_summary = _teacher_summary(teacher_scores)
    teacher_summary.write_csv(output_dir / "teacher_forced_summary.csv")

    evaluation_dir = output_dir / "evaluation"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "evaluate_ecological_trajectories.py"),
        "--observations",
        str(observation_path),
        "--output-dir",
        str(evaluation_dir),
        "--bootstrap-replicates",
        "1000",
        "--bootstrap-seed",
        str(args.seed),
    ]
    for name, path in prediction_paths.items():
        command.extend(("--prediction", f"{name}={path}"))
    if not args.skip_evaluation:
        subprocess.run(command, cwd=PROJECT_ROOT, check=True)

    input_paths = [
        data_path,
        prior_path,
        archive_path,
        *metrics_paths.values(),
        *(
            model_root
            / name
            / args.model_checkpoint_name
            / "trajectory_predictor_config.json"
            for name in models
        ),
        *(
            model_root / name / args.model_checkpoint_name / "trajectory_predictor.pt"
            for name in models
        ),
        tokenizer_dir / "spatial_tokenizer_config.json",
        tokenizer_dir / "spatial_tokenizer.pt",
    ]
    if args.environment_climatology is not None:
        input_paths.append(Path(args.environment_climatology))
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "evaluation_design": {
            "split_unit": "bird",
            "evaluation_partition": (
                "external_test" if evaluation_key == "test_bird_ids" else "validation"
            ),
            "evaluation_birds_frozen": evaluation_ids,
            "model_checkpoint_name": args.model_checkpoint_name,
            "included_birds": list(episodes),
            "weekly_observation_rule": (
                "one real observation nearest ISO-week midpoint; no interpolation"
            ),
            "history_weeks": args.history_weeks,
            "min_target_weeks": args.min_target_weeks,
            "max_target_weeks": args.max_target_weeks,
            "num_samples": args.num_samples,
            "target_keys": len(target_keys),
            "models": list(predictions),
        },
        "leakage_rule": (
            "Model weights and feature normalization use training bird IDs only; "
            "checkpoint selection and temperature scaling may use the disjoint "
            "internal calibration birds. External-test targets are read only for "
            "scoring and teacher-forced prefixes after their own step."
        ),
        "inputs": [_record(path) for path in input_paths],
        "artifacts": [
            _record(observation_path),
            _record(episode_path),
            *[_record(path) for path in prediction_paths.values()],
            _record(teacher_path),
            _record(output_dir / "teacher_forced_summary.csv"),
        ],
        "evaluation_command": command,
    }
    manifest_path = output_dir / "generation_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"M4 generated {len(episodes)} birds, {len(target_keys)} targets, "
        f"{args.num_samples} samples/model in {output_dir}"
    )
    print(teacher_summary)


if __name__ == "__main__":
    main()
