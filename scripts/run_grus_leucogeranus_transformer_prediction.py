#!/usr/bin/env python3
"""Run zero-shot frozen transfer-Transformer inference on Siberian Crane tracks."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl
import torch
from torch import Tensor
from torch.nn import functional as F

from src.models.birdflow import BirdFlowPrior
from src.models.kronos_spatial import (
    EARTH_RADIUS_KM,
    KronosSpatialTokenizer,
)
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor

SPECIES = "Grus leucogeranus"
BIRD_COLUMN = "individual-local-identifier"
LATITUDE_COLUMN = "location-lat"
LONGITUDE_COLUMN = "location-long"
TIMESTAMP_COLUMN = "datetime"
S1_COLUMN = "spatial_coarse_id"
S2_COLUMN = "spatial_fine_id"


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _file_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return device


def _parse_tracking(path: Path) -> pl.DataFrame:
    frame = pl.read_csv(path).with_row_index("__source_row")
    required = {
        BIRD_COLUMN,
        LATITUDE_COLUMN,
        LONGITUDE_COLUMN,
        TIMESTAMP_COLUMN,
        "individual-taxon-canonical-name",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"tracking input is missing columns: {sorted(missing)}")
    frame = (
        frame.filter(pl.col("individual-taxon-canonical-name") == SPECIES)
        .with_columns(
            pl.col(TIMESTAMP_COLUMN)
            .str.to_datetime(strict=False)
            .alias("__timestamp")
        )
        .with_columns(
            pl.col("__timestamp").dt.iso_year().alias("__iso_year"),
            pl.col("__timestamp").dt.week().alias("__iso_week"),
        )
        .drop_nulls(
            [
                BIRD_COLUMN,
                LATITUDE_COLUMN,
                LONGITUDE_COLUMN,
                "__timestamp",
                "__iso_year",
                "__iso_week",
            ]
        )
        .filter(
            pl.col(LATITUDE_COLUMN).is_between(-90.0, 90.0)
            & pl.col(LONGITUDE_COLUMN).is_between(-180.0, 180.0)
            & (pl.col("__iso_week") <= 52)
        )
    )
    if frame.is_empty():
        raise ValueError("tracking input has no eligible rows")
    return frame


def _regularize_weekly(frame: pl.DataFrame) -> pl.DataFrame:
    selected: dict[tuple[str, int, int], tuple[tuple[Any, ...], dict[str, Any]]] = {}
    for row in frame.iter_rows(named=True):
        bird = str(row[BIRD_COLUMN])
        iso_year = int(row["__iso_year"])
        iso_week = int(row["__iso_week"])
        target = datetime.fromisocalendar(iso_year, iso_week, 4).replace(
            hour=12,
            minute=0,
            second=0,
            microsecond=0,
        )
        timestamp = row["__timestamp"]
        rank = (
            abs((timestamp - target).total_seconds()),
            timestamp,
            int(row["__source_row"]),
        )
        key = (bird, iso_year, iso_week)
        if key not in selected or rank < selected[key][0]:
            selected[key] = (rank, row)

    weekly = pl.DataFrame([value[1] for value in selected.values()]).sort(
        [BIRD_COLUMN, "__timestamp"]
    )
    segment_ids: list[str] = []
    previous_ordinal: dict[str, int] = {}
    segment_index: dict[str, int] = {}
    for row in weekly.iter_rows(named=True):
        bird = str(row[BIRD_COLUMN])
        ordinal = datetime.fromisocalendar(
            int(row["__iso_year"]),
            int(row["__iso_week"]),
            1,
        ).date().toordinal() // 7
        if bird not in previous_ordinal or ordinal != previous_ordinal[bird] + 1:
            segment_index[bird] = segment_index.get(bird, -1) + 1
        previous_ordinal[bird] = ordinal
        segment_ids.append(f"{bird}::segment-{segment_index[bird]}")
    return weekly.with_columns(
        pl.Series("trajectory-segment-id", segment_ids),
        pl.col("__timestamp").alias(TIMESTAMP_COLUMN),
    )


def _encode_tracking(
    weekly: pl.DataFrame,
    tokenizer: KronosSpatialTokenizer,
) -> pl.DataFrame:
    latitude = torch.tensor(
        weekly[LATITUDE_COLUMN].to_numpy(),
        dtype=torch.float32,
    )
    longitude = torch.tensor(
        weekly[LONGITUDE_COLUMN].to_numpy(),
        dtype=torch.float32,
    )
    config = tokenizer.config
    in_domain = (
        torch.isfinite(latitude)
        & torch.isfinite(longitude)
        & (latitude >= float(config.grid_latitude_min))
        & (latitude <= float(config.grid_latitude_max))
        & (longitude >= float(config.grid_longitude_min))
        & (longitude <= float(config.grid_longitude_max))
    )
    if not bool(in_domain.all()):
        raise ValueError(
            f"{int((~in_domain).sum())} weekly tracking points are outside "
            "the frozen tokenizer domain"
        )
    with torch.no_grad():
        coarse, fine = tokenizer.encode_latlon(latitude, longitude)
    return weekly.with_columns(
        pl.Series(S1_COLUMN, coarse.numpy()),
        pl.Series(S2_COLUMN, fine.numpy()),
    )


def _occurrence_only_frame(
    combined_path: Path,
    tracking_birds: set[str],
) -> pl.DataFrame:
    frame = pl.read_csv(combined_path)
    required = {
        BIRD_COLUMN,
        LATITUDE_COLUMN,
        LONGITUDE_COLUMN,
        TIMESTAMP_COLUMN,
        "source_file",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"combined input is missing columns: {sorted(missing)}")
    occurrence = (
        frame.filter(pl.col("source_file").is_null())
        .with_columns(
            pl.col(TIMESTAMP_COLUMN)
            .str.to_datetime(strict=False)
            .alias("__timestamp")
        )
        .with_columns(pl.col("__timestamp").dt.week().alias("__iso_week"))
        .drop_nulls(
            [
                BIRD_COLUMN,
                LATITUDE_COLUMN,
                LONGITUDE_COLUMN,
                "__timestamp",
                "__iso_week",
            ]
        )
        .filter(
            pl.col(LATITUDE_COLUMN).is_between(-90.0, 90.0)
            & pl.col(LONGITUDE_COLUMN).is_between(-180.0, 180.0)
            & (pl.col("__iso_week") <= 52)
        )
    )
    overlap = tracking_birds.intersection(
        str(value) for value in occurrence[BIRD_COLUMN].unique().to_list()
    )
    if overlap:
        raise ValueError(
            f"occurrence prior contains evaluation bird identifiers: {sorted(overlap)}"
        )
    if occurrence.is_empty():
        raise ValueError("occurrence-only prior input is empty")
    return occurrence


def _build_occurrence_prior(
    occurrence: pl.DataFrame,
    tokenizer: KronosSpatialTokenizer,
    *,
    uniform_mixture: float,
    output_path: Path,
) -> tuple[BirdFlowPrior, dict[str, Any]]:
    latitude = torch.tensor(
        occurrence[LATITUDE_COLUMN].to_numpy(),
        dtype=torch.float32,
    )
    longitude = torch.tensor(
        occurrence[LONGITUDE_COLUMN].to_numpy(),
        dtype=torch.float32,
    )
    config = tokenizer.config
    in_domain = (
        torch.isfinite(latitude)
        & torch.isfinite(longitude)
        & (latitude >= float(config.grid_latitude_min))
        & (latitude <= float(config.grid_latitude_max))
        & (longitude >= float(config.grid_longitude_min))
        & (longitude <= float(config.grid_longitude_max))
    )
    if not bool(in_domain.any()):
        raise ValueError("no occurrence-only rows fall inside the tokenizer domain")
    with torch.no_grad():
        coarse, _ = tokenizer.encode_latlon(
            latitude[in_domain],
            longitude[in_domain],
        )
    weeks = torch.tensor(
        occurrence["__iso_week"].to_numpy(),
        dtype=torch.long,
    )[in_domain]
    vocabulary_size = int(tokenizer.config.subtoken_vocabulary_size)
    counts = torch.zeros(52, vocabulary_size, dtype=torch.float64)
    for week, coarse_id in zip(weeks.tolist(), coarse.tolist(), strict=True):
        counts[int(week) - 1, int(coarse_id)] += 1.0
    global_counts = counts.sum(dim=0)
    if float(global_counts.sum()) <= 0.0:
        raise ValueError("occurrence-only S1 counts are empty")
    empty_weeks: list[int] = []
    abundance = torch.empty_like(counts)
    for index in range(52):
        row = counts[index]
        if float(row.sum()) <= 0.0:
            row = global_counts
            empty_weeks.append(index + 1)
        probability = row / row.sum()
        probability = (
            (1.0 - uniform_mixture) * probability
            + uniform_mixture / vocabulary_size
        )
        abundance[index] = probability / probability.sum()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        species=np.asarray([SPECIES]),
        abundance=abundance.float().numpy()[None, ...],
    )
    prior = BirdFlowPrior.from_npz(output_path, strict=True)
    audit = {
        "raw_occurrence_rows": occurrence.height,
        "in_domain_occurrence_rows": int(in_domain.sum()),
        "out_of_domain_occurrence_rows": int((~in_domain).sum()),
        "occurrence_individuals": occurrence[BIRD_COLUMN].n_unique(),
        "empty_weeks_using_global_fallback": empty_weeks,
        "evaluation_bird_identifier_overlap": 0,
        "transitions_in_prior": False,
    }
    return prior, audit


def _haversine_km(
    latitude_a: float,
    longitude_a: float,
    latitude_b: float,
    longitude_b: float,
) -> float:
    lat_a = math.radians(latitude_a)
    lon_a = math.radians(longitude_a)
    lat_b = math.radians(latitude_b)
    lon_b = math.radians(longitude_b)
    delta_lat = lat_b - lat_a
    delta_lon = lon_b - lon_a
    value = (
        math.sin(delta_lat / 2.0) ** 2
        + math.cos(lat_a)
        * math.cos(lat_b)
        * math.sin(delta_lon / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, max(0.0, value))))


def _project_motion(
    previous_latitude: float | None,
    previous_longitude: float | None,
    current_latitude: float,
    current_longitude: float,
    *,
    multiplier: float,
) -> tuple[float, float]:
    if previous_latitude is None or previous_longitude is None:
        return current_latitude, current_longitude
    lat1 = math.radians(previous_latitude)
    lon1 = math.radians(previous_longitude)
    lat2 = math.radians(current_latitude)
    lon2 = math.radians(current_longitude)
    delta_lon = lon2 - lon1
    y = math.sin(delta_lon) * math.cos(lat2)
    x = (
        math.cos(lat1) * math.sin(lat2)
        - math.sin(lat1) * math.cos(lat2) * math.cos(delta_lon)
    )
    bearing = math.atan2(y, x)
    haversine = (
        math.sin((lat2 - lat1) / 2.0) ** 2
        + math.cos(lat1) * math.cos(lat2) * math.sin(delta_lon / 2.0) ** 2
    )
    angular_distance = (
        2.0 * math.asin(math.sqrt(min(1.0, max(0.0, haversine)))) * multiplier
    )
    projected_latitude = math.asin(
        min(
            1.0,
            max(
                -1.0,
                math.sin(lat2) * math.cos(angular_distance)
                + math.cos(lat2)
                * math.sin(angular_distance)
                * math.cos(bearing),
            ),
        )
    )
    projected_longitude = lon2 + math.atan2(
        math.sin(bearing) * math.sin(angular_distance) * math.cos(lat2),
        math.cos(angular_distance)
        - math.sin(lat2) * math.sin(projected_latitude),
    )
    projected_longitude = (projected_longitude + math.pi) % (2.0 * math.pi) - math.pi
    return math.degrees(projected_latitude), math.degrees(projected_longitude)


def _encode_projected_s1(
    tokenizer: KronosSpatialTokenizer,
    latitude: float,
    longitude: float,
    fallback_s1: int,
) -> tuple[int, bool]:
    config = tokenizer.config
    valid = (
        math.isfinite(latitude)
        and math.isfinite(longitude)
        and float(config.grid_latitude_min)
        <= latitude
        <= float(config.grid_latitude_max)
        and float(config.grid_longitude_min)
        <= longitude
        <= float(config.grid_longitude_max)
    )
    if not valid:
        return fallback_s1, False
    with torch.no_grad():
        coarse, _ = tokenizer.encode_latlon(
            torch.tensor([latitude], dtype=torch.float32),
            torch.tensor([longitude], dtype=torch.float32),
        )
    return int(coarse.item()), True


def _s1_center(
    tokenizer: KronosSpatialTokenizer,
    coarse_id: int,
) -> tuple[float, float]:
    config = tokenizer.config
    coarse_bins = int(config.grid_coarse_bins_per_axis)
    fine_bins = int(config.grid_fine_bins_per_axis)
    total_bins = coarse_bins * fine_bins
    coarse_latitude = coarse_id // coarse_bins
    coarse_longitude = coarse_id % coarse_bins
    latitude_bin = coarse_latitude * fine_bins + fine_bins / 2.0
    longitude_bin = coarse_longitude * fine_bins + fine_bins / 2.0
    latitude_min = math.sin(math.radians(float(config.grid_latitude_min)))
    latitude_max = math.sin(math.radians(float(config.grid_latitude_max)))
    latitude_coordinate = latitude_min + (latitude_bin / total_bins) * (
        latitude_max - latitude_min
    )
    longitude = float(config.grid_longitude_min) + (
        longitude_bin / total_bins
    ) * (float(config.grid_longitude_max) - float(config.grid_longitude_min))
    return math.degrees(math.asin(min(1.0, max(-1.0, latitude_coordinate)))), longitude


def _decode(
    tokenizer: KronosSpatialTokenizer,
    coarse_id: int,
    fine_id: int,
) -> tuple[float, float]:
    with torch.no_grad():
        latitude, longitude = tokenizer.decode_latlon(
            torch.tensor([coarse_id], dtype=torch.long),
            torch.tensor([fine_id], dtype=torch.long),
        )
    return float(latitude.item()), float(longitude.item())


def _load_models(
    protocol: Mapping[str, Any],
    device: torch.device,
) -> tuple[list[tuple[int, HierarchicalTrajectoryPredictor]], list[dict[str, Any]]]:
    models: list[tuple[int, HierarchicalTrajectoryPredictor]] = []
    records: list[dict[str, Any]] = []
    template = str(protocol["models"]["checkpoint_template"])
    for raw_seed in protocol["models"]["seeds"]:
        seed = int(raw_seed)
        checkpoint = PROJECT_ROOT / template.format(seed=seed)
        model = HierarchicalTrajectoryPredictor.from_pretrained(
            checkpoint,
            map_location=device,
        )
        if (
            not model.config.use_birdflow_context
            or model.config.birdflow_context_dim != 4
        ):
            raise ValueError(
                f"seed {seed} checkpoint lacks the required BirdFlow context"
            )
        model = model.to(device).eval()
        models.append((seed, model))
        records.extend(
            [
                _file_record(checkpoint / model.config_name),
                _file_record(checkpoint / model.weights_name),
            ]
        )
    return models, records


@torch.inference_mode()
def _ensemble_hidden(
    models: Sequence[tuple[int, HierarchicalTrajectoryPredictor]],
    coarse_history: Tensor,
    fine_history: Tensor,
    birdflow_context: Tensor,
    target_prior: Tensor,
    device: torch.device,
) -> tuple[list[tuple[HierarchicalTrajectoryPredictor, Tensor]], Tensor]:
    coarse_batch = coarse_history[None, :].to(device)
    fine_batch = fine_history[None, :].to(device)
    birdflow_batch = birdflow_context[None, :, :].to(device)
    padding_mask = torch.zeros_like(coarse_batch, dtype=torch.bool)
    states: list[tuple[HierarchicalTrajectoryPredictor, Tensor]] = []
    coarse_probabilities: list[Tensor] = []
    for _, model in models:
        hidden = model._encode_history(
            coarse_batch,
            fine_batch,
            padding_mask=padding_mask,
            context=None,
            birdflow_context=birdflow_batch,
        )[0, -1]
        states.append((model, hidden))
        logits = model._coarse_logits(
            hidden[None, :],
            target_prior[None, :].to(device),
        )[0]
        coarse_probabilities.append(F.softmax(logits.float(), dim=-1))
    return states, torch.stack(coarse_probabilities).mean(dim=0)


@torch.inference_mode()
def _ensemble_fine(
    states: Sequence[tuple[HierarchicalTrajectoryPredictor, Tensor]],
    candidate_s1: Sequence[int],
    device: torch.device,
) -> Tensor:
    coarse = torch.tensor(candidate_s1, dtype=torch.long, device=device)
    seed_probabilities: list[Tensor] = []
    for model, hidden in states:
        expanded = hidden[None, :].expand(coarse.shape[0], -1)
        logits = model._fine_logits(expanded, coarse)
        seed_probabilities.append(F.softmax(logits.float(), dim=-1))
    return torch.stack(seed_probabilities).mean(dim=0)


def _candidate_ids(
    target_prior: Tensor,
    current_s1: int,
    motion_s1: int,
    *,
    top_k: int,
) -> list[int]:
    ordered = [
        current_s1,
        *[int(value) for value in target_prior.topk(top_k).indices.tolist()],
        motion_s1,
    ]
    return list(dict.fromkeys(ordered))


def _metric_summary(rows: pl.DataFrame, prefix: str) -> dict[str, Any]:
    error_column = f"{prefix}_error_km"
    s1_column = f"{prefix}_s1"
    s2_column = f"{prefix}_s2"
    per_bird: list[dict[str, Any]] = []
    for bird_frame in rows.partition_by(BIRD_COLUMN, maintain_order=True):
        error = bird_frame[error_column].to_numpy()
        s1_correct = (
            bird_frame[s1_column].to_numpy()
            == bird_frame["target_s1"].to_numpy()
        )
        joint_correct = s1_correct & (
            bird_frame[s2_column].to_numpy()
            == bird_frame["target_s2"].to_numpy()
        )
        per_bird.append(
            {
                "bird": str(bird_frame[BIRD_COLUMN][0]),
                "transitions": bird_frame.height,
                "mean_error_km": float(np.mean(error)),
                "median_error_km": float(np.median(error)),
                "s1_top1": float(np.mean(s1_correct)),
                "joint_top1": float(np.mean(joint_correct)),
                "radius_100km": float(np.mean(error <= 100.0)),
                "radius_250km": float(np.mean(error <= 250.0)),
                "radius_500km": float(np.mean(error <= 500.0)),
            }
        )
    return {
        "pooled": {
            "transitions": rows.height,
            "mean_error_km": float(rows[error_column].mean()),
            "median_error_km": float(rows[error_column].median()),
            "s1_top1": float((rows[s1_column] == rows["target_s1"]).mean()),
            "joint_top1": float(
                (
                    (rows[s1_column] == rows["target_s1"])
                    & (rows[s2_column] == rows["target_s2"])
                ).mean()
            ),
            "radius_100km": float((rows[error_column] <= 100.0).mean()),
            "radius_250km": float((rows[error_column] <= 250.0).mean()),
            "radius_500km": float((rows[error_column] <= 500.0).mean()),
        },
        "equal_bird": {
            name: float(np.mean([float(row[name]) for row in per_bird]))
            for name in (
                "mean_error_km",
                "median_error_km",
                "s1_top1",
                "joint_top1",
                "radius_100km",
                "radius_250km",
                "radius_500km",
            )
        },
        "per_bird": per_bird,
    }


@torch.inference_mode()
def _score_transitions(
    weekly: pl.DataFrame,
    *,
    models: Sequence[tuple[int, HierarchicalTrajectoryPredictor]],
    prior: BirdFlowPrior,
    tokenizer: KronosSpatialTokenizer,
    protocol: Mapping[str, Any],
    device: torch.device,
) -> list[dict[str, Any]]:
    decoder = protocol["candidate_decoder"]
    rows: list[dict[str, Any]] = []
    maximum_history = int(protocol["weekly_sampling"]["maximum_history"])
    for segment in weekly.partition_by("trajectory-segment-id", maintain_order=True):
        segment = segment.sort(TIMESTAMP_COLUMN)
        if segment.height < 2:
            continue
        records = segment.to_dicts()
        for target_index in range(1, len(records)):
            history_start = max(0, target_index - maximum_history)
            history = records[history_start:target_index]
            next_records = records[history_start + 1 : target_index + 1]
            current = records[target_index - 1]
            target = records[target_index]
            coarse_history = torch.tensor(
                [int(row[S1_COLUMN]) for row in history],
                dtype=torch.long,
            )
            fine_history = torch.tensor(
                [int(row[S2_COLUMN]) for row in history],
                dtype=torch.long,
            )
            source_weeks = torch.tensor(
                [int(row["__iso_week"]) for row in history],
                dtype=torch.long,
            )
            target_weeks = torch.tensor(
                [int(row["__iso_week"]) for row in next_records],
                dtype=torch.long,
            )
            birdflow = prior.sequence_context(
                SPECIES,
                source_weeks,
                target_weeks,
                coarse_history,
            )
            target_prior = birdflow.coarse_prior[-1].float()
            states, neural_coarse_probability = _ensemble_hidden(
                models,
                coarse_history,
                fine_history,
                birdflow.continuous,
                target_prior,
                device,
            )

            previous = history[-2] if len(history) >= 2 else None
            projected_latitude, projected_longitude = _project_motion(
                None if previous is None else float(previous[LATITUDE_COLUMN]),
                None if previous is None else float(previous[LONGITUDE_COLUMN]),
                float(current[LATITUDE_COLUMN]),
                float(current[LONGITUDE_COLUMN]),
                multiplier=float(decoder["motion_multiplier"]),
            )
            motion_s1, motion_in_domain = _encode_projected_s1(
                tokenizer,
                projected_latitude,
                projected_longitude,
                int(current[S1_COLUMN]),
            )
            candidates = _candidate_ids(
                target_prior,
                int(current[S1_COLUMN]),
                motion_s1,
                top_k=int(decoder["birdflow_top_k"]),
            )
            candidate_fine_probability = _ensemble_fine(
                states,
                candidates,
                device,
            ).cpu()
            candidate_s2 = candidate_fine_probability.argmax(dim=-1)
            candidate_fine_score = candidate_fine_probability.max(dim=-1).values.log()
            candidate_scores: list[float] = []
            for index, candidate_s1 in enumerate(candidates):
                center_latitude, center_longitude = _s1_center(
                    tokenizer,
                    candidate_s1,
                )
                motion_distance = _haversine_km(
                    center_latitude,
                    center_longitude,
                    projected_latitude,
                    projected_longitude,
                )
                motion_score = -0.5 * (
                    motion_distance / float(decoder["motion_scale_km"])
                ) ** 2
                score = (
                    math.log(max(float(target_prior[candidate_s1]), 1e-12))
                    + float(decoder["motion_log_weight"]) * motion_score
                    + float(decoder["stay_log_bonus"])
                    * float(candidate_s1 == int(current[S1_COLUMN]))
                    + float(decoder["fine_log_weight"])
                    * float(candidate_fine_score[index])
                )
                candidate_scores.append(score)
            selected_index = int(np.argmax(candidate_scores))
            routed_s1 = int(candidates[selected_index])
            routed_s2 = int(candidate_s2[selected_index])

            neural_s1 = int(neural_coarse_probability.argmax())
            neural_s2 = int(
                _ensemble_fine(states, [neural_s1], device)[0].argmax().cpu()
            )
            prior_s1 = int(target_prior.argmax())
            prior_s2 = int(
                _ensemble_fine(states, [prior_s1], device)[0].argmax().cpu()
            )
            target_s1 = int(target[S1_COLUMN])
            target_s2 = int(target[S2_COLUMN])
            oracle_probability = _ensemble_fine(
                states,
                [target_s1],
                device,
            )[0].cpu()
            oracle_s2 = int(oracle_probability.argmax())
            oracle_nll = -math.log(max(float(oracle_probability[target_s2]), 1e-12))

            decoded: dict[str, tuple[int, int]] = {
                "candidate": (routed_s1, routed_s2),
                "neural": (neural_s1, neural_s2),
                "prior_transformer": (prior_s1, prior_s2),
                "persistence": (int(current[S1_COLUMN]), int(current[S2_COLUMN])),
                "oracle_s1": (target_s1, oracle_s2),
            }
            output: dict[str, Any] = {
                BIRD_COLUMN: str(target[BIRD_COLUMN]),
                "trajectory_segment_id": str(target["trajectory-segment-id"]),
                "target_datetime": target[TIMESTAMP_COLUMN].isoformat(),
                "iso_year": int(target["__iso_year"]),
                "iso_week": int(target["__iso_week"]),
                "history_length": len(history),
                "current_latitude": float(current[LATITUDE_COLUMN]),
                "current_longitude": float(current[LONGITUDE_COLUMN]),
                "current_s1": int(current[S1_COLUMN]),
                "current_s2": int(current[S2_COLUMN]),
                "target_latitude": float(target[LATITUDE_COLUMN]),
                "target_longitude": float(target[LONGITUDE_COLUMN]),
                "target_s1": target_s1,
                "target_s2": target_s2,
                "candidate_s1_count": len(candidates),
                "candidate_s1_ids": "|".join(str(value) for value in candidates),
                "candidate_s1_recall": int(target_s1 in candidates),
                "motion_projected_latitude": projected_latitude,
                "motion_projected_longitude": projected_longitude,
                "motion_projection_in_domain": int(motion_in_domain),
                "oracle_s1_s2_nll": oracle_nll,
                "oracle_s1_s2_top1": int(oracle_s2 == target_s2),
            }
            for prefix, (predicted_s1, predicted_s2) in decoded.items():
                predicted_latitude, predicted_longitude = _decode(
                    tokenizer,
                    predicted_s1,
                    predicted_s2,
                )
                output[f"{prefix}_s1"] = predicted_s1
                output[f"{prefix}_s2"] = predicted_s2
                output[f"{prefix}_latitude"] = predicted_latitude
                output[f"{prefix}_longitude"] = predicted_longitude
                output[f"{prefix}_error_km"] = _haversine_km(
                    predicted_latitude,
                    predicted_longitude,
                    float(target[LATITUDE_COLUMN]),
                    float(target[LONGITUDE_COLUMN]),
                )
            rows.append(output)
    return rows


def run(protocol_path: Path, *, device_name: str) -> dict[str, Any]:
    protocol = _load_json(protocol_path)
    if protocol.get("status") != "FROZEN_BEFORE_TRANSFORMER_SCORING":
        raise RuntimeError("Transformer prediction protocol is not frozen")
    tracking_path = PROJECT_ROOT / protocol["inputs"]["tracking_csv"]
    combined_path = PROJECT_ROOT / protocol["inputs"]["combined_csv"]
    tokenizer_dir = PROJECT_ROOT / protocol["inputs"]["tokenizer_dir"]
    output_dir = PROJECT_ROOT / protocol["outputs"]["directory"]
    output_dir.mkdir(parents=True, exist_ok=True)
    prior_path = output_dir / protocol["outputs"]["occurrence_prior_npz"]
    predictions_path = output_dir / protocol["outputs"]["predictions_csv"]
    summary_path = output_dir / protocol["outputs"]["summary_json"]

    tokenizer = KronosSpatialTokenizer.from_pretrained(tokenizer_dir).cpu().eval()
    tracking = _parse_tracking(tracking_path)
    weekly = _encode_tracking(_regularize_weekly(tracking), tokenizer)
    tracking_birds = {
        str(value) for value in weekly[BIRD_COLUMN].unique().to_list()
    }
    occurrence = _occurrence_only_frame(combined_path, tracking_birds)
    prior, prior_audit = _build_occurrence_prior(
        occurrence,
        tokenizer,
        uniform_mixture=float(protocol["occurrence_prior"]["uniform_mixture"]),
        output_path=prior_path,
    )
    device = _device(device_name)
    models, checkpoint_records = _load_models(protocol, device)
    prediction_rows = _score_transitions(
        weekly,
        models=models,
        prior=prior,
        tokenizer=tokenizer,
        protocol=protocol,
        device=device,
    )
    if not prediction_rows:
        raise RuntimeError("Transformer scoring produced no transitions")
    predictions = pl.DataFrame(prediction_rows).sort(
        [BIRD_COLUMN, "target_datetime"]
    )
    predictions.write_csv(predictions_path)

    decoders = {
        name: _metric_summary(predictions, name)
        for name in (
            "candidate",
            "neural",
            "prior_transformer",
            "persistence",
            "oracle_s1",
        )
    }
    per_bird_conditional = (
        predictions.group_by(BIRD_COLUMN)
        .agg(
            pl.len().alias("transitions"),
            pl.col("oracle_s1_s2_nll").mean().alias("oracle_s1_s2_nll"),
            pl.col("oracle_s1_s2_top1").mean().alias("oracle_s1_s2_top1"),
            pl.col("candidate_s1_recall").mean().alias("candidate_s1_recall"),
        )
        .sort(BIRD_COLUMN)
        .to_dicts()
    )
    summary = {
        "schema_version": 1,
        "experiment": protocol["experiment"],
        "status": "COMPLETE_ZERO_SHOT_TRANSFORMER_SCORING",
        "scope": protocol["scope"],
        "device": str(device),
        "species": SPECIES,
        "models": {
            "label": protocol["models"]["label"],
            "seeds": [int(value) for value in protocol["models"]["seeds"]],
            "ensemble": "arithmetic mean of seed-level categorical probabilities",
            "grus_weight_updates": False,
        },
        "cohort": {
            "birds": weekly[BIRD_COLUMN].n_unique(),
            "weekly_nodes": weekly.height,
            "segments": weekly["trajectory-segment-id"].n_unique(),
            "prediction_transitions": predictions.height,
            "initial_nodes_excluded_from_predictions": weekly[
                "trajectory-segment-id"
            ].n_unique(),
        },
        "occurrence_only_prior_audit": prior_audit,
        "candidate_decoder": protocol["candidate_decoder"],
        "metrics": {
            "decoders": decoders,
            "candidate_s1_recall_pooled": float(
                predictions["candidate_s1_recall"].mean()
            ),
            "oracle_s1_conditional_s2": {
                "pooled_nll": float(predictions["oracle_s1_s2_nll"].mean()),
                "pooled_top1": float(predictions["oracle_s1_s2_top1"].mean()),
                "equal_bird_nll": float(
                    np.mean(
                        [float(row["oracle_s1_s2_nll"]) for row in per_bird_conditional]
                    )
                ),
                "equal_bird_top1": float(
                    np.mean(
                        [
                            float(row["oracle_s1_s2_top1"])
                            for row in per_bird_conditional
                        ]
                    )
                ),
            },
            "per_bird_conditional": per_bird_conditional,
        },
        "interpretation": {
            "transformer_used": True,
            "target_s1_used_by_candidate_decoder": False,
            "target_s1_used_only_for_oracle_conditional_diagnostic": True,
            "confirmatory_claim": False,
        },
        "artifacts": {
            "protocol": _file_record(protocol_path),
            "tracking_input": _file_record(tracking_path),
            "combined_input": _file_record(combined_path),
            "tokenizer_config": _file_record(
                tokenizer_dir / tokenizer.config_name
            ),
            "tokenizer_weights": _file_record(
                tokenizer_dir / tokenizer.weights_name
            ),
            "occurrence_prior": _file_record(prior_path),
            "predictions": _file_record(predictions_path),
            "checkpoints": checkpoint_records,
        },
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        "Grus Transformer prediction complete: "
        f"birds={summary['cohort']['birds']} "
        f"transitions={summary['cohort']['prediction_transitions']} "
        f"candidate_median_km="
        f"{decoders['candidate']['pooled']['median_error_km']:.3f} "
        f"persistence_median_km="
        f"{decoders['persistence']['pooled']['median_error_km']:.3f} "
        f"oracle_s2_nll="
        f"{summary['metrics']['oracle_s1_conditional_s2']['pooled_nll']:.4f}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="configs/grus_transformer_prediction_protocol.json",
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run(PROJECT_ROOT / args.protocol, device_name=args.device)


if __name__ == "__main__":
    main()
