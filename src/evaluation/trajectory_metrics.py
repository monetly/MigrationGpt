"""Ecological and probabilistic metrics for sampled migration trajectories."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

EARTH_RADIUS_KM = 6371.0088


@dataclass(frozen=True)
class EvaluationConfig:
    """Fixed definitions used for one fair trajectory evaluation."""

    coverage_levels: tuple[float, ...] = (0.5, 0.95)
    stopover_speed_km_per_day: float = 20.0
    min_stopover_steps: int = 2
    bootstrap_replicates: int = 1000
    bootstrap_seed: int = 42

    def __post_init__(self) -> None:
        if not self.coverage_levels:
            raise ValueError("coverage_levels cannot be empty")
        if any(level <= 0.0 or level >= 1.0 for level in self.coverage_levels):
            raise ValueError("coverage levels must be strictly between zero and one")
        if len(set(self.coverage_levels)) != len(self.coverage_levels):
            raise ValueError("coverage levels must be unique")
        if self.stopover_speed_km_per_day < 0.0:
            raise ValueError("stopover speed threshold cannot be negative")
        if self.min_stopover_steps <= 0:
            raise ValueError("min_stopover_steps must be positive")
        if self.bootstrap_replicates < 0:
            raise ValueError("bootstrap_replicates cannot be negative")


@dataclass
class EvaluationTables:
    """Audit-friendly tables produced from one model's sampled trajectories."""

    summary: pl.DataFrame
    point_errors: pl.DataFrame
    by_horizon: pl.DataFrame
    by_bird: pl.DataFrame
    by_species: pl.DataFrame
    calibration: pl.DataFrame
    ecology: pl.DataFrame
    occupancy: pl.DataFrame


def great_circle_distance_km(
    latitude_a: Any,
    longitude_a: Any,
    latitude_b: Any,
    longitude_b: Any,
) -> np.ndarray:
    """Return numerically stable great-circle distance in kilometres."""
    lat_a = np.radians(np.asarray(latitude_a, dtype=np.float64))
    lon_a = np.radians(np.asarray(longitude_a, dtype=np.float64))
    lat_b = np.radians(np.asarray(latitude_b, dtype=np.float64))
    lon_b = np.radians(np.asarray(longitude_b, dtype=np.float64))
    delta_lat = lat_b - lat_a
    delta_lon = (lon_b - lon_a + np.pi) % (2.0 * np.pi) - np.pi
    haversine = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat_a) * np.cos(lat_b) * np.sin(delta_lon / 2.0) ** 2
    )
    central_angle = 2.0 * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))
    return EARTH_RADIUS_KM * central_angle


def _validate_coordinates(
    latitude: np.ndarray,
    longitude: np.ndarray,
    *,
    label: str,
) -> None:
    if not np.isfinite(latitude).all() or not np.isfinite(longitude).all():
        raise ValueError(f"{label} contains non-finite coordinates")
    if np.any((latitude < -90.0) | (latitude > 90.0)):
        raise ValueError(f"{label} latitude is outside [-90, 90]")
    if np.any((longitude < -180.0) | (longitude > 180.0)):
        raise ValueError(f"{label} longitude is outside [-180, 180]")


def _coordinate_arrays(frame: pl.DataFrame, *, label: str) -> tuple[np.ndarray, ...]:
    latitude = np.asarray(frame["latitude"].to_numpy(), dtype=np.float64)
    longitude = np.asarray(frame["longitude"].to_numpy(), dtype=np.float64)
    _validate_coordinates(latitude, longitude, label=label)
    return latitude, longitude


def _require_columns(frame: pl.DataFrame, required: set[str], label: str) -> None:
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing columns: {sorted(missing)}")


def _forecasts_only(predictions: pl.DataFrame) -> pl.DataFrame:
    required = {
        "bird_id",
        "sample_id",
        "step",
        "timestamp",
        "latitude",
        "longitude",
    }
    _require_columns(predictions, required, "predictions")
    forecasts = predictions
    if "is_observed" in forecasts.columns:
        forecasts = forecasts.filter(~pl.col("is_observed").fill_null(False))
    forecasts = forecasts.filter(pl.col("step") > 0)
    if forecasts.is_empty():
        raise ValueError("predictions contain no forecast rows with step > 0")
    if forecasts["timestamp"].null_count():
        raise ValueError("predictions contain null timestamps")
    _coordinate_arrays(forecasts, label="predictions")

    unique = forecasts.unique(
        subset=["bird_id", "sample_id", "timestamp"],
        keep="first",
    )
    if unique.height != forecasts.height:
        raise ValueError("predictions contain duplicate bird/sample/timestamp rows")
    step_counts = forecasts.group_by(["bird_id", "timestamp"]).agg(
        pl.col("step").n_unique().alias("n_steps")
    )
    if step_counts["n_steps"].max() != 1:
        raise ValueError("the same bird/timestamp has inconsistent forecast steps")
    return forecasts.sort(["bird_id", "sample_id", "timestamp"])


def prediction_target_keys(
    predictions: pl.DataFrame,
) -> frozenset[tuple[str, datetime, int]]:
    """Return the exact target set used to enforce fair model comparison."""
    forecasts = _forecasts_only(predictions)
    keys = {
        (str(row["bird_id"]), row["timestamp"], int(row["step"]))
        for row in forecasts.select("bird_id", "timestamp", "step")
        .unique()
        .iter_rows(named=True)
    }
    return frozenset(keys)


def assert_fair_prediction_targets(
    predictions_by_model: dict[str, pl.DataFrame],
) -> frozenset[tuple[str, datetime, int]]:
    """Reject comparisons that do not share birds, timestamps, and horizons."""
    if not predictions_by_model:
        raise ValueError("at least one prediction table is required")
    reference_name: str | None = None
    reference: frozenset[tuple[str, datetime, int]] | None = None
    for name, predictions in predictions_by_model.items():
        keys = prediction_target_keys(predictions)
        if reference is None:
            reference_name = name
            reference = keys
            continue
        if keys != reference:
            missing = len(reference.difference(keys))
            extra = len(keys.difference(reference))
            raise ValueError(
                f"model {name!r} target set differs from {reference_name!r}: "
                f"missing={missing}, extra={extra}"
            )
    if reference is None:
        raise RuntimeError("target validation produced no reference")
    return reference


def _spherical_center(
    latitude: np.ndarray,
    longitude: np.ndarray,
) -> tuple[float, float]:
    lat = np.radians(latitude)
    lon = np.radians(longitude)
    xyz = np.column_stack(
        (np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat))
    )
    center = xyz.mean(axis=0)
    norm = float(np.linalg.norm(center))
    if norm < 1e-12:
        pairwise = great_circle_distance_km(
            latitude[:, None],
            longitude[:, None],
            latitude[None, :],
            longitude[None, :],
        )
        index = int(np.argmin(pairwise.sum(axis=1)))
        return float(latitude[index]), float(longitude[index])
    center /= norm
    center_latitude = math.degrees(math.asin(float(np.clip(center[2], -1.0, 1.0))))
    center_longitude = math.degrees(math.atan2(float(center[1]), float(center[0])))
    return center_latitude, center_longitude


def _energy_score_km(
    sample_latitude: np.ndarray,
    sample_longitude: np.ndarray,
    truth_latitude: float,
    truth_longitude: float,
) -> float:
    truth_distance = great_circle_distance_km(
        sample_latitude,
        sample_longitude,
        truth_latitude,
        truth_longitude,
    ).mean()
    pairwise = great_circle_distance_km(
        sample_latitude[:, None],
        sample_longitude[:, None],
        sample_latitude[None, :],
        sample_longitude[None, :],
    )
    return float(truth_distance - 0.5 * pairwise.mean())


def _count_stopover_runs(mask: np.ndarray, minimum_steps: int) -> int:
    count = 0
    run = 0
    for value in mask:
        if bool(value):
            run += 1
        else:
            count += int(run >= minimum_steps)
            run = 0
    count += int(run >= minimum_steps)
    return count


def path_ecology_metrics(
    latitude: Sequence[float],
    longitude: Sequence[float],
    timestamps: Sequence[datetime],
    *,
    stopover_speed_km_per_day: float = 20.0,
    min_stopover_steps: int = 2,
) -> dict[str, float]:
    """Compute movement and stopover summaries for one ordered path."""
    if len(latitude) != len(longitude) or len(latitude) != len(timestamps):
        raise ValueError("path coordinates and timestamps must have equal length")
    if len(latitude) < 2:
        raise ValueError("ecological path metrics require at least two positions")
    if stopover_speed_km_per_day < 0.0 or min_stopover_steps <= 0:
        raise ValueError("invalid stopover definition")
    lat = np.asarray(latitude, dtype=np.float64)
    lon = np.asarray(longitude, dtype=np.float64)
    _validate_coordinates(lat, lon, label="path")
    elapsed_days = np.asarray(
        [
            (later - earlier).total_seconds() / 86400.0
            for earlier, later in zip(timestamps[:-1], timestamps[1:], strict=True)
        ],
        dtype=np.float64,
    )
    if np.any(elapsed_days <= 0.0):
        raise ValueError("path timestamps must be strictly increasing")
    segment_distance = great_circle_distance_km(
        lat[:-1],
        lon[:-1],
        lat[1:],
        lon[1:],
    )
    speed = segment_distance / elapsed_days
    path_length = float(segment_distance.sum())
    total_days = float(elapsed_days.sum())
    displacement = float(great_circle_distance_km(lat[0], lon[0], lat[-1], lon[-1]))
    stopover = speed <= stopover_speed_km_per_day
    return {
        "path_length_km": path_length,
        "net_displacement_km": displacement,
        "straightness": displacement / path_length if path_length > 0.0 else 0.0,
        "mean_speed_km_per_day": path_length / total_days,
        "max_speed_km_per_day": float(speed.max()),
        "stopover_count": float(_count_stopover_runs(stopover, min_stopover_steps)),
        "stopover_time_fraction": float(elapsed_days[stopover].sum() / total_days),
    }


def _join_truth(
    forecasts: pl.DataFrame,
    observations: pl.DataFrame,
) -> pl.DataFrame:
    required = {"bird_id", "timestamp", "latitude", "longitude"}
    _require_columns(observations, required, "observations")
    if observations["timestamp"].null_count():
        raise ValueError("observations contain null timestamps")
    _coordinate_arrays(observations, label="observations")
    unique = observations.unique(subset=["bird_id", "timestamp"], keep="first")
    if unique.height != observations.height:
        raise ValueError("observations contain duplicate bird/timestamp rows")

    columns = [
        pl.col("bird_id"),
        pl.col("timestamp"),
        pl.col("latitude").alias("truth_latitude"),
        pl.col("longitude").alias("truth_longitude"),
    ]
    if "spatial_coarse_id" in observations.columns:
        columns.append(pl.col("spatial_coarse_id").alias("truth_spatial_coarse_id"))
    if "species" in observations.columns:
        columns.append(pl.col("species").alias("truth_species"))
    truth = observations.select(columns)
    scored = forecasts.join(truth, on=["bird_id", "timestamp"], how="left")
    if scored["truth_latitude"].null_count() or scored["truth_longitude"].null_count():
        missing = (
            scored.filter(
                pl.col("truth_latitude").is_null() | pl.col("truth_longitude").is_null()
            )
            .select("bird_id", "timestamp")
            .unique()
        )
        first = missing.row(0, named=True)
        raise ValueError(
            f"observations are missing {missing.height} prediction targets; "
            f"first={first['bird_id']}@{first['timestamp']}"
        )
    errors = great_circle_distance_km(
        scored["latitude"].to_numpy(),
        scored["longitude"].to_numpy(),
        scored["truth_latitude"].to_numpy(),
        scored["truth_longitude"].to_numpy(),
    )
    scored = scored.with_columns(pl.Series("error_km", errors))
    if "species" in scored.columns and "truth_species" in scored.columns:
        mismatch = scored.filter(
            pl.col("species").cast(pl.String) != pl.col("truth_species").cast(pl.String)
        )
        if mismatch.height:
            raise ValueError("prediction and observation species labels disagree")
    if "species" in scored.columns:
        species_expression = pl.col("species").cast(pl.String)
    elif "truth_species" in scored.columns:
        species_expression = pl.col("truth_species").cast(pl.String)
    else:
        species_expression = pl.lit("unknown")
    return scored.with_columns(
        species_expression.fill_null("unknown").alias("evaluation_species")
    )


def _ensemble_targets(
    scored: pl.DataFrame,
    coverage_levels: Sequence[float],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    grouped: dict[tuple[str, datetime, int], list[dict[str, Any]]] = defaultdict(list)
    columns = [
        "bird_id",
        "evaluation_species",
        "timestamp",
        "step",
        "sample_id",
        "latitude",
        "longitude",
        "truth_latitude",
        "truth_longitude",
    ]
    for row in scored.select(columns).iter_rows(named=True):
        key = (str(row["bird_id"]), row["timestamp"], int(row["step"]))
        grouped[key].append(row)

    target_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    for (bird_id, timestamp, step), rows in sorted(
        grouped.items(), key=lambda item: (item[0][0], item[0][1], item[0][2])
    ):
        latitude = np.asarray([row["latitude"] for row in rows], dtype=np.float64)
        longitude = np.asarray([row["longitude"] for row in rows], dtype=np.float64)
        truth_latitude = float(rows[0]["truth_latitude"])
        truth_longitude = float(rows[0]["truth_longitude"])
        center_latitude, center_longitude = _spherical_center(latitude, longitude)
        center_error = float(
            great_circle_distance_km(
                center_latitude,
                center_longitude,
                truth_latitude,
                truth_longitude,
            )
        )
        energy_score = _energy_score_km(
            latitude,
            longitude,
            truth_latitude,
            truth_longitude,
        )
        radius_distance = great_circle_distance_km(
            latitude,
            longitude,
            center_latitude,
            center_longitude,
        )
        target_rows.append(
            {
                "bird_id": bird_id,
                "species": str(rows[0]["evaluation_species"]),
                "timestamp": timestamp,
                "step": step,
                "center_error_km": center_error,
                "energy_score_km": energy_score,
                "n_samples": len(rows),
            }
        )
        for level in coverage_levels:
            radius = float(np.quantile(radius_distance, level, method="higher"))
            coverage_rows.append(
                {
                    "bird_id": bird_id,
                    "timestamp": timestamp,
                    "step": step,
                    "level": float(level),
                    "radius_km": radius,
                    "covered": center_error <= radius + 1e-9,
                }
            )
    return target_rows, coverage_rows


def _final_errors(scored: pl.DataFrame) -> np.ndarray:
    maxima: dict[tuple[str, int], int] = {}
    rows = scored.select("bird_id", "sample_id", "step", "error_km").to_dicts()
    for row in rows:
        key = (str(row["bird_id"]), int(row["sample_id"]))
        maxima[key] = max(maxima.get(key, -1), int(row["step"]))
    return np.asarray(
        [
            float(row["error_km"])
            for row in rows
            if int(row["step"]) == maxima[(str(row["bird_id"]), int(row["sample_id"]))]
        ],
        dtype=np.float64,
    )


def _horizon_table(
    scored: pl.DataFrame,
    target_rows: list[dict[str, Any]],
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for step in sorted(int(value) for value in scored["step"].unique().to_list()):
        point = scored.filter(pl.col("step") == step)
        errors = np.asarray(point["error_km"].to_numpy(), dtype=np.float64)
        targets = [row for row in target_rows if int(row["step"]) == step]
        rows.append(
            {
                "step": step,
                "sample_mean_error_km": float(errors.mean()),
                "sample_median_error_km": float(np.median(errors)),
                "sample_p90_error_km": float(np.quantile(errors, 0.9)),
                "centroid_mean_error_km": float(
                    np.mean([row["center_error_km"] for row in targets])
                ),
                "energy_score_km": float(
                    np.mean([row["energy_score_km"] for row in targets])
                ),
                "n_targets": len(targets),
                "n_sample_positions": point.height,
            }
        )
    return pl.DataFrame(rows)


def _bootstrap_mean_ci(
    values: Sequence[float],
    *,
    replicates: int,
    seed: int,
) -> tuple[float, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return math.nan, math.nan
    point = float(array.mean())
    if array.size == 1 or replicates == 0:
        return point, point
    generator = np.random.default_rng(seed)
    indices = generator.integers(0, array.size, size=(replicates, array.size))
    means = array[indices].mean(axis=1)
    lower, upper = np.quantile(means, (0.025, 0.975))
    return float(lower), float(upper)


def _calibration_table(
    coverage_rows: list[dict[str, Any]],
    config: EvaluationConfig,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for level_index, level in enumerate(config.coverage_levels):
        selected = [row for row in coverage_rows if row["level"] == level]
        empirical = float(np.mean([row["covered"] for row in selected]))
        by_bird: dict[str, list[float]] = defaultdict(list)
        for row in selected:
            by_bird[str(row["bird_id"])].append(float(row["covered"]))
        lower, upper = _bootstrap_mean_ci(
            [float(np.mean(values)) for values in by_bird.values()],
            replicates=config.bootstrap_replicates,
            seed=config.bootstrap_seed + level_index,
        )
        rows.append(
            {
                "level": float(level),
                "empirical_coverage": empirical,
                "calibration_error": abs(empirical - level),
                "mean_radius_km": float(
                    np.mean([row["radius_km"] for row in selected])
                ),
                "n_targets": len(selected),
                "n_birds": len(by_bird),
                "ci_lower_95": lower,
                "ci_upper_95": upper,
            }
        )
    return pl.DataFrame(rows)


def _bird_table(
    scored: pl.DataFrame,
    target_rows: list[dict[str, Any]],
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    for bird_id in sorted(str(value) for value in scored["bird_id"].unique()):
        bird = scored.filter(pl.col("bird_id").cast(pl.String) == bird_id)
        targets = [row for row in target_rows if row["bird_id"] == bird_id]
        species = bird["evaluation_species"].unique().to_list()
        if len(species) != 1:
            raise ValueError(f"bird {bird_id!r} maps to multiple species")
        rows.append(
            {
                "bird_id": bird_id,
                "species": str(species[0]),
                "sample_ade_km": float(bird["error_km"].mean()),
                "sample_fde_km": float(_final_errors(bird).mean()),
                "centroid_ade_km": float(
                    np.mean([row["center_error_km"] for row in targets])
                ),
                "energy_score_km": float(
                    np.mean([row["energy_score_km"] for row in targets])
                ),
                "n_targets": len(targets),
                "n_samples": bird["sample_id"].n_unique(),
            }
        )
    return pl.DataFrame(rows)


def _species_table(
    scored: pl.DataFrame,
    target_rows: list[dict[str, Any]],
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    species_values = sorted(
        str(value) for value in scored["evaluation_species"].unique()
    )
    for species in species_values:
        selected = scored.filter(pl.col("evaluation_species") == species)
        targets = [row for row in target_rows if row["species"] == species]
        rows.append(
            {
                "species": species,
                "sample_ade_km": float(selected["error_km"].mean()),
                "sample_fde_km": float(_final_errors(selected).mean()),
                "centroid_ade_km": float(
                    np.mean([row["center_error_km"] for row in targets])
                ),
                "energy_score_km": float(
                    np.mean([row["energy_score_km"] for row in targets])
                ),
                "n_birds": selected["bird_id"].n_unique(),
                "n_targets": len(targets),
                "n_samples": selected.select("bird_id", "sample_id").unique().height,
            }
        )
    return pl.DataFrame(rows)


def _ecology_table(
    scored: pl.DataFrame,
    config: EvaluationConfig,
) -> pl.DataFrame:
    truth_paths: dict[str, dict[datetime, tuple[float, float]]] = defaultdict(dict)
    prediction_paths: dict[tuple[str, int], dict[datetime, tuple[float, float]]] = (
        defaultdict(dict)
    )
    species_by_bird: dict[str, str] = {}
    columns = [
        "bird_id",
        "evaluation_species",
        "sample_id",
        "timestamp",
        "latitude",
        "longitude",
        "truth_latitude",
        "truth_longitude",
    ]
    for row in scored.select(columns).iter_rows(named=True):
        bird_id = str(row["bird_id"])
        species = str(row["evaluation_species"])
        if bird_id in species_by_bird and species_by_bird[bird_id] != species:
            raise ValueError(f"bird {bird_id!r} maps to multiple species")
        species_by_bird[bird_id] = species
        timestamp = row["timestamp"]
        truth_paths[bird_id][timestamp] = (
            float(row["truth_latitude"]),
            float(row["truth_longitude"]),
        )
        prediction_paths[(bird_id, int(row["sample_id"]))][timestamp] = (
            float(row["latitude"]),
            float(row["longitude"]),
        )

    truth_metrics: dict[str, dict[str, float]] = {}
    for bird_id, path in truth_paths.items():
        timestamps = sorted(path)
        if len(timestamps) < 2:
            continue
        truth_metrics[bird_id] = path_ecology_metrics(
            [path[value][0] for value in timestamps],
            [path[value][1] for value in timestamps],
            timestamps,
            stopover_speed_km_per_day=config.stopover_speed_km_per_day,
            min_stopover_steps=config.min_stopover_steps,
        )

    rows: list[dict[str, Any]] = []
    for (bird_id, sample_id), path in sorted(prediction_paths.items()):
        if bird_id not in truth_metrics:
            continue
        timestamps = sorted(path)
        if len(timestamps) < 2:
            continue
        predicted = path_ecology_metrics(
            [path[value][0] for value in timestamps],
            [path[value][1] for value in timestamps],
            timestamps,
            stopover_speed_km_per_day=config.stopover_speed_km_per_day,
            min_stopover_steps=config.min_stopover_steps,
        )
        for metric, predicted_value in predicted.items():
            observed_value = truth_metrics[bird_id][metric]
            rows.append(
                {
                    "bird_id": bird_id,
                    "species": species_by_bird[bird_id],
                    "sample_id": sample_id,
                    "metric": metric,
                    "predicted": predicted_value,
                    "observed": observed_value,
                    "absolute_error": abs(predicted_value - observed_value),
                }
            )
    if not rows:
        return pl.DataFrame(
            schema={
                "bird_id": pl.String,
                "species": pl.String,
                "sample_id": pl.Int64,
                "metric": pl.String,
                "predicted": pl.Float64,
                "observed": pl.Float64,
                "absolute_error": pl.Float64,
            }
        )
    return pl.DataFrame(rows)


def _occupancy_table(scored: pl.DataFrame) -> pl.DataFrame:
    required = {"spatial_coarse_id", "truth_spatial_coarse_id"}
    if not required.issubset(scored.columns):
        return pl.DataFrame(
            schema={
                "species": pl.String,
                "step": pl.Int64,
                "occupancy_tv": pl.Float64,
                "coarse_mode_accuracy": pl.Float64,
                "n_targets": pl.Int64,
                "n_states": pl.Int64,
            }
        )
    rows: list[dict[str, Any]] = []
    columns = [
        "bird_id",
        "evaluation_species",
        "timestamp",
        "step",
        "spatial_coarse_id",
        "truth_spatial_coarse_id",
    ]
    group_values = (
        scored.select("evaluation_species", "step")
        .unique()
        .sort(["evaluation_species", "step"])
    )
    for group in group_values.iter_rows(named=True):
        species = str(group["evaluation_species"])
        step = int(group["step"])
        selected = scored.filter(
            (pl.col("evaluation_species") == species) & (pl.col("step") == step)
        )
        grouped: dict[tuple[str, datetime], list[dict[str, Any]]] = defaultdict(list)
        for row in selected.select(columns).iter_rows(named=True):
            grouped[(str(row["bird_id"]), row["timestamp"])].append(row)
        predicted_mass: Counter[int] = Counter()
        truth_mass: Counter[int] = Counter()
        correct = 0
        for target_rows in grouped.values():
            sample_states = [int(row["spatial_coarse_id"]) for row in target_rows]
            truth_state = int(target_rows[0]["truth_spatial_coarse_id"])
            counts = Counter(sample_states)
            for state, count in counts.items():
                predicted_mass[state] += count / len(sample_states)
            truth_mass[truth_state] += 1.0
            maximum_count = max(counts.values())
            mode_state = min(
                state for state, count in counts.items() if count == maximum_count
            )
            correct += int(mode_state == truth_state)
        n_targets = len(grouped)
        states = set(predicted_mass).union(truth_mass)
        total_variation = 0.5 * sum(
            abs(predicted_mass[state] / n_targets - truth_mass[state] / n_targets)
            for state in states
        )
        rows.append(
            {
                "species": species,
                "step": step,
                "occupancy_tv": float(total_variation),
                "coarse_mode_accuracy": correct / n_targets,
                "n_targets": n_targets,
                "n_states": len(states),
            }
        )
    return pl.DataFrame(rows)


def _summary_table(
    by_bird: pl.DataFrame,
    calibration: pl.DataFrame,
    ecology: pl.DataFrame,
    occupancy: pl.DataFrame,
    config: EvaluationConfig,
) -> pl.DataFrame:
    rows: list[dict[str, Any]] = []
    primary_metrics = (
        "sample_ade_km",
        "sample_fde_km",
        "centroid_ade_km",
        "energy_score_km",
    )
    for metric_index, metric in enumerate(primary_metrics):
        values = np.asarray(by_bird[metric].to_numpy(), dtype=np.float64)
        lower, upper = _bootstrap_mean_ci(
            values,
            replicates=config.bootstrap_replicates,
            seed=config.bootstrap_seed + metric_index,
        )
        rows.append(
            {
                "scope": "overall",
                "metric": metric,
                "value": float(values.mean()),
                "ci_lower_95": lower,
                "ci_upper_95": upper,
                "n": by_bird.height,
                "unit": "km",
            }
        )
    rows.append(
        {
            "scope": "uncertainty",
            "metric": "calibration_mae",
            "value": float(calibration["calibration_error"].mean()),
            "ci_lower_95": None,
            "ci_upper_95": None,
            "n": calibration.height,
            "unit": "fraction",
        }
    )
    for row in calibration.iter_rows(named=True):
        level_name = f"coverage_{int(round(float(row['level']) * 100)):02d}"
        rows.append(
            {
                "scope": "uncertainty",
                "metric": level_name,
                "value": float(row["empirical_coverage"]),
                "ci_lower_95": float(row["ci_lower_95"]),
                "ci_upper_95": float(row["ci_upper_95"]),
                "n": int(row["n_birds"]),
                "unit": "fraction",
            }
        )
    if occupancy.height:
        weights = np.asarray(occupancy["n_targets"].to_numpy(), dtype=np.float64)
        for metric, unit in (
            ("occupancy_tv", "fraction"),
            ("coarse_mode_accuracy", "fraction"),
        ):
            values = np.asarray(occupancy[metric].to_numpy(), dtype=np.float64)
            rows.append(
                {
                    "scope": "population",
                    "metric": metric,
                    "value": float(np.average(values, weights=weights)),
                    "ci_lower_95": None,
                    "ci_upper_95": None,
                    "n": int(weights.sum()),
                    "unit": unit,
                }
            )
    if ecology.height:
        metrics = sorted(str(value) for value in ecology["metric"].unique())
        for metric_index, metric in enumerate(metrics):
            selected = ecology.filter(pl.col("metric") == metric)
            bird_values = selected.group_by("bird_id").agg(
                pl.col("absolute_error").mean().alias("bird_error")
            )
            values = np.asarray(bird_values["bird_error"].to_numpy(), dtype=np.float64)
            lower, upper = _bootstrap_mean_ci(
                values,
                replicates=config.bootstrap_replicates,
                seed=config.bootstrap_seed + 100 + metric_index,
            )
            unit = "fraction"
            if metric.endswith("_km"):
                unit = "km"
            elif metric.endswith("_km_per_day"):
                unit = "km/day"
            elif metric == "stopover_count":
                unit = "count"
            rows.append(
                {
                    "scope": "ecology",
                    "metric": f"{metric}_mae",
                    "value": float(values.mean()),
                    "ci_lower_95": lower,
                    "ci_upper_95": upper,
                    "n": bird_values.height,
                    "unit": unit,
                }
            )
    return pl.DataFrame(rows)


def evaluate_trajectory_samples(
    predictions: pl.DataFrame,
    observations: pl.DataFrame,
    *,
    config: EvaluationConfig | None = None,
) -> EvaluationTables:
    """Evaluate Monte Carlo paths against exact held-out trajectory targets."""
    config = config or EvaluationConfig()
    forecasts = _forecasts_only(predictions)
    scored = _join_truth(forecasts, observations)
    target_rows, coverage_rows = _ensemble_targets(
        scored,
        config.coverage_levels,
    )
    calibration = _calibration_table(coverage_rows, config)
    ecology = _ecology_table(scored, config)
    occupancy = _occupancy_table(scored)
    by_bird = _bird_table(scored, target_rows)
    by_species = _species_table(scored, target_rows)
    point_columns = [
        "bird_id",
        "evaluation_species",
        "sample_id",
        "step",
        "timestamp",
        "latitude",
        "longitude",
        "truth_latitude",
        "truth_longitude",
        "error_km",
    ]
    if "spatial_coarse_id" in scored.columns:
        point_columns.append("spatial_coarse_id")
    if "truth_spatial_coarse_id" in scored.columns:
        point_columns.append("truth_spatial_coarse_id")
    return EvaluationTables(
        summary=_summary_table(
            by_bird,
            calibration,
            ecology,
            occupancy,
            config,
        ),
        point_errors=scored.select(point_columns),
        by_horizon=_horizon_table(scored, target_rows),
        by_bird=by_bird,
        by_species=by_species,
        calibration=calibration,
        ecology=ecology,
        occupancy=occupancy,
    )


__all__ = [
    "EARTH_RADIUS_KM",
    "EvaluationConfig",
    "EvaluationTables",
    "assert_fair_prediction_targets",
    "evaluate_trajectory_samples",
    "great_circle_distance_km",
    "path_ecology_metrics",
    "prediction_target_keys",
]
