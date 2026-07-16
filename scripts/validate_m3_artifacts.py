#!/usr/bin/env python3
"""Validate frozen M3 predictors, priors, and held-out seasonal rollouts."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl

EARTH_RADIUS_KM = 6371.0088
STAGES = (1, 2, 3)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path_record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _quantiles(values: np.ndarray) -> dict[str, float]:
    return {
        label: float(np.quantile(values, quantile))
        for label, quantile in (
            ("minimum", 0.0),
            ("median", 0.5),
            ("p90", 0.9),
            ("p95", 0.95),
            ("p99", 0.99),
            ("maximum", 1.0),
        )
    }


def _great_circle_km(latitude: np.ndarray, longitude: np.ndarray) -> np.ndarray:
    latitude = np.deg2rad(latitude)
    longitude = np.deg2rad(longitude)
    latitude_delta = np.diff(latitude, axis=1)
    longitude_delta = np.diff(longitude, axis=1)
    haversine = (
        np.sin(latitude_delta / 2.0) ** 2
        + np.cos(latitude[:, :-1])
        * np.cos(latitude[:, 1:])
        * np.sin(longitude_delta / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))


def _jensen_shannon(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    first /= first.sum()
    second /= second.sum()
    midpoint = 0.5 * (first + second)
    first_positive = first > 0.0
    second_positive = second > 0.0
    return float(
        0.5
        * (
            np.sum(
                first[first_positive]
                * np.log(first[first_positive] / midpoint[first_positive])
            )
            + np.sum(
                second[second_positive]
                * np.log(second[second_positive] / midpoint[second_positive])
            )
        )
    )


def _load_prior(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        abundance = np.asarray(archive["abundance"][0], dtype=np.float64)
        transitions = np.asarray(archive["transitions"][0], dtype=np.float64)
    return abundance, transitions


def _training_summary(training_root: Path) -> tuple[dict[str, Any], list[str]]:
    summaries: dict[str, Any] = {}
    validation_ids: list[str] | None = None
    for stage in STAGES:
        metrics_path = training_root / f"stage_{stage}" / "training_metrics.json"
        metrics = _read_json(metrics_path)
        if validation_ids is None:
            validation_ids = list(metrics["validation_bird_ids"])
        elif list(metrics["validation_bird_ids"]) != validation_ids:
            raise ValueError("training stages do not share the same validation birds")
        best = metrics["history"][metrics["best_epoch"] - 1]["validation"]
        summaries[f"stage_{stage}"] = {
            "metrics_artifact": _path_record(metrics_path),
            "best_epoch": metrics["best_epoch"],
            "best_composite_validation_loss": metrics["best_validation_loss"],
            "best_predictive_token_nll": best["coarse_loss"] + best["fine_loss"],
            "coarse_top1": best["coarse_top1"],
            "fine_top1": best["fine_top1"],
            "joint_top1": best["joint_top1"],
            "population_loss": best["population_loss"],
            "flow_loss": best["flow_loss"],
            "population_groups": best["population_groups"],
            "training_rows": metrics["training_rows"],
            "validation_rows": metrics["validation_rows"],
            "training_birds": metrics["training_birds"],
            "validation_birds": metrics["validation_birds"],
            "training_windows": metrics["training_windows"],
            "validation_windows": metrics["validation_windows"],
            "bird_id_overlap": metrics["bird_id_overlap"],
            "input_sha256": metrics["inputs"][0]["sha256"],
            "birdflow_prior": metrics["birdflow_prior"],
        }
    if validation_ids is None:
        raise RuntimeError("training summary did not load any stages")
    return summaries, validation_ids


def _prior_bridge_summary(
    encoded_path: Path,
    direct_prior_path: Path,
    calibrated_prior_path: Path,
    validation_ids: list[str],
) -> dict[str, Any]:
    frame = pl.read_parquet(encoded_path).filter(
        pl.col("individual-local-identifier").cast(pl.String).is_in(validation_ids)
    )
    weeks = ((frame["datetime"].dt.week().to_numpy() - 1) % 52).astype(np.int64)
    codes = frame["spatial_coarse_id"].to_numpy().astype(np.int64)

    def support(path: Path) -> dict[str, float]:
        abundance, _ = _load_prior(path)
        mass = abundance[weeks, codes]
        return {
            "nonzero_coverage": float(np.mean(mass > 0.0)),
            "mean_log_mass": float(np.log(np.clip(mass, 1e-12, None)).mean()),
            "median_mass": float(np.median(mass)),
            "minimum_mass": float(mass.min()),
            "maximum_mass": float(mass.max()),
        }

    return {
        "validation_rows": frame.height,
        "validation_birds": frame["individual-local-identifier"].n_unique(),
        "direct_grid_projection": support(direct_prior_path),
        "training_only_contextual_bridge": support(calibrated_prior_path),
    }


def _validate_rollout(
    path: Path,
    provenance_path: Path,
    abundance: np.ndarray,
    transitions: np.ndarray,
    *,
    expected_birds: list[str],
    expected_samples: int,
    expected_steps: int,
    expected_hours: float,
) -> tuple[dict[str, Any], list[str]]:
    frame = pl.read_parquet(path).sort(["bird_id", "sample_id", "step"])
    provenance = _read_json(provenance_path)
    required_columns = {
        "bird_id",
        "species",
        "birdflow_species",
        "sample_id",
        "sample_seed",
        "step",
        "timestamp",
        "week",
        "spatial_coarse_id",
        "spatial_fine_id",
        "latitude",
        "longitude",
        "is_observed",
    }
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        raise ValueError(f"rollout is missing columns: {missing_columns}")
    rows_per_path = expected_steps + 1
    expected_paths = len(expected_birds) * expected_samples
    expected_rows = expected_paths * rows_per_path
    checks: dict[str, bool] = {
        "expected_rows": frame.height == expected_rows,
        "no_nulls": frame.null_count().row(0) == tuple(0 for _ in frame.columns),
        "expected_birds": sorted(frame["bird_id"].unique().to_list())
        == sorted(expected_birds),
        "scientific_species_preserved": frame["species"].unique().to_list()
        == ["Scolopax minor"],
        "birdflow_species_preserved": frame["birdflow_species"].unique().to_list()
        == ["American Woodcock"],
    }
    if not checks["expected_rows"]:
        raise ValueError(
            f"rollout {path} has {frame.height} rows, expected {expected_rows}"
        )

    bird = frame["bird_id"].to_numpy().reshape(expected_paths, rows_per_path)
    sample = frame["sample_id"].to_numpy().reshape(expected_paths, rows_per_path)
    seed = frame["sample_seed"].to_numpy().reshape(expected_paths, rows_per_path)
    step = frame["step"].to_numpy().reshape(expected_paths, rows_per_path)
    observed = frame["is_observed"].to_numpy().reshape(expected_paths, rows_per_path)
    coarse = (
        frame["spatial_coarse_id"].to_numpy().reshape(expected_paths, rows_per_path)
    )
    fine = frame["spatial_fine_id"].to_numpy().reshape(expected_paths, rows_per_path)
    latitude = frame["latitude"].to_numpy().reshape(expected_paths, rows_per_path)
    longitude = frame["longitude"].to_numpy().reshape(expected_paths, rows_per_path)
    week = frame["week"].to_numpy().reshape(expected_paths, rows_per_path)
    timestamps = (
        frame["timestamp"]
        .cast(pl.Int64)
        .to_numpy()
        .reshape(expected_paths, rows_per_path)
    )
    checks.update(
        {
            "path_keys_constant": bool(
                np.all(bird == bird[:, :1])
                and np.all(sample == sample[:, :1])
                and np.all(seed == seed[:, :1])
            ),
            "steps_exact": bool(
                np.array_equal(
                    step,
                    np.tile(np.arange(rows_per_path), (expected_paths, 1)),
                )
            ),
            "anchor_only_observed": bool(
                np.all(observed[:, 0]) and not np.any(observed[:, 1:])
            ),
            "timestamps_exact": bool(
                np.allclose(
                    np.diff(timestamps, axis=1) / 3_600_000_000.0,
                    expected_hours,
                )
            ),
            "finite_coordinates": bool(
                np.isfinite(latitude).all() and np.isfinite(longitude).all()
            ),
            "coordinate_bounds": bool(
                np.all(np.abs(latitude) <= 90.0) and np.all(np.abs(longitude) <= 180.0)
            ),
            "token_bounds": bool(
                np.all((coarse >= 0) & (coarse < abundance.shape[-1]))
                and np.all((fine >= 0) & (fine < abundance.shape[-1]))
            ),
        }
    )
    provenance_birds = list(provenance["birds"])
    checks["provenance_birds_exact"] = provenance_birds == expected_birds
    checks["provenance_artifact_hash_exact"] = provenance["artifact"][
        "sha256"
    ] == _sha256(path)
    base_seed = int(provenance["seed"])
    expected_seed = np.empty(expected_paths, dtype=np.int64)
    for bird_index, bird_id in enumerate(provenance_birds):
        selected = bird[:, 0] == bird_id
        expected_seed[selected] = (
            base_seed + bird_index * expected_samples + sample[selected, 0]
        )
    checks["sample_seeds_exact"] = bool(np.array_equal(seed[:, 0], expected_seed))
    checks["anchors_identical_per_bird"] = all(
        np.unique(
            np.column_stack(
                (
                    coarse[bird[:, 0] == bird_id, 0],
                    fine[bird[:, 0] == bird_id, 0],
                    latitude[bird[:, 0] == bird_id, 0],
                    longitude[bird[:, 0] == bird_id, 0],
                )
            ),
            axis=0,
        ).shape[0]
        == 1
        for bird_id in expected_birds
    )
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise ValueError(f"rollout checks failed for {path}: {failed}")

    generated_week = ((week[:, 1:] - 1) % 52).astype(np.int64)
    generated_coarse = coarse[:, 1:]
    abundance_mass = abundance[generated_week, generated_coarse]
    source_week = ((week[:, :-1] - 1) % 52).astype(np.int64)
    transition_mass = transitions[
        source_week,
        coarse[:, :-1],
        coarse[:, 1:],
    ]
    weekly_jsd: list[float] = []
    for week_index in range(52):
        codes = generated_coarse[generated_week == week_index]
        generated_distribution = np.bincount(
            codes,
            minlength=abundance.shape[-1],
        ).astype(np.float64)
        weekly_jsd.append(
            _jensen_shannon(generated_distribution, abundance[week_index])
        )
    weekly_distance = _great_circle_km(latitude, longitude)
    unique_sequences = int(np.unique(generated_coarse, axis=0).shape[0])
    metrics = {
        "artifact": _path_record(path),
        "provenance": _path_record(provenance_path),
        "checks": checks,
        "rows": frame.height,
        "paths": expected_paths,
        "birds": len(expected_birds),
        "samples_per_bird": expected_samples,
        "generated_steps": expected_steps,
        "unique_s1_sequences": unique_sequences,
        "unique_s1_sequence_fraction": unique_sequences / expected_paths,
        "generated_s1_support": int(np.unique(generated_coarse).size),
        "generated_s2_support": int(np.unique(fine[:, 1:]).size),
        "coordinate_extent": {
            "latitude": [float(latitude.min()), float(latitude.max())],
            "longitude": [float(longitude.min()), float(longitude.max())],
        },
        "weekly_distance_km": _quantiles(weekly_distance.ravel()),
        "weekly_distance_over_1000_km_fraction": float(
            np.mean(weekly_distance > 1000.0)
        ),
        "weekly_distance_over_2000_km_fraction": float(
            np.mean(weekly_distance > 2000.0)
        ),
        "mean_log_birdflow_abundance_mass": float(
            np.log(np.clip(abundance_mass, 1e-12, None)).mean()
        ),
        "mean_log_birdflow_transition_mass": float(
            np.log(np.clip(transition_mass, 1e-12, None)).mean()
        ),
        "mean_weekly_abundance_jsd": float(np.mean(weekly_jsd)),
        "weekly_abundance_jsd": weekly_jsd,
        "history_qa": provenance["history_qa"],
    }
    return metrics, provenance_birds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", required=True)
    parser.add_argument("--encoded-data-path", required=True)
    parser.add_argument("--direct-prior-path", required=True)
    parser.add_argument("--calibrated-prior-path", required=True)
    parser.add_argument("--stage-1-rollout", required=True)
    parser.add_argument("--stage-2-rollout", required=True)
    parser.add_argument("--stage-3-rollout", required=True)
    parser.add_argument("--reproducibility-reference", default=None)
    parser.add_argument("--reproducibility-bird", default="15LA08")
    parser.add_argument("--expected-samples", type=int, default=100)
    parser.add_argument("--expected-steps", type=int, default=52)
    parser.add_argument("--expected-hours", type=float, default=168.0)
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    training_root = Path(args.training_root)
    encoded_path = Path(args.encoded_data_path)
    direct_prior_path = Path(args.direct_prior_path)
    calibrated_prior_path = Path(args.calibrated_prior_path)
    training, validation_ids = _training_summary(training_root)
    if any(training[f"stage_{stage}"]["bird_id_overlap"] for stage in STAGES):
        raise ValueError("training and validation bird IDs overlap")
    abundance, transitions = _load_prior(calibrated_prior_path)
    rollout_paths = {
        1: Path(args.stage_1_rollout),
        2: Path(args.stage_2_rollout),
        3: Path(args.stage_3_rollout),
    }
    rollouts: dict[str, Any] = {}
    expected_order: list[str] | None = None
    for stage, path in rollout_paths.items():
        provenance_path = path.with_suffix(path.suffix + ".provenance.json")
        metrics, birds = _validate_rollout(
            path,
            provenance_path,
            abundance,
            transitions,
            expected_birds=validation_ids,
            expected_samples=args.expected_samples,
            expected_steps=args.expected_steps,
            expected_hours=args.expected_hours,
        )
        if expected_order is None:
            expected_order = birds
        elif birds != expected_order:
            raise ValueError("rollout stages do not share the same bird order")
        rollouts[f"stage_{stage}"] = metrics

    reproducibility: dict[str, Any] | None = None
    if args.reproducibility_reference is not None:
        formal = (
            pl.read_parquet(rollout_paths[3])
            .filter(pl.col("bird_id") == args.reproducibility_bird)
            .sort(["bird_id", "sample_id", "step"])
        )
        reference = pl.read_parquet(args.reproducibility_reference).sort(
            ["bird_id", "sample_id", "step"]
        )
        reproducibility = {
            "bird_id": args.reproducibility_bird,
            "rows": formal.height,
            "reference": _path_record(args.reproducibility_reference),
            "exact_frame_match": formal.equals(reference),
        }
        if not reproducibility["exact_frame_match"]:
            raise ValueError("formal Stage 3 output differs from reproducibility run")

    stage_1_nll = training["stage_1"]["best_predictive_token_nll"]
    stage_2_nll = training["stage_2"]["best_predictive_token_nll"]
    stage_3_nll = training["stage_3"]["best_predictive_token_nll"]
    milestone_checks = {
        "no_split_leakage": all(
            not training[f"stage_{stage}"]["bird_id_overlap"] for stage in STAGES
        ),
        "contextual_prior_support_at_least_95_percent": False,
        "stage_2_predictive_nll_below_stage_1": stage_2_nll < stage_1_nll,
        "stage_3_predictive_nll_below_stage_2": stage_3_nll < stage_2_nll,
        "stage_3_population_groups_active": training["stage_3"]["population_groups"]
        > 0,
        "stage_3_prior_alignment_better_than_stage_1": rollouts["stage_3"][
            "mean_weekly_abundance_jsd"
        ]
        < rollouts["stage_1"]["mean_weekly_abundance_jsd"],
        "all_rollouts_have_no_over_2000_km_week": all(
            rollouts[f"stage_{stage}"]["weekly_distance_over_2000_km_fraction"] == 0.0
            for stage in STAGES
        ),
        "all_rollouts_retain_full_sequence_diversity": all(
            rollouts[f"stage_{stage}"]["unique_s1_sequence_fraction"] == 1.0
            for stage in STAGES
        ),
    }
    prior_bridge = _prior_bridge_summary(
        encoded_path,
        direct_prior_path,
        calibrated_prior_path,
        validation_ids,
    )
    milestone_checks["contextual_prior_support_at_least_95_percent"] = (
        prior_bridge["training_only_contextual_bridge"]["nonzero_coverage"] >= 0.95
    )
    if not all(milestone_checks.values()):
        failed = sorted(name for name, passed in milestone_checks.items() if not passed)
        raise ValueError(f"M3 milestone checks failed: {failed}")

    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "status": "PASS",
        "milestone_checks": milestone_checks,
        "training": training,
        "validation_bird_ids": validation_ids,
        "prior_bridge": prior_bridge,
        "rollouts": rollouts,
        "reproducibility": reproducibility,
        "inputs": [
            _path_record(encoded_path),
            _path_record(direct_prior_path),
            _path_record(calibrated_prior_path),
        ],
        "notes": [
            "Stage 3 composite loss includes population and flow terms; its "
            "predictive token NLL is coarse_loss + fine_loss.",
            "Spatial thresholds are M3 engineering QA gates, not ecological "
            "performance claims; M4 performs formal held-out comparison.",
        ],
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"M3 artifact QA PASS; saved {output_path}")


if __name__ == "__main__":
    main()
