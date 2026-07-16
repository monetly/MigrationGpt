#!/usr/bin/env python3
"""Generate reproducible multi-week Monte Carlo migration trajectories."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl
import torch
from torch import Tensor

from src.models.birdflow import BirdFlowPrior
from src.models.kronos_spatial import KronosSpatialTokenizer
from src.models.kronos_spatial_data import prepare_trajectory_frame
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor
from src.models.trajectory_rollout import (
    TrajectoryRolloutConfig,
    rollout_trajectories,
)


def read_table(path: str | Path) -> pl.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path, try_parse_dates=True)


def write_table(frame: pl.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".csv":
        frame.write_csv(path)
    else:
        frame.write_parquet(path)
    return path


def _resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path_record(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def load_context_statistics(
    path: str | Path,
    context_columns: Sequence[str],
) -> tuple[Tensor, Tensor]:
    """Load training-only normalization statistics saved by the trainer."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    saved_columns = tuple(str(value) for value in data.get("context_columns", []))
    if saved_columns != tuple(context_columns):
        raise ValueError(
            "context columns do not match training statistics: "
            f"expected {saved_columns}, got {tuple(context_columns)}"
        )
    mean_values = data.get("context_mean")
    scale_values = data.get("context_scale")
    if mean_values is None or scale_values is None:
        raise ValueError(
            "training metrics do not contain context_mean/context_scale; retrain "
            "or provide metrics produced by the current trainer"
        )
    mean = torch.tensor(mean_values, dtype=torch.float32)
    scale = torch.tensor(scale_values, dtype=torch.float32)
    if mean.numel() != len(context_columns) or scale.numel() != len(context_columns):
        raise ValueError("saved context statistics have the wrong dimension")
    return mean, scale.clamp_min(1e-6)


def normalize_context_frame(
    frame: pl.DataFrame,
    context_columns: Sequence[str],
    mean: Tensor,
    scale: Tensor,
) -> Tensor:
    missing = set(context_columns).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing context columns: {sorted(missing)}")
    values = np.asarray(
        frame.select(
            [pl.col(name).cast(pl.Float64, strict=False) for name in context_columns]
        ).to_numpy(),
        dtype=np.float32,
    )
    normalized = (torch.from_numpy(values) - mean) / scale
    return torch.nan_to_num(normalized.float())


def _python_datetimes(frame: pl.DataFrame, timestamp_column: str) -> list[datetime]:
    values = frame[timestamp_column].to_list()
    if any(not isinstance(value, datetime) for value in values):
        raise ValueError(f"{timestamp_column!r} must contain valid datetimes")
    return list(values)


def forecast_context_for_bird(
    forecast_frame: pl.DataFrame,
    *,
    bird_id: str,
    expected_timestamps: Sequence[datetime],
    bird_column: str,
    timestamp_column: str,
    context_columns: Sequence[str],
    mean: Tensor,
    scale: Tensor,
) -> Tensor:
    """Select exogenous forecast rows at exactly the rollout timestamps."""
    working = forecast_frame
    if bird_column in working.columns:
        working = working.filter(pl.col(bird_column).cast(pl.String) == bird_id)
    if timestamp_column not in working.columns:
        raise ValueError(f"Forecast context is missing {timestamp_column!r}")
    if working.schema[timestamp_column] in (pl.String, pl.Utf8):
        working = working.with_columns(
            pl.col(timestamp_column).str.to_datetime(strict=False)
        )
    if working[timestamp_column].null_count():
        raise ValueError("Forecast context contains invalid timestamps")
    if working[timestamp_column].n_unique() != working.height:
        raise ValueError("Forecast context contains duplicate timestamps")
    by_timestamp = {
        row[timestamp_column]: row
        for row in working.select(timestamp_column, *context_columns).iter_rows(
            named=True
        )
    }
    missing = [value for value in expected_timestamps if value not in by_timestamp]
    if missing:
        raise ValueError(
            f"Forecast context is missing {len(missing)} rollout timestamps; "
            f"first: {missing[0].isoformat()}"
        )
    selected = pl.DataFrame([by_timestamp[value] for value in expected_timestamps])
    return normalize_context_frame(selected, context_columns, mean, scale)


def _context_statistics_path(
    predictor_dir: Path,
    explicit_path: str | None,
) -> Path:
    if explicit_path is not None:
        return Path(explicit_path)
    candidate = predictor_dir.parent / "training_metrics.json"
    if candidate.is_file():
        return candidate
    raise ValueError(
        "A context-enabled predictor requires --training-metrics-path; no "
        f"training_metrics.json was found at {candidate}"
    )


def _prepare_input(frame: pl.DataFrame) -> pl.DataFrame:
    required = {
        "individual-local-identifier",
        "individual-taxon-canonical-name",
        "location-lat",
        "location-long",
        "spatial_coarse_id",
        "spatial_fine_id",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Input trajectory table is missing: {sorted(missing)}")
    prepared = prepare_trajectory_frame(frame)
    if prepared.height != frame.height:
        raise ValueError("Input trajectories contain null coordinates or timestamps")
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Sample S1/S2 migration paths autoregressively and decode each newly "
            "generated prefix to latitude/longitude."
        )
    )
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--predictor-dir", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--birdflow-prior", default=None)
    parser.add_argument(
        "--birdflow-species-column",
        default=None,
        help=(
            "Optional column whose registered label is used to query BirdFlow while "
            "the output species field keeps the trajectory taxonomy."
        ),
    )
    parser.add_argument("--bird-ids", nargs="*", default=None)
    parser.add_argument("--max-birds", type=int, default=1)
    parser.add_argument("--history-length", type=int, default=32)
    parser.add_argument("--steps", type=int, default=52)
    parser.add_argument("--num-samples", type=int, default=100)
    parser.add_argument("--rollout-batch-size", type=int, default=32)
    parser.add_argument("--step-hours", type=float, default=24.0 * 7.0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--context-columns", nargs="*", default=[])
    parser.add_argument("--training-metrics-path", default=None)
    parser.add_argument("--forecast-context-path", default=None)
    parser.add_argument(
        "--future-context-policy",
        choices=("error", "last_observed"),
        default="error",
        help=(
            "When no forecast table is supplied, either fail or repeat the last "
            "observed context using past information only"
        ),
    )
    parser.add_argument("--no-anchor", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    if args.history_length <= 0:
        parser.error("--history-length must be positive")
    if args.max_birds is not None and args.max_birds <= 0:
        parser.error("--max-birds must be positive")

    device = _resolve_device(args.device)
    predictor_dir = Path(args.predictor_dir)
    tokenizer_dir = Path(args.tokenizer_dir)
    predictor = HierarchicalTrajectoryPredictor.from_pretrained(
        predictor_dir,
        map_location=device,
    )
    tokenizer = KronosSpatialTokenizer.from_pretrained(
        tokenizer_dir,
        map_location=device,
    )
    prior = (
        None
        if args.birdflow_prior is None
        else BirdFlowPrior.from_npz(args.birdflow_prior)
    )

    if predictor.config.context_dim != len(args.context_columns):
        raise ValueError(
            f"Predictor expects {predictor.config.context_dim} context columns, "
            f"got {len(args.context_columns)}"
        )
    context_mean = torch.empty(0)
    context_scale = torch.empty(0)
    statistics_path: Path | None = None
    if args.context_columns:
        statistics_path = _context_statistics_path(
            predictor_dir,
            args.training_metrics_path,
        )
        context_mean, context_scale = load_context_statistics(
            statistics_path,
            args.context_columns,
        )

    frame = _prepare_input(read_table(args.data_path))
    if (
        args.birdflow_species_column is not None
        and args.birdflow_species_column not in frame.columns
    ):
        raise ValueError(
            f"BirdFlow species column is absent: {args.birdflow_species_column!r}"
        )
    bird_column = "individual-local-identifier"
    timestamp_column = "datetime"
    if args.bird_ids:
        requested = set(str(value) for value in args.bird_ids)
        frame = frame.filter(pl.col(bird_column).cast(pl.String).is_in(requested))
        present = set(str(value) for value in frame[bird_column].unique().to_list())
        missing_birds = sorted(requested.difference(present))
        if missing_birds:
            raise ValueError(f"Requested birds are absent: {missing_birds}")
    bird_ids = [str(value) for value in frame[bird_column].unique(maintain_order=True)]
    if args.max_birds is not None:
        bird_ids = bird_ids[: args.max_birds]
    if not bird_ids:
        raise ValueError("No birds were selected")

    forecast_frame = (
        None
        if args.forecast_context_path is None
        else read_table(args.forecast_context_path)
    )
    result_rows: list[dict[str, Any]] = []
    history_qa: dict[str, dict[str, int]] = {}
    for bird_index, bird_id in enumerate(bird_ids):
        bird_rows = frame.filter(pl.col(bird_column).cast(pl.String) == bird_id).sort(
            timestamp_column
        )
        unique_bird_rows = bird_rows.unique(
            subset=timestamp_column,
            keep="last",
            maintain_order=True,
        )
        bird = unique_bird_rows.tail(args.history_length)
        history_qa[bird_id] = {
            "available_rows": bird_rows.height,
            "duplicate_timestamps_dropped": bird_rows.height - unique_bird_rows.height,
            "history_rows_used": bird.height,
        }
        if bird.is_empty():
            continue
        species_values = bird["individual-taxon-canonical-name"].drop_nulls().unique()
        if species_values.len() != 1:
            raise ValueError(f"Bird {bird_id!r} does not have exactly one species")
        species = str(species_values[0])
        birdflow_species = species
        if args.birdflow_species_column is not None:
            birdflow_species_values = (
                bird[args.birdflow_species_column].drop_nulls().unique()
            )
            if birdflow_species_values.len() != 1:
                raise ValueError(
                    f"Bird {bird_id!r} does not have exactly one BirdFlow species"
                )
            birdflow_species = str(birdflow_species_values[0])
        history_timestamps = _python_datetimes(bird, timestamp_column)
        history_coarse = torch.tensor(
            bird["spatial_coarse_id"].cast(pl.Int64).to_numpy(),
            dtype=torch.long,
        )
        history_fine = torch.tensor(
            bird["spatial_fine_id"].cast(pl.Int64).to_numpy(),
            dtype=torch.long,
        )

        normalized_history_context: Tensor | None = None
        normalized_future_context: Tensor | None = None
        expected_timestamps = [
            history_timestamps[-1] + timedelta(hours=args.step_hours * (step + 1))
            for step in range(args.steps)
        ]
        if args.context_columns:
            normalized_history_context = normalize_context_frame(
                bird,
                args.context_columns,
                context_mean,
                context_scale,
            )
            if forecast_frame is not None:
                normalized_future_context = forecast_context_for_bird(
                    forecast_frame,
                    bird_id=bird_id,
                    expected_timestamps=expected_timestamps,
                    bird_column=bird_column,
                    timestamp_column=timestamp_column,
                    context_columns=args.context_columns,
                    mean=context_mean,
                    scale=context_scale,
                )
            elif args.future_context_policy == "last_observed":
                normalized_future_context = normalized_history_context[-1:].repeat(
                    args.steps,
                    1,
                )
            else:
                raise ValueError(
                    "Context-enabled rollout requires --forecast-context-path or "
                    "--future-context-policy last_observed"
                )

        bird_seed = args.seed + bird_index * args.num_samples
        rollout = rollout_trajectories(
            predictor,
            tokenizer,
            history_coarse,
            history_fine,
            history_timestamps,
            species=birdflow_species,
            birdflow_prior=prior,
            normalized_history_context=normalized_history_context,
            normalized_future_context=normalized_future_context,
            config=TrajectoryRolloutConfig(
                steps=args.steps,
                num_samples=args.num_samples,
                step_hours=args.step_hours,
                temperature=args.temperature,
                top_k=args.top_k,
                seed=bird_seed,
                batch_size=args.rollout_batch_size,
            ),
            device=device,
        )
        anchor = bird.row(-1, named=True)
        for sample_index, sample_seed in enumerate(rollout.sample_seeds):
            if not args.no_anchor:
                result_rows.append(
                    {
                        "bird_id": bird_id,
                        "species": species,
                        "birdflow_species": birdflow_species,
                        "sample_id": sample_index,
                        "sample_seed": sample_seed,
                        "step": 0,
                        "timestamp": history_timestamps[-1],
                        "week": history_timestamps[-1].isocalendar().week,
                        "spatial_coarse_id": int(history_coarse[-1]),
                        "spatial_fine_id": int(history_fine[-1]),
                        "latitude": float(anchor["location-lat"]),
                        "longitude": float(anchor["location-long"]),
                        "is_observed": True,
                    }
                )
            for step_index, timestamp in enumerate(rollout.timestamps):
                result_rows.append(
                    {
                        "bird_id": bird_id,
                        "species": species,
                        "birdflow_species": birdflow_species,
                        "sample_id": sample_index,
                        "sample_seed": sample_seed,
                        "step": step_index + 1,
                        "timestamp": timestamp,
                        "week": timestamp.isocalendar().week,
                        "spatial_coarse_id": int(
                            rollout.coarse_ids[sample_index, step_index]
                        ),
                        "spatial_fine_id": int(
                            rollout.fine_ids[sample_index, step_index]
                        ),
                        "latitude": float(rollout.latitude[sample_index, step_index]),
                        "longitude": float(rollout.longitude[sample_index, step_index]),
                        "is_observed": False,
                    }
                )

    output = write_table(
        pl.DataFrame(result_rows).sort(["bird_id", "sample_id", "step"]),
        args.output_path,
    )
    input_paths = [Path(args.data_path)]
    if args.birdflow_prior is not None:
        input_paths.append(Path(args.birdflow_prior))
    if args.forecast_context_path is not None:
        input_paths.append(Path(args.forecast_context_path))
    if statistics_path is not None:
        input_paths.append(statistics_path)
    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "inputs": [_path_record(path) for path in input_paths],
        "predictor": [
            _path_record(predictor_dir / predictor.config_name),
            _path_record(predictor_dir / predictor.weights_name),
        ],
        "tokenizer": [
            _path_record(tokenizer_dir / tokenizer.config_name),
            _path_record(tokenizer_dir / tokenizer.weights_name),
        ],
        "artifact": _path_record(output),
        "birds": bird_ids,
        "history_qa": history_qa,
        "steps": args.steps,
        "num_samples_per_bird": args.num_samples,
        "rollout_batch_size": args.rollout_batch_size,
        "step_hours": args.step_hours,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "seed": args.seed,
        "context_columns": args.context_columns,
        "birdflow_species_column": args.birdflow_species_column,
        "future_context_source": (
            "forecast_table"
            if args.forecast_context_path is not None
            else args.future_context_policy
        ),
        "leakage_rule": (
            "No future target token or coordinate is read. Exogenous context is "
            "appended only after sampling the token at its timestamp."
        ),
    }
    provenance_path = output.with_suffix(output.suffix + ".provenance.json")
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Saved {len(bird_ids)} birds x {args.num_samples} samples x "
        f"{args.steps} steps to {output}"
    )
    print(f"Saved rollout provenance to {provenance_path}")


if __name__ == "__main__":
    main()
