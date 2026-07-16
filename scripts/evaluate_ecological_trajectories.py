#!/usr/bin/env python3
"""Evaluate multiple trajectory models on one exact held-out target set."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from src.evaluation.trajectory_metrics import (
    EvaluationConfig,
    EvaluationTables,
    assert_fair_prediction_targets,
    evaluate_trajectory_samples,
)


def read_table(path: str | Path) -> pl.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path, try_parse_dates=True)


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


def _rename_first(
    frame: pl.DataFrame,
    target: str,
    candidates: tuple[str, ...],
) -> pl.DataFrame:
    if target in frame.columns:
        return frame
    for candidate in candidates:
        if candidate in frame.columns:
            return frame.rename({candidate: target})
    return frame


def normalize_observations(frame: pl.DataFrame) -> pl.DataFrame:
    """Normalize Movebank or M3-style truth columns without resampling time."""
    frame = _rename_first(
        frame,
        "bird_id",
        ("individual-local-identifier", "individual_id"),
    )
    frame = _rename_first(frame, "timestamp", ("datetime",))
    frame = _rename_first(frame, "latitude", ("location-lat", "lat"))
    frame = _rename_first(frame, "longitude", ("location-long", "lon"))
    frame = _rename_first(
        frame,
        "species",
        ("individual-taxon-canonical-name",),
    )
    if "timestamp" in frame.columns and frame.schema["timestamp"] == pl.String:
        frame = frame.with_columns(pl.col("timestamp").str.to_datetime(strict=False))
    if "bird_id" in frame.columns:
        frame = frame.with_columns(pl.col("bird_id").cast(pl.String))
    return frame


def normalize_predictions(frame: pl.DataFrame) -> pl.DataFrame:
    """Normalize baseline aliases to the M3 sampled-trajectory contract."""
    frame = _rename_first(
        frame,
        "bird_id",
        ("individual-local-identifier", "individual_id"),
    )
    frame = _rename_first(frame, "timestamp", ("datetime",))
    frame = _rename_first(frame, "latitude", ("location-lat", "lat"))
    frame = _rename_first(frame, "longitude", ("location-long", "lon"))
    frame = _rename_first(
        frame,
        "species",
        ("individual-taxon-canonical-name",),
    )
    if "sample_id" not in frame.columns:
        frame = frame.with_columns(pl.lit(0, dtype=pl.Int64).alias("sample_id"))
    if "timestamp" in frame.columns and frame.schema["timestamp"] == pl.String:
        frame = frame.with_columns(pl.col("timestamp").str.to_datetime(strict=False))
    if "bird_id" in frame.columns:
        frame = frame.with_columns(pl.col("bird_id").cast(pl.String))
    return frame


def _parse_prediction(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("prediction must use NAME=PATH")
    name, raw_path = value.split("=", 1)
    name = name.strip()
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise argparse.ArgumentTypeError(
            "model name may contain only letters, numbers, dot, underscore, and dash"
        )
    path = Path(raw_path).expanduser()
    if not path.is_file():
        raise argparse.ArgumentTypeError(f"prediction file does not exist: {path}")
    return name, path


def _with_model(frame: pl.DataFrame, name: str) -> pl.DataFrame:
    return frame.with_columns(pl.lit(name).alias("model")).select(
        "model",
        *frame.columns,
    )


def _concat_tables(
    evaluated: dict[str, EvaluationTables],
    attribute: str,
) -> pl.DataFrame:
    frames = [
        _with_model(getattr(tables, attribute), name)
        for name, tables in evaluated.items()
    ]
    return pl.concat(frames, how="diagonal_relaxed")


def _write_outputs(
    evaluated: dict[str, EvaluationTables],
    output_dir: Path,
) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for name in (
        "summary",
        "point_errors",
        "by_horizon",
        "by_bird",
        "by_species",
        "calibration",
        "ecology",
        "occupancy",
    ):
        path = output_dir / f"{name}.parquet"
        _concat_tables(evaluated, name).write_parquet(path)
        outputs.append(path)
    summary = _concat_tables(evaluated, "summary")
    summary_csv = output_dir / "summary.csv"
    summary.write_csv(summary_csv)
    outputs.append(summary_csv)
    summary_json = output_dir / "summary.json"
    summary_json.write_text(
        json.dumps(
            summary.to_dicts(),
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )
    outputs.append(summary_json)
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Compare sampled migration trajectories using an identical held-out "
            "bird/timestamp/horizon target set."
        )
    )
    parser.add_argument("--observations", required=True)
    parser.add_argument(
        "--prediction",
        action="append",
        required=True,
        type=_parse_prediction,
        metavar="NAME=PATH",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--coverage-levels",
        nargs="+",
        type=float,
        default=(0.5, 0.95),
    )
    parser.add_argument("--stopover-speed-km-per-day", type=float, default=20.0)
    parser.add_argument("--min-stopover-steps", type=int, default=2)
    parser.add_argument("--bootstrap-replicates", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    args = parser.parse_args()

    prediction_specs: list[tuple[str, Path]] = args.prediction
    names = [name for name, _ in prediction_specs]
    if len(names) != len(set(names)):
        parser.error("prediction model names must be unique")

    observation_path = Path(args.observations)
    if not observation_path.is_file():
        parser.error(f"observation file does not exist: {observation_path}")
    observations = normalize_observations(read_table(observation_path))
    predictions = {
        name: normalize_predictions(read_table(path)) for name, path in prediction_specs
    }
    target_keys = assert_fair_prediction_targets(predictions)
    config = EvaluationConfig(
        coverage_levels=tuple(args.coverage_levels),
        stopover_speed_km_per_day=args.stopover_speed_km_per_day,
        min_stopover_steps=args.min_stopover_steps,
        bootstrap_replicates=args.bootstrap_replicates,
        bootstrap_seed=args.bootstrap_seed,
    )
    evaluated = {
        name: evaluate_trajectory_samples(table, observations, config=config)
        for name, table in predictions.items()
    }

    output_dir = Path(args.output_dir)
    outputs = _write_outputs(evaluated, output_dir)
    provenance = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "observations": _path_record(observation_path),
        "predictions": {name: _path_record(path) for name, path in prediction_specs},
        "target_key_count": len(target_keys),
        "target_definition": "exact bird_id + timestamp + forecast step",
        "coverage_levels": list(config.coverage_levels),
        "coverage_definition": (
            "empirical radial quantile around the spherical ensemble center"
        ),
        "stopover_speed_km_per_day": config.stopover_speed_km_per_day,
        "min_stopover_steps": config.min_stopover_steps,
        "bootstrap_replicates": config.bootstrap_replicates,
        "bootstrap_seed": config.bootstrap_seed,
        "confidence_interval": (
            "95% percentile bootstrap clustered at bird level; unavailable "
            "population aggregate rows are null"
        ),
        "main_probabilistic_score": "spherical energy score",
        "excluded_primary_metrics": {
            "minADE/minFDE": "biased by the number of Monte Carlo samples",
            "trajectory_log_likelihood": (
                "requires teacher-forced truth probabilities; never inferred "
                "from sampled-path frequency"
            ),
        },
        "outputs": [_path_record(path) for path in outputs],
    }
    provenance_path = output_dir / "evaluation_provenance.json"
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Evaluated {len(evaluated)} models on {len(target_keys)} exact targets "
        f"and saved results to {output_dir}"
    )


if __name__ == "__main__":
    main()
