#!/usr/bin/env python3
"""Validate a fitted circular BirdFlow HDF5 model against a frozen config."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _scalar(dataset: h5py.Dataset) -> Any:
    value = dataset[()]
    return value.item() if hasattr(value, "item") else value


def _decode(value: Any) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else str(value)


def validate_birdflow_hdf(
    input_path: str | Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    """Validate structure, fitted mass, flow continuity, losses, and parameters."""
    input_path = Path(input_path).resolve()
    model_config = config["model"]
    expected_hyperparameters = config["training"]["hyperparameters"]
    week_count = int(model_config["week_count"])
    active_cells = int(model_config["active_cells"])
    if input_path.name != model_config["filename"]:
        raise ValueError(
            f"Input filename {input_path.name!r} does not match the frozen config"
        )

    with h5py.File(input_path, "r") as model:
        required = {
            "dates",
            "distr",
            "geom",
            "marginals",
            "metadata",
            "species",
        }
        missing = required.difference(model)
        if missing:
            raise ValueError(f"BirdFlow HDF5 is missing groups: {sorted(missing)}")
        if "distances" in model:
            raise ValueError("Fitted BirdFlow HDF5 unexpectedly retains distances")

        distributions = np.asarray(model["distr"], dtype=np.float64)
        dynamic_mask = np.asarray(model["geom/dynamic_mask"], dtype=bool)
        expected_shape = (active_cells, week_count + 1)
        if distributions.shape != expected_shape:
            raise ValueError(
                f"distr has shape {distributions.shape}, expected {expected_shape}"
            )
        if dynamic_mask.shape != expected_shape:
            raise ValueError(
                "dynamic mask has shape "
                f"{dynamic_mask.shape}, expected {expected_shape}"
            )
        if not np.array_equal(distributions[:, 0], distributions[:, -1]):
            raise ValueError("Circular input does not repeat the first distribution")
        if not np.array_equal(dynamic_mask[:, 0], dynamic_mask[:, -1]):
            raise ValueError("Circular input does not repeat the first dynamic mask")

        dates = np.asarray(model["dates"])
        date_fields = dates.dtype.names or ()
        if dates.shape != (week_count + 1,) or "date" not in date_fields:
            raise ValueError("dates must contain week_count + 1 structured rows")
        date_values = [_decode(value) for value in dates["date"]]
        if date_values[0] != date_values[-1]:
            raise ValueError("Circular input does not repeat the first date")
        if len(set(date_values)) != week_count:
            raise ValueError("dates do not contain the expected unique weeks")

        marginals: list[np.ndarray] = []
        marginal_sums: list[float] = []
        marginal_minima: list[float] = []
        observation_row_l1: list[float] = []
        observation_column_l1: list[float] = []
        for week in range(week_count):
            name = f"Week{week + 1}_to_{week + 2}"
            if name not in model["marginals"]:
                raise ValueError(f"Missing marginal {name}")
            marginal = np.asarray(model[f"marginals/{name}"], dtype=np.float64)
            expected_marginal_shape = (
                int(dynamic_mask[:, week].sum()),
                int(dynamic_mask[:, week + 1].sum()),
            )
            if marginal.shape != expected_marginal_shape:
                raise ValueError(
                    f"{name} has shape {marginal.shape}, "
                    f"expected {expected_marginal_shape}"
                )
            if not np.isfinite(marginal).all() or np.any(marginal < 0.0):
                raise ValueError(f"{name} contains invalid probability mass")
            total = float(marginal.sum())
            if not np.isclose(total, 1.0, rtol=1e-5, atol=1e-5):
                raise ValueError(f"{name} probability mass sums to {total}")
            source = distributions[:, week][dynamic_mask[:, week]]
            destination = distributions[:, week + 1][dynamic_mask[:, week + 1]]
            marginal_sums.append(total)
            marginal_minima.append(float(marginal.min()))
            observation_row_l1.append(float(np.abs(marginal.sum(1) - source).sum()))
            observation_column_l1.append(
                float(np.abs(marginal.sum(0) - destination).sum())
            )
            marginals.append(marginal)
        if len(model["marginals"]) != week_count:
            raise ValueError("marginals contains unexpected datasets")

        continuity_l1 = [
            float(np.abs(marginals[week].sum(0) - marginals[week + 1].sum(1)).sum())
            for week in range(week_count - 1)
        ]
        if max(continuity_l1) > 1e-5:
            raise ValueError("Non-circular adjacent marginals are not flow-continuous")
        circular_l1 = float(np.abs(marginals[-1].sum(0) - marginals[0].sum(1)).sum())

        actual_hyperparameters = {
            name: _scalar(model[f"metadata/hyperparameters/{name}"])
            for name in model["metadata/hyperparameters"]
        }
        if set(actual_hyperparameters) != set(expected_hyperparameters):
            raise ValueError("Stored hyperparameter names do not match the config")
        for name, expected in expected_hyperparameters.items():
            actual = actual_hyperparameters[name]
            if isinstance(expected, bool):
                matches = bool(actual) is expected
            else:
                matches = bool(
                    np.isclose(float(actual), float(expected), rtol=0.0, atol=1e-12)
                )
            if not matches:
                raise ValueError(
                    f"Stored hyperparameter {name}={actual!r}, expected {expected!r}"
                )

        losses = {
            name: np.asarray(model[f"metadata/loss_values/{name}"], dtype=np.float64)
            for name in model["metadata/loss_values"]
        }
        training_steps = int(expected_hyperparameters["training_steps"])
        if set(losses) != {"total", "obs", "dist", "ent"}:
            raise ValueError("Stored loss component names are unexpected")
        if any(values.shape != (training_steps,) for values in losses.values()):
            raise ValueError("Stored loss curves do not match training_steps")
        if any(not np.isfinite(values).all() for values in losses.values()):
            raise ValueError("Stored loss curves contain non-finite values")
        if not losses["total"][-1] < losses["total"][0]:
            raise ValueError("Total training loss did not decrease")

    return {
        "active_cells": active_cells,
        "unique_weeks": week_count,
        "circular_distribution_columns": week_count + 1,
        "marginal_count": len(marginals),
        "marginal_sum_range": [min(marginal_sums), max(marginal_sums)],
        "marginal_minimum": min(marginal_minima),
        "noncircular_flow_continuity_l1_max": max(continuity_l1),
        "circular_endpoint_l1": circular_l1,
        "observation_row_l1_range": [
            min(observation_row_l1),
            max(observation_row_l1),
        ],
        "observation_column_l1_range": [
            min(observation_column_l1),
            max(observation_column_l1),
        ],
        "hyperparameters": actual_hyperparameters,
        "loss_steps": training_steps,
        "loss_initial": {name: float(values[0]) for name, values in losses.items()},
        "loss_final": {name: float(values[-1]) for name, values in losses.items()},
        "loss_total_decreased": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate a fitted circular BirdFlow HDF5 model."
    )
    parser.add_argument("--input-path", required=True)
    parser.add_argument("--config-path", required=True)
    parser.add_argument("--output-path", required=True)
    args = parser.parse_args()

    input_path = Path(args.input_path).resolve()
    config_path = Path(args.config_path).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    qa = validate_birdflow_hdf(input_path, config)
    payload = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_TRACKING_FREE_LOO_MODEL_REBUILT",
        "config": _record(config_path),
        "artifact": _record(input_path),
        "qa": qa,
        "official_100km_calibration": config["official_100km_calibration"],
    }
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Validated BirdFlow model and saved {output_path}")


if __name__ == "__main__":
    main()
