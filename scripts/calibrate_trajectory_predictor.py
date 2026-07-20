#!/usr/bin/env python3
"""Fit leakage-safe S1/S2 temperature scaling on internal calibration birds."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_prediction_data import (
    PredictionColumns,
    TrajectoryPredictionDataset,
)
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor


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


def _read_frame(path: Path) -> pl.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path, try_parse_dates=True)


def _fit_temperature(logits: Tensor, targets: Tensor) -> float:
    logits = logits.double()
    targets = targets.long()
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=0.25,
        max_iter=100,
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = F.cross_entropy(logits / temperature, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_temperature.detach().exp().clamp(0.05, 20.0))
    if not math.isfinite(temperature):
        raise RuntimeError("temperature optimization produced a non-finite value")
    return temperature


def _expected_calibration_error(
    logits: Tensor,
    targets: Tensor,
    *,
    bins: int = 15,
) -> float:
    probabilities = F.softmax(logits.float(), dim=-1)
    confidence, prediction = probabilities.max(dim=-1)
    correct = prediction.eq(targets).float()
    result = torch.zeros((), dtype=torch.float32)
    boundaries = torch.linspace(0.0, 1.0, bins + 1)
    for lower, upper in zip(boundaries[:-1], boundaries[1:], strict=True):
        selected = (confidence > lower) & (confidence <= upper)
        if selected.any():
            weight = selected.float().mean()
            result += (
                weight * (confidence[selected].mean() - correct[selected].mean()).abs()
            )
    return float(result)


def _metrics(logits: Tensor, targets: Tensor, temperature: float) -> dict[str, float]:
    scaled = logits.float() / temperature
    probabilities = F.softmax(scaled, dim=-1)
    confidence, prediction = probabilities.max(dim=-1)
    target_probability = probabilities.gather(1, targets[:, None]).squeeze(1)
    return {
        "temperature": temperature,
        "nll": float(F.cross_entropy(scaled, targets)),
        "top1_accuracy": float(prediction.eq(targets).float().mean()),
        "mean_confidence": float(confidence.mean()),
        "mean_target_probability": float(target_probability.mean()),
        "ece_15": _expected_calibration_error(scaled, targets),
    }


@torch.no_grad()
def _collect_logits(
    model: HierarchicalTrajectoryPredictor,
    loader: DataLoader,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    model = model.to(device).eval()
    coarse_logits: list[Tensor] = []
    coarse_targets: list[Tensor] = []
    fine_logits: list[Tensor] = []
    fine_targets: list[Tensor] = []
    for batch in loader:
        padding_mask = batch["padding_mask"].to(device)
        kwargs: dict[str, Tensor] = {}
        for name in (
            "context",
            "birdflow_context",
            "birdflow_coarse_prior",
        ):
            value = batch.get(name)
            if isinstance(value, Tensor):
                kwargs[name] = value.to(device)
        output = model(
            batch["coarse_ids"].to(device),
            batch["fine_ids"].to(device),
            padding_mask=padding_mask,
            coarse_targets=batch["coarse_targets"].to(device),
            fine_targets=batch["fine_targets"].to(device),
            **kwargs,
        )
        valid = ~padding_mask
        coarse_logits.append(output.coarse_logits[valid].float().cpu())
        coarse_targets.append(batch["coarse_targets"][valid.cpu()].long())
        fine_logits.append(output.fine_logits[valid].float().cpu())
        fine_targets.append(batch["fine_targets"][valid.cpu()].long())
    return (
        torch.cat(coarse_logits),
        torch.cat(coarse_targets),
        torch.cat(fine_logits),
        torch.cat(fine_targets),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-dir", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--birdflow-prior", default=None)
    parser.add_argument("--species-column", default="individual-taxon-canonical-name")
    parser.add_argument("--source-checkpoint-name", default="best")
    parser.add_argument("--output-checkpoint-name", default="calibrated")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--development-only",
        action="store_true",
        help=(
            "Require the exact physically isolated development input used in training."
        ),
    )
    args = parser.parse_args()

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    stage_dir = Path(args.stage_dir)
    metrics_path = stage_dir / "training_metrics.json"
    training_metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    calibration_ids = [str(item) for item in training_metrics["validation_bird_ids"]]
    test_ids = [str(item) for item in training_metrics.get("test_bird_ids", [])]
    if not calibration_ids:
        raise ValueError("training metrics do not contain calibration bird IDs")
    overlap = set(calibration_ids).intersection(test_ids)
    if overlap:
        raise RuntimeError(f"Calibration/test bird overlap: {sorted(overlap)}")
    if args.development_only:
        if training_metrics.get("development_only") is not True or test_ids:
            raise RuntimeError("Training metrics do not prove development-only input")

    data_path = Path(args.data_path)
    frame = _read_frame(data_path)
    if args.development_only:
        expected_data = training_metrics["inputs"][0]
        actual_data = _path_record(data_path)
        if (
            expected_data.get("bytes") != actual_data["bytes"]
            or expected_data.get("sha256") != actual_data["sha256"]
        ):
            raise RuntimeError("Calibration input differs from the training input")
        if "cohort_role" not in frame.columns:
            raise RuntimeError("Development-only calibration input lacks cohort_role")
        roles = set(frame["cohort_role"].drop_nulls().to_list())
        if not roles or not roles.issubset({"training", "calibration"}):
            raise RuntimeError(f"Calibration input contains forbidden roles: {roles}")
    bird_column = "individual-local-identifier"
    calibration_frame = frame.filter(
        pl.col(bird_column).cast(pl.String).is_in(calibration_ids)
    )
    present = set(
        str(item)
        for item in calibration_frame[bird_column].drop_nulls().unique().to_list()
    )
    if present != set(calibration_ids):
        raise ValueError("not every calibration bird is present in the data")

    prior = None
    if args.birdflow_prior is not None:
        prior = BirdFlowPrior.from_npz(
            args.birdflow_prior,
            strict=bool(training_metrics.get("strict_birdflow_prior", False)),
            transition_weight=float(
                training_metrics.get("birdflow_transition_weight", 0.5)
            ),
        )
    context_columns = training_metrics.get("context_columns", [])
    context_mean = torch.tensor(training_metrics.get("context_mean", []))
    context_scale = torch.tensor(training_metrics.get("context_scale", []))
    train_args = training_metrics["arguments"]
    dataset = TrajectoryPredictionDataset(
        calibration_frame,
        sequence_length=int(train_args["sequence_length"]),
        stride=int(train_args["stride"]),
        min_sequence_length=int(train_args["min_sequence_length"]),
        context_columns=context_columns,
        context_mean=context_mean,
        context_scale=context_scale,
        birdflow_prior=prior,
        columns=PredictionColumns(species=args.species_column),
        sequence_group_column=training_metrics.get("sequence_group_column"),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    source_dir = stage_dir / args.source_checkpoint_name
    model = HierarchicalTrajectoryPredictor.from_pretrained(source_dir)
    coarse_logits, coarse_targets, fine_logits, fine_targets = _collect_logits(
        model,
        loader,
        device,
    )
    coarse_temperature = _fit_temperature(coarse_logits, coarse_targets)
    fine_temperature = _fit_temperature(fine_logits, fine_targets)
    before = {
        "coarse": _metrics(coarse_logits, coarse_targets, 1.0),
        "fine": _metrics(fine_logits, fine_targets, 1.0),
    }
    after = {
        "coarse": _metrics(coarse_logits, coarse_targets, coarse_temperature),
        "fine": _metrics(fine_logits, fine_targets, fine_temperature),
    }
    model.config.coarse_temperature = coarse_temperature
    model.config.fine_temperature = fine_temperature
    output_dir = model.save_pretrained(stage_dir / args.output_checkpoint_name)

    input_paths = [data_path, metrics_path, source_dir / model.weights_name]
    if args.birdflow_prior is not None:
        input_paths.append(Path(args.birdflow_prior))
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "calibration_partition": "internal held-out birds",
        "temperature_objective": (
            "Separate global S1 and S2 token-level cross-entropy minima on all "
            "valid calibration-window tokens."
        ),
        "temperature_constraints": [0.05, 20.0],
        "calibration_bird_ids": calibration_ids,
        "test_bird_ids_excluded": test_ids,
        "bird_overlap": sorted(overlap),
        "calibration_rows": calibration_frame.height,
        "calibration_windows": len(dataset),
        "calibration_tokens": int(coarse_targets.numel()),
        "before": before,
        "after": after,
        "joint_nll_before": before["coarse"]["nll"] + before["fine"]["nll"],
        "joint_nll_after": after["coarse"]["nll"] + after["fine"]["nll"],
        "arguments": vars(args),
        "inputs": [_path_record(path) for path in input_paths],
        "checkpoint": [
            _path_record(output_dir / model.config_name),
            _path_record(output_dir / model.weights_name),
        ],
    }
    (stage_dir / "calibration_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Saved calibrated checkpoint to {output_dir}; "
        f"T_S1={coarse_temperature:.3f}, T_S2={fine_temperature:.3f}, "
        f"joint NLL {summary['joint_nll_before']:.4f} -> "
        f"{summary['joint_nll_after']:.4f}"
    )


if __name__ == "__main__":
    main()
