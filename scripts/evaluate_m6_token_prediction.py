#!/usr/bin/env python3
"""Evaluate frozen M6 gaps with causal, teacher-forced token likelihoods."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch
from torch import Tensor

from src.evaluation.token_metrics import (
    brier_score,
    expected_calibration_error,
    token_nll,
    topk_accuracy,
)
from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_prediction_data import (
    PredictionColumns,
    TrajectoryPredictionDataset,
)
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _read_frame(path: Path) -> pl.DataFrame:
    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path, try_parse_dates=True)


def _context_statistics(
    metrics_path: Path | None,
    context_columns: list[str],
) -> tuple[Tensor | None, Tensor | None]:
    if not context_columns:
        return None, None
    if metrics_path is None:
        raise ValueError("--training-metrics is required when context columns are used")
    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    mean = payload.get("context_mean")
    scale = payload.get("context_scale")
    if mean is None or scale is None:
        raise ValueError("Training metrics do not contain context_mean/context_scale")
    return torch.tensor(mean, dtype=torch.float32), torch.tensor(
        scale, dtype=torch.float32
    )


def _metric_block(logits: Tensor, targets: Tensor) -> dict[str, float]:
    vocabulary_size = logits.shape[-1]
    topk = topk_accuracy(
        logits, targets, ks=(1, min(5, vocabulary_size), min(10, vocabulary_size))
    )
    return {
        "nll": float(token_nll(logits, targets)),
        "top1_accuracy": topk[1],
        "top5_accuracy": topk[min(5, vocabulary_size)],
        "top10_accuracy": topk[min(10, vocabulary_size)],
        "brier_score": float(brier_score(logits, targets)),
        "ece_15": float(expected_calibration_error(logits, targets, bins=15)),
    }


@torch.no_grad()
def _score_gap(
    model: HierarchicalTrajectoryPredictor,
    group: pl.DataFrame,
    gap: dict[str, Any],
    *,
    prior: BirdFlowPrior | None,
    columns: PredictionColumns,
    context_columns: list[str],
    context_mean: Tensor | None,
    context_scale: Tensor | None,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    last_hidden = int(gap["last_hidden_index"])
    gap_steps = int(gap["gap_steps"])
    causal_prefix = group.head(last_hidden + 1).tail(
        model.config.max_sequence_length + 1
    )
    dataset = TrajectoryPredictionDataset(
        causal_prefix,
        sequence_length=model.config.max_sequence_length,
        stride=model.config.max_sequence_length,
        min_sequence_length=1,
        context_columns=context_columns,
        context_mean=context_mean,
        context_scale=context_scale,
        birdflow_prior=prior,
        columns=columns,
    )
    if not dataset:
        raise ValueError(f"No causal sequence for gap {gap}")
    item = dataset[-1]
    padding_mask = item["padding_mask"].unsqueeze(0).to(device)
    valid_length = int((~padding_mask).sum())
    if gap_steps > valid_length:
        raise ValueError("Gap is longer than the model's available causal window")
    kwargs: dict[str, Tensor] = {}
    for name in ("context", "birdflow_context", "birdflow_coarse_prior"):
        value = item.get(name)
        if isinstance(value, Tensor):
            kwargs[name] = value.unsqueeze(0).to(device)
    coarse_targets = item["coarse_targets"].unsqueeze(0).to(device)
    fine_targets = item["fine_targets"].unsqueeze(0).to(device)
    output = model(
        item["coarse_ids"].unsqueeze(0).to(device),
        item["fine_ids"].unsqueeze(0).to(device),
        padding_mask=padding_mask,
        coarse_targets=coarse_targets,
        fine_targets=fine_targets,
        **kwargs,
    )
    selected = slice(valid_length - gap_steps, valid_length)
    return (
        output.coarse_logits[0, selected].float().cpu(),
        coarse_targets[0, selected].long().cpu(),
        output.fine_logits[0, selected].float().cpu(),
        fine_targets[0, selected].long().cpu(),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--training-fraction", type=float, required=True)
    parser.add_argument("--birdflow-prior")
    parser.add_argument("--species-column", default="birdflow_species")
    parser.add_argument("--context-columns", nargs="*", default=[])
    parser.add_argument("--training-metrics")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model_dir = Path(args.model_dir)
    data_path = Path(args.data_path)
    benchmark_path = Path(args.benchmark)
    metrics_path = Path(args.training_metrics) if args.training_metrics else None

    model = HierarchicalTrajectoryPredictor.from_pretrained(
        model_dir, map_location=device
    ).to(device).eval()
    if model.config.context_dim != len(args.context_columns):
        raise ValueError("Checkpoint context_dim does not match --context-columns")
    if model.config.use_birdflow_context and not args.birdflow_prior:
        raise ValueError("BirdFlow checkpoint requires --birdflow-prior")
    if not model.config.use_birdflow_context and args.birdflow_prior:
        raise ValueError(
            "Observation-only checkpoint must not receive a BirdFlow prior"
        )
    prior_path = Path(args.birdflow_prior) if args.birdflow_prior else None
    prior = BirdFlowPrior.from_npz(prior_path) if prior_path else None
    context_mean, context_scale = _context_statistics(
        metrics_path, args.context_columns
    )

    frame = _read_frame(data_path)
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    bird_column = "individual-local-identifier"
    test_ids = set(benchmark["split"]["external_test_bird_ids"])
    groups = {
        str(group[bird_column][0]): group
        for group in frame.filter(pl.col(bird_column).cast(pl.String).is_in(test_ids))
        .sort([bird_column, "timestamp"])
        .partition_by(bird_column, maintain_order=True)
    }
    columns = PredictionColumns(species=args.species_column)
    by_horizon: dict[int, list[tuple[Tensor, Tensor, Tensor, Tensor]]] = defaultdict(
        list
    )
    rows: list[dict[str, Any]] = []
    for gap in benchmark["continuous_gap_masks"]:
        bird_id = str(gap["bird_id"])
        if bird_id not in test_ids or bird_id not in groups:
            raise ValueError(f"Frozen gap bird is absent from external test: {bird_id}")
        scored = _score_gap(
            model,
            groups[bird_id],
            gap,
            prior=prior,
            columns=columns,
            context_columns=args.context_columns,
            context_mean=context_mean,
            context_scale=context_scale,
            device=device,
        )
        by_horizon[int(gap["gap_steps"])].append(scored)
        coarse_logits, coarse_targets, fine_logits, fine_targets = scored
        rows.append(
            {
                "bird_id": bird_id,
                "gap_steps": int(gap["gap_steps"]),
                "token_count": int(coarse_targets.numel()),
                "coarse_nll": float(token_nll(coarse_logits, coarse_targets)),
                "fine_nll": float(token_nll(fine_logits, fine_targets)),
                "joint_nll": float(
                    token_nll(coarse_logits, coarse_targets)
                    + token_nll(fine_logits, fine_targets)
                ),
            }
        )

    aggregate: dict[str, Any] = {}
    for gap_steps, values in sorted(by_horizon.items()):
        coarse_logits = torch.cat([value[0] for value in values])
        coarse_targets = torch.cat([value[1] for value in values])
        fine_logits = torch.cat([value[2] for value in values])
        fine_targets = torch.cat([value[3] for value in values])
        coarse = _metric_block(coarse_logits, coarse_targets)
        fine = _metric_block(fine_logits, fine_targets)
        aggregate[str(gap_steps)] = {
            "bird_count": len(values),
            "token_count": int(coarse_targets.numel()),
            "coarse": coarse,
            "fine": fine,
            "joint_nll": coarse["nll"] + fine["nll"],
        }

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "milestone": "M6",
        "evaluation": "causal_teacher_forced_gap_token_likelihood",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_name,
        "seed": args.seed,
        "training_fraction": args.training_fraction,
        "device": str(device),
        "inputs": {
            "model_weights": _record(model_dir / model.weights_name),
            "model_config": _record(model_dir / model.config_name),
            "data": _record(data_path),
            "benchmark": _record(benchmark_path),
            "birdflow_prior": _record(prior_path) if prior_path else None,
            "training_metrics": _record(metrics_path) if metrics_path else None,
        },
        "method_note": (
            "For an h-step frozen gap, the right anchor is excluded. The true hidden "
            "token sequence is scored by the causal autoregressive factorization; "
            "prior hidden tokens are teacher-forced only as required to compute "
            "sequence NLL."
        ),
        "aggregate_by_gap_steps": aggregate,
        "per_bird_gap": rows,
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(aggregate, indent=2))
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
