#!/usr/bin/env python3
"""Score frozen M7 gaps and persist independently recomputable token metrics."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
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
from torch.nn import functional as F

from scripts.build_m7_token_benchmark import stable_observation_ids
from scripts.evaluate_m6_token_prediction import (
    _context_statistics,
    _metric_block,
    _read_frame,
    _record,
    _score_gap,
)
from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_prediction_data import PredictionColumns
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor


def _token_metric_rows(
    logits: Tensor,
    targets: Tensor,
    *,
    level: str,
    bird_id: str,
    gap_steps: int,
    observation_ids: list[str],
) -> list[dict[str, Any]]:
    probabilities = F.softmax(logits.float(), dim=-1)
    predictions = probabilities.argmax(dim=-1)
    confidence = probabilities.max(dim=-1).values
    target_probability = probabilities.gather(1, targets[:, None]).squeeze(1)
    brier = probabilities.square().sum(dim=-1) - 2.0 * target_probability + 1.0
    nll = -target_probability.clamp_min(1e-12).log()
    rows: list[dict[str, Any]] = []
    for offset in range(targets.numel()):
        rows.append(
            {
                "bird_id": bird_id,
                "gap_steps": gap_steps,
                "gap_token_offset": offset + 1,
                "observation_id": observation_ids[offset],
                "level": level,
                "target_id": int(targets[offset]),
                "prediction_id": int(predictions[offset]),
                "correct": bool(predictions[offset] == targets[offset]),
                "confidence": float(confidence[offset]),
                "target_probability": float(target_probability[offset]),
                "nll": float(nll[offset]),
                "brier_score": float(brier[offset]),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--seed", type=int, required=True)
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
    model = (
        HierarchicalTrajectoryPredictor.from_pretrained(model_dir, map_location=device)
        .to(device)
        .eval()
    )
    if model.config.context_dim != len(args.context_columns):
        raise ValueError("Checkpoint context_dim does not match --context-columns")
    if model.config.use_birdflow_context != bool(args.birdflow_prior):
        raise ValueError("Checkpoint and BirdFlow-prior treatment roles disagree")
    prior_path = Path(args.birdflow_prior) if args.birdflow_prior else None
    prior = BirdFlowPrior.from_npz(prior_path) if prior_path else None
    context_mean, context_scale = _context_statistics(
        metrics_path, args.context_columns
    )

    frame = _read_frame(data_path).with_columns(
        pl.col("individual-local-identifier").cast(pl.String)
    )
    frame = frame.with_columns(stable_observation_ids(frame))
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    bird_column = "individual-local-identifier"
    test_ids = set(benchmark["split"]["external_test_bird_ids"])
    groups = {
        str(group[bird_column][0]): group
        for group in frame.filter(pl.col(bird_column).is_in(test_ids))
        .sort([bird_column, "timestamp"])
        .partition_by(bird_column, maintain_order=True)
    }
    if set(groups) != test_ids:
        raise ValueError("Not every frozen external-test bird is in encoded data")

    columns = PredictionColumns(species=args.species_column)
    by_horizon: dict[int, list[tuple[Tensor, Tensor, Tensor, Tensor]]] = defaultdict(
        list
    )
    all_scores: list[tuple[Tensor, Tensor, Tensor, Tensor]] = []
    per_bird_gap: list[dict[str, Any]] = []
    token_scores: list[dict[str, Any]] = []
    for gap in benchmark["continuous_gap_masks"]:
        bird_id = str(gap["bird_id"])
        if bird_id not in test_ids:
            raise ValueError(f"Frozen gap is outside external test: {bird_id}")
        group = groups[bird_id]
        first_hidden = int(gap["first_hidden_index"])
        last_hidden = int(gap["last_hidden_index"])
        observation_ids = [
            str(value)
            for value in group["m7_observation_id"][
                first_hidden : last_hidden + 1
            ].to_list()
        ]
        if observation_ids != list(gap["hidden_event_ids"]):
            raise RuntimeError(f"Frozen observation IDs drifted for {bird_id}")
        scored = _score_gap(
            model,
            group,
            gap,
            prior=prior,
            columns=columns,
            context_columns=args.context_columns,
            context_mean=context_mean,
            context_scale=context_scale,
            device=device,
        )
        gap_steps = int(gap["gap_steps"])
        by_horizon[gap_steps].append(scored)
        all_scores.append(scored)
        coarse_logits, coarse_targets, fine_logits, fine_targets = scored
        coarse = _metric_block(coarse_logits, coarse_targets)
        fine = _metric_block(fine_logits, fine_targets)
        per_bird_gap.append(
            {
                "bird_id": bird_id,
                "gap_steps": gap_steps,
                "token_count": int(coarse_targets.numel()),
                "coarse": coarse,
                "fine": fine,
                "joint_nll": coarse["nll"] + fine["nll"],
            }
        )
        token_scores.extend(
            _token_metric_rows(
                coarse_logits,
                coarse_targets,
                level="S1",
                bird_id=bird_id,
                gap_steps=gap_steps,
                observation_ids=observation_ids,
            )
        )
        token_scores.extend(
            _token_metric_rows(
                fine_logits,
                fine_targets,
                level="S2",
                bird_id=bird_id,
                gap_steps=gap_steps,
                observation_ids=observation_ids,
            )
        )

    def aggregate(
        values: list[tuple[Tensor, Tensor, Tensor, Tensor]],
    ) -> dict[str, Any]:
        coarse_logits = torch.cat([value[0] for value in values])
        coarse_targets = torch.cat([value[1] for value in values])
        fine_logits = torch.cat([value[2] for value in values])
        fine_targets = torch.cat([value[3] for value in values])
        coarse = _metric_block(coarse_logits, coarse_targets)
        fine = _metric_block(fine_logits, fine_targets)
        return {
            "bird_count": len({row["bird_id"] for row in per_bird_gap}),
            "gap_count": len(values),
            "token_count": int(coarse_targets.numel()),
            "coarse": coarse,
            "fine": fine,
            "joint_nll": coarse["nll"] + fine["nll"],
        }

    aggregate_by_horizon = {
        str(gap_steps): aggregate(values)
        for gap_steps, values in sorted(by_horizon.items())
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "milestone": "M7",
        "evaluation": "causal_teacher_forced_frozen_external_gaps",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "model_name": args.model_name,
        "seed": args.seed,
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
            "The right anchor is excluded. Earlier hidden tokens are teacher-forced "
            "only to evaluate the causal autoregressive likelihood of a multi-step gap."
        ),
        "aggregate_overall": aggregate(all_scores),
        "aggregate_by_gap_steps": aggregate_by_horizon,
        "per_bird_gap": per_bird_gap,
        "token_scores": token_scores,
    }
    output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload["aggregate_overall"], indent=2))
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
