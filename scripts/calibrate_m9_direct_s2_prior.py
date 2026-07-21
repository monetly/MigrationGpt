#!/usr/bin/env python3
"""Fit the additive M9 S2 BirdFlow scale on development birds only."""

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

from scripts.train_trajectory_predictor import load_trajectory_data
from src.models.birdflow import BirdFlowPrior
from src.models.birdflow_s2 import BirdFlowFinePrior, apply_birdflow_fine_prior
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


def _equal_bird_nll(
    logits: Tensor,
    targets: Tensor,
    bird_ids: list[str],
) -> Tensor:
    losses = F.cross_entropy(logits, targets, reduction="none")
    bird_losses = [
        losses[
            torch.tensor(
                [item == bird_id for item in bird_ids],
                dtype=torch.bool,
                device=losses.device,
            )
        ].mean()
        for bird_id in sorted(set(bird_ids))
    ]
    return torch.stack(bird_losses).mean()


def _objective(
    raw_logits: Tensor,
    fine_prior: Tensor,
    targets: Tensor,
    bird_ids: list[str],
    *,
    beta: float | Tensor,
    temperature: float,
) -> Tensor:
    adjusted = apply_birdflow_fine_prior(raw_logits, fine_prior, beta)
    return _equal_bird_nll(adjusted / temperature, targets, bird_ids)


def fit_beta(
    raw_logits: Tensor,
    fine_prior: Tensor,
    targets: Tensor,
    bird_ids: list[str],
    *,
    temperature: float,
    beta_max: float = 0.25,
) -> dict[str, float]:
    """Fit bounded beta and explicitly compare both closed boundaries."""
    if beta_max <= 0.0:
        raise ValueError("beta_max must be positive")
    if temperature <= 0.0:
        raise ValueError("temperature must be positive")
    if raw_logits.shape != fine_prior.shape:
        raise ValueError("raw_logits and fine_prior must have the same shape")
    if raw_logits.shape[0] != targets.numel() or targets.numel() != len(bird_ids):
        raise ValueError("logits, targets, and bird IDs must have the same length")

    logits64 = raw_logits.detach().double()
    prior64 = fine_prior.detach().double()
    targets = targets.detach().long()
    initial_fraction = 0.05 / beta_max
    raw_beta = torch.tensor(
        math.log(initial_fraction / (1.0 - initial_fraction)),
        dtype=torch.float64,
        requires_grad=True,
    )
    optimizer = torch.optim.LBFGS(
        [raw_beta],
        lr=0.25,
        max_iter=100,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        beta = beta_max * torch.sigmoid(raw_beta)
        loss = _objective(
            logits64,
            prior64,
            targets,
            bird_ids,
            beta=beta,
            temperature=temperature,
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    fitted = float(beta_max * torch.sigmoid(raw_beta.detach()))
    candidates = sorted({0.0, fitted, float(beta_max)})
    scored = [
        (
            float(
                _objective(
                    logits64,
                    prior64,
                    targets,
                    bird_ids,
                    beta=candidate,
                    temperature=temperature,
                )
            ),
            candidate,
        )
        for candidate in candidates
    ]
    best_loss = min(value[0] for value in scored)
    selected = min(
        candidate
        for loss, candidate in scored
        if loss <= best_loss + 1e-12
    )
    return {
        "beta": selected,
        "equal_bird_s2_nll": best_loss,
        "interior_beta": fitted,
        "beta_zero_nll": next(loss for loss, beta in scored if beta == 0.0),
        "beta_max_nll": next(loss for loss, beta in scored if beta == beta_max),
    }


def _ece(logits: Tensor, targets: Tensor, bins: int = 15) -> float:
    probabilities = F.softmax(logits.float(), dim=-1)
    confidence, prediction = probabilities.max(dim=-1)
    correct = prediction.eq(targets).float()
    result = torch.tensor(0.0)
    boundaries = torch.linspace(0.0, 1.0, bins + 1)
    for index in range(bins):
        lower = boundaries[index]
        upper = boundaries[index + 1]
        selected = (confidence > lower) & (confidence <= upper)
        if selected.any():
            weight = selected.float().mean()
            result += weight * (
                confidence[selected].mean() - correct[selected].mean()
            ).abs()
    return float(result)


def _metrics_by_bird(
    logits: Tensor,
    targets: Tensor,
    bird_ids: list[str],
) -> tuple[dict[str, float], dict[str, dict[str, float]]]:
    per_bird: dict[str, dict[str, float]] = {}
    for bird_id in sorted(set(bird_ids)):
        selected = torch.tensor([item == bird_id for item in bird_ids])
        bird_logits = logits[selected]
        bird_targets = targets[selected]
        probabilities = F.softmax(bird_logits.float(), dim=-1)
        target_probability = probabilities.gather(
            1,
            bird_targets[:, None],
        ).squeeze(1)
        predictions = probabilities.argmax(dim=-1)
        brier = (
            probabilities.square().sum(dim=-1)
            - 2.0 * target_probability
            + 1.0
        )
        per_bird[bird_id] = {
            "tokens": int(bird_targets.numel()),
            "nll": float(-target_probability.clamp_min(1e-12).log().mean()),
            "top1": float(predictions.eq(bird_targets).float().mean()),
            "target_probability": float(target_probability.mean()),
            "brier": float(brier.mean()),
            "ece15": _ece(bird_logits, bird_targets),
        }
    aggregate = {
        name: sum(values[name] for values in per_bird.values()) / len(per_bird)
        for name in ("nll", "top1", "target_probability", "brier", "ece15")
    }
    aggregate["birds"] = len(per_bird)
    aggregate["tokens"] = targets.numel()
    return aggregate, per_bird


@torch.no_grad()
def _collect(
    model: HierarchicalTrajectoryPredictor,
    loader: DataLoader,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, list[str]]:
    model = model.to(device).eval()
    logits: list[Tensor] = []
    priors: list[Tensor] = []
    targets: list[Tensor] = []
    bird_ids: list[str] = []
    for batch in loader:
        padding_mask = batch["padding_mask"].to(device)
        output = model(
            batch["coarse_ids"].to(device),
            batch["fine_ids"].to(device),
            padding_mask=padding_mask,
            context=(
                batch["context"].to(device) if "context" in batch else None
            ),
            birdflow_context=batch["birdflow_context"].to(device),
            birdflow_coarse_prior=batch["birdflow_coarse_prior"].to(device),
            coarse_targets=batch["coarse_targets"].to(device),
            fine_targets=batch["fine_targets"].to(device),
        )
        valid = ~padding_mask
        logits.append(output.fine_logits[valid].double().cpu())
        priors.append(batch["birdflow_fine_prior"][valid.cpu()].double())
        targets.append(batch["fine_targets"][valid.cpu()].long())
        for row, bird_id in enumerate(batch["bird_id"]):
            bird_ids.extend([str(bird_id)] * int(valid[row].sum()))
    return (
        torch.cat(logits),
        torch.cat(priors),
        torch.cat(targets),
        bird_ids,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True)
    parser.add_argument("--training-metrics", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--birdflow-prior", required=True)
    parser.add_argument("--birdflow-fine-prior", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument(
        "--species-column",
        default=None,
        help="Defaults to the frozen training command's species column.",
    )
    parser.add_argument("--uniform-background-mixture", type=float, default=0.05)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--development-only", action="store_true")
    args = parser.parse_args()
    if not args.development_only:
        raise ValueError("M9 fine-prior calibration requires --development-only")

    paths = {
        name: Path(value).resolve()
        for name, value in {
            "checkpoint": args.checkpoint_dir,
            "training_metrics": args.training_metrics,
            "data": args.data_path,
            "birdflow_prior": args.birdflow_prior,
            "birdflow_fine_prior": args.birdflow_fine_prior,
        }.items()
    }
    metrics = json.loads(paths["training_metrics"].read_text(encoding="utf-8"))
    calibration_ids = sorted(str(item) for item in metrics["validation_bird_ids"])
    if len(calibration_ids) != 6:
        raise RuntimeError("M9 protocol requires exactly six calibration birds")

    frame = load_trajectory_data(paths["data"])
    if "cohort_role" not in frame.columns:
        raise ValueError("Development-only input must contain cohort_role")
    roles = set(frame["cohort_role"].drop_nulls().to_list())
    if not roles or not roles.issubset({"training", "calibration"}):
        raise RuntimeError(f"Development input contains forbidden roles: {roles}")
    train_args = metrics["arguments"]
    species_column = args.species_column or train_args["species_column"]
    columns = PredictionColumns(species=species_column)
    bird_column = columns.trajectory.bird_id
    frame = frame.with_columns(pl.col(bird_column).cast(pl.String))
    calibration = frame.filter(pl.col(bird_column).is_in(calibration_ids))
    present = set(calibration[bird_column].drop_nulls().unique().to_list())
    if present != set(calibration_ids):
        raise RuntimeError("not every frozen calibration bird is present")

    prior = BirdFlowPrior.from_npz(
        paths["birdflow_prior"],
        strict=True,
        transition_weight=float(metrics["birdflow_transition_weight"]),
    )
    fine_prior = BirdFlowFinePrior.from_npz(
        paths["birdflow_fine_prior"],
        strict=True,
        uniform_background_mixture=args.uniform_background_mixture,
    )
    if prior.species != fine_prior.species:
        raise RuntimeError("S1 and S2 BirdFlow prior species differ")
    dataset = TrajectoryPredictionDataset(
        calibration,
        sequence_length=int(train_args["sequence_length"]),
        stride=int(train_args["stride"]),
        min_sequence_length=int(train_args["min_sequence_length"]),
        context_columns=metrics.get("context_columns", []),
        context_mean=torch.tensor(metrics.get("context_mean", [])),
        context_scale=torch.tensor(metrics.get("context_scale", [])),
        birdflow_prior=prior,
        birdflow_fine_prior=fine_prior,
        columns=columns,
        sequence_group_column=metrics.get("sequence_group_column"),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
        if args.device != "auto"
        else "cpu"
    )
    model = HierarchicalTrajectoryPredictor.from_pretrained(
        paths["checkpoint"],
        map_location=device,
    )
    if not model.config.use_birdflow_context:
        raise RuntimeError("M9 direct-S2 requires an M8 BirdFlow checkpoint")
    raw_logits, token_priors, targets, token_birds = _collect(model, loader, device)
    temperature = float(model.config.fine_temperature)
    fitted = fit_beta(
        raw_logits,
        token_priors,
        targets,
        token_birds,
        temperature=temperature,
    )
    beta = fitted["beta"]
    baseline_logits = raw_logits / temperature
    direct_logits = apply_birdflow_fine_prior(
        raw_logits,
        token_priors,
        beta,
    ) / temperature
    baseline, baseline_by_bird = _metrics_by_bird(
        baseline_logits,
        targets,
        token_birds,
    )
    direct, direct_by_bird = _metrics_by_bird(
        direct_logits,
        targets,
        token_birds,
    )
    paired = {
        bird_id: {
            "s2_nll_improvement": (
                baseline_by_bird[bird_id]["nll"] - direct_by_bird[bird_id]["nll"]
            ),
            "s2_top1_improvement": (
                direct_by_bird[bird_id]["top1"] - baseline_by_bird[bird_id]["top1"]
            ),
            "s2_ece15_improvement": (
                baseline_by_bird[bird_id]["ece15"]
                - direct_by_bird[bird_id]["ece15"]
            ),
        }
        for bird_id in calibration_ids
    }

    loo: list[dict[str, Any]] = []
    for held_out in calibration_ids:
        train_mask = torch.tensor([bird_id != held_out for bird_id in token_birds])
        held_mask = ~train_mask
        loo_fit = fit_beta(
            raw_logits[train_mask],
            token_priors[train_mask],
            targets[train_mask],
            [bird_id for bird_id in token_birds if bird_id != held_out],
            temperature=temperature,
        )
        held_baseline = float(
            F.cross_entropy(baseline_logits[held_mask], targets[held_mask])
        )
        held_direct = float(
            F.cross_entropy(
                apply_birdflow_fine_prior(
                    raw_logits[held_mask],
                    token_priors[held_mask],
                    loo_fit["beta"],
                )
                / temperature,
                targets[held_mask],
            )
        )
        loo.append(
            {
                "held_out_bird_id": held_out,
                **loo_fit,
                "held_out_s2_nll_improvement": held_baseline - held_direct,
            }
        )

    output = {
        "schema_version": 1,
        "milestone": "M9-direct-S2",
        "status": "development_calibration_complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint_weights_changed": False,
        "s1_logits_changed": False,
        "s1_temperature_changed": False,
        "s2_temperature_changed": False,
        "fine_temperature": temperature,
        "fit": fitted,
        "baseline": baseline,
        "direct_s2": direct,
        "mean_s2_nll_improvement": baseline["nll"] - direct["nll"],
        "mean_joint_nll_improvement": baseline["nll"] - direct["nll"],
        "birds_with_positive_s2_nll_effect": sum(
            values["s2_nll_improvement"] > 0.0 for values in paired.values()
        ),
        "paired_bird_effects": paired,
        "leave_one_bird_out": loo,
        "arguments": vars(args),
        "inputs": [
            _path_record(paths["checkpoint"] / model.config_name),
            _path_record(paths["checkpoint"] / model.weights_name),
            _path_record(paths["training_metrics"]),
            _path_record(paths["data"]),
            _path_record(paths["birdflow_prior"]),
            _path_record(paths["birdflow_fine_prior"]),
        ],
    }
    output_path = Path(args.output_path).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_name(output_path.name + ".tmp")
    temporary.write_text(
        json.dumps(output, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(output_path)
    print(
        f"Saved M9 calibration to {output_path}; beta={beta:.6f}, "
        f"equal-bird S2 NLL improvement={output['mean_s2_nll_improvement']:.6f}"
    )


if __name__ == "__main__":
    main()
