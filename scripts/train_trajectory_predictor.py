#!/usr/bin/env python3
"""Train the three-stage Kronos S1/S2 next-token model."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_prediction_data import (
    PopulationGroupBatchSampler,
    PredictionColumns,
    TrajectoryPredictionDataset,
    fit_context_statistics,
    grouped_trajectory_split,
)
from src.models.trajectory_predictor import (
    HierarchicalTrajectoryPredictor,
    TrajectoryPredictorConfig,
)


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


def load_trajectory_data(
    path: str | Path,
    *,
    max_rows: int | None = None,
    max_birds: int | None = None,
) -> pl.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        query = pl.scan_parquet(path)
        if max_rows is not None:
            query = query.limit(max_rows)
        frame = query.collect()
    elif path.is_file():
        frame = pl.read_csv(path, try_parse_dates=True)
        if max_rows is not None:
            frame = frame.head(max_rows)
    else:
        csv_paths = sorted(path.rglob("*.csv"))
        if not csv_paths:
            raise ValueError(f"No CSV files found under {path}")
        frames: list[pl.DataFrame] = []
        remaining = max_rows
        for csv_path in csv_paths:
            item = pl.read_csv(csv_path, try_parse_dates=True)
            if remaining is not None:
                item = item.head(remaining)
                remaining -= item.height
            frames.append(item)
            if remaining is not None and remaining <= 0:
                break
        frame = pl.concat(frames, how="diagonal_relaxed")

    if max_birds is not None:
        bird_column = "individual-local-identifier"
        selected = (
            frame[bird_column]
            .drop_nulls()
            .unique(maintain_order=True)
            .head(max_birds)
            .to_list()
        )
        frame = frame.filter(pl.col(bird_column).is_in(selected))
    return frame


def _device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _loader(
    dataset: TrajectoryPredictionDataset,
    *,
    stage: int,
    batch_size: int,
    training: bool,
    num_workers: int,
    seed: int,
) -> DataLoader:
    common = {
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if stage == 3:
        sampler = PopulationGroupBatchSampler(
            dataset,
            batch_size=batch_size,
            shuffle=training,
            drop_last=False,
            seed=seed,
        )
        return DataLoader(dataset, batch_sampler=sampler, **common)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=training,
        generator=torch.Generator().manual_seed(seed),
        **common,
    )


def _optional_tensor(
    batch: dict[str, object],
    name: str,
    device: torch.device,
) -> Tensor | None:
    value = batch.get(name)
    return value.to(device) if isinstance(value, Tensor) else None


def _run_epoch(
    model: HierarchicalTrajectoryPredictor,
    loader: DataLoader,
    device: torch.device,
    *,
    stage: int,
    optimizer: torch.optim.Optimizer | None,
    amp_dtype: torch.dtype | None,
    grad_clip: float,
    population_loss_weight: float,
    flow_loss_weight: float,
    min_population_group_size: int,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {
        "loss": 0.0,
        "coarse_loss": 0.0,
        "fine_loss": 0.0,
        "predictive_loss": 0.0,
        "population_loss": 0.0,
        "flow_loss": 0.0,
        "coarse_correct": 0.0,
        "fine_correct": 0.0,
        "joint_correct": 0.0,
        "tokens": 0.0,
        "population_groups": 0.0,
        "flow_groups": 0.0,
        "batches": 0.0,
    }
    for batch in loader:
        coarse_ids = batch["coarse_ids"].to(device)
        fine_ids = batch["fine_ids"].to(device)
        coarse_targets = batch["coarse_targets"].to(device)
        fine_targets = batch["fine_targets"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with (
            torch.set_grad_enabled(training),
            torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ),
        ):
            output = model(
                coarse_ids,
                fine_ids,
                padding_mask=padding_mask,
                context=_optional_tensor(batch, "context", device),
                birdflow_context=(
                    _optional_tensor(batch, "birdflow_context", device)
                    if stage >= 2
                    else None
                ),
                birdflow_coarse_prior=(
                    _optional_tensor(batch, "birdflow_coarse_prior", device)
                    if stage >= 2
                    else None
                ),
                coarse_targets=coarse_targets,
                fine_targets=fine_targets,
                population_target_distribution=(
                    _optional_tensor(batch, "population_target_distribution", device)
                    if stage == 3
                    else None
                ),
                population_group_ids=(
                    _optional_tensor(batch, "population_group_ids", device)
                    if stage == 3
                    else None
                ),
                population_individual_ids=(
                    _optional_tensor(batch, "population_individual_ids", device)
                    if stage == 3
                    else None
                ),
                population_mask=(
                    _optional_tensor(batch, "population_mask", device)
                    if stage == 3
                    else None
                ),
                flow_target_distribution=(
                    _optional_tensor(batch, "flow_target_distribution", device)
                    if stage == 3
                    else None
                ),
                flow_group_ids=(
                    _optional_tensor(batch, "flow_group_ids", device)
                    if stage == 3
                    else None
                ),
                flow_individual_ids=(
                    _optional_tensor(batch, "flow_individual_ids", device)
                    if stage == 3
                    else None
                ),
                flow_source_ids=(
                    _optional_tensor(batch, "flow_source_ids", device)
                    if stage == 3
                    else None
                ),
                flow_mask=(
                    _optional_tensor(batch, "flow_mask", device) if stage == 3 else None
                ),
                population_loss_weight=(population_loss_weight if stage == 3 else 0.0),
                flow_loss_weight=(flow_loss_weight if stage == 3 else 0.0),
                min_population_group_size=min_population_group_size,
            )
        if output.loss is None:
            raise RuntimeError("Training targets did not produce a loss")
        if training:
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        valid = ~padding_mask
        coarse_prediction = output.coarse_logits.argmax(dim=-1)
        fine_prediction = output.fine_logits.argmax(dim=-1)
        totals["loss"] += float(output.loss.detach())
        totals["coarse_loss"] += float(output.coarse_loss.detach())
        totals["fine_loss"] += float(output.fine_loss.detach())
        totals["predictive_loss"] += float(
            (output.coarse_loss + output.fine_loss).detach()
        )
        if output.population_loss is not None:
            totals["population_loss"] += float(output.population_loss.detach())
        if output.flow_loss is not None:
            totals["flow_loss"] += float(output.flow_loss.detach())
        totals["coarse_correct"] += float(
            ((coarse_prediction == coarse_targets) & valid).sum()
        )
        totals["fine_correct"] += float(
            ((fine_prediction == fine_targets) & valid).sum()
        )
        totals["joint_correct"] += float(
            (
                (coarse_prediction == coarse_targets)
                & (fine_prediction == fine_targets)
                & valid
            ).sum()
        )
        totals["tokens"] += float(valid.sum())
        totals["population_groups"] += output.population_groups
        totals["flow_groups"] += output.flow_groups
        totals["batches"] += 1

    batches = max(totals.pop("batches"), 1.0)
    tokens = max(totals.pop("tokens"), 1.0)
    result = {
        "loss": totals["loss"] / batches,
        "coarse_loss": totals["coarse_loss"] / batches,
        "fine_loss": totals["fine_loss"] / batches,
        "predictive_loss": totals["predictive_loss"] / batches,
        "population_loss": totals["population_loss"] / batches,
        "flow_loss": totals["flow_loss"] / batches,
        "coarse_top1": totals["coarse_correct"] / tokens,
        "fine_top1": totals["fine_correct"] / tokens,
        "joint_top1": totals["joint_correct"] / tokens,
        "population_groups": totals["population_groups"],
        "flow_groups": totals["flow_groups"],
        "tokens": tokens,
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train stage 1 (focal bird), stage 2 (+ BirdFlow context), or "
            "stage 3 (+ multi-bird population and flow losses)."
        )
    )
    parser.add_argument("--stage", type=int, choices=(1, 2, 3), required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", default="results/trajectory_predictor")
    parser.add_argument("--birdflow-prior", default=None)
    parser.add_argument(
        "--birdflow-prior-scale",
        type=float,
        default=0.04858735157374206,
        help="Initial coefficient on log BirdFlow S1 probability.",
    )
    parser.add_argument(
        "--fixed-birdflow-prior-scale",
        action="store_true",
        help="Keep the log-prior coefficient fixed instead of learning it.",
    )
    parser.add_argument(
        "--sparse-benchmark",
        default=None,
        help="Frozen M6 benchmark JSON providing train/calibration/test birds.",
    )
    parser.add_argument(
        "--training-fraction",
        type=float,
        default=None,
        help="Nested M6 training-bird fraction selected for --seed.",
    )
    parser.add_argument(
        "--species-column",
        default="individual-taxon-canonical-name",
    )
    parser.add_argument("--context-columns", nargs="*", default=[])
    parser.add_argument(
        "--gated-context",
        action="store_true",
        help="Apply a near-zero initialized learned scale to exogenous context.",
    )
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--stride", type=int, default=64)
    parser.add_argument("--min-sequence-length", type=int, default=8)
    parser.add_argument("--model-dim", type=int, default=256)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--feedforward-dim", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument(
        "--validation-bird-ids",
        nargs="*",
        default=None,
        help="Optional explicit calibration/checkpoint-selection bird IDs.",
    )
    parser.add_argument(
        "--training-bird-ids",
        nargs="*",
        default=None,
        help=(
            "Optional explicit training subset; all other non-validation birds "
            "are excluded."
        ),
    )
    parser.add_argument(
        "--test-bird-ids",
        nargs="*",
        default=None,
        help="Bird IDs excluded from all training and checkpoint selection.",
    )
    parser.add_argument(
        "--development-only",
        action="store_true",
        help="Require a physically isolated training/calibration-only input file.",
    )
    parser.add_argument(
        "--sequence-group-column",
        default=None,
        help=(
            "Optional segment column; prediction windows never cross group boundaries."
        ),
    )
    parser.add_argument(
        "--strict-birdflow-prior",
        action="store_true",
        help=(
            "Reject invalid prior rows and week numbers instead of repairing/wrapping."
        ),
    )
    parser.add_argument(
        "--birdflow-transition-weight",
        type=float,
        default=0.5,
        help="Weight on transition rows versus target-week abundance.",
    )
    parser.add_argument("--split-unit", choices=("bird", "bird_year"), default="bird")
    parser.add_argument("--population-loss-weight", type=float, default=0.25)
    parser.add_argument("--flow-loss-weight", type=float, default=0.25)
    parser.add_argument("--min-population-group-size", type=int, default=2)
    parser.add_argument(
        "--group-loss-warmup-epochs",
        type=int,
        default=0,
        help="Linearly warm Stage 3 population/flow weights over this many epochs.",
    )
    parser.add_argument(
        "--initialize-from",
        default=None,
        help="Optional compatible predictor checkpoint used to initialize training.",
    )
    parser.add_argument(
        "--checkpoint-selection-metric",
        choices=("auto", "loss", "predictive_loss"),
        default="auto",
    )
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-birds", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    sparse_benchmark: dict[str, Any] | None = None
    if args.sparse_benchmark is not None:
        if args.training_fraction is None:
            raise ValueError("--training-fraction is required with --sparse-benchmark")
        sparse_benchmark = json.loads(
            Path(args.sparse_benchmark).read_text(encoding="utf-8")
        )
        frozen_split = sparse_benchmark["split"]
        args.validation_bird_ids = frozen_split["calibration_bird_ids"]
        args.test_bird_ids = frozen_split["external_test_bird_ids"]

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = _device(args.device)
    output_dir = Path(args.output_dir) / f"stage_{args.stage}"
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_trajectory_data(
        args.data_path,
        max_rows=args.max_rows,
        max_birds=args.max_birds,
    )
    columns = PredictionColumns(species=args.species_column)
    bird_column = columns.trajectory.bird_id
    frame = frame.with_columns(pl.col(bird_column).cast(pl.String))
    if args.development_only:
        if args.sparse_benchmark is not None or args.test_bird_ids:
            raise ValueError(
                "--development-only cannot receive a benchmark or test bird IDs"
            )
        if "cohort_role" not in frame.columns:
            raise ValueError("Development-only input must contain cohort_role")
        observed_roles = set(frame["cohort_role"].drop_nulls().to_list())
        if not observed_roles or not observed_roles.issubset(
            {"training", "calibration"}
        ):
            raise RuntimeError(
                f"Development-only input contains forbidden roles: {observed_roles}"
            )
    available_birds = set(frame[bird_column].drop_nulls().unique().to_list())
    test_bird_ids = sorted(set(args.test_bird_ids or []))
    unknown_test = set(test_bird_ids).difference(available_birds)
    if unknown_test:
        raise ValueError(f"Unknown test bird IDs: {sorted(unknown_test)}")
    test_frame = frame.filter(pl.col(bird_column).is_in(test_bird_ids))
    development_frame = frame.filter(~pl.col(bird_column).is_in(test_bird_ids))
    if args.validation_bird_ids:
        explicit_validation = sorted(set(args.validation_bird_ids))
        overlap_with_test = set(explicit_validation).intersection(test_bird_ids)
        if overlap_with_test:
            raise ValueError(
                f"Validation and test birds overlap: {sorted(overlap_with_test)}"
            )
        unknown_validation = set(explicit_validation).difference(available_birds)
        if unknown_validation:
            raise ValueError(
                f"Unknown validation bird IDs: {sorted(unknown_validation)}"
            )
        validation_frame = development_frame.filter(
            pl.col(bird_column).is_in(explicit_validation)
        )
        training_frame = development_frame.filter(
            ~pl.col(bird_column).is_in(explicit_validation)
        )
        split_strategy = "explicit-train-calibration-test-birds"
    else:
        training_frame, validation_frame = grouped_trajectory_split(
            development_frame,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
            split_unit=args.split_unit,
            columns=columns,
        )
        split_strategy = (
            "random-development-calibration-with-explicit-test"
            if test_bird_ids
            else "random-train-validation"
        )
    if args.training_bird_ids is not None:
        explicit_training = sorted(set(args.training_bird_ids))
        if not explicit_training:
            raise ValueError("--training-bird-ids cannot be empty")
        overlap_with_validation = set(explicit_training).intersection(
            set(args.validation_bird_ids or [])
        )
        if overlap_with_validation:
            raise ValueError(
                "Training and validation birds overlap: "
                f"{sorted(overlap_with_validation)}"
            )
        overlap_with_test = set(explicit_training).intersection(test_bird_ids)
        if overlap_with_test:
            raise ValueError(
                f"Training and test birds overlap: {sorted(overlap_with_test)}"
            )
        unknown_training = set(explicit_training).difference(available_birds)
        if unknown_training:
            raise ValueError(f"Unknown training bird IDs: {sorted(unknown_training)}")
        training_frame = training_frame.filter(
            pl.col(bird_column).is_in(explicit_training)
        )
        split_strategy = "explicit-development-only-training-subset-and-calibration"
    training_bird_ids = sorted(
        str(value)
        for value in training_frame[bird_column].drop_nulls().unique().to_list()
    )
    validation_bird_ids = sorted(
        str(value)
        for value in validation_frame[bird_column].drop_nulls().unique().to_list()
    )
    overlap = set(training_bird_ids).intersection(validation_bird_ids)
    if args.split_unit == "bird" and overlap:
        raise RuntimeError(f"Bird-level split leaked individuals: {sorted(overlap)}")
    if set(training_bird_ids).intersection(test_bird_ids):
        raise RuntimeError("Training and test birds overlap")
    if set(validation_bird_ids).intersection(test_bird_ids):
        raise RuntimeError("Validation and test birds overlap")
    if sparse_benchmark is not None:
        fraction_key = f"{args.training_fraction:.2f}"
        seed_key = str(args.seed)
        try:
            selected_training_birds = sparse_benchmark["nested_training_subsets"][
                seed_key
            ][fraction_key]
        except KeyError as error:
            raise ValueError(
                f"M6 benchmark has no subset for seed={seed_key}, "
                f"fraction={fraction_key}"
            ) from error
        unknown_subset = set(selected_training_birds).difference(training_bird_ids)
        if unknown_subset:
            raise RuntimeError(
                f"Frozen training subset is outside the training role: {unknown_subset}"
            )
        training_frame = training_frame.filter(
            pl.col(bird_column).is_in(selected_training_birds)
        )
        training_bird_ids = sorted(selected_training_birds)
        split_strategy = "frozen-m6-nested-train-calibration-test-birds"
    context_mean, context_scale = fit_context_statistics(
        training_frame,
        args.context_columns,
    )

    prior: BirdFlowPrior | None = None
    if args.stage >= 2:
        if args.birdflow_prior is None:
            raise ValueError("--birdflow-prior is required for stages 2 and 3")
        prior = BirdFlowPrior.from_npz(
            args.birdflow_prior,
            strict=args.strict_birdflow_prior,
            transition_weight=args.birdflow_transition_weight,
        )
        if prior.vocabulary_size != 256:
            raise ValueError(
                "BirdFlow prior must be projected to the 256-code S1 space"
            )
        if args.stage == 3 and not prior.has_transitions:
            raise ValueError("Stage 3 requires BirdFlow transition matrices")

    dataset_kwargs = {
        "sequence_length": args.sequence_length,
        "stride": args.stride,
        "min_sequence_length": args.min_sequence_length,
        "context_columns": args.context_columns,
        "context_mean": context_mean,
        "context_scale": context_scale,
        "birdflow_prior": prior,
        "columns": columns,
        "sequence_group_column": args.sequence_group_column,
    }
    training_set = TrajectoryPredictionDataset(training_frame, **dataset_kwargs)
    validation_set = TrajectoryPredictionDataset(validation_frame, **dataset_kwargs)
    if len(training_set) == 0 or len(validation_set) == 0:
        raise ValueError("Both splits need at least one valid trajectory window")

    training_loader = _loader(
        training_set,
        stage=args.stage,
        batch_size=args.batch_size,
        training=True,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    validation_loader = _loader(
        validation_set,
        stage=args.stage,
        batch_size=args.batch_size,
        training=False,
        num_workers=args.num_workers,
        seed=args.seed,
    )
    config = TrajectoryPredictorConfig(
        model_dim=args.model_dim,
        num_layers=args.layers,
        num_heads=args.heads,
        feedforward_dim=args.feedforward_dim,
        dropout=args.dropout,
        max_sequence_length=args.sequence_length,
        context_dim=len(args.context_columns),
        use_gated_context=args.gated_context,
        birdflow_context_dim=(prior.context_dim if prior is not None else 0),
        use_birdflow_context=args.stage >= 2,
        birdflow_prior_scale=args.birdflow_prior_scale,
        learn_birdflow_prior_scale=not args.fixed_birdflow_prior_scale,
    )
    if args.initialize_from is None:
        model = HierarchicalTrajectoryPredictor(config)
    else:
        model = HierarchicalTrajectoryPredictor.from_pretrained(
            args.initialize_from,
            map_location="cpu",
        )
        if model.config != config:
            raise ValueError("--initialize-from checkpoint config is incompatible")
    model = model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    amp_dtype: torch.dtype | None = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    history: list[dict[str, object]] = []
    best_validation = float("inf")
    best_epoch = 0
    selection_metric = args.checkpoint_selection_metric
    if selection_metric == "auto":
        selection_metric = "predictive_loss" if args.stage == 3 else "loss"
    for epoch in range(1, args.epochs + 1):
        warmup_scale = 1.0
        if args.group_loss_warmup_epochs > 0:
            warmup_scale = min(1.0, epoch / args.group_loss_warmup_epochs)
        effective_population_weight = args.population_loss_weight * warmup_scale
        effective_flow_weight = args.flow_loss_weight * warmup_scale
        train_metrics = _run_epoch(
            model,
            training_loader,
            device,
            stage=args.stage,
            optimizer=optimizer,
            amp_dtype=amp_dtype,
            grad_clip=args.grad_clip,
            population_loss_weight=effective_population_weight,
            flow_loss_weight=effective_flow_weight,
            min_population_group_size=args.min_population_group_size,
        )
        validation_metrics = _run_epoch(
            model,
            validation_loader,
            device,
            stage=args.stage,
            optimizer=None,
            amp_dtype=amp_dtype,
            grad_clip=args.grad_clip,
            population_loss_weight=effective_population_weight,
            flow_loss_weight=effective_flow_weight,
            min_population_group_size=args.min_population_group_size,
        )
        record = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
            "effective_population_loss_weight": effective_population_weight,
            "effective_flow_loss_weight": effective_flow_weight,
        }
        history.append(record)
        print(
            f"stage={args.stage} epoch={epoch:03d} "
            f"train={train_metrics['loss']:.5f} "
            f"validation={validation_metrics['loss']:.5f} "
            f"S1={validation_metrics['coarse_top1']:.3f} "
            f"S2={validation_metrics['fine_top1']:.3f} "
            f"joint={validation_metrics['joint_top1']:.3f}"
        )
        validation_selection = validation_metrics[selection_metric]
        if validation_selection < best_validation:
            best_validation = validation_selection
            best_epoch = epoch
            model.save_pretrained(output_dir / "best")

    model.save_pretrained(output_dir / "final")
    best_validation_metrics = history[best_epoch - 1]["validation"]
    input_paths = [Path(args.data_path)]
    if args.birdflow_prior is not None:
        input_paths.append(Path(args.birdflow_prior))
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "stage": args.stage,
        "records": frame.height,
        "training_rows": training_frame.height,
        "validation_rows": validation_frame.height,
        "training_birds": len(training_bird_ids),
        "validation_birds": len(validation_bird_ids),
        "test_rows": test_frame.height,
        "test_birds": len(test_bird_ids),
        "training_bird_ids": training_bird_ids,
        "validation_bird_ids": validation_bird_ids,
        "test_bird_ids": test_bird_ids,
        "bird_id_overlap": sorted(overlap),
        "training_windows": len(training_set),
        "validation_windows": len(validation_set),
        "best_validation_metric": best_validation,
        "best_validation_loss": best_validation_metrics["loss"],
        "best_validation_predictive_loss": best_validation_metrics["predictive_loss"],
        "checkpoint_selection_metric": selection_metric,
        "split_strategy": split_strategy,
        "development_only": args.development_only,
        "sequence_group_column": args.sequence_group_column,
        "best_epoch": best_epoch,
        "context_columns": args.context_columns,
        "context_mean": context_mean.tolist(),
        "context_scale": context_scale.tolist(),
        "split_unit": args.split_unit,
        "seed": args.seed,
        "birdflow_prior": args.birdflow_prior,
        "strict_birdflow_prior": args.strict_birdflow_prior,
        "birdflow_transition_weight": args.birdflow_transition_weight,
        "birdflow_prior_scale_initial": args.birdflow_prior_scale,
        "birdflow_prior_scale_final": float(
            torch.nn.functional.softplus(model.birdflow_logit_scale_raw.detach().cpu())
        ),
        "learn_birdflow_prior_scale": not args.fixed_birdflow_prior_scale,
        "population_loss_weight": (
            args.population_loss_weight if args.stage == 3 else 0.0
        ),
        "flow_loss_weight": args.flow_loss_weight if args.stage == 3 else 0.0,
        "arguments": vars(args),
        "inputs": [_path_record(path) for path in input_paths],
        "best_checkpoint": [
            _path_record(output_dir / "best" / model.config_name),
            _path_record(output_dir / "best" / model.weights_name),
        ],
        "history": history,
    }
    (output_dir / "training_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved stage {args.stage} predictor to {output_dir / 'best'}")


if __name__ == "__main__":
    main()
