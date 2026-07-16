#!/usr/bin/env python3
"""Pre-train the Kronos-style spatial tokenizer on migration trajectories."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset, Subset

from src.models.kronos_spatial import (
    EARTH_RADIUS_KM,
    KronosSpatialTokenizer,
    KronosSpatialTokenizerConfig,
)
from src.models.kronos_spatial_data import (
    SpatialTokenizerDataset,
    fit_standardizer_from_dataset,
    split_window_indices_by_bird,
)


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _data_records(path: str | Path) -> list[dict[str, object]]:
    path = Path(path).resolve()
    paths = [path] if path.is_file() else sorted(path.rglob("*.csv"))
    paths.extend(sorted(path.rglob("*.parquet")) if path.is_dir() else [])
    return [
        {
            "path": str(item),
            "bytes": item.stat().st_size,
            "sha256": _sha256(item),
        }
        for item in paths
    ]


def load_trajectory_data(
    path: str | Path,
    *,
    max_rows: int | None = None,
    max_birds: int | None = None,
) -> pl.DataFrame:
    """Load parquet or CSV trajectory data with optional development limits."""
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        lazy_frame = pl.scan_parquet(path)
        if max_rows is not None:
            lazy_frame = lazy_frame.limit(max_rows)
        frame = lazy_frame.collect()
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
        bird_ids = frame[bird_column].drop_nulls().unique(maintain_order=True)
        selected_birds = bird_ids.head(max_birds).to_list()
        frame = frame.filter(pl.col(bird_column).is_in(selected_birds))
    return frame


def _device_from_argument(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def _run_epoch(
    model: KronosSpatialTokenizer,
    loader: DataLoader,
    device: torch.device,
    *,
    optimizer: torch.optim.Optimizer | None,
    amp_dtype: torch.dtype | None,
    grad_clip: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {
        "loss": 0.0,
        "coarse": 0.0,
        "fine": 0.0,
        "quant": 0.0,
        "geographic": 0.0,
        "bit_balance": 0.0,
        "code_decorrelation": 0.0,
        "spatial_code": 0.0,
        "fine_improvement": 0.0,
    }
    batches = 0

    for batch in loader:
        features = batch["features"].to(device)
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
            output = model(features, padding_mask)
        if not torch.isfinite(output.loss):
            raise FloatingPointError("tokenizer produced a non-finite loss")

        if training:
            output.loss.backward()
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), grad_clip
            )
            if not torch.isfinite(gradient_norm):
                raise FloatingPointError("tokenizer produced non-finite gradients")
            optimizer.step()

        totals["loss"] += output.loss.detach().float().item()
        totals["coarse"] += output.coarse_loss.detach().float().item()
        totals["fine"] += output.fine_loss.detach().float().item()
        totals["quant"] += output.commitment_loss.detach().float().item()
        totals["geographic"] += output.geographic_loss.detach().float().item()
        totals["bit_balance"] += output.bit_balance_loss.detach().float().item()
        totals["code_decorrelation"] += (
            output.code_decorrelation_loss.detach().float().item()
        )
        totals["spatial_code"] += output.spatial_code_loss.detach().float().item()
        totals["fine_improvement"] += (
            output.fine_improvement_loss.detach().float().item()
        )
        batches += 1

    if batches == 0:
        return totals
    return {name: value / batches for name, value in totals.items()}


@torch.no_grad()
def _measure_code_usage(
    model: KronosSpatialTokenizer,
    loader: DataLoader,
    device: torch.device,
    *,
    max_batches: int = 20,
) -> tuple[int, int]:
    model.eval()
    coarse: set[int] = set()
    fine: set[int] = set()
    for index, batch in enumerate(loader):
        if index >= max_batches:
            break
        features = batch["features"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        coarse_ids, fine_ids = model.encode(features, padding_mask)
        valid = ~padding_mask
        coarse.update(coarse_ids[valid].cpu().tolist())
        fine.update(fine_ids[valid].cpu().tolist())
    return len(coarse), len(fine)


@torch.no_grad()
def _measure_code_statistics(
    model: KronosSpatialTokenizer,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float | int]:
    pairs: list[torch.Tensor] = []
    for batch in loader:
        features = batch["features"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        coarse_ids, fine_ids = model.encode(features, padding_mask)
        valid = ~padding_mask
        pairs.append(torch.stack((coarse_ids[valid], fine_ids[valid]), dim=-1).cpu())
    values = torch.cat(pairs)
    _, counts = torch.unique(values, dim=0, return_counts=True)
    probabilities = counts.float() / counts.sum()
    entropy_bits = -(probabilities * torch.log2(probabilities)).sum().item()
    return {
        "observations": values.shape[0],
        "joint_codes_used": counts.shape[0],
        "joint_entropy_bits": entropy_bits,
        "effective_joint_states": 2**entropy_bits,
    }


@torch.no_grad()
def _measure_geographic_error_km(
    model: KronosSpatialTokenizer,
    loader: DataLoader,
    device: torch.device,
) -> dict[str, float | int]:
    """Measure fine-token position reconstruction error on valid rows."""
    model.eval()
    distances: list[torch.Tensor] = []
    for batch in loader:
        features = batch["features"].to(device)
        padding_mask = batch["padding_mask"].to(device)
        output = model(features, padding_mask)
        predicted = torch.nn.functional.normalize(
            output.fine_reconstruction[..., :3],
            p=2,
            dim=-1,
        )
        target = torch.nn.functional.normalize(features[..., :3], p=2, dim=-1)
        cosine = (predicted * target).sum(dim=-1).clamp(-1.0, 1.0)
        distance = torch.acos(cosine) * EARTH_RADIUS_KM
        distances.append(distance[~padding_mask].float().cpu())

    if not distances:
        raise ValueError("cannot measure geographic error without validation rows")
    values = torch.cat(distances)
    return {
        "observations": values.numel(),
        "mean_km": values.mean().item(),
        "median_km": values.median().item(),
        "p90_km": torch.quantile(values, 0.90).item(),
        "p95_km": torch.quantile(values, 0.95).item(),
        "max_km": values.max().item(),
    }


def _make_loader(
    dataset: Dataset,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    generator: torch.Generator | None = None,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        generator=generator,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Train a Transformer + Binary Spherical Quantization tokenizer "
            "and split each 16-bit code into two 8-bit spatial subtokens."
        )
    )
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--output-dir", default="results/kronos_spatial_tokenizer")
    parser.add_argument("--sequence-length", type=int, default=256)
    parser.add_argument("--stride", type=int, default=128)
    parser.add_argument("--min-sequence-length", type=int, default=32)
    parser.add_argument("--model-dim", type=int, default=128)
    parser.add_argument("--latent-bits", type=int, default=16)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--feedforward-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--fourier-bands", type=int, default=4)
    parser.add_argument("--commitment-weight", type=float, default=0.25)
    parser.add_argument("--geographic-loss-weight", type=float, default=0.0)
    parser.add_argument(
        "--causal-attention",
        action="store_true",
        help="Prevent every token and reconstruction from attending to later rows.",
    )
    parser.add_argument(
        "--token-local-geography",
        action="store_true",
        help=(
            "Encode only the current sphere coordinate and decode each code "
            "without trajectory context."
        ),
    )
    parser.add_argument("--coarse-geographic-fraction", type=float, default=0.5)
    parser.add_argument("--fine-residual-scale", type=float, default=0.75)
    parser.add_argument("--bit-balance-loss-weight", type=float, default=0.0)
    parser.add_argument("--code-decorrelation-loss-weight", type=float, default=0.0)
    parser.add_argument("--spatial-code-loss-weight", type=float, default=0.0)
    parser.add_argument("--coarse-distance-scale-km", type=float, default=500.0)
    parser.add_argument("--fine-distance-scale-km", type=float, default=100.0)
    parser.add_argument("--fine-improvement-loss-weight", type=float, default=0.0)
    parser.add_argument("--fine-improvement-margin", type=float, default=0.0)
    parser.add_argument(
        "--checkpoint-selection-metric",
        choices=("auto", "loss", "fine"),
        default="auto",
        help=(
            "Validation metric used to save the best checkpoint. auto selects "
            "fine for token-local geography and loss otherwise."
        ),
    )
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument(
        "--validation-bird-ids",
        nargs="+",
        default=None,
        help=(
            "Optional explicit held-out bird IDs. When supplied, these replace "
            "the random bird split and make the evaluation cohort reproducible."
        ),
    )
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--max-birds", type=int, default=None)
    parser.add_argument("--max-standardizer-windows", type=int, default=5000)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    device = _device_from_argument(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading trajectories from {args.data_path}")
    frame = load_trajectory_data(
        args.data_path,
        max_rows=args.max_rows,
        max_birds=args.max_birds,
    )
    dataset = SpatialTokenizerDataset(
        frame,
        sequence_length=args.sequence_length,
        stride=args.stride,
        min_sequence_length=args.min_sequence_length,
    )
    if len(dataset) < 2:
        raise ValueError("At least two valid trajectory windows are required")

    config = KronosSpatialTokenizerConfig(
        model_dim=args.model_dim,
        latent_bits=args.latent_bits,
        num_layers=args.layers,
        num_heads=args.heads,
        feedforward_dim=args.feedforward_dim,
        dropout=args.dropout,
        max_sequence_length=args.sequence_length,
        fourier_bands=args.fourier_bands,
        commitment_loss_weight=args.commitment_weight,
        geographic_loss_weight=args.geographic_loss_weight,
        causal_attention=args.causal_attention,
        token_local_geography=args.token_local_geography,
        coarse_geographic_fraction=args.coarse_geographic_fraction,
        fine_residual_scale=args.fine_residual_scale,
        bit_balance_loss_weight=args.bit_balance_loss_weight,
        code_decorrelation_loss_weight=args.code_decorrelation_loss_weight,
        spatial_code_loss_weight=args.spatial_code_loss_weight,
        coarse_distance_scale_km=args.coarse_distance_scale_km,
        fine_distance_scale_km=args.fine_distance_scale_km,
        fine_improvement_loss_weight=args.fine_improvement_loss_weight,
        fine_improvement_margin=args.fine_improvement_margin,
    )
    model = KronosSpatialTokenizer(config)
    if args.validation_bird_ids:
        available_birds = set(
            frame["individual-local-identifier"].drop_nulls().cast(pl.String).to_list()
        )
        requested_birds = set(args.validation_bird_ids)
        missing_birds = sorted(requested_birds - available_birds)
        if missing_birds:
            raise ValueError(
                "Validation birds are absent from the dataset: "
                + ", ".join(missing_birds)
            )
        validation_indices = [
            index
            for index, bird_id in enumerate(dataset.window_bird_ids)
            if bird_id in requested_birds
        ]
        training_indices = [
            index
            for index, bird_id in enumerate(dataset.window_bird_ids)
            if bird_id not in requested_birds
        ]
        validation_birds = tuple(sorted(requested_birds))
        if not training_indices or not validation_indices:
            raise ValueError("Explicit bird split must leave both sets non-empty")
        split_strategy = "explicit-bird-held-out"
    else:
        training_indices, validation_indices, validation_birds = (
            split_window_indices_by_bird(
                dataset,
                validation_fraction=args.validation_fraction,
                seed=args.seed,
            )
        )
        split_strategy = "seeded-bird-held-out"
    training_set = Subset(dataset, training_indices)
    validation_set = Subset(dataset, validation_indices)
    fit_standardizer_from_dataset(
        model,
        training_set,
        max_windows=args.max_standardizer_windows,
    )
    training_loader = _make_loader(
        training_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        generator=torch.Generator().manual_seed(args.seed),
    )
    validation_loader = _make_loader(
        validation_set,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )

    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    amp_dtype: torch.dtype | None = None
    if device.type == "cuda":
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    print(
        f"Training {len(training_set)} windows; validating {len(validation_set)} "
        f"windows on {device}"
    )
    history: list[dict[str, object]] = []
    best_validation = float("inf")
    selection_metric = args.checkpoint_selection_metric
    if selection_metric == "auto":
        selection_metric = "fine" if args.token_local_geography else "loss"
    for epoch in range(1, args.epochs + 1):
        train_metrics = _run_epoch(
            model,
            training_loader,
            device,
            optimizer=optimizer,
            amp_dtype=amp_dtype,
            grad_clip=args.grad_clip,
        )
        validation_metrics = _run_epoch(
            model,
            validation_loader,
            device,
            optimizer=None,
            amp_dtype=amp_dtype,
            grad_clip=args.grad_clip,
        )
        record: dict[str, object] = {
            "epoch": epoch,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(record)
        print(
            f"epoch={epoch:03d} train={train_metrics['loss']:.5f} "
            f"validation={validation_metrics['loss']:.5f} "
            f"coarse={validation_metrics['coarse']:.5f} "
            f"fine={validation_metrics['fine']:.5f} "
            f"geo={validation_metrics['geographic']:.5f} "
            f"balance={validation_metrics['bit_balance']:.5f} "
            f"structure={validation_metrics['spatial_code']:.5f}"
        )
        if validation_metrics[selection_metric] < best_validation:
            best_validation = validation_metrics[selection_metric]
            model.save_pretrained(output_dir / "best")

    model.save_pretrained(output_dir / "final")
    best_model = KronosSpatialTokenizer.from_pretrained(
        output_dir / "best",
        map_location=device,
    ).to(device)
    coarse_usage, fine_usage = _measure_code_usage(
        best_model,
        validation_loader,
        device,
    )
    geographic_error = _measure_geographic_error_km(
        best_model,
        validation_loader,
        device,
    )
    code_statistics = _measure_code_statistics(
        best_model,
        validation_loader,
        device,
    )
    summary = {
        "records": frame.height,
        "birds": frame["individual-local-identifier"].n_unique(),
        "windows": len(dataset),
        "training_windows": len(training_set),
        "validation_windows": len(validation_set),
        "validation_birds": list(validation_birds),
        "split_strategy": split_strategy,
        "seed": args.seed,
        "data": _data_records(args.data_path),
        "arguments": vars(args),
        "checkpoint_selection_metric": selection_metric,
        "best_validation_metric": best_validation,
        "best_validation_loss": min(item["validation"]["loss"] for item in history),
        "coarse_codes_used": coarse_usage,
        "fine_codes_used": fine_usage,
        "heldout_fine_reconstruction_error": geographic_error,
        "heldout_code_statistics": code_statistics,
        "subtoken_vocabulary_size": config.subtoken_vocabulary_size,
        "best_checkpoint": [
            {
                "path": str((output_dir / "best" / name).resolve()),
                "bytes": (output_dir / "best" / name).stat().st_size,
                "sha256": _sha256(output_dir / "best" / name),
            }
            for name in (model.config_name, model.weights_name)
        ],
        "history": history,
    }
    (output_dir / "training_metrics.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Saved tokenizer to {output_dir / 'best'}; code usage "
        f"S1={coarse_usage}/{config.subtoken_vocabulary_size}, "
        f"S2={fine_usage}/{config.subtoken_vocabulary_size}; held-out fine "
        f"reconstruction mean={geographic_error['mean_km']:.1f} km, "
        f"median={geographic_error['median_km']:.1f} km, "
        f"p90={geographic_error['p90_km']:.1f} km"
    )


if __name__ == "__main__":
    main()
