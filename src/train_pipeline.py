"""Command-line pipeline from raw CSV folder to LLaMA-Factory training config."""

from __future__ import annotations

import argparse
from pathlib import Path

from .models import (
    HybridEncodingConfig,
    LLaMAFactoryTrainConfig,
    SequenceWindowConfig,
    prepare_training_artifacts,
    suggested_train_command,
    write_llamafactory_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="End-to-end pipeline for Qwen migration modeling."
    )
    parser.add_argument(
        "--csv-path",
        required=True,
        help="Path to a CSV file or directory of CSV files exported from Movebank.",
    )
    parser.add_argument(
        "--model-name-or-path",
        default="Qwen/Qwen3-0.6B",
        help="Base Qwen checkpoint already available on disk.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/qwen_pipeline",
        help="Directory to store engineered features, tokenizer, and configs.",
    )
    parser.add_argument(
        "--dataset-name",
        default="migration_pt",
        help="Dataset identifier to register inside LLaMA-Factory.",
    )
    parser.add_argument("--interval-hours", type=int, default=2, help="Resampling interval.")
    parser.add_argument("--h3-resolution", type=int, default=6, help="H3 resolution.")
    parser.add_argument("--short-steps", type=int, default=1, help="Short displacement lag.")
    parser.add_argument("--medium-steps", type=int, default=3, help="Medium displacement lag.")
    parser.add_argument(
        "--delta-reference-hours",
        type=float,
        default=2.0,
        help="Delta time normalization divisor.",
    )
    parser.add_argument(
        "--delta-hours-cap",
        type=float,
        default=12.0,
        help="Upper bound when clamping delta hours.",
    )
    parser.add_argument("--window-size", type=int, default=64, help="LM window length.")
    parser.add_argument("--stride", type=int, default=32, help="Stride when sliding windows.")
    parser.add_argument("--min-window-size", type=int, default=8, help="Minimum usable window.")
    parser.add_argument("--sequence-length", type=int, default=512, help="Tokenizer seq length.")
    parser.add_argument("--batch-size", type=int, default=1, help="Per-device batch size.")
    parser.add_argument("--grad-accum", type=int, default=16, help="Gradient accumulation steps.")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Finetuning LR.")
    parser.add_argument("--epochs", type=float, default=3.0, help="Number of epochs.")
    parser.add_argument("--warmup-ratio", type=float, default=0.03, help="Warmup ratio.")
    parser.add_argument("--logging-steps", type=int, default=10, help="Logging interval.")
    parser.add_argument("--save-steps", type=int, default=200, help="Checkpoint save interval.")
    parser.add_argument(
        "--scheduler",
        choices=["cosine", "linear", "constant", "constant_with_warmup"],
        default="cosine",
        help="LR scheduler type.",
    )
    parser.add_argument(
        "--optimizer",
        default="adamw_torch",
        help="Optimizer registered inside Transformers.",
    )
    parser.add_argument(
        "--train-config-path",
        default=None,
        help="Optional override for the generated train config path.",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Enable fp16 mixed precision (default False).",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="Enable bf16 mixed precision (default False).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.fp16 and args.bf16:
        raise ValueError("fp16 and bf16 are mutually exclusive options.")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    encoding_config = HybridEncodingConfig(
        h3_resolution=args.h3_resolution,
        short_displacement_steps=args.short_steps,
        medium_displacement_steps=args.medium_steps,
        delta_reference_hours=args.delta_reference_hours,
        delta_hours_cap=args.delta_hours_cap,
    )
    window_config = SequenceWindowConfig(
        window_size=args.window_size,
        stride=args.stride,
        min_window_size=args.min_window_size,
    )

    artifacts = prepare_training_artifacts(
        csv_path=args.csv_path,
        model_name_or_path=args.model_name_or_path,
        output_dir=output_dir,
        interval_hours=args.interval_hours,
        encoding_config=encoding_config,
        window_config=window_config,
        sequence_length=args.sequence_length,
        dataset_name=args.dataset_name,
    )

    finetune_dir = output_dir / "finetuned"
    train_config = LLaMAFactoryTrainConfig(
        model_name_or_path=args.model_name_or_path,
        dataset_dir=str(artifacts.dataset_path.parent),
        dataset=args.dataset_name,
        output_dir=str(finetune_dir),
        tokenizer_dir=str(artifacts.tokenizer_dir),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        num_train_epochs=args.epochs,
        max_seq_length=args.sequence_length,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        lr_scheduler_type=args.scheduler,
        fp16=args.fp16,
        bf16=args.bf16,
        optim=args.optimizer,
    )

    train_config_path = args.train_config_path or output_dir / "train_config.json"
    config_path = write_llamafactory_config(train_config, train_config_path)

    print("=== Pipeline Summary ===")
    print(f"CSV source: {args.csv_path}")
    print(f"Birds processed: {artifacts.num_birds}")
    print(f"Training windows: {artifacts.num_windows}")
    print(f"Engineered features: {artifacts.features_path}")
    print(f"Tokenizer directory: {artifacts.tokenizer_dir}")
    print(f"Dataset JSON: {artifacts.dataset_path}")
    print(f"Dataset info: {artifacts.dataset_info_path}")
    print(f"LLaMA-Factory config: {config_path}")
    print("Launch training with:")
    print(f"  {suggested_train_command(config_path)}")


if __name__ == "__main__":
    main()
