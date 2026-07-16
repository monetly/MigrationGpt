#!/usr/bin/env python3
"""Training script for bird migration modeling with Qwen + H3 vocabulary.

Uses HuggingFace Trainer directly for training.

This script:
1. Loads and preprocesses trajectory data
2. Replaces Qwen vocabulary with H3 tokens
3. Trains the model using HuggingFace Trainer
4. Saves model weights
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl  # noqa: E402
import torch  # noqa: E402
from transformers import (  # noqa: E402
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from src.models import (  # noqa: E402
    HybridEncodingConfig,
    MigrationSequenceDataset,
    SequenceWindowConfig,
    TelemetryFeatureEngineer,
    collect_h3_vocabulary,
    create_h3_only_tokenizer,
    save_h3_vocabulary,
)
from src.pre_process.pipeline_polars import run_pipeline  # noqa: E402


def load_filtered_data(
    data_path: str | Path,
    min_duration_hours: float = 5000.0,
    interval_hours: int = 2,
) -> pl.DataFrame:
    """Load and filter trajectory data."""
    data_path = Path(data_path)

    if data_path.suffix == ".parquet":
        print(f"Loading from Parquet: {data_path}")
        df = pl.read_parquet(data_path)
    else:
        print(f"Loading and resampling from: {data_path}")
        if data_path.is_file():
            df = run_pipeline(str(data_path), interval_hours=interval_hours)
        else:
            frames = []
            csv_files = list(data_path.glob("*.csv"))
            if not csv_files:
                csv_files = list(data_path.rglob("*.csv"))

            for csv_file in csv_files:
                print(f"  Processing: {csv_file.name}")
                frame = run_pipeline(str(csv_file), interval_hours=interval_hours)
                if not frame.is_empty():
                    frames.append(frame)

            if not frames:
                raise ValueError(f"No data loaded from {data_path}")

            df = pl.concat(frames, how="vertical").sort(
                ["individual-local-identifier", "datetime"]
            )

    print(f"Total records: {df.height:,}")
    print(f"Total birds: {df['individual-local-identifier'].n_unique()}")

    # Filter by duration if needed
    if min_duration_hours > 0 and "datetime" in df.columns:
        durations = (
            df.group_by("individual-local-identifier")
            .agg(
                [
                    pl.col("datetime").min().alias("first_record"),
                    pl.col("datetime").max().alias("last_record"),
                ]
            )
            .with_columns(
                (pl.col("last_record") - pl.col("first_record"))
                .dt.total_hours()
                .alias("duration_hours")
            )
        )

        valid_birds = durations.filter(pl.col("duration_hours") > min_duration_hours)[
            "individual-local-identifier"
        ].to_list()

        if valid_birds:
            df = df.filter(pl.col("individual-local-identifier").is_in(valid_birds))
            print(
                f"After filtering (>{min_duration_hours}h): {df.height:,} records, {len(valid_birds)} birds"  # noqa: E501
            )

    return df


def prepare_training_data(
    df: pl.DataFrame,
    output_dir: Path,
    model_name_or_path: str,
    encoding_config: HybridEncodingConfig,
    window_config: SequenceWindowConfig,
    sequence_length: int = 512,
) -> tuple:
    """Prepare training data and return dataset, tokenizer, and model."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Feature engineering
    print("Engineering features...")
    engineer = TelemetryFeatureEngineer(encoding_config)
    feature_df = engineer.transform(df)

    features_path = output_dir / "features.parquet"
    feature_df.write_parquet(features_path)
    print(f"  Saved features to: {features_path}")

    # Collect H3 vocabulary
    print("Collecting H3 vocabulary...")
    h3_tokens = collect_h3_vocabulary(feature_df)
    vocab_path = output_dir / "h3_vocabulary.json"
    save_h3_vocabulary(h3_tokens, vocab_path)
    print(f"  Vocabulary size: {len(h3_tokens)} H3 tokens")

    # Replace vocabulary and save tokenizer
    print("Replacing Qwen vocabulary with H3 tokens...")
    tokenizer_dir = output_dir / "tokenizer"
    # tokenizer, vocab_size = replace_qwen_vocabulary(
    #     model_name_or_path,
    #     h3_tokens,
    #     tokenizer_dir,
    # )
    tokenizer, vocab_size = create_h3_only_tokenizer(
        h3_tokens,
        tokenizer_dir,
    )
    # Set padding token if not set
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"  Total vocabulary size: {len(tokenizer)}")

    # Load and resize model
    print("Loading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )

    # Resize embeddings if needed
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        print(
            f"  Resizing embeddings: {model.get_input_embeddings().num_embeddings} -> {len(tokenizer)}"  # noqa: E501
        )
        model.resize_token_embeddings(len(tokenizer))

    # Create dataset
    print("Creating training dataset...")
    dataset = MigrationSequenceDataset(
        feature_df,
        tokenizer,
        sequence_length=sequence_length,
        window_config=window_config,
    )
    print(f"  Training windows: {len(dataset)}")

    return dataset, tokenizer, model, feature_df


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train Qwen model for bird migration trajectory prediction."
    )

    # Data arguments
    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to trajectory data (CSV file/dir or Parquet).",
    )
    parser.add_argument(
        "--min-duration-hours",
        type=float,
        default=5000.0,
        help="Minimum recording duration in hours (default: 5000).",
    )
    parser.add_argument(
        "--interval-hours",
        type=int,
        default=2,
        help="Resampling interval in hours (default: 2).",
    )

    # Model arguments
    parser.add_argument(
        "--model-name-or-path",
        default="Qwen/Qwen3-0.6B",
        help="Base Qwen model to finetune.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/training",
        help="Output directory for all artifacts.",
    )

    # Encoding arguments
    parser.add_argument("--h3-resolution", type=int, default=6, help="H3 resolution.")
    parser.add_argument(
        "--window-size", type=int, default=64, help="Sequence window size."
    )
    parser.add_argument("--stride", type=int, default=32, help="Window stride.")
    parser.add_argument(
        "--min-window-size", type=int, default=8, help="Minimum window size."
    )
    parser.add_argument(
        "--sequence-length", type=int, default=512, help="Max sequence length."
    )

    # Training arguments
    parser.add_argument(
        "--batch-size", type=int, default=4, help="Per-device batch size."
    )
    parser.add_argument(
        "--grad-accum", type=int, default=4, help="Gradient accumulation steps."
    )
    parser.add_argument(
        "--learning-rate", type=float, default=2e-5, help="Learning rate."
    )
    parser.add_argument("--epochs", type=float, default=3.0, help="Number of epochs.")
    parser.add_argument(
        "--warmup-ratio", type=float, default=0.03, help="Warmup ratio."
    )
    parser.add_argument(
        "--logging-steps", type=int, default=10, help="Logging interval."
    )
    parser.add_argument(
        "--save-steps", type=int, default=500, help="Checkpoint save interval."
    )
    parser.add_argument("--fp16", action="store_true", help="Use FP16 mixed precision.")
    parser.add_argument("--bf16", action="store_true", help="Use BF16 mixed precision.")

    # Run control
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only prepare data, don't train.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Show what would be done without executing.",
    )

    args = parser.parse_args()

    # Default to bf16 if neither specified and CUDA available
    if not args.fp16 and not args.bf16:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            args.bf16 = True
        elif torch.cuda.is_available():
            args.fp16 = True

    output_dir = Path(args.output_dir)
    checkpoints_dir = output_dir / "checkpoints"

    print("=" * 60)
    print("Bird Migration Training Pipeline (HuggingFace Trainer)")
    print("=" * 60)
    print(f"Data path: {args.data_path}")
    print(f"Model: {args.model_name_or_path}")
    print(f"Output: {output_dir}")
    print()

    if args.dry_run:
        print("[DRY RUN] Would execute the following steps:")
        print("  1. Load and filter trajectory data")
        print("  2. Engineer features with H3 encoding")
        print("  3. Replace Qwen vocabulary with H3 tokens")
        print("  4. Train with HuggingFace Trainer")
        print("  5. Save model weights")
        return

    # Load data
    print("Step 1: Loading data...")
    df = load_filtered_data(
        args.data_path,
        min_duration_hours=args.min_duration_hours,
        interval_hours=args.interval_hours,
    )

    # Prepare training data
    print("\nStep 2: Preparing training data...")
    encoding_config = HybridEncodingConfig(h3_resolution=args.h3_resolution)
    window_config = SequenceWindowConfig(
        window_size=args.window_size,
        stride=args.stride,
        min_window_size=args.min_window_size,
    )

    dataset, tokenizer, model, feature_df = prepare_training_data(
        df,
        output_dir,
        args.model_name_or_path,
        encoding_config,
        window_config,
        sequence_length=args.sequence_length,
    )

    print("\n" + "=" * 60)
    print("Training Preparation Complete")
    print("=" * 60)
    print(f"  Birds: {feature_df['individual-local-identifier'].n_unique()}")
    print(f"  Training windows: {len(dataset)}")
    print(f"  Vocabulary size: {len(tokenizer)}")

    if args.prepare_only:
        print("\n[PREPARE ONLY] Training not launched.")
        return

    # Configure training
    print("\nStep 3: Training...")
    training_args = TrainingArguments(
        output_dir=str(checkpoints_dir),
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.learning_rate,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=3,
        fp16=args.fp16,
        bf16=args.bf16,
        dataloader_num_workers=4,
        remove_unused_columns=False,
        report_to="none",
        lr_scheduler_type="cosine",
        optim="adamw_torch",
    )

    # Data collator for language modeling
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM, not masked LM
    )

    # Create trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=data_collator,
    )

    # Train
    print(f"\nStarting training for {args.epochs} epochs...")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Gradient accumulation: {args.grad_accum}")
    print(f"  Effective batch size: {args.batch_size * args.grad_accum}")
    print(f"  Learning rate: {args.learning_rate}")
    print()

    trainer.train()

    # Save final model
    print("\nStep 4: Saving model...")
    final_model_dir = output_dir / "final_model"
    trainer.save_model(str(final_model_dir))
    tokenizer.save_pretrained(str(final_model_dir))

    print("\n" + "=" * 60)
    print("Training Complete!")
    print("=" * 60)
    print(f"Model saved to: {final_model_dir}")
    print(f"Checkpoints saved to: {checkpoints_dir}")


if __name__ == "__main__":
    main()
