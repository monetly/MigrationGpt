#!/usr/bin/env python3
"""MigrationGPT v2 Training Script.

Implements the v2 training pipeline with:
- Dual-layer H3 encoding (H3_6 + H3_5)
- Discrete time tokens (DOY, HOD, DT)
- Gap token handling for trajectory breaks
- Resolution Dropout for zero-shot robustness
- Two-phase training (256 -> 512 window size)
- Per-bird sampling strategy
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

from src.models import (
    DiscreteEncodingConfig,
    SequenceWindowConfigV2,
    TelemetryFeatureEngineerV2,
    MigrationSequenceDatasetV2,
    build_v2_vocabulary_list,
    create_v2_tokenizer,
    save_v2_vocabulary,
    get_vocabulary_stats,
)
from src.pre_process.pipeline_polars import run_pipeline


def load_and_filter_data(
    data_path: str | Path,
    min_duration_days: int = 180,
    interval_hours: int = 2,
    max_birds: int | None = None,
) -> pl.DataFrame:
    """Load and filter trajectory data.
    
    Args:
        data_path: Path to data (CSV file/dir or Parquet)
        min_duration_days: Minimum recording duration in days (default: 180)
        interval_hours: Resampling interval in hours (default: 2)
        max_birds: Maximum number of birds to load (for memory-constrained systems)
    
    Returns:
        Filtered DataFrame
    """
    data_path = Path(data_path)
    
    if data_path.suffix == ".parquet":
        print(f"Loading from Parquet (lazy): {data_path}")
        # Use lazy loading to reduce memory usage
        lf = pl.scan_parquet(data_path)
        
        # Get unique bird IDs first (lightweight query)
        bird_ids = lf.select("individual-local-identifier").unique().collect()["individual-local-identifier"].to_list()
        print(f"  Found {len(bird_ids)} birds in data")
        
        # Optionally limit number of birds
        if max_birds and len(bird_ids) > max_birds:
            import random
            random.shuffle(bird_ids)
            bird_ids = bird_ids[:max_birds]
            print(f"  Limiting to {max_birds} birds")
        
        # Filter and collect only needed birds
        df = lf.filter(
            pl.col("individual-local-identifier").is_in(bird_ids)
        ).collect()
        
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
    
    # Filter by duration (days)
    min_duration_hours = min_duration_days * 24
    if min_duration_hours > 0 and "datetime" in df.columns:
        durations = (
            df.group_by("individual-local-identifier")
            .agg([
                pl.col("datetime").min().alias("first_record"),
                pl.col("datetime").max().alias("last_record"),
            ])
            .with_columns(
                (pl.col("last_record") - pl.col("first_record"))
                .dt.total_hours()
                .alias("duration_hours")
            )
        )
        
        valid_birds = durations.filter(
            pl.col("duration_hours") > min_duration_hours
        )["individual-local-identifier"].to_list()
        
        if valid_birds:
            df = df.filter(pl.col("individual-local-identifier").is_in(valid_birds))
            print(f"After filtering (>{min_duration_days} days): "
                  f"{df.height:,} records, {len(valid_birds)} birds")
    
    return df


def prepare_training_data_streaming(
    data_path: Path,
    output_dir: Path,
    model_name_or_path: str,
    encoding_config: DiscreteEncodingConfig,
    window_config: SequenceWindowConfigV2,
    max_sequence_length: int = 512,
    apply_dropout: bool = True,
    max_birds: int | None = None,
    min_duration_days: int = 180,
) -> tuple:
    """Prepare training data with streaming to reduce memory usage.
    
    Processes birds one-by-one:
    1. First pass: collect vocabulary from all birds
    2. Second pass: create windows bird-by-bird
    
    Returns:
        tuple: (windows_list, tokenizer, model, num_birds)
    """
    from src.models.encoding_v2 import (
        TelemetryFeatureEngineerV2,
        detect_gaps_and_segment,
        build_windows_from_segments,
        SequenceWindowV2,
    )
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("Step 2a: Collecting vocabulary (first pass)...")
    
    # Lazy scan to get bird IDs
    lf = pl.scan_parquet(data_path)
    bird_ids = lf.select("individual-local-identifier").unique().collect()["individual-local-identifier"].to_list()
    
    if max_birds and len(bird_ids) > max_birds:
        import random
        random.shuffle(bird_ids)
        bird_ids = bird_ids[:max_birds]
    
    print(f"  Processing {len(bird_ids)} birds")
    
    # First pass: collect H3 tokens for vocabulary
    all_h3_6 = set()
    all_h3_5 = set()
    engineer = TelemetryFeatureEngineerV2(encoding_config)
    
    min_duration_hours = min_duration_days * 24
    valid_bird_ids = []
    
    for i, bird_id in enumerate(bird_ids):
        # Load single bird
        bird_df = lf.filter(pl.col("individual-local-identifier") == bird_id).collect()
        
        if bird_df.is_empty():
            continue
        
        # Check duration
        if "datetime" in bird_df.columns:
            duration_hours = (
                bird_df["datetime"].max() - bird_df["datetime"].min()
            ).total_seconds() / 3600
            if duration_hours < min_duration_hours:
                del bird_df
                continue
        
        valid_bird_ids.append(bird_id)
        
        # Transform to get H3 tokens
        try:
            feature_df = engineer.transform(bird_df)
            if "h3_6" in feature_df.columns:
                all_h3_6.update(feature_df["h3_6"].drop_nulls().unique().to_list())
            if "h3_5" in feature_df.columns:
                all_h3_5.update(feature_df["h3_5"].drop_nulls().unique().to_list())
        except Exception as e:
            print(f"    Warning: Failed to process bird {bird_id}: {e}")
        
        # Free memory
        del bird_df, feature_df
        
        if (i + 1) % 10 == 0:
            print(f"    Vocabulary pass: {i + 1}/{len(bird_ids)} birds")
    
    print(f"  Found {len(valid_bird_ids)} valid birds (>{min_duration_days} days)")
    print(f"  Collected {len(all_h3_6)} H3_6 and {len(all_h3_5)} H3_5 tokens")
    
    # Build vocabulary
    from src.models.encoding_v2 import GAP_TOKENS, DT_TOKENS, DISPLACEMENT_TOKENS, DOY_BUCKETS, HOD_BUCKETS
    
    vocabulary = []
    vocabulary.append("<PAD>")
    vocabulary.append("<BOS>")
    vocabulary.append("<EOS>")
    vocabulary.append("H3_6:UNK")
    vocabulary.append("H3_5:UNK")
    vocabulary.extend([f"H3_6:{h}" for h in sorted(all_h3_6)])
    vocabulary.extend([f"H3_5:{h}" for h in sorted(all_h3_5)])
    vocabulary.extend(GAP_TOKENS.keys())
    vocabulary.extend(DT_TOKENS.keys())
    vocabulary.extend(DISPLACEMENT_TOKENS.keys())
    vocabulary.extend([f"DOY_{i}" for i in range(DOY_BUCKETS)])
    vocabulary.extend([f"HOD_{i}" for i in range(HOD_BUCKETS)])
    
    vocab_path = output_dir / "vocabulary_v2.json"
    save_v2_vocabulary(vocabulary, vocab_path)
    print(f"  Vocabulary size: {len(vocabulary)} tokens")
    
    # Create tokenizer
    print("Step 2b: Creating tokenizer...")
    tokenizer_dir = output_dir / "tokenizer_v2"
    tokenizer, _ = create_v2_tokenizer(vocabulary, tokenizer_dir)
    
    # Load model
    print(f"Step 2c: Loading model: {model_name_or_path}...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        print(f"  Resizing embeddings: {model.get_input_embeddings().num_embeddings} -> {len(tokenizer)}")
        model.resize_token_embeddings(len(tokenizer))
    
    # Second pass: create windows bird-by-bird
    print("Step 2d: Creating windows (second pass)...")
    all_windows: list[SequenceWindowV2] = []
    
    for i, bird_id in enumerate(valid_bird_ids):
        # Load single bird
        bird_df = lf.filter(pl.col("individual-local-identifier") == bird_id).collect()
        
        try:
            # Transform
            feature_df = engineer.transform(bird_df)
            
            # Create segments and windows for this bird
            segments = detect_gaps_and_segment(
                feature_df,
                gap_threshold_hours=encoding_config.gap_threshold_hours,
            )
            
            windows = build_windows_from_segments(
                segments,
                encoding_config,
                window_config,
                apply_dropout=apply_dropout,
            )
            
            # Apply per-bird limit
            if encoding_config.windows_per_bird > 0 and len(windows) > encoding_config.windows_per_bird:
                import random
                windows = random.sample(windows, encoding_config.windows_per_bird)
            
            all_windows.extend(windows)
            
        except Exception as e:
            print(f"    Warning: Failed to create windows for bird {bird_id}: {e}")
        
        # Free memory
        del bird_df, feature_df
        
        if (i + 1) % 10 == 0:
            print(f"    Window pass: {i + 1}/{len(valid_bird_ids)} birds, total windows: {len(all_windows)}")
    
    print(f"  Total training windows: {len(all_windows)}")
    
    # Save sample tokens
    if all_windows:
        sample_path = output_dir / "sample_tokens.txt"
        with open(sample_path, "w") as f:
            for i in range(min(5, len(all_windows))):
                window = all_windows[i]
                f.write(f"=== Window {i} (bird: {window.bird_id}) ===\n")
                f.write(" ".join(window.tokens[:50]) + "...\n\n")
        print(f"  Saved sample tokens to: {sample_path}")
    
    return all_windows, tokenizer, model, len(valid_bird_ids)




def main() -> None:
    parser = argparse.ArgumentParser(
        description="MigrationGPT v2 Training with discrete token encoding."
    )
    
    # Data arguments
    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to trajectory data (CSV file/dir or Parquet).",
    )
    parser.add_argument(
        "--min-duration-days",
        type=int,
        default=180,
        help="Minimum recording duration in days (default: 180).",
    )
    parser.add_argument(
        "--interval-hours",
        type=int,
        default=2,
        help="Resampling interval in hours (default: 2).",
    )
    parser.add_argument(
        "--max-birds",
        type=int,
        default=None,
        help="Maximum birds to load (for memory-constrained systems).",
    )
    
    # Model arguments
    parser.add_argument(
        "--model-name-or-path",
        default="Qwen/Qwen3-0.6B",
        help="Base Qwen model to finetune.",
    )
    parser.add_argument(
        "--output-dir",
        default="results/training_v2",
        help="Output directory for all artifacts.",
    )
    
    # V2 encoding arguments
    parser.add_argument(
        "--h3-dropout-rate",
        type=float,
        default=0.2,
        help="Resolution dropout rate for H3_6 tokens (default: 0.2).",
    )
    parser.add_argument(
        "--windows-per-bird",
        type=int,
        default=30,
        help="Max windows per bird per epoch (default: 30).",
    )
    parser.add_argument(
        "--gap-threshold-hours",
        type=float,
        default=6.0,
        help="Gap threshold in hours (default: 6).",
    )
    
    # Window arguments
    parser.add_argument(
        "--window-size",
        type=int,
        default=512,
        help="Sequence window size in points (default: 512).",
    )
    parser.add_argument(
        "--stride",
        type=int,
        default=128,
        help="Window stride (default: 128).",
    )
    parser.add_argument(
        "--min-window-size",
        type=int,
        default=128,
        help="Minimum window size (default: 128).",
    )
    parser.add_argument(
        "--max-sequence-length",
        type=int,
        default=512,
        help="Max token sequence length (default: 512).",
    )
    
    # Two-phase training
    parser.add_argument(
        "--phase",
        type=int,
        choices=[1, 2],
        default=None,
        help="Training phase: 1=256 windows, 2=512 windows. Default: auto.",
    )
    parser.add_argument(
        "--resume-from",
        default=None,
        help="Resume from checkpoint (for phase 2).",
    )
    
    # Training arguments
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device batch size.")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--learning-rate", type=float, default=2e-5, help="Learning rate.")
    parser.add_argument("--epochs", type=float, default=3.0, help="Number of epochs.")
    parser.add_argument("--warmup-ratio", type=float, default=0.03, help="Warmup ratio.")
    parser.add_argument("--logging-steps", type=int, default=10, help="Logging interval.")
    parser.add_argument("--save-steps", type=int, default=500, help="Checkpoint save interval.")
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
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility.",
    )
    
    args = parser.parse_args()
    
    # Set random seeds
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    
    # Handle two-phase training
    if args.phase == 1:
        args.window_size = 256
        print("Phase 1: Using window_size=256")
    elif args.phase == 2:
        args.window_size = 512
        print("Phase 2: Using window_size=512")
    
    # Default to bf16 if neither specified and CUDA available
    if not args.fp16 and not args.bf16:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            args.bf16 = True
        elif torch.cuda.is_available():
            args.fp16 = True
    
    output_dir = Path(args.output_dir)
    checkpoints_dir = output_dir / "checkpoints"
    
    print("=" * 60)
    print("MigrationGPT v2 Training Pipeline")
    print("=" * 60)
    print(f"Data path: {args.data_path}")
    print(f"Model: {args.model_name_or_path}")
    print(f"Output: {output_dir}")
    print(f"H3 dropout rate: {args.h3_dropout_rate}")
    print(f"Windows per bird: {args.windows_per_bird}")
    print(f"Window size: {args.window_size}")
    print()
    
    if args.dry_run:
        print("[DRY RUN] Would execute the following steps:")
        print("  1. Load and filter trajectory data (≥180 days)")
        print("  2. Engineer features with v2 discrete encoding")
        print("  3. Build v2 vocabulary (H3_6, H3_5, DOY, HOD, DT, D)")
        print("  4. Create tokenizer with gap tokens")
        print("  5. Apply resolution dropout during training")
        print("  6. Train with HuggingFace Trainer")
        print("  7. Save model weights")
        return
    
    # Configure encoding
    encoding_config = DiscreteEncodingConfig(
        h3_resolution_fine=6,
        h3_resolution_coarse=5,
        gap_threshold_hours=args.gap_threshold_hours,
        min_duration_days=args.min_duration_days,
        h3_dropout_rate=args.h3_dropout_rate,
        windows_per_bird=args.windows_per_bird,
    )
    
    window_config = SequenceWindowConfigV2(
        window_size=args.window_size,
        stride=args.stride,
        min_window_size=args.min_window_size,
    )
    
    # Load data - use streaming for parquet to reduce memory
    data_path = Path(args.data_path)
    
    if data_path.suffix == ".parquet":
        # Streaming mode for large parquet files
        print("Step 1-2: Loading data with streaming (memory-efficient)...")
        windows_list, tokenizer, model, num_birds = prepare_training_data_streaming(
            data_path,
            output_dir,
            args.model_name_or_path if not args.resume_from else args.resume_from,
            encoding_config,
            window_config,
            max_sequence_length=args.max_sequence_length,
            apply_dropout=args.h3_dropout_rate > 0,
            max_birds=args.max_birds,
            min_duration_days=args.min_duration_days,
        )
        
        # Create a simple dataset wrapper from windows list
        from src.models.encoding_v2 import SequenceWindowV2
        
        class WindowListDataset(Dataset):
            """Simple dataset wrapper for pre-computed windows."""
            
            def __init__(
                self,
                windows: list[SequenceWindowV2],
                tokenizer,
                max_length: int = 512,
            ):
                self._windows = windows
                self.tokenizer = tokenizer
                self.max_length = max_length
            
            def __len__(self):
                return len(self._windows)
            
            def __getitem__(self, idx):
                window = self._windows[idx]
                tokens = list(window.tokens)
                
                if self.tokenizer.bos_token:
                    tokens = [self.tokenizer.bos_token] + tokens
                if self.tokenizer.eos_token:
                    tokens = tokens + [self.tokenizer.eos_token]
                
                encoded = self.tokenizer(
                    tokens,
                    is_split_into_words=True,
                    max_length=self.max_length,
                    truncation=True,
                    padding="max_length",
                    return_tensors="pt",
                )
                
                batch = {k: v.squeeze(0) for k, v in encoded.items()}
                labels = batch["input_ids"].clone()
                pad_id = self.tokenizer.pad_token_id
                if pad_id is not None:
                    labels = labels.masked_fill(labels == pad_id, -100)
                batch["labels"] = labels
                return batch
        
        dataset = WindowListDataset(windows_list, tokenizer, args.max_sequence_length)
        
        print("\n" + "=" * 60)
        print("Training Preparation Complete")
        print("=" * 60)
        print(f"  Birds: {num_birds}")
        print(f"  Training windows: {len(dataset)}")
        print(f"  Vocabulary size: {len(tokenizer)}")
    else:
        # Standard mode for CSV files (smaller data)
        print("Step 1: Loading data...")
        df = load_and_filter_data(
            args.data_path,
            min_duration_days=args.min_duration_days,
            interval_hours=args.interval_hours,
            max_birds=args.max_birds,
        )
        
        # Import TelemetryFeatureEngineerV2 here for CSV path
        from src.models.encoding_v2 import TelemetryFeatureEngineerV2
        engineer = TelemetryFeatureEngineerV2(encoding_config)
        feature_df = engineer.transform(df)
        
        # Build vocabulary
        vocabulary = build_v2_vocabulary_list(feature_df)
        tokenizer_dir = output_dir / "tokenizer_v2"
        tokenizer, _ = create_v2_tokenizer(vocabulary, tokenizer_dir)
        
        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path if not args.resume_from else args.resume_from,
            trust_remote_code=True,
            dtype=torch.bfloat16,
        )
        if model.get_input_embeddings().num_embeddings != len(tokenizer):
            model.resize_token_embeddings(len(tokenizer))
        
        # Create dataset
        dataset = MigrationSequenceDatasetV2(
            feature_df,
            tokenizer,
            encoding_config=encoding_config,
            window_config=window_config,
            max_sequence_length=args.max_sequence_length,
            apply_dropout=args.h3_dropout_rate > 0,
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
        seed=args.seed,
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,  # Causal LM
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
    print(f"  Resolution dropout: {args.h3_dropout_rate}")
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
    print("\nNext steps:")
    if args.phase == 1:
        print(f"  Run phase 2: python scripts/train_v2.py --phase 2 --resume-from {final_model_dir} ...")
    else:
        print(f"  Evaluate: python scripts/evaluate_memory.py --model-dir {final_model_dir} ...")


if __name__ == "__main__":
    main()
