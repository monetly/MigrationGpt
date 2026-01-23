#!/usr/bin/env python3
"""Structure ablation experiments for MigrationGPT v2.

Implements structure-destroying control experiments:
- Segment shuffling: Randomly reorder 7-day trajectory blocks
- Compare Memory Gain between real and shuffled trajectories

Success criterion:
- Real trajectory MemoryGain >> Shuffled trajectory MemoryGain
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from pathlib import Path
from collections import defaultdict
from datetime import timedelta

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.models import (
    DiscreteEncodingConfig,
    SequenceWindowConfigV2,
    TelemetryFeatureEngineerV2,
    MigrationSequenceDatasetV2,
)
from src.pre_process.pipeline_polars import run_pipeline


# Segment length for shuffling (7 days = 168 hours at 2h intervals = 84 steps)
SEGMENT_DAYS = 7
SEGMENT_STEPS = 84  # 7 days * 24 hours / 2 hours


def shuffle_trajectory_segments(
    df: pl.DataFrame,
    segment_steps: int = SEGMENT_STEPS,
    seed: int = 42,
) -> pl.DataFrame:
    """Shuffle trajectory segments within each bird.
    
    Divides each bird's trajectory into fixed-size blocks and
    randomly reorders them, destroying long-range temporal structure.
    
    Args:
        df: DataFrame with trajectory data
        segment_steps: Number of consecutive points per segment
        seed: Random seed for reproducibility
    
    Returns:
        DataFrame with shuffled segments
    """
    random.seed(seed)
    
    if df.is_empty():
        return df
    
    sorted_df = df.sort(["individual-local-identifier", "datetime"])
    groups = sorted_df.partition_by("individual-local-identifier", maintain_order=True)
    
    shuffled_frames = []
    
    for group in groups:
        bird_id = group["individual-local-identifier"][0]
        rows = group.to_dicts()
        
        # Split into segments
        segments = []
        for i in range(0, len(rows), segment_steps):
            segment = rows[i:i + segment_steps]
            if len(segment) >= segment_steps // 2:  # Keep segments at least half-size
                segments.append(segment)
        
        if len(segments) <= 1:
            # Not enough segments to shuffle
            shuffled_frames.append(group)
            continue
        
        # Shuffle segments
        random.shuffle(segments)
        
        # Reconstruct DataFrame
        shuffled_rows = []
        for segment in segments:
            shuffled_rows.extend(segment)
        
        shuffled_frames.append(pl.DataFrame(shuffled_rows))
    
    return pl.concat(shuffled_frames, how="vertical")


def compute_memory_gain_for_df(
    model,
    tokenizer,
    device: str,
    df: pl.DataFrame,
    encoding_config: DiscreteEncodingConfig,
    window_config: SequenceWindowConfigV2,
    k_short: int = 16,
    k_long: int = 512,
    label: str = "original",
) -> pl.DataFrame:
    """Compute Memory Gain for a given DataFrame."""
    
    # Feature engineering
    engineer = TelemetryFeatureEngineerV2(encoding_config)
    feature_df = engineer.transform(df)
    
    # Create dataset
    dataset = MigrationSequenceDatasetV2(
        feature_df,
        tokenizer,
        encoding_config=encoding_config,
        window_config=window_config,
        apply_dropout=False,
    )
    
    if len(dataset) == 0:
        return pl.DataFrame()
    
    print(f"  Computing {label} Memory Gain ({len(dataset)} windows)...")
    
    bird_stats: dict[str, dict] = defaultdict(lambda: {
        "nll_short_sum": 0.0,
        "nll_long_sum": 0.0,
        "count_short": 0,
        "count_long": 0,
        "sample_count": 0,
    })
    
    for idx in range(len(dataset)):
        sample = dataset[idx]
        meta = dataset.window_metadata(idx)
        
        input_ids = sample["input_ids"].unsqueeze(0).to(device)
        attention_mask = sample["attention_mask"].unsqueeze(0).to(device)
        
        # Short context NLL
        nll_short, count_short = _compute_nll_with_limit(
            model, tokenizer, device, input_ids, attention_mask, k_short
        )
        
        # Long context NLL
        nll_long, count_long = _compute_nll_with_limit(
            model, tokenizer, device, input_ids, attention_mask, k_long
        )
        
        stats = bird_stats[meta.bird_id]
        stats["nll_short_sum"] += nll_short
        stats["nll_long_sum"] += nll_long
        stats["count_short"] += count_short
        stats["count_long"] += count_long
        stats["sample_count"] += 1
        
        if (idx + 1) % 100 == 0:
            print(f"    Processed {idx + 1}/{len(dataset)}")
    
    # Aggregate
    rows = []
    for bird_id, stats in bird_stats.items():
        if stats["count_short"] == 0 or stats["count_long"] == 0:
            continue
        
        avg_nll_short = stats["nll_short_sum"] / stats["count_short"]
        avg_nll_long = stats["nll_long_sum"] / stats["count_long"]
        memory_gain = avg_nll_short - avg_nll_long
        
        rows.append({
            "bird_id": bird_id,
            "condition": label,
            "nll_short": avg_nll_short,
            "nll_long": avg_nll_long,
            "memory_gain": memory_gain,
            "ppl_short": math.exp(avg_nll_short),
            "ppl_long": math.exp(avg_nll_long),
            "samples": stats["sample_count"],
        })
    
    return pl.DataFrame(rows)


def _compute_nll_with_limit(
    model,
    tokenizer,
    device: str,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    context_length: int,
) -> tuple[float, int]:
    """Compute NLL with limited context."""
    seq_len = input_ids.size(1)
    
    if context_length >= seq_len:
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
        
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_mask = attention_mask[:, 1:].contiguous()
        
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        ).view(shift_labels.size())
        
        pad_id = tokenizer.pad_token_id
        valid_mask = (shift_labels != pad_id).float() * shift_mask.float()
        
        return (loss * valid_mask).sum().item(), int(valid_mask.sum().item())
    
    # Sliding context
    total_nll = 0.0
    token_count = 0
    
    for pos in range(1, seq_len):
        if attention_mask[0, pos] == 0:
            continue
        if input_ids[0, pos] == tokenizer.pad_token_id:
            continue
        
        start = max(0, pos - context_length)
        context_ids = input_ids[:, start:pos]
        context_mask = attention_mask[:, start:pos]
        
        with torch.no_grad():
            outputs = model(input_ids=context_ids, attention_mask=context_mask)
            logits = outputs.logits[:, -1, :]
        
        target = input_ids[0, pos]
        loss = F.cross_entropy(logits, target.unsqueeze(0))
        
        total_nll += loss.item()
        token_count += 1
    
    return total_nll, token_count


def run_ablation(
    model,
    tokenizer,
    device: str,
    df: pl.DataFrame,
    encoding_config: DiscreteEncodingConfig,
    window_config: SequenceWindowConfigV2,
    k_short: int = 16,
    k_long: int = 512,
    n_shuffles: int = 3,
    seed: int = 42,
) -> pl.DataFrame:
    """Run structure ablation experiment.
    
    Compares Memory Gain between:
    1. Original (real) trajectories
    2. Shuffled (structure-destroyed) trajectories
    
    Args:
        n_shuffles: Number of shuffle replicates
    
    Returns:
        Combined DataFrame with results
    """
    all_results = []
    
    # Original trajectories
    print("\n[1] Computing Memory Gain for ORIGINAL trajectories...")
    original_df = compute_memory_gain_for_df(
        model, tokenizer, device, df,
        encoding_config, window_config,
        k_short=k_short, k_long=k_long,
        label="original",
    )
    all_results.append(original_df)
    
    # Shuffled trajectories
    for i in range(n_shuffles):
        print(f"\n[{i+2}] Computing Memory Gain for SHUFFLED trajectories (replicate {i+1})...")
        
        shuffled_df = shuffle_trajectory_segments(df, seed=seed + i)
        
        result = compute_memory_gain_for_df(
            model, tokenizer, device, shuffled_df,
            encoding_config, window_config,
            k_short=k_short, k_long=k_long,
            label=f"shuffled_{i+1}",
        )
        all_results.append(result)
    
    return pl.concat(all_results, how="vertical")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Structure ablation experiments for MigrationGPT v2."
    )
    
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--interval-hours", type=int, default=2)
    parser.add_argument("--min-duration-days", type=int, default=30)
    
    parser.add_argument("--k-short", type=int, default=16)
    parser.add_argument("--k-long", type=int, default=512)
    parser.add_argument("--n-shuffles", type=int, default=3)
    parser.add_argument("--segment-steps", type=int, default=SEGMENT_STEPS)
    parser.add_argument("--seed", type=int, default=42)
    
    parser.add_argument("--output", "-o", default="ablation_results.csv")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-resample", action="store_true", help="Skip resampling, load raw CSV.")
    parser.add_argument("--min-window-size", type=int, default=16, help="Minimum window size.")
    
    args = parser.parse_args()
    
    # Load model
    model_dir = Path(args.model_dir)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Loading model from: {model_dir}")
    
    tokenizer_dir = model_dir / "tokenizer_v2"
    if not tokenizer_dir.exists():
        tokenizer_dir = model_dir.parent / "tokenizer_v2"
    if not tokenizer_dir.exists():
        tokenizer_dir = model_dir
    
    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_dir),
        local_files_only=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        dtype=torch.float16 if device == "cuda" else torch.float32,
        local_files_only=True,
    )
    
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))
    
    model.to(device)
    model.eval()
    
    # Load data
    print(f"\nLoading data from: {args.data_path}")
    data_path = Path(args.data_path)
    
    if data_path.suffix == ".parquet":
        df = pl.read_parquet(data_path)
    elif args.no_resample:
        df = pl.read_csv(data_path)
        if df.schema.get("datetime") == pl.Utf8:
            df = df.with_columns(pl.col("datetime").str.strptime(pl.Datetime, strict=False))
        df = df.sort(["individual-local-identifier", "datetime"])
    else:
        df = run_pipeline(str(data_path), interval_hours=args.interval_hours)
    
    print(f"Loaded {df.height:,} records, {df['individual-local-identifier'].n_unique()} birds")
    
    # Config
    encoding_config = DiscreteEncodingConfig(
        min_duration_days=args.min_duration_days,
        h3_dropout_rate=0.0,
    )
    
    window_config = SequenceWindowConfigV2(
        window_size=512,
        stride=max(16, args.min_window_size // 2),
        min_window_size=args.min_window_size,
    )
    
    # Run ablation
    print("\n" + "=" * 60)
    print("Structure Ablation Experiment")
    print("=" * 60)
    print(f"Segment size: {args.segment_steps} steps (~{args.segment_steps * 2 / 24:.1f} days)")
    print(f"K_short={args.k_short}, K_long={args.k_long}")
    print(f"Number of shuffle replicates: {args.n_shuffles}")
    
    results = run_ablation(
        model, tokenizer, device, df,
        encoding_config, window_config,
        k_short=args.k_short,
        k_long=args.k_long,
        n_shuffles=args.n_shuffles,
        seed=args.seed,
    )
    
    # Save results
    results.write_csv(args.output)
    print(f"\nResults saved to: {args.output}")
    
    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    
    summary = (
        results.group_by("condition")
        .agg([
            pl.col("memory_gain").mean().alias("mean_memory_gain"),
            pl.col("memory_gain").std().alias("std_memory_gain"),
            pl.len().alias("n_birds"),
        ])
        .sort("condition")
    )
    
    print(summary)
    
    # Statistical comparison
    original_gains = results.filter(pl.col("condition") == "original")["memory_gain"].to_list()
    shuffled_gains = results.filter(pl.col("condition").str.starts_with("shuffled"))["memory_gain"].to_list()
    
    if original_gains and shuffled_gains:
        mean_orig = sum(original_gains) / len(original_gains)
        mean_shuf = sum(shuffled_gains) / len(shuffled_gains)
        
        print(f"\nMean Original Memory Gain: {mean_orig:.4f}")
        print(f"Mean Shuffled Memory Gain: {mean_shuf:.4f}")
        print(f"Difference: {mean_orig - mean_shuf:.4f}")
        
        if mean_orig > mean_shuf:
            print("\n✓ SUCCESS: Original trajectories show higher Memory Gain than shuffled.")
            print("  → Long-term dependencies reflect actual trajectory structure.")
        else:
            print("\n✗ WARNING: Shuffled trajectories have similar or higher Memory Gain.")
            print("  → Memory metric may not reflect trajectory structure.")
    
    print("\nAblation completed!")


if __name__ == "__main__":
    main()
