#!/usr/bin/env python3
"""Memory evaluation script for MigrationGPT v2.

Computes memory-related metrics:
- Raw NLL/PPL: Basic negative log-likelihood and perplexity
- Backoff NLL: NLL with H3_6 tokens replaced by UNK
- Memory Gain: NLL(K_short) - NLL(K_long) 
- NLL-K Curve: NLL at various context lengths
- Structure ablation: Comparison with shuffled segments
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from collections import defaultdict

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
    apply_h3_backoff,
)
from src.pre_process.pipeline_polars import run_pipeline


# Default context lengths for memory curve
DEFAULT_CONTEXT_LENGTHS = [16, 64, 256, 512]


def load_model_and_tokenizer(
    model_dir: str | Path,
    device: str | None = None,
) -> tuple:
    """Load model and tokenizer from checkpoint."""
    model_dir = Path(model_dir)
    
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Loading model from: {model_dir}")
    
    # Find tokenizer
    tokenizer_dir = model_dir / "tokenizer_v2"
    if not tokenizer_dir.exists():
        tokenizer_dir = model_dir.parent / "tokenizer_v2"
    if not tokenizer_dir.exists():
        tokenizer_dir = model_dir
    
    print(f"Loading tokenizer from: {tokenizer_dir}")
    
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
    
    return model, tokenizer, device


def compute_nll_with_context_limit(
    model,
    tokenizer,
    device: str,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    context_length: int,
) -> tuple[float, int]:
    """Compute NLL with limited context length.
    
    Only the last `context_length` tokens are used as context for prediction.
    
    Returns:
        tuple: (total_nll, token_count)
    """
    seq_len = input_ids.size(1)
    
    if context_length >= seq_len:
        # Full context
        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
        
        # Shift for causal LM
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = input_ids[:, 1:].contiguous()
        shift_mask = attention_mask[:, 1:].contiguous()
        
        # Compute per-token loss
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        ).view(shift_labels.size())
        
        # Mask padding
        pad_id = tokenizer.pad_token_id
        valid_mask = (shift_labels != pad_id).float() * shift_mask.float()
        
        total_nll = (loss * valid_mask).sum().item()
        token_count = valid_mask.sum().item()
        
        return total_nll, int(token_count)
    
    # Limited context: slide through sequence
    total_nll = 0.0
    token_count = 0
    
    for pos in range(1, seq_len):
        if attention_mask[0, pos] == 0:
            continue
        if input_ids[0, pos] == tokenizer.pad_token_id:
            continue
        
        # Context window: [max(0, pos-context_length):pos]
        start = max(0, pos - context_length)
        context_ids = input_ids[:, start:pos]
        context_mask = attention_mask[:, start:pos]
        
        with torch.no_grad():
            outputs = model(input_ids=context_ids, attention_mask=context_mask)
            logits = outputs.logits[:, -1, :]  # Last position
        
        target = input_ids[0, pos]
        loss = F.cross_entropy(logits, target.unsqueeze(0))
        
        total_nll += loss.item()
        token_count += 1
    
    return total_nll, token_count


def compute_memory_gain(
    model,
    tokenizer,
    device: str,
    dataset: MigrationSequenceDatasetV2,
    k_short: int = 16,
    k_long: int = 512,
    batch_size: int = 1,
) -> pl.DataFrame:
    """Compute Memory Gain for each bird.
    
    MemoryGain = NLL(K_short) - NLL(K_long)
    
    Higher values indicate stronger long-term dependencies.
    """
    bird_stats: dict[str, dict] = defaultdict(lambda: {
        "nll_short_sum": 0.0,
        "nll_long_sum": 0.0,
        "token_count_short": 0,
        "token_count_long": 0,
        "sample_count": 0,
    })
    
    print(f"Computing Memory Gain (K_short={k_short}, K_long={k_long})...")
    
    for idx in range(len(dataset)):
        sample = dataset[idx]
        meta = dataset.window_metadata(idx)
        
        input_ids = sample["input_ids"].unsqueeze(0).to(device)
        attention_mask = sample["attention_mask"].unsqueeze(0).to(device)
        
        # NLL with short context
        nll_short, count_short = compute_nll_with_context_limit(
            model, tokenizer, device, input_ids, attention_mask, k_short
        )
        
        # NLL with long context
        nll_long, count_long = compute_nll_with_context_limit(
            model, tokenizer, device, input_ids, attention_mask, k_long
        )
        
        stats = bird_stats[meta.bird_id]
        stats["nll_short_sum"] += nll_short
        stats["nll_long_sum"] += nll_long
        stats["token_count_short"] += count_short
        stats["token_count_long"] += count_long
        stats["sample_count"] += 1
        
        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(dataset)} windows")
    
    # Aggregate results
    rows = []
    for bird_id, stats in bird_stats.items():
        if stats["token_count_short"] == 0 or stats["token_count_long"] == 0:
            continue
        
        avg_nll_short = stats["nll_short_sum"] / stats["token_count_short"]
        avg_nll_long = stats["nll_long_sum"] / stats["token_count_long"]
        memory_gain = avg_nll_short - avg_nll_long
        
        rows.append({
            "bird_id": bird_id,
            "nll_short": avg_nll_short,
            "nll_long": avg_nll_long,
            "memory_gain": memory_gain,
            "ppl_short": math.exp(avg_nll_short),
            "ppl_long": math.exp(avg_nll_long),
            "samples": stats["sample_count"],
        })
    
    return pl.DataFrame(rows)


def compute_backoff_nll(
    model,
    tokenizer,
    device: str,
    dataset: MigrationSequenceDatasetV2,
    batch_size: int = 1,
) -> pl.DataFrame:
    """Compute Backoff NLL (H3_6 replaced with UNK).
    
    This metric is robust to spatial OOD and useful for
    cross-region zero-shot evaluation.
    """
    bird_stats: dict[str, dict] = defaultdict(lambda: {
        "nll_raw_sum": 0.0,
        "nll_backoff_sum": 0.0,
        "token_count": 0,
        "sample_count": 0,
    })
    
    print("Computing Backoff NLL (H3_6 -> UNK)...")
    
    for idx in range(len(dataset)):
        sample = dataset[idx]
        meta = dataset.window_metadata(idx)
        
        # Raw NLL
        input_ids = sample["input_ids"].unsqueeze(0).to(device)
        attention_mask = sample["attention_mask"].unsqueeze(0).to(device)
        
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
        raw_nll = (loss * valid_mask).sum().item()
        token_count = valid_mask.sum().item()
        
        # Backoff NLL (replace H3_6 tokens)
        backoff_tokens = apply_h3_backoff(meta.tokens, backoff_h3_6=True, backoff_h3_5=False)
        
        # Re-tokenize with backoff
        if tokenizer.bos_token:
            backoff_tokens = [tokenizer.bos_token] + backoff_tokens
        if tokenizer.eos_token:
            backoff_tokens = backoff_tokens + [tokenizer.eos_token]
        
        backoff_encoded = tokenizer(
            backoff_tokens,
            is_split_into_words=True,
            max_length=input_ids.size(1),
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        
        backoff_ids = backoff_encoded["input_ids"].to(device)
        backoff_mask = backoff_encoded["attention_mask"].to(device)
        
        with torch.no_grad():
            outputs = model(input_ids=backoff_ids, attention_mask=backoff_mask)
            logits = outputs.logits
        
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = backoff_ids[:, 1:].contiguous()
        shift_mask = backoff_mask[:, 1:].contiguous()
        
        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            reduction="none",
        ).view(shift_labels.size())
        
        valid_mask = (shift_labels != pad_id).float() * shift_mask.float()
        backoff_nll = (loss * valid_mask).sum().item()
        
        stats = bird_stats[meta.bird_id]
        stats["nll_raw_sum"] += raw_nll
        stats["nll_backoff_sum"] += backoff_nll
        stats["token_count"] += token_count
        stats["sample_count"] += 1
        
        if (idx + 1) % 100 == 0:
            print(f"  Processed {idx + 1}/{len(dataset)} windows")
    
    # Aggregate
    rows = []
    for bird_id, stats in bird_stats.items():
        if stats["token_count"] == 0:
            continue
        
        avg_nll_raw = stats["nll_raw_sum"] / stats["token_count"]
        avg_nll_backoff = stats["nll_backoff_sum"] / stats["token_count"]
        
        rows.append({
            "bird_id": bird_id,
            "raw_nll": avg_nll_raw,
            "backoff_nll": avg_nll_backoff,
            "raw_ppl": math.exp(avg_nll_raw),
            "backoff_ppl": math.exp(avg_nll_backoff),
            "nll_increase": avg_nll_backoff - avg_nll_raw,
            "samples": stats["sample_count"],
        })
    
    return pl.DataFrame(rows)


def compute_nll_curve(
    model,
    tokenizer,
    device: str,
    dataset: MigrationSequenceDatasetV2,
    context_lengths: list[int] | None = None,
) -> pl.DataFrame:
    """Compute NLL at multiple context lengths.
    
    Returns DataFrame with columns for each K value.
    """
    context_lengths = context_lengths or DEFAULT_CONTEXT_LENGTHS
    
    bird_stats: dict[str, dict] = defaultdict(lambda: {
        f"nll_k{k}_sum": 0.0 for k in context_lengths
    } | {
        f"count_k{k}": 0 for k in context_lengths
    } | {"sample_count": 0})
    
    print(f"Computing NLL curve for K ∈ {context_lengths}...")
    
    for idx in range(len(dataset)):
        sample = dataset[idx]
        meta = dataset.window_metadata(idx)
        
        input_ids = sample["input_ids"].unsqueeze(0).to(device)
        attention_mask = sample["attention_mask"].unsqueeze(0).to(device)
        
        for k in context_lengths:
            nll, count = compute_nll_with_context_limit(
                model, tokenizer, device, input_ids, attention_mask, k
            )
            bird_stats[meta.bird_id][f"nll_k{k}_sum"] += nll
            bird_stats[meta.bird_id][f"count_k{k}"] += count
        
        bird_stats[meta.bird_id]["sample_count"] += 1
        
        if (idx + 1) % 50 == 0:
            print(f"  Processed {idx + 1}/{len(dataset)} windows")
    
    # Aggregate
    rows = []
    for bird_id, stats in bird_stats.items():
        row = {"bird_id": bird_id, "samples": stats["sample_count"]}
        
        for k in context_lengths:
            count = stats[f"count_k{k}"]
            if count > 0:
                row[f"nll_k{k}"] = stats[f"nll_k{k}_sum"] / count
                row[f"ppl_k{k}"] = math.exp(row[f"nll_k{k}"])
            else:
                row[f"nll_k{k}"] = None
                row[f"ppl_k{k}"] = None
        
        rows.append(row)
    
    return pl.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate memory metrics for MigrationGPT v2."
    )
    
    # Model
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to trained model checkpoint.",
    )
    
    # Data
    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to trajectory data.",
    )
    parser.add_argument(
        "--interval-hours",
        type=int,
        default=2,
    )
    parser.add_argument(
        "--min-duration-days",
        type=int,
        default=1,
        help="Minimum duration for evaluation (default: 1 day).",
    )
    parser.add_argument(
        "--no-resample",
        action="store_true",
        help="Skip resampling, load raw CSV directly (for inference data).",
    )
    
    # Metrics
    parser.add_argument(
        "--compute-memory-gain",
        action="store_true",
        help="Compute Memory Gain metric.",
    )
    parser.add_argument(
        "--compute-backoff",
        action="store_true",
        help="Compute Backoff NLL metric.",
    )
    parser.add_argument(
        "--compute-curve",
        action="store_true",
        help="Compute NLL-K curve.",
    )
    parser.add_argument(
        "--compute-all",
        action="store_true",
        help="Compute all metrics.",
    )
    
    # Memory gain parameters
    parser.add_argument("--k-short", type=int, default=16, help="Short context length.")
    parser.add_argument("--k-long", type=int, default=512, help="Long context length.")
    
    # Output
    parser.add_argument("--output", "-o", help="Output file prefix.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--min-window-size", type=int, default=16, help="Minimum points per window (default: 16).")
    
    args = parser.parse_args()
    
    if args.compute_all:
        args.compute_memory_gain = True
        args.compute_backoff = True
        args.compute_curve = True
    
    if not any([args.compute_memory_gain, args.compute_backoff, args.compute_curve]):
        parser.error("Specify at least one metric to compute (or --compute-all)")
    
    # Load model
    model, tokenizer, device = load_model_and_tokenizer(args.model_dir, args.device)
    
    # Load data
    print(f"\nLoading data from: {args.data_path}")
    data_path = Path(args.data_path)
    
    if data_path.suffix == ".parquet":
        df = pl.read_parquet(data_path)
    elif args.no_resample:
        # Load raw CSV without resampling (for inference data)
        df = pl.read_csv(data_path)
        # Convert datetime column
        if df.schema.get("datetime") == pl.Utf8:
            df = df.with_columns(
                pl.col("datetime").str.strptime(pl.Datetime, strict=False)
            )
        df = df.sort(["individual-local-identifier", "datetime"])
    else:
        df = run_pipeline(str(data_path), interval_hours=args.interval_hours)
    
    print(f"Loaded {df.height:,} records, {df['individual-local-identifier'].n_unique()} birds")
    
    # Feature engineering
    config = DiscreteEncodingConfig(
        min_duration_days=args.min_duration_days,
        h3_dropout_rate=0.0,  # No dropout during evaluation
    )
    
    engineer = TelemetryFeatureEngineerV2(config)
    feature_df = engineer.transform(df)
    
    window_config = SequenceWindowConfigV2(
        window_size=512,
        stride=max(16, args.min_window_size // 2),
        min_window_size=args.min_window_size,
    )
    
    dataset = MigrationSequenceDatasetV2(
        feature_df,
        tokenizer,
        encoding_config=config,
        window_config=window_config,
        apply_dropout=False,
    )
    
    print(f"Created {len(dataset)} evaluation windows")
    
    output_prefix = args.output or "memory_eval"
    
    # Compute metrics
    if args.compute_memory_gain:
        print("\n" + "=" * 50)
        print("Computing Memory Gain")
        print("=" * 50)
        
        memory_df = compute_memory_gain(
            model, tokenizer, device, dataset,
            k_short=args.k_short,
            k_long=args.k_long,
        )
        
        print("\nResults:")
        print(memory_df.describe())
        
        out_path = f"{output_prefix}_memory_gain.csv"
        memory_df.write_csv(out_path)
        print(f"Saved to: {out_path}")
        
        mean_gain = memory_df["memory_gain"].mean()
        print(f"\nMean Memory Gain: {mean_gain:.4f}")
    
    if args.compute_backoff:
        print("\n" + "=" * 50)
        print("Computing Backoff NLL")
        print("=" * 50)
        
        backoff_df = compute_backoff_nll(model, tokenizer, device, dataset)
        
        print("\nResults:")
        print(backoff_df.describe())
        
        out_path = f"{output_prefix}_backoff.csv"
        backoff_df.write_csv(out_path)
        print(f"Saved to: {out_path}")
        
        mean_raw = backoff_df["raw_ppl"].mean()
        mean_backoff = backoff_df["backoff_ppl"].mean()
        print(f"\nMean Raw PPL: {mean_raw:.4f}")
        print(f"Mean Backoff PPL: {mean_backoff:.4f}")
    
    if args.compute_curve:
        print("\n" + "=" * 50)
        print("Computing NLL-K Curve")
        print("=" * 50)
        
        curve_df = compute_nll_curve(model, tokenizer, device, dataset)
        
        print("\nResults:")
        print(curve_df.describe())
        
        out_path = f"{output_prefix}_nll_curve.csv"
        curve_df.write_csv(out_path)
        print(f"Saved to: {out_path}")
    
    print("\n" + "=" * 50)
    print("Evaluation Complete!")
    print("=" * 50)


if __name__ == "__main__":
    main()
