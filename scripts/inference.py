#!/usr/bin/env python3
"""Inference script for computing perplexity of bird trajectories.

Supports:
- Single bird perplexity calculation
- Species-level average perplexity
- Batch computation for all birds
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
from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from src.models import (  # noqa: E402
    HybridEncodingConfig,
    MigrationSequenceDataset,
    SequenceWindowConfig,
    TelemetryFeatureEngineer,
    compute_perplexity_by_bird,
)
from src.pre_process.pipeline_polars import run_pipeline  # noqa: E402


def load_model_and_tokenizer(
    model_dir: str | Path,
    device: str | None = None,
) -> tuple:
    """Load finetuned model and tokenizer from checkpoint directory.

    Returns:
        tuple: (model, tokenizer, device)
    """
    model_dir = Path(model_dir)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading model from: {model_dir}")
    print(f"Device: {device}")

    # Try to find tokenizer in parent directory or model directory
    tokenizer_dir = model_dir.parent / "tokenizer"
    if not tokenizer_dir.exists():
        tokenizer_dir = model_dir / "tokenizer"
    if not tokenizer_dir.exists():
        tokenizer_dir = model_dir  # Try model directory itself

    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_dir),
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        trust_remote_code=True,
        dtype=torch.float16 if device == "cuda" else torch.float32,
    )

    # Resize embeddings if needed
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))

    model.to(device)
    model.eval()

    return model, tokenizer, device


def compute_single_bird_perplexity(
    model,
    tokenizer,
    device: str,
    df: pl.DataFrame,
    bird_id: str,
    encoding_config: HybridEncodingConfig,
    window_config: SequenceWindowConfig,
    sequence_length: int = 512,
) -> dict:
    """Compute perplexity for a single bird.

    Returns:
        dict with bird_id, avg_nll, perplexity, and sample count
    """
    # Filter to single bird
    bird_df = df.filter(pl.col("individual-local-identifier") == bird_id)

    if bird_df.is_empty():
        return {"bird_id": bird_id, "error": "Bird not found in data"}

    # Feature engineering
    engineer = TelemetryFeatureEngineer(encoding_config)
    feature_df = engineer.transform(bird_df)

    # Create dataset
    dataset = MigrationSequenceDataset(
        feature_df,
        tokenizer,
        sequence_length=sequence_length,
        window_config=window_config,
    )

    if len(dataset) == 0:
        return {"bird_id": bird_id, "error": "Not enough data points for window"}

    # Compute perplexity
    result_df = compute_perplexity_by_bird(model, dataset, batch_size=1, device=device)

    if result_df.is_empty():
        return {"bird_id": bird_id, "error": "Failed to compute perplexity"}

    row = result_df.to_dicts()[0]
    return {
        "bird_id": bird_id,
        "avg_nll": row["avg_nll"],
        "perplexity": row["perplexity"],
        "samples": row["samples"],
    }


def compute_all_birds_perplexity(
    model,
    tokenizer,
    device: str,
    df: pl.DataFrame,
    encoding_config: HybridEncodingConfig,
    window_config: SequenceWindowConfig,
    sequence_length: int = 512,
    batch_size: int = 1,
) -> pl.DataFrame:
    """Compute perplexity for all birds in the dataset."""
    # Feature engineering for all data
    engineer = TelemetryFeatureEngineer(encoding_config)
    feature_df = engineer.transform(df)

    # Create dataset
    dataset = MigrationSequenceDataset(
        feature_df,
        tokenizer,
        sequence_length=sequence_length,
        window_config=window_config,
    )

    print(
        f"Computing perplexity for {feature_df['individual-local-identifier'].n_unique()} birds..."  # noqa: E501
    )
    print(f"Total windows: {len(dataset)}")

    # Compute perplexity
    result_df = compute_perplexity_by_bird(
        model, dataset, batch_size=batch_size, device=device
    )

    return result_df


def compute_species_average_perplexity(
    perplexity_df: pl.DataFrame,
    species_df: pl.DataFrame,
) -> pl.DataFrame:
    """Compute average perplexity per species.

    Args:
        perplexity_df: DataFrame with bird_id, perplexity columns
        species_df: DataFrame with bird_id and species (individual-taxon-canonical-name) columns

    Returns:
        DataFrame with species-level statistics
    """  # noqa: E501
    # Get unique bird-species mapping
    species_mapping = species_df.select(
        [
            "individual-local-identifier",
            "individual-taxon-canonical-name",
        ]
    ).unique()

    # Join with perplexity data
    joined = perplexity_df.join(
        species_mapping,
        left_on="bird_id",
        right_on="individual-local-identifier",
        how="left",
    )

    # Group by species and compute statistics
    species_stats = (
        joined.group_by("individual-taxon-canonical-name")
        .agg(
            [
                pl.len().alias("bird_count"),
                pl.col("perplexity").mean().alias("mean_perplexity"),
                pl.col("perplexity").std().alias("std_perplexity"),
                pl.col("perplexity").min().alias("min_perplexity"),
                pl.col("perplexity").max().alias("max_perplexity"),
                pl.col("perplexity").median().alias("median_perplexity"),
            ]
        )
        .sort("mean_perplexity")
    )

    return species_stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute perplexity for bird trajectories."
    )

    # Model arguments
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Path to finetuned model checkpoint directory.",
    )
    parser.add_argument(
        "--tokenizer-dir",
        default=None,
        help="Path to tokenizer directory (defaults to model-dir/../tokenizer).",
    )

    # Data arguments
    parser.add_argument(
        "--data-path",
        required=True,
        help="Path to trajectory data (CSV, directory, or Parquet).",
    )
    parser.add_argument(
        "--interval-hours",
        type=int,
        default=2,
        help="Resampling interval in hours.",
    )

    # Query arguments (mutually exclusive)
    query_group = parser.add_mutually_exclusive_group(required=True)
    query_group.add_argument(
        "--bird-id",
        help="Compute perplexity for a single bird.",
    )
    query_group.add_argument(
        "--species",
        help="Compute average perplexity for a species.",
    )
    query_group.add_argument(
        "--all",
        action="store_true",
        help="Compute perplexity for all birds.",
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

    # Output arguments
    parser.add_argument(
        "--output",
        "-o",
        help="Output file for results (CSV format).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Batch size for inference.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device to use (cuda/cpu, auto-detected if not specified).",
    )

    args = parser.parse_args()

    # Load model and tokenizer
    model, tokenizer, device = load_model_and_tokenizer(args.model_dir, args.device)

    # Load data
    print(f"\nLoading data from: {args.data_path}")
    data_path = Path(args.data_path)

    if data_path.suffix == ".parquet":
        df = pl.read_parquet(data_path)
    elif data_path.is_file():
        df = run_pipeline(str(data_path), interval_hours=args.interval_hours)
    else:
        # Load from directory
        frames = []
        csv_files = list(data_path.glob("*.csv"))
        if not csv_files:
            csv_files = list(data_path.rglob("*.csv"))

        for csv_file in csv_files:
            frame = run_pipeline(str(csv_file), interval_hours=args.interval_hours)
            if not frame.is_empty():
                frames.append(frame)

        df = pl.concat(frames, how="vertical")

    print(
        f"Loaded {df.height:,} records, {df['individual-local-identifier'].n_unique()} birds"  # noqa: E501
    )

    # Configure encoding
    encoding_config = HybridEncodingConfig(h3_resolution=args.h3_resolution)
    window_config = SequenceWindowConfig(
        window_size=args.window_size,
        stride=args.stride,
        min_window_size=args.min_window_size,
    )

    # Execute query
    if args.bird_id:
        print(f"\nComputing perplexity for bird: {args.bird_id}")
        result = compute_single_bird_perplexity(
            model,
            tokenizer,
            device,
            df,
            args.bird_id,
            encoding_config,
            window_config,
            sequence_length=args.sequence_length,
        )
        print("\nResult:")
        for key, value in result.items():
            print(f"  {key}: {value}")

        if args.output:
            result_df = pl.DataFrame([result])
            result_df.write_csv(args.output)
            print(f"\nSaved to: {args.output}")

    elif args.species:
        print(f"\nComputing average perplexity for species: {args.species}")

        # Filter to species
        species_df = df.filter(
            pl.col("individual-taxon-canonical-name") == args.species
        )

        if species_df.is_empty():
            print(f"ERROR: No data found for species '{args.species}'")
            return

        bird_count = species_df["individual-local-identifier"].n_unique()
        print(f"Found {bird_count} birds of this species")

        # Compute perplexity for all birds of this species
        result_df = compute_all_birds_perplexity(
            model,
            tokenizer,
            device,
            species_df,
            encoding_config,
            window_config,
            sequence_length=args.sequence_length,
            batch_size=args.batch_size,
        )

        # Calculate species average
        mean_ppl = result_df["perplexity"].mean()
        std_ppl = result_df["perplexity"].std()

        print(f"\nSpecies: {args.species}")
        print(f"  Birds: {result_df.height}")
        print(f"  Mean Perplexity: {mean_ppl:.4f}")
        print(f"  Std Perplexity: {std_ppl:.4f}")
        print(f"  Min: {result_df['perplexity'].min():.4f}")
        print(f"  Max: {result_df['perplexity'].max():.4f}")

        if args.output:
            result_df.write_csv(args.output)
            print(f"\nSaved per-bird results to: {args.output}")

    else:  # --all
        print("\nComputing perplexity for all birds...")

        result_df = compute_all_birds_perplexity(
            model,
            tokenizer,
            device,
            df,
            encoding_config,
            window_config,
            sequence_length=args.sequence_length,
            batch_size=args.batch_size,
        )

        print(f"\nProcessed {result_df.height} birds")
        print("\nTop 10 by perplexity:")
        print(result_df.sort("perplexity", descending=True).head(10))

        # Add species info if available
        if "individual-taxon-canonical-name" in df.columns:
            species_stats = compute_species_average_perplexity(result_df, df)
            print("\nPer-species statistics:")
            print(species_stats)

            if args.output:
                # Save both per-bird and per-species results
                output_path = Path(args.output)
                result_df.write_csv(output_path)
                species_path = output_path.with_name(
                    output_path.stem + "_by_species" + output_path.suffix
                )
                species_stats.write_csv(species_path)
                print(f"\nSaved per-bird results to: {output_path}")
                print(f"Saved species statistics to: {species_path}")
        elif args.output:
            result_df.write_csv(args.output)
            print(f"\nSaved to: {args.output}")


if __name__ == "__main__":
    main()
