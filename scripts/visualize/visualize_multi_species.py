#!/usr/bin/env python3
"""Enhanced multi-species perplexity comparison with Memory Gain analysis."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import seaborn as sns
except ImportError:
    sns = None

plt.rcParams["font.family"] = "sans-serif"
try:
    plt.style.use("seaborn-v0_8-whitegrid")
except OSError:
    plt.style.use("default")


def get_color_palette(n_colors: int) -> list:
    """Return a plotting color palette with seaborn fallback."""
    if sns is not None:
        return sns.color_palette("husl", n_colors=n_colors)
    cmap = plt.get_cmap("tab10")
    return [cmap(i % cmap.N) for i in range(n_colors)]


def load_species_data(data_files: list[tuple[str, str]]) -> pd.DataFrame:
    """Load data for multiple species.

    Args:
        data_files: List of (filepath, species_name) tuples

    Returns:
        Combined DataFrame
    """
    all_data = []

    for filepath, species_name in data_files:
        filepath = Path(filepath)

        if not filepath.exists():
            print(f"Warning: File not found: {filepath}")
            continue

        df = pd.read_csv(filepath)
        df["species"] = species_name
        all_data.append(df)

        print(f"Loaded {len(df)} samples for {species_name}")

    if not all_data:
        return None

    return pd.concat(all_data, ignore_index=True)


def create_stacked_area_chart(df: pd.DataFrame, output_dir: Path):
    """Create stacked area chart showing species distribution across PPL ranges."""
    ppl_col = (
        "ppl_long"
        if "ppl_long" in df.columns
        else df.select_dtypes(include="number").columns[0]
    )

    # Define PPL bins
    bins = np.linspace(1, 15, 15)
    bin_centers = [(bins[i] + bins[i + 1]) / 2 for i in range(len(bins) - 1)]

    # Get species list and colors
    species_list = df["species"].unique().tolist()
    colors = get_color_palette(len(species_list))

    # Compute histograms
    histograms = {}
    for species in species_list:
        species_data = df[df["species"] == species][ppl_col]
        hist, _ = np.histogram(species_data, bins=bins)
        histograms[species] = hist

    # Calculate proportions
    total_per_bin = np.zeros(len(bins) - 1)
    for species in species_list:
        total_per_bin += histograms[species]

    total_per_bin = np.where(total_per_bin == 0, 1, total_per_bin)

    percentages = {}
    for species in species_list:
        percentages[species] = histograms[species] / total_per_bin * 100

    # Plot
    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.array(bin_centers)
    y_bottom = np.zeros(len(x))

    for species, color in zip(species_list, colors, strict=False):
        y = percentages[species]
        ax.fill_between(
            x, y_bottom, y_bottom + y, alpha=0.8, label=species, color=color
        )
        y_bottom = y_bottom + y

    ax.set_xlabel("Perplexity (PPL_long)", fontsize=14)
    ax.set_ylabel("Species Proportion (%)", fontsize=14)
    ax.set_title(
        "Species Distribution across Perplexity Ranges", fontsize=16, fontweight="bold"
    )
    ax.legend(loc="upper right", fontsize=11)
    ax.set_xlim(1, 15)
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(
        output_dir / "ppl_species_stacked_area.png", dpi=150, bbox_inches="tight"
    )
    plt.savefig(output_dir / "ppl_species_stacked_area.pdf", bbox_inches="tight")
    print(f"Saved: {output_dir / 'ppl_species_stacked_area.png'}")
    plt.close()


def create_memory_gain_comparison(df: pd.DataFrame, output_dir: Path):
    """Create Memory Gain comparison plot across species."""
    if "memory_gain" not in df.columns:
        print("Warning: 'memory_gain' column not found, skipping Memory Gain plot")
        return

    species_list = df["species"].unique().tolist()

    fig, ax = plt.subplots(figsize=(12, 7))

    # Box plot
    df.boxplot(column="memory_gain", by="species", ax=ax, patch_artist=True)

    # Add mean line
    species_means = df.groupby("species")["memory_gain"].mean()
    positions = range(1, len(species_list) + 1)
    ax.plot(
        positions, species_means.values, "ro-", linewidth=2, markersize=8, label="Mean"
    )

    ax.set_xlabel("Species", fontsize=14)
    ax.set_ylabel("Memory Gain", fontsize=14)
    ax.set_title(
        "Memory Gain Comparison Across Species", fontsize=16, fontweight="bold"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.suptitle("")  # Remove default boxplot title

    plt.tight_layout()
    plt.savefig(output_dir / "memory_gain_comparison.png", dpi=150, bbox_inches="tight")
    plt.savefig(output_dir / "memory_gain_comparison.pdf", bbox_inches="tight")
    print(f"Saved: {output_dir / 'memory_gain_comparison.png'}")
    plt.close()


def create_summary_table(df: pd.DataFrame, output_dir: Path):
    """Create summary statistics table."""
    metrics = []

    for species in df["species"].unique():
        species_df = df[df["species"] == species]

        ppl_col = (
            "ppl_long"
            if "ppl_long" in df.columns
            else df.select_dtypes(include="number").columns[0]
        )

        metric_row = {
            "Species": species,
            "N_Birds": len(species_df),
            "Mean_PPL": species_df[ppl_col].mean(),
            "Median_PPL": species_df[ppl_col].median(),
            "Std_PPL": species_df[ppl_col].std(),
        }

        if "memory_gain" in df.columns:
            metric_row["Mean_Memory_Gain"] = species_df["memory_gain"].mean()
            metric_row["Median_Memory_Gain"] = species_df["memory_gain"].median()

        metrics.append(metric_row)

    summary_df = pd.DataFrame(metrics)

    # Save to CSV
    summary_path = output_dir / "species_summary_statistics.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    # Print to console
    print("\n=== Species Summary Statistics ===")
    print(summary_df.to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Multi-species perplexity comparison")

    parser.add_argument(
        "--data-files",
        nargs="+",
        required=True,
        help="List of CSV files with perplexity data",
    )
    parser.add_argument(
        "--species-names",
        nargs="+",
        required=True,
        help="Species names corresponding to data files",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/multi_species",
        help="Output directory",
    )

    args = parser.parse_args()

    if len(args.data_files) != len(args.species_names):
        raise ValueError("Number of data files must match number of species names")

    # Load data
    data_files = list(zip(args.data_files, args.species_names, strict=False))
    df = load_species_data(data_files)

    if df is None or df.empty:
        print("Error: No data loaded")
        return

    print(f"\nTotal samples: {len(df)}")
    print(f"Species: {df['species'].value_counts().to_dict()}")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Generate visualizations
    create_stacked_area_chart(df, output_dir)
    create_memory_gain_comparison(df, output_dir)
    create_summary_table(df, output_dir)

    print(f"\n=== All visualizations saved to {output_dir} ===")


if __name__ == "__main__":
    main()
