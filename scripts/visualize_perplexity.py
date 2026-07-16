#!/usr/bin/env python3
"""Visualize perplexity distributions across different bird species.

Generates various plots to compare perplexity distributions:
- Box plots
- Violin plots
- Histograms
- Density plots
"""

from __future__ import annotations

import argparse
from pathlib import Path

import polars as pl


def load_perplexity_data(
    perplexity_path: str | Path,
    species_path: str | Path | None = None,
) -> pl.DataFrame:
    """Load perplexity data and optionally merge with species info."""
    perplexity_path = Path(perplexity_path)

    if perplexity_path.suffix == ".parquet":
        df = pl.read_parquet(perplexity_path)
    else:
        df = pl.read_csv(perplexity_path)

    # If species data provided separately, merge it
    if species_path:
        species_path = Path(species_path)
        if species_path.suffix == ".parquet":
            species_df = pl.read_parquet(species_path)
        else:
            species_df = pl.read_csv(species_path)

        # Merge on bird_id
        if "individual-taxon-canonical-name" in species_df.columns:
            species_mapping = species_df.select(
                [
                    "individual-local-identifier",
                    "individual-taxon-canonical-name",
                ]
            ).unique()

            df = df.join(
                species_mapping,
                left_on="bird_id",
                right_on="individual-local-identifier",
                how="left",
            )

    return df


def create_boxplot(
    df: pl.DataFrame,
    output_path: Path,
    species_col: str = "individual-taxon-canonical-name",
    title: str = "Perplexity Distribution by Species",
):
    """Create box plot of perplexity by species."""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")  # Non-interactive backend

    # Prepare data for plotting
    species_groups = (
        df.group_by(species_col)
        .agg(
            [
                pl.col("perplexity").alias("perplexities"),
            ]
        )
        .sort(species_col)
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    species_names = species_groups[species_col].to_list()
    perplexity_lists = [p.to_list() for p in species_groups["perplexities"]]

    bp = ax.boxplot(perplexity_lists, labels=species_names, patch_artist=True)

    # Color the boxes
    colors = plt.cm.Set3(range(len(species_names)))
    for patch, color in zip(bp["boxes"], colors, strict=False):
        patch.set_facecolor(color)

    ax.set_xlabel("Species", fontsize=12)
    ax.set_ylabel("Perplexity", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved box plot to: {output_path}")


def create_violin_plot(
    df: pl.DataFrame,
    output_path: Path,
    species_col: str = "individual-taxon-canonical-name",
    title: str = "Perplexity Distribution by Species (Violin Plot)",
):
    """Create violin plot of perplexity by species."""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")

    species_groups = (
        df.group_by(species_col)
        .agg(
            [
                pl.col("perplexity").alias("perplexities"),
            ]
        )
        .sort(species_col)
    )

    fig, ax = plt.subplots(figsize=(12, 6))

    species_names = species_groups[species_col].to_list()
    perplexity_lists = [p.to_list() for p in species_groups["perplexities"]]

    parts = ax.violinplot(
        perplexity_lists,
        positions=range(len(species_names)),
        showmeans=True,
        showmedians=True,
    )

    # Color the violins
    colors = plt.cm.Set3(range(len(species_names)))
    for pc, color in zip(parts["bodies"], colors, strict=False):
        pc.set_facecolor(color)
        pc.set_alpha(0.7)

    ax.set_xticks(range(len(species_names)))
    ax.set_xticklabels(species_names, rotation=45, ha="right")
    ax.set_xlabel("Species", fontsize=12)
    ax.set_ylabel("Perplexity", fontsize=12)
    ax.set_title(title, fontsize=14)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved violin plot to: {output_path}")


def create_histogram(
    df: pl.DataFrame,
    output_path: Path,
    species_col: str = "individual-taxon-canonical-name",
    title: str = "Perplexity Histogram by Species",
    bins: int = 30,
):
    """Create overlapping histograms of perplexity by species."""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")

    species_list = df[species_col].unique().to_list()

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = plt.cm.Set2(range(len(species_list)))

    for species, color in zip(species_list, colors, strict=False):
        species_data = df.filter(pl.col(species_col) == species)["perplexity"].to_list()
        ax.hist(
            species_data,
            bins=bins,
            alpha=0.5,
            label=species,
            color=color,
            edgecolor="black",
        )

    ax.set_xlabel("Perplexity", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved histogram to: {output_path}")


def create_density_plot(
    df: pl.DataFrame,
    output_path: Path,
    species_col: str = "individual-taxon-canonical-name",
    title: str = "Perplexity Density by Species",
):
    """Create kernel density estimate plot of perplexity by species."""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")
    import numpy as np
    from scipy import stats

    species_list = df[species_col].unique().to_list()

    fig, ax = plt.subplots(figsize=(12, 6))

    colors = plt.cm.Set2(range(len(species_list)))

    for species, color in zip(species_list, colors, strict=False):
        species_data = df.filter(pl.col(species_col) == species)[
            "perplexity"
        ].to_numpy()

        if len(species_data) > 1:
            kde = stats.gaussian_kde(species_data)
            x_range = np.linspace(species_data.min(), species_data.max(), 200)
            ax.plot(x_range, kde(x_range), label=species, color=color, linewidth=2)
            ax.fill_between(x_range, kde(x_range), alpha=0.3, color=color)

    ax.set_xlabel("Perplexity", fontsize=12)
    ax.set_ylabel("Density", fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.legend(loc="upper right")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved density plot to: {output_path}")


def create_comparison_summary(
    df: pl.DataFrame,
    output_path: Path,
    species_col: str = "individual-taxon-canonical-name",
):
    """Create a summary comparison figure with multiple subplots."""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")
    import numpy as np
    from scipy import stats

    species_groups = (
        df.group_by(species_col)
        .agg(
            [
                pl.col("perplexity").alias("perplexities"),
                pl.len().alias("count"),
                pl.col("perplexity").mean().alias("mean_ppl"),
                pl.col("perplexity").std().alias("std_ppl"),
            ]
        )
        .sort("mean_ppl")
    )

    species_names = species_groups[species_col].to_list()
    perplexity_lists = [p.to_list() for p in species_groups["perplexities"]]
    means = species_groups["mean_ppl"].to_list()
    stds = species_groups["std_ppl"].to_list()
    counts = species_groups["count"].to_list()

    fig = plt.figure(figsize=(16, 12))

    # 1. Box plot (top left)
    ax1 = fig.add_subplot(2, 2, 1)
    bp = ax1.boxplot(perplexity_lists, labels=species_names, patch_artist=True)
    colors = plt.cm.Set3(range(len(species_names)))
    for patch, color in zip(bp["boxes"], colors, strict=False):
        patch.set_facecolor(color)
    ax1.set_title("Box Plot", fontsize=12)
    ax1.set_ylabel("Perplexity")
    ax1.tick_params(axis="x", rotation=45)

    # 2. Bar chart with error bars (top right)
    ax2 = fig.add_subplot(2, 2, 2)
    x_pos = range(len(species_names))
    ax2.bar(
        x_pos, means, yerr=stds, capsize=5, color=colors, edgecolor="black", alpha=0.7
    )
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(species_names, rotation=45, ha="right")
    ax2.set_title("Mean Perplexity ± Std", fontsize=12)
    ax2.set_ylabel("Perplexity")

    # 3. Sample count (bottom left)
    ax3 = fig.add_subplot(2, 2, 3)
    ax3.bar(x_pos, counts, color=colors, edgecolor="black")
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(species_names, rotation=45, ha="right")
    ax3.set_title("Sample Count by Species", fontsize=12)
    ax3.set_ylabel("Number of Birds")

    # 4. Density plot (bottom right)
    ax4 = fig.add_subplot(2, 2, 4)
    for species, data, color in zip(
        species_names, perplexity_lists, colors, strict=False
    ):  # noqa: E501
        if len(data) > 1:
            data_arr = np.array(data)
            kde = stats.gaussian_kde(data_arr)
            x_range = np.linspace(data_arr.min(), data_arr.max(), 200)
            ax4.plot(x_range, kde(x_range), label=species, color=color, linewidth=2)
    ax4.set_title("Density Plot", fontsize=12)
    ax4.set_xlabel("Perplexity")
    ax4.set_ylabel("Density")
    ax4.legend(loc="upper right", fontsize=8)

    plt.suptitle(
        "Perplexity Distribution Comparison by Species", fontsize=14, fontweight="bold"
    )
    plt.tight_layout()
    plt.subplots_adjust(top=0.93)
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"Saved summary figure to: {output_path}")


def create_interactive_html(
    df: pl.DataFrame,
    output_path: Path,
    species_col: str = "individual-taxon-canonical-name",
    title: str = "Perplexity Distribution by Species",
):
    """Create interactive HTML visualization using plotly."""
    try:
        import plotly.express as px
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        print("WARNING: plotly not installed. Skipping interactive HTML plot.")
        return

    # Convert to pandas for plotly
    pandas_df = df.to_pandas()

    # Create subplot figure
    fig = make_subplots(
        rows=2,
        cols=2,
        subplot_titles=("Box Plot", "Strip Plot", "Histogram", "Statistics"),
        specs=[
            [{"type": "box"}, {"type": "scatter"}],
            [{"type": "histogram"}, {"type": "table"}],
        ],
    )

    species_list = pandas_df[species_col].unique()
    colors = px.colors.qualitative.Set2

    # 1. Box plot
    for i, species in enumerate(species_list):
        species_data = pandas_df[pandas_df[species_col] == species]["perplexity"]
        fig.add_trace(
            go.Box(y=species_data, name=species, marker_color=colors[i % len(colors)]),
            row=1,
            col=1,
        )

    # 2. Strip plot
    for i, species in enumerate(species_list):
        species_data = pandas_df[pandas_df[species_col] == species]
        fig.add_trace(
            go.Scatter(
                x=[species] * len(species_data),
                y=species_data["perplexity"],
                mode="markers",
                name=species,
                marker=dict(color=colors[i % len(colors)], size=8, opacity=0.6),
                showlegend=False,
            ),
            row=1,
            col=2,
        )

    # 3. Histogram
    for i, species in enumerate(species_list):
        species_data = pandas_df[pandas_df[species_col] == species]["perplexity"]
        fig.add_trace(
            go.Histogram(
                x=species_data,
                name=species,
                opacity=0.5,
                marker_color=colors[i % len(colors)],
            ),
            row=2,
            col=1,
        )

    # 4. Statistics table
    stats_data = (
        df.group_by(species_col)
        .agg(
            [
                pl.len().alias("Count"),
                pl.col("perplexity").mean().alias("Mean"),
                pl.col("perplexity").std().alias("Std"),
                pl.col("perplexity").min().alias("Min"),
                pl.col("perplexity").max().alias("Max"),
            ]
        )
        .sort("Mean")
    )

    stats_pandas = stats_data.to_pandas()
    fig.add_trace(
        go.Table(
            header=dict(values=list(stats_pandas.columns)),
            cells=dict(
                values=[
                    stats_pandas[col].round(3)
                    if col != species_col
                    else stats_pandas[col]
                    for col in stats_pandas.columns
                ]
            ),
        ),
        row=2,
        col=2,
    )

    fig.update_layout(
        title=title,
        height=800,
        showlegend=True,
    )

    fig.write_html(output_path)
    print(f"Saved interactive HTML to: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visualize perplexity distributions across bird species."
    )

    parser.add_argument(
        "--input",
        "-i",
        required=True,
        help="Input CSV/Parquet file with perplexity data (must have bird_id, perplexity columns).",  # noqa: E501
    )
    parser.add_argument(
        "--species-data",
        help="Optional: separate file with bird_id to species mapping.",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output directory for figures.",
    )
    parser.add_argument(
        "--plot-type",
        nargs="+",
        choices=["boxplot", "violin", "histogram", "density", "summary", "html", "all"],
        default=["summary"],
        help="Types of plots to generate (default: summary).",
    )
    parser.add_argument(
        "--species-column",
        default="individual-taxon-canonical-name",
        help="Column name for species classification.",
    )
    parser.add_argument(
        "--title-prefix",
        default="",
        help="Prefix for plot titles.",
    )
    parser.add_argument(
        "--format",
        choices=["png", "pdf", "svg"],
        default="png",
        help="Output image format (default: png).",
    )

    args = parser.parse_args()

    # Load data
    print(f"Loading perplexity data from: {args.input}")
    df = load_perplexity_data(args.input, args.species_data)

    if args.species_column not in df.columns:
        print(f"WARNING: Species column '{args.species_column}' not found.")
        print(f"Available columns: {df.columns}")
        print("Treating all birds as single species.")
        df = df.with_columns(pl.lit("All Birds").alias(args.species_column))

    print(f"Loaded {df.height} birds")
    print(f"Species: {df[args.species_column].unique().to_list()}")

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Determine which plots to create
    plot_types = args.plot_type
    if "all" in plot_types:
        plot_types = ["boxplot", "violin", "histogram", "density", "summary", "html"]

    title_prefix = args.title_prefix + " " if args.title_prefix else ""

    # Generate plots
    if "boxplot" in plot_types:
        create_boxplot(
            df,
            output_dir / f"perplexity_boxplot.{args.format}",
            args.species_column,
            f"{title_prefix}Perplexity Distribution by Species (Box Plot)",
        )

    if "violin" in plot_types:
        create_violin_plot(
            df,
            output_dir / f"perplexity_violin.{args.format}",
            args.species_column,
            f"{title_prefix}Perplexity Distribution by Species (Violin Plot)",
        )

    if "histogram" in plot_types:
        create_histogram(
            df,
            output_dir / f"perplexity_histogram.{args.format}",
            args.species_column,
            f"{title_prefix}Perplexity Histogram by Species",
        )

    if "density" in plot_types:
        create_density_plot(
            df,
            output_dir / f"perplexity_density.{args.format}",
            args.species_column,
            f"{title_prefix}Perplexity Density by Species",
        )

    if "summary" in plot_types:
        create_comparison_summary(
            df,
            output_dir / f"perplexity_summary.{args.format}",
            args.species_column,
        )

    if "html" in plot_types:
        create_interactive_html(
            df,
            output_dir / "perplexity_interactive.html",
            args.species_column,
            f"{title_prefix}Perplexity Distribution by Species",
        )

    print(f"\nAll plots saved to: {output_dir}")


if __name__ == "__main__":
    main()
