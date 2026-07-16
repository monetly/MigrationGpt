#!/usr/bin/env python3
"""Generate paper-ready figures from ecology paper suite outputs."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SPECIES = [
    ("oriental_stork", "Oriental Stork"),
    ("siberian_crane", "Siberian Crane"),
    ("black_faced_spoonbill", "Black-faced Spoonbill"),
]

FEATURE_LEVELS = [
    ("h3_only_eval", "H3 only"),
    ("h3_time_eval", "H3 + time"),
    ("full_features_eval", "Full features"),
]

RESOLUTION_LEVELS = [
    ("resolution_5_eval", "Resolution 5"),
    ("resolution_6_eval", "Resolution 6"),
    ("resolution_7_eval", "Resolution 7"),
]

COLORS = {
    "Oriental Stork": "#4C78A8",
    "Siberian Crane": "#F58518",
    "Black-faced Spoonbill": "#54A24B",
}

SPATIAL_METHOD_COLORS = {
    "MigrationGPT (H3 decoded)": "#4C78A8",
    "H3 oracle centroid": "#72B7B2",
}


def load_default_species_metrics(default_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for tag, label in SPECIES:
        path = default_dir / f"memory_eval_{tag}_memory_gain.csv"
        df = pd.read_csv(path)
        df["species"] = label
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def load_default_nll(default_dir: Path) -> dict[str, dict[int, float]]:
    summary: dict[str, dict[int, float]] = {}
    for tag, label in SPECIES:
        path = default_dir / f"memory_eval_{tag}_nll_curve.csv"
        df = pd.read_csv(path)
        result: dict[int, float] = {}
        for k in [16, 64, 256, 512]:
            weighted = (df[f"nll_k{k}"] * df["samples"]).sum() / df["samples"].sum()
            result[k] = float(weighted)
        summary[label] = result
    return summary


def load_weighted_summary(
    base_dir: Path, levels: list[tuple[str, str]]
) -> pd.DataFrame:
    rows: list[dict[str, float | str | int]] = []
    for dirname, label in levels:
        per_species = []
        for tag, species_label in SPECIES:
            path = base_dir / dirname / f"memory_eval_{tag}_memory_gain.csv"
            df = pd.read_csv(path)
            per_species.append(df)
            total_windows = int(df["samples"].sum())
            rows.append(
                {
                    "group": label,
                    "species": species_label,
                    "windows": total_windows,
                    "weighted_ppl": float(
                        (df["ppl_long"] * df["samples"]).sum() / total_windows
                    ),
                    "weighted_mg": float(
                        (df["memory_gain"] * df["samples"]).sum() / total_windows
                    ),
                    "kind": "per_species",
                }
            )

        combined = pd.concat(per_species, ignore_index=True)
        total_windows = int(combined["samples"].sum())
        rows.append(
            {
                "group": label,
                "species": "All species",
                "windows": total_windows,
                "weighted_ppl": float(
                    (combined["ppl_long"] * combined["samples"]).sum() / total_windows
                ),
                "weighted_mg": float(
                    (combined["memory_gain"] * combined["samples"]).sum()
                    / total_windows
                ),
                "kind": "overall",
            }
        )
    return pd.DataFrame(rows)


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.05,
        label,
        transform=ax.transAxes,
        fontsize=13,
        fontweight="bold",
        va="bottom",
    )


def plot_default_species_metrics(df: pd.DataFrame, output_dir: Path) -> None:
    species_order = [label for _, label in SPECIES]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))

    rng = np.random.default_rng(42)
    metrics = [
        ("memory_gain", "Memory Gain"),
        ("ppl_long", "PPL (long context)"),
    ]

    for ax, (column, ylabel) in zip(axes, metrics, strict=False):
        data = [
            df.loc[df["species"] == species, column].to_numpy()
            for species in species_order
        ]
        box = ax.boxplot(
            data,
            patch_artist=True,
            tick_labels=species_order,
            widths=0.55,
            showfliers=False,
        )
        for patch, species in zip(box["boxes"], species_order, strict=False):
            patch.set_facecolor(COLORS[species])
            patch.set_alpha(0.55)

        for idx, species in enumerate(species_order, start=1):
            values = df.loc[df["species"] == species, column].to_numpy()
            jitter = rng.normal(0.0, 0.04, size=len(values))
            ax.scatter(
                np.full(len(values), idx) + jitter,
                values,
                s=32,
                color=COLORS[species],
                edgecolors="black",
                linewidths=0.4,
                zorder=3,
            )
            ax.text(
                idx,
                ax.get_ylim()[1],
                f"n={len(values)}",
                ha="center",
                va="bottom",
                fontsize=9,
            )

        ax.set_ylabel(ylabel)
        ax.tick_params(axis="x", rotation=12)
        ax.grid(True, axis="y", alpha=0.25)

    axes[0].set_title("Long-context gain by species")
    axes[1].set_title("Predictability by species")
    add_panel_label(axes[0], "A")
    add_panel_label(axes[1], "B")

    fig.tight_layout()
    fig.savefig(output_dir / "default_species_metrics.pdf", bbox_inches="tight")
    fig.savefig(
        output_dir / "default_species_metrics.png", dpi=200, bbox_inches="tight"
    )
    plt.close(fig)


def plot_default_nll_curves(
    curves: dict[str, dict[int, float]], output_dir: Path
) -> None:
    fig, ax = plt.subplots(figsize=(6.4, 4.6))
    x = [16, 64, 256, 512]

    for species, values in curves.items():
        y = [values[k] for k in x]
        ax.plot(
            x,
            y,
            marker="o",
            linewidth=2.2,
            markersize=6,
            color=COLORS[species],
            label=species,
        )

    ax.set_xscale("log", base=2)
    ax.set_xticks(x)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Context length K")
    ax.set_ylabel("Weighted average NLL")
    ax.set_title("Context-length dependence by species")
    ax.grid(True, alpha=0.25)
    ax.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(output_dir / "default_nll_curves.pdf", bbox_inches="tight")
    fig.savefig(output_dir / "default_nll_curves.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_weighted_summary(
    df: pd.DataFrame,
    output_dir: Path,
    basename: str,
    title_left: str,
    title_right: str,
) -> None:
    overall = df[df["kind"] == "overall"].copy()
    x = np.arange(len(overall))

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))

    axes[0].bar(x, overall["weighted_mg"], color="#4C78A8", alpha=0.85)
    axes[0].set_xticks(x, overall["group"], rotation=12)
    axes[0].set_ylabel("Weighted Memory Gain")
    axes[0].set_title(title_left)
    axes[0].grid(True, axis="y", alpha=0.25)
    for xi, yi in zip(x, overall["weighted_mg"], strict=False):
        axes[0].text(xi, yi + 0.02, f"{yi:.3f}", ha="center", va="bottom", fontsize=9)

    axes[1].bar(x, overall["weighted_ppl"], color="#F58518", alpha=0.85)
    axes[1].set_xticks(x, overall["group"], rotation=12)
    axes[1].set_ylabel("Weighted PPL")
    axes[1].set_title(title_right)
    axes[1].grid(True, axis="y", alpha=0.25)
    for xi, yi in zip(x, overall["weighted_ppl"], strict=False):
        axes[1].text(xi, yi + 0.02, f"{yi:.3f}", ha="center", va="bottom", fontsize=9)

    add_panel_label(axes[0], "A")
    add_panel_label(axes[1], "B")
    fig.tight_layout()
    fig.savefig(output_dir / f"{basename}.pdf", bbox_inches="tight")
    fig.savefig(output_dir / f"{basename}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def load_spatial_representation_samples(spatial_dir: Path) -> pd.DataFrame:
    return pd.read_csv(spatial_dir / "per_sample_results.csv")


def write_spatial_summary_tables(spatial_dir: Path, output_dir: Path) -> None:
    pd.read_csv(spatial_dir / "overall_summary.csv").to_csv(
        output_dir / "spatial_representation_overall_summary.csv",
        index=False,
    )
    pd.read_csv(spatial_dir / "per_species_summary.csv").to_csv(
        output_dir / "spatial_representation_species_summary.csv",
        index=False,
    )
    pd.read_csv(spatial_dir / "step_length_summary.csv").to_csv(
        output_dir / "spatial_representation_step_length_summary.csv",
        index=False,
    )


def plot_spatial_representation(df: pd.DataFrame, output_dir: Path) -> None:
    methods = list(SPATIAL_METHOD_COLORS.keys())
    species_order = [label for _, label in SPECIES]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))

    overall_data = [
        df.loc[df["method"] == method, "error_km"].to_numpy() for method in methods
    ]
    box = axes[0].boxplot(
        overall_data,
        patch_artist=True,
        tick_labels=methods,
        widths=0.6,
        showfliers=False,
    )
    for patch, method in zip(box["boxes"], methods, strict=False):
        patch.set_facecolor(SPATIAL_METHOD_COLORS[method])
        patch.set_alpha(0.6)
    axes[0].set_ylabel("Haversine error (km)")
    axes[0].set_title("Matched next-location task")
    axes[0].tick_params(axis="x", rotation=16)
    axes[0].grid(True, axis="y", alpha=0.25)

    summary = (
        df.groupby(["species", "method"], as_index=False)["error_km"]
        .mean()
        .rename(columns={"error_km": "mean_error_km"})
    )
    x = np.arange(len(species_order))
    width = 0.2
    offsets = np.linspace(-1.5 * width, 1.5 * width, num=len(methods))

    for offset, method in zip(offsets, methods, strict=False):
        subset = summary[summary["method"] == method].set_index("species")
        y = [subset.loc[species, "mean_error_km"] for species in species_order]
        axes[1].bar(
            x + offset,
            y,
            width=width,
            label=method,
            color=SPATIAL_METHOD_COLORS[method],
            alpha=0.85,
        )

    axes[1].set_xticks(x, species_order, rotation=12)
    axes[1].set_ylabel("Mean Haversine error (km)")
    axes[1].set_title("Species-level coordinate accuracy")
    axes[1].grid(True, axis="y", alpha=0.25)
    axes[1].legend(frameon=False, fontsize=8)

    add_panel_label(axes[0], "A")
    add_panel_label(axes[1], "B")

    fig.tight_layout()
    fig.savefig(
        output_dir / "spatial_representation_comparison.pdf", bbox_inches="tight"
    )
    fig.savefig(
        output_dir / "spatial_representation_comparison.png",
        dpi=200,
        bbox_inches="tight",
    )
    plt.close(fig)


def write_summary_tables(
    output_dir: Path,
    species_df: pd.DataFrame,
    feature_df: pd.DataFrame,
    resolution_df: pd.DataFrame,
) -> None:
    species_rows = []
    for _, label in SPECIES:
        subset = species_df[species_df["species"] == label]
        windows = int(subset["samples"].sum())
        species_rows.append(
            {
                "Species": label,
                "Birds": len(subset),
                "Windows": windows,
                "Mean_PPL": subset["ppl_long"].mean(),
                "Mean_Memory_Gain": subset["memory_gain"].mean(),
                "Weighted_PPL": (subset["ppl_long"] * subset["samples"]).sum()
                / windows,
                "Weighted_Memory_Gain": (
                    subset["memory_gain"] * subset["samples"]
                ).sum()
                / windows,
            }
        )
    pd.DataFrame(species_rows).to_csv(
        output_dir / "updated_species_metrics.csv", index=False
    )
    feature_df[feature_df["kind"] == "overall"].to_csv(
        output_dir / "feature_ablation_summary.csv", index=False
    )
    resolution_df[resolution_df["kind"] == "overall"].to_csv(
        output_dir / "resolution_ablation_summary.csv", index=False
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate paper-ready figures for the migration study."
    )
    parser.add_argument(
        "--default-results-dir",
        type=Path,
        default=Path("results/ecology_paper_suite_sc_update/default_model"),
        help="Updated default-model evaluation directory.",
    )
    parser.add_argument(
        "--feature-results-dir",
        type=Path,
        default=Path("results/ecology_paper_suite/feature_ablation"),
        help="Feature-ablation result directory.",
    )
    parser.add_argument(
        "--resolution-results-dir",
        type=Path,
        default=Path("results/ecology_paper_suite/resolution_ablation"),
        help="Resolution-ablation result directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("paper/figures"),
        help="Destination for paper figures.",
    )
    parser.add_argument(
        "--spatial-results-dir",
        type=Path,
        default=Path("results/spatial_representation_experiment"),
        help="Spatial-representation experiment directory.",
    )
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)

    default_species = load_default_species_metrics(args.default_results_dir)
    default_curves = load_default_nll(args.default_results_dir)
    feature_summary = load_weighted_summary(args.feature_results_dir, FEATURE_LEVELS)
    resolution_summary = load_weighted_summary(
        args.resolution_results_dir, RESOLUTION_LEVELS
    )
    spatial_samples = load_spatial_representation_samples(args.spatial_results_dir)

    plot_default_species_metrics(default_species, args.output_dir)
    plot_default_nll_curves(default_curves, args.output_dir)
    plot_weighted_summary(
        feature_summary,
        args.output_dir,
        basename="feature_ablation_summary",
        title_left="Feature ablation: weighted Memory Gain",
        title_right="Feature ablation: weighted PPL",
    )
    plot_weighted_summary(
        resolution_summary,
        args.output_dir,
        basename="resolution_ablation_summary",
        title_left="Resolution ablation: weighted Memory Gain",
        title_right="Resolution ablation: weighted PPL",
    )
    plot_spatial_representation(spatial_samples, args.output_dir)
    write_summary_tables(
        args.output_dir, default_species, feature_summary, resolution_summary
    )
    write_spatial_summary_tables(args.spatial_results_dir, args.output_dir)


if __name__ == "__main__":
    main()
