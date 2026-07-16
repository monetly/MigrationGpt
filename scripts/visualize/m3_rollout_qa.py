#!/usr/bin/env python3
"""Render static M3 held-out rollout and metric QA figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

STAGES = (1, 2, 3)
STAGE_LABELS = {1: "Stage 1", 2: "Stage 2", 3: "Stage 3"}
STAGE_COLORS = {1: "#3568A8", 2: "#D8872F", 3: "#6D7C36"}
INK = "#25313C"
GRID = "#D9DEE3"
GOLD = "#C7A23A"
NEUTRAL = "#87919B"
EARTH_RADIUS_KM = 6371.0088


def _read_rollouts(paths: dict[int, Path]) -> dict[int, pl.DataFrame]:
    return {
        stage: pl.read_parquet(path).sort(["bird_id", "sample_id", "step"])
        for stage, path in paths.items()
    }


def _weekly_distance(frame: pl.DataFrame) -> np.ndarray:
    paths = frame["bird_id"].n_unique() * frame["sample_id"].n_unique()
    rows_per_path = frame.height // paths
    latitude = np.deg2rad(frame["latitude"].to_numpy().reshape(paths, rows_per_path))
    longitude = np.deg2rad(frame["longitude"].to_numpy().reshape(paths, rows_per_path))
    latitude_delta = np.diff(latitude, axis=1)
    longitude_delta = np.diff(longitude, axis=1)
    haversine = (
        np.sin(latitude_delta / 2.0) ** 2
        + np.cos(latitude[:, :-1])
        * np.cos(latitude[:, 1:])
        * np.sin(longitude_delta / 2.0) ** 2
    )
    return (
        2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(haversine, 0.0, 1.0)))
    ).ravel()


def _style_axis(axis: plt.Axes) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color(INK)
    axis.tick_params(colors=INK, labelsize=9)
    axis.grid(axis="y", color=GRID, linewidth=0.7, alpha=0.8)
    axis.set_axisbelow(True)


def render_spatial_figure(
    rollouts: dict[int, pl.DataFrame],
    output_path: Path,
    *,
    samples_per_bird: int,
) -> None:
    figure, axes = plt.subplots(1, 3, figsize=(15.5, 5.3), sharex=True, sharey=True)
    for stage, axis in zip(STAGES, axes, strict=True):
        frame = rollouts[stage].filter(pl.col("sample_id") < samples_per_bird)
        for path in frame.partition_by(["bird_id", "sample_id"], maintain_order=True):
            axis.plot(
                path["longitude"],
                path["latitude"],
                color=STAGE_COLORS[stage],
                linewidth=0.55,
                alpha=0.22,
            )
        anchors = frame.filter(pl.col("step") == 0).unique(
            subset="bird_id",
            maintain_order=True,
        )
        endpoints = frame.filter(pl.col("step") == 52)
        axis.scatter(
            endpoints["longitude"],
            endpoints["latitude"],
            s=5,
            color=STAGE_COLORS[stage],
            alpha=0.45,
            linewidths=0,
            label="52-week endpoints",
        )
        axis.scatter(
            anchors["longitude"],
            anchors["latitude"],
            s=31,
            facecolor=GOLD,
            edgecolor=INK,
            linewidth=0.6,
            zorder=5,
            label="Observed anchors",
        )
        axis.set_title(STAGE_LABELS[stage], color=INK, fontsize=12, weight="bold")
        axis.set_xlabel("Longitude (degrees)", color=INK)
        axis.grid(color=GRID, linewidth=0.65, alpha=0.75)
        axis.set_xlim(-106, -65)
        axis.set_ylim(23, 55)
        axis.set_aspect(1.0 / np.cos(np.deg2rad(39.0)))
        axis.spines[["top", "right"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color(INK)
        axis.tick_params(colors=INK, labelsize=9)
    axes[0].set_ylabel("Latitude (degrees)", color=INK)
    handles, labels = axes[-1].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        bbox_to_anchor=(0.5, -0.01),
    )
    figure.suptitle(
        "M3 held-out 52-week migration rollouts",
        color=INK,
        fontsize=15,
        weight="bold",
        y=1.01,
    )
    figure.text(
        0.5,
        0.955,
        (
            f"10 held-out American Woodcock; {samples_per_bird} of 100 "
            "paths per bird shown; gold markers are observed anchors"
        ),
        ha="center",
        color=NEUTRAL,
        fontsize=10,
    )
    figure.tight_layout(rect=(0.02, 0.06, 1.0, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    figure.savefig(
        output_path.with_suffix(".svg"),
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def render_metric_figure(
    rollouts: dict[int, pl.DataFrame],
    qa: dict[str, object],
    output_path: Path,
) -> None:
    labels = [STAGE_LABELS[stage] for stage in STAGES]
    colors = [STAGE_COLORS[stage] for stage in STAGES]
    training = qa["training"]
    rollout_metrics = qa["rollouts"]
    predictive_nll = [
        training[f"stage_{stage}"]["best_predictive_token_nll"] for stage in STAGES
    ]
    weekly_jsd = [
        rollout_metrics[f"stage_{stage}"]["mean_weekly_abundance_jsd"]
        for stage in STAGES
    ]
    transition_log_mass = [
        rollout_metrics[f"stage_{stage}"]["mean_log_birdflow_transition_mass"]
        for stage in STAGES
    ]
    distances = [_weekly_distance(rollouts[stage]) for stage in STAGES]

    figure, axes = plt.subplots(2, 2, figsize=(12.5, 8.3))
    panels = axes.ravel()
    panels[0].bar(labels, predictive_nll, color=colors, edgecolor=INK, linewidth=0.5)
    panels[0].set_title("Held-out predictive token NLL", color=INK, weight="bold")
    panels[0].set_ylabel("Coarse + fine NLL (lower is better)", color=INK)
    panels[0].set_ylim(0, max(predictive_nll) * 1.13)
    for index, value in enumerate(predictive_nll):
        panels[0].text(index, value + 0.08, f"{value:.3f}", ha="center", color=INK)

    panels[1].bar(labels, weekly_jsd, color=colors, edgecolor=INK, linewidth=0.5)
    panels[1].set_title("Weekly abundance alignment", color=INK, weight="bold")
    panels[1].set_ylabel("Mean JSD to BirdFlow (lower is better)", color=INK)
    panels[1].set_ylim(0, max(weekly_jsd) * 1.2)
    for index, value in enumerate(weekly_jsd):
        panels[1].text(index, value + 0.006, f"{value:.3f}", ha="center", color=INK)

    panels[2].bar(
        labels,
        transition_log_mass,
        color=colors,
        edgecolor=INK,
        linewidth=0.5,
    )
    panels[2].set_title("BirdFlow transition consistency", color=INK, weight="bold")
    panels[2].set_ylabel("Mean log transition mass (higher is better)", color=INK)
    panels[2].axhline(0.0, color=INK, linewidth=0.7)
    for index, value in enumerate(transition_log_mass):
        panels[2].text(
            index,
            value + 0.22,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            color="white",
        )

    box = panels[3].boxplot(
        distances,
        tick_labels=labels,
        showfliers=False,
        patch_artist=True,
        widths=0.58,
        medianprops={"color": INK, "linewidth": 1.3},
        whiskerprops={"color": INK},
        capprops={"color": INK},
    )
    for patch, color in zip(box["boxes"], colors, strict=True):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
        patch.set_edgecolor(INK)
    panels[3].set_title("Weekly decoded displacement", color=INK, weight="bold")
    panels[3].set_ylabel("Great-circle distance (km)", color=INK)
    panels[3].set_ylim(0, 1000)
    panels[3].text(
        0.02,
        0.95,
        "All 156,000 generated transitions; outliers hidden in boxplot",
        transform=panels[3].transAxes,
        va="top",
        color=NEUTRAL,
        fontsize=8.5,
    )
    for axis in panels:
        _style_axis(axis)
    figure.suptitle(
        "M3 model and seasonal rollout QA",
        color=INK,
        fontsize=15,
        weight="bold",
        y=0.995,
    )
    figure.text(
        0.5,
        0.955,
        (
            "Bird-level held-out split; 10 birds × 100 paths × 52 weeks per "
            "stage; calibrated prior learned from training birds only"
        ),
        ha="center",
        color=NEUTRAL,
        fontsize=9.5,
    )
    figure.tight_layout(rect=(0.02, 0.02, 1.0, 0.93), h_pad=2.5, w_pad=2.0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=180, bbox_inches="tight", facecolor="white")
    figure.savefig(
        output_path.with_suffix(".svg"),
        bbox_inches="tight",
        facecolor="white",
    )
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qa-path", required=True)
    parser.add_argument("--stage-1-rollout", required=True)
    parser.add_argument("--stage-2-rollout", required=True)
    parser.add_argument("--stage-3-rollout", required=True)
    parser.add_argument("--spatial-output-path", required=True)
    parser.add_argument("--metric-output-path", required=True)
    parser.add_argument("--samples-per-bird", type=int, default=5)
    args = parser.parse_args()
    if args.samples_per_bird <= 0:
        raise ValueError("samples_per_bird must be positive")
    paths = {
        1: Path(args.stage_1_rollout),
        2: Path(args.stage_2_rollout),
        3: Path(args.stage_3_rollout),
    }
    rollouts = _read_rollouts(paths)
    qa = json.loads(Path(args.qa_path).read_text(encoding="utf-8"))
    if qa.get("status") != "PASS":
        raise ValueError("QA summary must pass before visualization")
    render_spatial_figure(
        rollouts,
        Path(args.spatial_output_path),
        samples_per_bird=args.samples_per_bird,
    )
    render_metric_figure(rollouts, qa, Path(args.metric_output_path))
    print(f"Saved {args.spatial_output_path} and {args.metric_output_path}")


if __name__ == "__main__":
    main()
