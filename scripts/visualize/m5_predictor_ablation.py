#!/usr/bin/env python3
"""Summarize and visualize M5 calibration, environment, and Stage 3 ablations."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

INK = "#202124"
GRID = "#D9DEE5"
BLUE = "#276FBF"
GOLD = "#D4A72C"
GREEN = "#2E8B57"
PINK = "#C65A7A"
GREY = "#8A939E"


def _configure() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
        }
    )


def _save(fig: plt.Figure, output: Path, name: str) -> None:
    output.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(
            output / f"{name}.{suffix}",
            dpi=220,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _energy(path: Path) -> dict[str, float]:
    frame = pl.read_csv(path / "evaluation" / "summary.csv")
    return {
        str(row["model"]): float(row["value"])
        for row in frame.filter(
            (pl.col("scope") == "overall") & (pl.col("metric") == "energy_score_km")
        ).iter_rows(named=True)
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", default="results/paper/m5")
    args = parser.parse_args()
    root = Path(args.result_root)
    experiment_paths = {
        "uncalibrated": root / "m4_3way_uncalibrated",
        "calibrated": root / "m4_3way_calibrated",
        "stage3_control": root / "m4_stage3_control",
        "environment": root / "m4_environment_calibrated",
        "environment_gated": root / "m4_environment_gated_calibrated",
    }
    energy = {name: _energy(path) for name, path in experiment_paths.items()}
    rows = [
        {"experiment": experiment, "model": model, "energy_score_km": value}
        for experiment, values in energy.items()
        for model, value in values.items()
    ]
    summary = pl.DataFrame(rows).sort("experiment", "energy_score_km")
    summary.write_csv(root / "m5_ablation_summary.csv")

    calibration_rows: list[dict[str, object]] = []
    calibration_root = root / "amewoo_predictor_3way_calibrated"
    for stage in (1, 2, 3):
        metrics = json.loads(
            (
                calibration_root / f"stage_{stage}" / "calibration_metrics.json"
            ).read_text()
        )
        calibration_rows.extend(
            (
                {
                    "stage": f"stage_{stage}",
                    "state": "before",
                    "joint_nll": metrics["joint_nll_before"],
                },
                {
                    "stage": f"stage_{stage}",
                    "state": "after",
                    "joint_nll": metrics["joint_nll_after"],
                },
            )
        )
    calibration = pl.DataFrame(calibration_rows)
    calibration.write_csv(root / "m5_calibration_summary.csv")

    result = {
        "evaluation": {
            "birds": 8,
            "exact_targets": 188,
            "samples_per_model": 100,
            "split": "48 train / 10 internal calibration / 10 external test birds",
            "seed": 42,
        },
        "energy_score_km": energy,
        "derived_comparisons_km": {
            "temperature_scaling_stage3": (
                energy["uncalibrated"]["stage_3"] - energy["calibrated"]["stage_3"]
            ),
            "stage3_total_gain_over_stage2": (
                energy["calibrated"]["stage_2"] - energy["calibrated"]["stage_3"]
            ),
            "stage3_group_constraint_gain_over_finetune_control": (
                energy["stage3_control"]["stage_3"] - energy["calibrated"]["stage_3"]
            ),
            "environment_gain_stage1": (
                energy["calibrated"]["stage_1"] - energy["environment"]["stage_1"]
            ),
            "environment_gain_stage2": (
                energy["calibrated"]["stage_2"] - energy["environment"]["stage_2"]
            ),
            "environment_gain_stage3": (
                energy["calibrated"]["stage_3"] - energy["environment"]["stage_3"]
            ),
            "best_proposed_gap_to_birdflow": (
                energy["calibrated"]["stage_3"] - energy["calibrated"]["birdflow"]
            ),
        },
        "selected_main_model": "calibrated stage_3 without environment",
        "scientific_status": (
            "Stage 3 constraints and Stage 1 environment show positive signals, "
            "but no proposed model beats BirdFlow."
        ),
    }
    (root / "m5_summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    _configure()
    labels = [
        "BirdFlow",
        "Stage 2",
        "Stage 3 finetune",
        "Stage 3 group",
    ]
    values = [
        energy["calibrated"]["birdflow"],
        energy["calibrated"]["stage_2"],
        energy["stage3_control"]["stage_3"],
        energy["calibrated"]["stage_3"],
    ]
    colors = [GOLD, GREY, BLUE, GREEN]
    fig, axis = plt.subplots(figsize=(8.4, 4.8))
    positions = np.arange(len(labels))
    axis.barh(positions, values, color=colors, edgecolor=INK, linewidth=0.7)
    axis.set_yticks(positions, labels=labels)
    axis.invert_yaxis()
    axis.set_xlabel("Energy score (km; lower is better)")
    axis.set_title("Stage 3 gain separates finetuning from group constraints")
    axis.xaxis.grid(True, color=GRID)
    axis.set_axisbelow(True)
    axis.spines[["top", "right"]].set_visible(False)
    for position, value in zip(positions, values, strict=True):
        axis.text(value + 5, position, f"{value:.1f}", va="center")
    _save(fig, root / "figures", "m5_stage3_ablation")

    labels = ["Stage 1", "Stage 2", "Stage 3"]
    baseline = [energy["calibrated"][f"stage_{index}"] for index in (1, 2, 3)]
    environmental = [energy["environment"][f"stage_{index}"] for index in (1, 2, 3)]
    positions = np.arange(3)
    width = 0.36
    fig, axis = plt.subplots(figsize=(8.4, 4.8))
    axis.bar(
        positions - width / 2,
        baseline,
        width,
        label="No environment",
        color=GREY,
        edgecolor=INK,
    )
    axis.bar(
        positions + width / 2,
        environmental,
        width,
        label="2003–2012 climate",
        color=GREEN,
        edgecolor=INK,
    )
    axis.axhline(energy["calibrated"]["birdflow"], color=GOLD, linewidth=2)
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Energy score (km; lower is better)")
    axis.set_title("Climate context helps Stage 1 but conflicts with BirdFlow")
    axis.yaxis.grid(True, color=GRID)
    axis.set_axisbelow(True)
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    _save(fig, root / "figures", "m5_environment_ablation")

    before = calibration.filter(pl.col("state") == "before")["joint_nll"].to_numpy()
    after = calibration.filter(pl.col("state") == "after")["joint_nll"].to_numpy()
    positions = np.arange(3)
    fig, axis = plt.subplots(figsize=(8.4, 4.8))
    axis.bar(
        positions - width / 2,
        before,
        width,
        label="Before",
        color=GREY,
        edgecolor=INK,
    )
    axis.bar(
        positions + width / 2,
        after,
        width,
        label="After",
        color=PINK,
        edgecolor=INK,
    )
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Internal calibration joint NLL")
    axis.set_title("Separate S1/S2 temperature scaling reduces calibration NLL")
    axis.yaxis.grid(True, color=GRID)
    axis.set_axisbelow(True)
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    _save(fig, root / "figures", "m5_temperature_calibration")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
