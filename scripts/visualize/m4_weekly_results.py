#!/usr/bin/env python3
"""Create publication-oriented M4 result and bottleneck diagnostics."""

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
import torch

from src.evaluation.trajectory_metrics import great_circle_distance_km
from src.models.kronos_spatial import KronosSpatialTokenizer
from src.models.trajectory_rollout import unit_sphere_to_latlon

BIRD_COLUMN = "individual-local-identifier"
TIME_COLUMN = "datetime"
COARSE_COLUMN = "spatial_coarse_id"
FINE_COLUMN = "spatial_fine_id"

INK = "#202124"
GRID = "#D9DEE5"
BLUE = "#276FBF"
GOLD = "#D4A72C"
ORANGE = "#D97706"
OLIVE = "#6B7D2A"
PINK = "#C65A7A"
GREY = "#8A939E"
LIGHT_GREY = "#C8CED6"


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


def _save(fig: plt.Figure, output_dir: Path, stem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "svg"):
        fig.savefig(
            output_dir / f"{stem}.{suffix}",
            dpi=220,
            bbox_inches="tight",
            facecolor="white",
        )
    plt.close(fig)


def _primary_metrics(summary: pl.DataFrame, output_dir: Path) -> None:
    metric = summary.filter(
        (pl.col("scope") == "overall") & (pl.col("metric") == "energy_score_km")
    ).sort("value", descending=True)
    labels = metric["model"].to_list()
    values = metric["value"].to_numpy()
    lower = metric["ci_lower_95"].to_numpy()
    upper = metric["ci_upper_95"].to_numpy()
    colors = [
        GOLD if label == "birdflow" else BLUE if label == "stage_3" else GREY
        for label in labels
    ]

    fig, axis = plt.subplots(figsize=(8.2, 4.8))
    positions = np.arange(len(labels))
    axis.barh(
        positions,
        values,
        color=colors,
        edgecolor=INK,
        linewidth=0.7,
        xerr=np.vstack((values - lower, upper - values)),
        error_kw={"ecolor": INK, "capsize": 3, "elinewidth": 1.0},
    )
    axis.set_yticks(positions, labels=[label.replace("_", " ") for label in labels])
    axis.set_xlim(left=0)
    axis.set_xlabel("Energy score (km; lower is better)")
    fig.suptitle(
        "Weekly held-out probabilistic trajectory error",
        x=0.125,
        y=0.98,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.125,
        0.92,
        "8 held-out birds, 188 exact weekly targets, 100 samples per bird; "
        "bars show 95% bird-bootstrap CI",
        fontsize=9,
        color="#555C66",
    )
    fig.subplots_adjust(top=0.86)
    axis.xaxis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    for position, value in zip(positions, values, strict=True):
        axis.text(value + max(values) * 0.012, position, f"{value:,.0f}", va="center")
    axis.spines[["top", "right"]].set_visible(False)
    _save(fig, output_dir, "m4_primary_energy_score")


def _horizon_metrics(horizon: pl.DataFrame, output_dir: Path) -> None:
    palette = {
        "birdflow": GOLD,
        "stage_3": BLUE,
        "stage_2": ORANGE,
        "stage_1": LIGHT_GREY,
        "markov": OLIVE,
    }
    selected = horizon.filter(pl.col("model").is_in(list(palette)))
    fig, (axis, count_axis) = plt.subplots(
        2,
        1,
        figsize=(9.0, 6.4),
        sharex=True,
        gridspec_kw={"height_ratios": [4, 1], "hspace": 0.08},
    )
    for model, color in palette.items():
        model_rows = selected.filter(pl.col("model") == model).sort("step")
        axis.plot(
            model_rows["step"],
            model_rows["energy_score_km"],
            label=model.replace("_", " "),
            color=color,
            linewidth=2.0 if model in {"birdflow", "stage_3"} else 1.4,
            marker="o" if model in {"birdflow", "stage_3"} else None,
            markersize=3,
            markevery=4,
        )
    counts = (
        selected.filter(pl.col("model") == "birdflow")
        .sort("step")
        .select("step", "n_targets")
    )
    count_axis.bar(
        counts["step"], counts["n_targets"], color=GREY, edgecolor=INK, linewidth=0.3
    )
    axis.set_ylabel("Energy score (km)")
    count_axis.set_ylabel("Birds")
    count_axis.set_xlabel("Forecast step (next observed ISO week)")
    fig.suptitle(
        "Energy score by weekly forecast horizon",
        x=0.125,
        y=0.98,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.125,
        0.935,
        "Target count declines at longer horizons; BirdFlow remains the "
        "reference to beat",
        fontsize=9,
        color="#555C66",
    )
    fig.subplots_adjust(top=0.87)
    axis.yaxis.grid(True, color=GRID, linewidth=0.8)
    count_axis.yaxis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    count_axis.set_axisbelow(True)
    axis.legend(frameon=False, ncol=3, loc="upper right")
    for item in (axis, count_axis):
        item.spines[["top", "right"]].set_visible(False)
    _save(fig, output_dir, "m4_energy_by_horizon")


@torch.no_grad()
def _oracle_errors(
    data: pl.DataFrame,
    observations: pl.DataFrame,
    tokenizer: KronosSpatialTokenizer,
    device: torch.device,
) -> pl.DataFrame:
    target_keys = {
        (str(row["bird_id"]), row["timestamp"]): int(row["step"])
        for row in observations.select("bird_id", "timestamp", "step").iter_rows(
            named=True
        )
    }
    rows: list[dict[str, object]] = []
    tokenizer = tokenizer.to(device).eval()
    for bird in data.partition_by(BIRD_COLUMN, maintain_order=True):
        bird_id = str(bird[BIRD_COLUMN][0])
        selected = [
            index
            for index, timestamp in enumerate(bird[TIME_COLUMN].to_list())
            if (bird_id, timestamp) in target_keys
        ]
        coarse = torch.tensor(bird[COARSE_COLUMN].to_numpy(), dtype=torch.long)
        fine = torch.tensor(bird[FINE_COLUMN].to_numpy(), dtype=torch.long)
        for index in selected:
            start = max(0, index + 1 - tokenizer.config.max_sequence_length)
            decoded = tokenizer.decode_ids(
                coarse[start : index + 1].unsqueeze(0).to(device),
                fine[start : index + 1].unsqueeze(0).to(device),
            )
            latitude, longitude = unit_sphere_to_latlon(decoded[0, -1, :3])
            timestamp = bird[TIME_COLUMN][index]
            error = float(
                great_circle_distance_km(
                    float(latitude.cpu()),
                    float(longitude.cpu()),
                    float(bird["location-lat"][index]),
                    float(bird["location-long"][index]),
                )
            )
            rows.append(
                {
                    "bird_id": bird_id,
                    "step": target_keys[(bird_id, timestamp)],
                    "timestamp": timestamp,
                    "oracle_decode_error_km": error,
                }
            )
    return pl.DataFrame(rows).sort(["bird_id", "step"])


def _oracle_figure(errors: pl.DataFrame, output_dir: Path) -> dict[str, float]:
    values = errors["oracle_decode_error_km"].to_numpy()
    summary = {
        "targets": int(values.size),
        "mean_km": float(values.mean()),
        "median_km": float(np.median(values)),
        "p90_km": float(np.quantile(values, 0.9)),
        "p95_km": float(np.quantile(values, 0.95)),
        "maximum_km": float(values.max()),
    }
    fig, axis = plt.subplots(figsize=(8.2, 4.8))
    axis.hist(values, bins=20, color=BLUE, edgecolor="white", linewidth=0.8)
    axis.axvline(summary["median_km"], color=GOLD, linewidth=2, label="median")
    axis.axvline(summary["mean_km"], color=PINK, linewidth=2, label="mean")
    axis.set_xlim(left=0)
    axis.set_xlabel("Great-circle error from true token prefix (km)")
    axis.set_ylabel("Held-out weekly targets")
    fig.suptitle(
        "Tokenizer oracle coordinate reconstruction error",
        x=0.125,
        y=0.98,
        ha="left",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.125,
        0.92,
        "True S1/S2 prefixes are decoded; error therefore isolates the "
        "spatial tokenizer bottleneck",
        fontsize=9,
        color="#555C66",
    )
    fig.subplots_adjust(top=0.86)
    axis.yaxis.grid(True, color=GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    _save(fig, output_dir, "m4_tokenizer_oracle_error")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", default="results/paper/m4/weekly_heldout")
    parser.add_argument(
        "--data-path", default="data/derived/amewoo_weekly_kronos_causal.parquet"
    )
    parser.add_argument(
        "--tokenizer-dir", default="results/paper/m2/amewoo_kronos_tokenizer/best"
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)

    result_dir = Path(args.result_dir)
    output_dir = result_dir / "figures"
    summary = pl.read_csv(result_dir / "evaluation" / "summary.csv")
    horizon = pl.read_parquet(result_dir / "evaluation" / "by_horizon.parquet")
    observations = pl.read_parquet(result_dir / "observations.parquet")
    data = pl.read_parquet(args.data_path).sort([BIRD_COLUMN, TIME_COLUMN])
    tokenizer = KronosSpatialTokenizer.from_pretrained(
        args.tokenizer_dir, map_location=device
    )

    _configure()
    _primary_metrics(summary, output_dir)
    _horizon_metrics(horizon, output_dir)
    errors = _oracle_errors(data, observations, tokenizer, device)
    errors.write_parquet(result_dir / "oracle_decode_errors.parquet")
    diagnostic = _oracle_figure(errors, output_dir)
    (result_dir / "oracle_decode_summary.json").write_text(
        json.dumps(diagnostic, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(diagnostic, indent=2))
    print(f"Saved M4 figures to {output_dir}")


if __name__ == "__main__":
    main()
