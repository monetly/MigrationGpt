#!/usr/bin/env python3
"""Validate and visualize an official BirdFlow model projected to S1.

The static QA figure compares source-grid abundance with the same probability
mass aggregated by frozen S1 code for four representative weeks. The adjacent
JSON report records the full 52-week numerical checks and artifact hashes.
"""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.environ["MPLCONFIGDIR"] = str(
    Path(tempfile.gettempdir()) / "migrationgpt-matplotlib"
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from scripts.project_birdflow_to_s1 import (
    _read_birdflow_archive,
    encode_coordinates_to_s1,
)
from src.models.kronos_spatial import KronosSpatialTokenizer


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mass_totals(frame: pl.DataFrame, mass_column: str) -> np.ndarray:
    return np.asarray(
        frame.group_by("week")
        .agg(pl.col(mass_column).sum().alias("total"))
        .sort("week")["total"]
        .to_numpy(),
        dtype=np.float64,
    )


def _require_complete_weeks(frame: pl.DataFrame, week_count: int, label: str) -> None:
    observed = set(int(value) for value in frame["week"].unique().to_list())
    expected = set(range(1, week_count + 1))
    if observed != expected:
        raise ValueError(
            f"{label} weeks differ from 1..{week_count}: "
            f"missing={sorted(expected - observed)}, "
            f"extra={sorted(observed - expected)}"
        )


def _weighted_s1_centroids(
    latitude: np.ndarray,
    longitude: np.ndarray,
    mass: np.ndarray,
    coarse_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    active_codes = np.unique(coarse_ids[mass > 0.0])
    centers_lat: list[float] = []
    centers_lon: list[float] = []
    code_mass: list[float] = []
    for code in active_codes:
        mask = coarse_ids == code
        weights = mass[mask]
        total = float(weights.sum())
        centers_lat.append(float(np.average(latitude[mask], weights=weights)))
        centers_lon.append(float(np.average(longitude[mask], weights=weights)))
        code_mass.append(total)
    return (
        active_codes,
        np.asarray(centers_lat),
        np.asarray(centers_lon),
        np.asarray(code_mass),
    )


def _validate_prior(
    prior_path: str | Path,
    *,
    week_count: int,
    vocabulary_size: int,
) -> dict[str, Any]:
    with np.load(prior_path, allow_pickle=False) as prior:
        species = np.asarray(prior["species"])
        abundance = np.asarray(prior["abundance"], dtype=np.float64)
        transitions = np.asarray(prior["transitions"], dtype=np.float64)
    expected_abundance = (1, week_count, vocabulary_size)
    expected_transitions = (1, week_count, vocabulary_size, vocabulary_size)
    if species.shape != (1,):
        raise ValueError("prior must contain exactly one species")
    if abundance.shape != expected_abundance:
        raise ValueError(
            "prior abundance has shape "
            f"{abundance.shape}, expected {expected_abundance}"
        )
    if transitions.shape != expected_transitions:
        raise ValueError(
            "prior transitions have shape "
            f"{transitions.shape}, expected {expected_transitions}"
        )
    if not np.isfinite(abundance).all() or np.any(abundance < 0.0):
        raise ValueError("prior abundance contains invalid values")
    if not np.allclose(abundance.sum(axis=-1), 1.0, rtol=1e-6, atol=1e-6):
        raise ValueError("prior abundance is not normalized per week")
    active_rows = transitions.sum(axis=-1) > 0.0
    if not np.isfinite(transitions).all() or np.any(transitions < 0.0):
        raise ValueError("prior transitions contain invalid values")
    if not np.allclose(
        transitions.sum(axis=-1)[active_rows],
        1.0,
        rtol=1e-6,
        atol=1e-6,
    ):
        raise ValueError("active prior transition rows are not normalized")
    return {
        "species": str(species[0]),
        "abundance_shape": list(abundance.shape),
        "transition_shape": list(transitions.shape),
        "active_transition_rows": int(active_rows.sum()),
    }


def validate_and_plot(args: argparse.Namespace) -> dict[str, Any]:
    """Run numerical QA, write the comparison figure, and return its report."""
    if len(args.weeks) != 4 or len(set(args.weeks)) != 4:
        raise ValueError("--weeks must contain four distinct week numbers")
    if any(week < 1 or week > args.week_count for week in args.weeks):
        raise ValueError("selected QA weeks are outside the configured year")

    archive = _read_birdflow_archive(
        args.archive_path,
        week_count=args.week_count,
    )
    tokenizer = KronosSpatialTokenizer.from_pretrained(
        args.tokenizer_dir,
        map_location="cpu",
    )
    coarse_ids = encode_coordinates_to_s1(
        tokenizer,
        archive["latitude"],
        archive["longitude"],
        device=args.device,
    )
    abundance_frame = pl.read_parquet(args.abundance_path)
    transition_frame = pl.read_parquet(args.transition_path)
    _require_complete_weeks(abundance_frame, args.week_count, "abundance")
    _require_complete_weeks(transition_frame, args.week_count, "transitions")
    if abundance_frame["species"].n_unique() != 1:
        raise ValueError("projected abundance must contain exactly one species")
    if transition_frame["species"].n_unique() != 1:
        raise ValueError("projected transitions must contain exactly one species")
    abundance_totals = _mass_totals(abundance_frame, "mass")
    transition_totals = _mass_totals(transition_frame, "mass")
    if not np.allclose(abundance_totals, 1.0, rtol=1e-8, atol=1e-8):
        raise ValueError("projected abundance is not mass-conserving")
    if not np.allclose(transition_totals, 1.0, rtol=1e-5, atol=1e-5):
        raise ValueError("projected transitions are not mass-conserving")

    vocabulary_size = tokenizer.config.subtoken_vocabulary_size
    prior_qa = _validate_prior(
        args.prior_path,
        week_count=args.week_count,
        vocabulary_size=vocabulary_size,
    )

    latitude = archive["latitude"]
    longitude = archive["longitude"]
    lon_padding = max(2.0, float(np.ptp(longitude)) * 0.03)
    lat_padding = max(1.0, float(np.ptp(latitude)) * 0.03)
    extent = (
        float(longitude.min() - lon_padding),
        float(longitude.max() + lon_padding),
        float(latitude.min() - lat_padding),
        float(latitude.max() + lat_padding),
    )
    figure, axes = plt.subplots(2, 4, figsize=(17.0, 8.6), sharex=True, sharey=True)
    for column, week in enumerate(args.weeks):
        week_index = week - 1
        mass = archive["abundance"][:, week_index]
        nonzero = mass > 0.0
        source_axis = axes[0, column]
        source_sizes = 8.0 + 220.0 * np.sqrt(mass[nonzero] / mass[nonzero].max())
        source_axis.scatter(
            longitude[nonzero],
            latitude[nonzero],
            s=source_sizes,
            marker="s",
            color="#3B6FB6",
            edgecolor="#17365D",
            linewidth=0.25,
            alpha=0.72,
        )
        source_axis.set_title(f"Week {week} · source grid", fontsize=11, loc="left")

        codes, center_lat, center_lon, code_mass = _weighted_s1_centroids(
            latitude,
            longitude,
            mass,
            coarse_ids,
        )
        projected_axis = axes[1, column]
        projected_sizes = 70.0 + 900.0 * np.sqrt(code_mass / code_mass.max())
        projected_axis.scatter(
            center_lon,
            center_lat,
            s=projected_sizes,
            marker="o",
            facecolor="#F2B84B",
            edgecolor="#704A00",
            linewidth=1.0,
            alpha=0.78,
        )
        label_styles = (
            (-6, -15, "right"),
            (6, -15, "left"),
            (6, 7, "left"),
        )
        for index, (x_offset, y_offset, alignment) in zip(
            np.argsort(code_mass)[-3:],
            label_styles,
            strict=True,
        ):
            projected_axis.annotate(
                f"S1 {int(codes[index])}",
                (center_lon[index], center_lat[index]),
                xytext=(x_offset, y_offset),
                textcoords="offset points",
                fontsize=7,
                color="#2D2D2D",
                ha=alignment,
            )
        projected_axis.set_title(
            f"Week {week} · {len(codes)} occupied S1 codes",
            fontsize=11,
            loc="left",
        )

    approximate_aspect = 1.0 / np.cos(np.deg2rad(float(np.mean(latitude))))
    for axis in axes.flat:
        axis.set_xlim(extent[0], extent[1])
        axis.set_ylim(extent[2], extent[3])
        axis.set_aspect(approximate_aspect)
        axis.grid(color="#D9D9D9", linewidth=0.55, alpha=0.75)
        axis.tick_params(labelsize=8)
    for axis in axes[:, 0]:
        axis.set_ylabel("Latitude (degrees)")
    for axis in axes[1, :]:
        axis.set_xlabel("Longitude (degrees)")

    figure.suptitle(
        "American Woodcock BirdFlow abundance projected to frozen S1",
        fontsize=16,
        x=0.06,
        y=0.98,
        ha="left",
    )
    figure.text(
        0.06,
        0.945,
        "Marker area represents weekly probability mass; source squares and S1 circles "
        "each sum to 1. Selected weeks span the annual cycle.",
        fontsize=10,
        color="#555555",
    )
    figure.subplots_adjust(left=0.06, right=0.99, bottom=0.08, top=0.89, wspace=0.12)
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=220, facecolor="white")
    plt.close(figure)

    occupied_per_week = [
        int(np.unique(coarse_ids[archive["abundance"][:, week] > 0.0]).size)
        for week in range(args.week_count)
    ]
    input_paths = {
        "archive": Path(args.archive_path),
        "tokenizer_config": Path(args.tokenizer_dir)
        / KronosSpatialTokenizer.config_name,
        "tokenizer_weights": Path(args.tokenizer_dir)
        / KronosSpatialTokenizer.weights_name,
        "abundance": Path(args.abundance_path),
        "transitions": Path(args.transition_path),
        "prior": Path(args.prior_path),
    }
    report = {
        "status": "PASS",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "species": archive["species"],
        "week_count": args.week_count,
        "selected_visual_weeks": args.weeks,
        "source_grid_cells": int(latitude.size),
        "source_s1_codes": int(np.unique(coarse_ids).size),
        "occupied_s1_codes_per_week": {
            "min": min(occupied_per_week),
            "max": max(occupied_per_week),
        },
        "projected_rows": {
            "abundance": abundance_frame.height,
            "transitions": transition_frame.height,
        },
        "projected_mass_range": {
            "abundance": [float(abundance_totals.min()), float(abundance_totals.max())],
            "transitions": [
                float(transition_totals.min()),
                float(transition_totals.max()),
            ],
        },
        "prior": prior_qa,
        "chart_contract": {
            "question": (
                "Does frozen-S1 aggregation preserve the annual spatial signal?"
            ),
            "takeaway": (
                "Probability mass is conserved and the coarse S1 regions retain the "
                "seasonal relocation visible in the source grid."
            ),
            "family": "faceted spatial comparison",
            "marks": "source squares versus probability-weighted S1 centroid circles",
            "palette": "hard two-root cap: blue source, gold S1, plus neutrals",
        },
        "artifacts": {
            name: {"path": str(path), "sha256": _sha256(path)}
            for name, path in input_paths.items()
        },
        "figure": {"path": str(output_path), "sha256": _sha256(output_path)},
    }
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-path", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--abundance-path", required=True)
    parser.add_argument("--transition-path", required=True)
    parser.add_argument("--prior-path", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--report-path", required=True)
    parser.add_argument("--week-count", type=int, default=52)
    parser.add_argument("--weeks", type=int, nargs=4, default=[1, 14, 27, 40])
    parser.add_argument("--device", default="cpu")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    report = validate_and_plot(args)
    print(
        f"M2 QA {report['status']}: {report['source_grid_cells']} grid cells, "
        f"{report['source_s1_codes']} S1 codes, {report['week_count']} weeks"
    )
    print(f"Saved figure to {args.output_path}")
    print(f"Saved report to {args.report_path}")


if __name__ == "__main__":
    main()
