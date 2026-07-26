#!/usr/bin/env python3
"""Generate the M9–M10 Bald Eagle manuscript figure set.

The script reads only frozen, repository-local evidence and derived weekly
artifacts. It exports privacy-safe figure-data tables plus PDF, SVG, and PNG
figures for the current Ecological Informatics manuscript.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / ".mplconfig"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import colors as mcolors  # noqa: E402
from matplotlib import patches  # noqa: E402
from matplotlib.collections import PolyCollection  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import FancyArrowPatch  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402
from pyproj import CRS, Transformer  # noqa: E402

INK = "#252A2E"
SECONDARY = "#687078"
GRID = "#D9DDE1"
BLUE = "#2F6B9A"
BLUE_LIGHT = "#BFD3E2"
GREY = "#7A7A7A"
GREY_LIGHT = "#E5E7EA"
ORANGE = "#D47443"
ORANGE_LIGHT = "#F1D1C1"
PURPLE = "#5B3A78"
PURPLE_LIGHT = "#D8CDE2"
WHITE = "#FFFFFF"

FIGURE_STEMS = (
    "fig01_study_workflow",
    "fig02_cohort_spatial_coverage",
    "fig03_bird_level_evidence",
    "fig04_mechanism_and_sources",
    "figs03_external_diagnostics",
    "figs04_source_composition_arms",
)

M9C_PATH = PROJECT_ROOT / "results/m9c_mechanism_ablation/mechanism_analysis.json"
M9D_PATH = (
    PROJECT_ROOT / "results/m9d_multisource_pretraining/development_analysis.json"
)
M10_PATH = PROJECT_ROOT / "docs/research/M10B_EXTERNAL_CONFIRMATION.json"
M8_AUDIT_PATH = PROJECT_ROOT / "docs/research/M8_BALD_EAGLE_COHORT_AUDIT.json"
M9D_AUDIT_PATH = PROJECT_ROOT / "docs/research/M9D_BALANCED_SOURCE_AUDIT.json"
TOKENIZER_CONFIG_PATH = (
    PROJECT_ROOT
    / "data/external/birdflow/rebuild_baleag_2023_150km/"
    "geographic_tokenizer/best/spatial_tokenizer_config.json"
)
SOURCE_DATA_PATH = (
    PROJECT_ROOT / "data/derived/m9d_balanced_sources/all_three.parquet"
)
TARGET_DATA_PATH = (
    PROJECT_ROOT / "data/derived/m8_bald_eagle_development_tokens.parquet"
)
EXTERNAL_DATA_PATH = (
    PROJECT_ROOT
    / "data/derived/m10b_nysdec_bald_eagle_argos_external_tokens.parquet"
)
NATURAL_EARTH_PATH = (
    PROJECT_ROOT / "scripts/visualize/ne_110m_admin_0_countries.geojson"
)


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _configure() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": WHITE,
            "savefig.facecolor": WHITE,
            "axes.facecolor": WHITE,
            "axes.edgecolor": INK,
            "axes.labelcolor": INK,
            "axes.titlesize": 9.2,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.labelsize": 8.2,
            "font.family": "DejaVu Sans",
            "font.size": 8.2,
            "text.color": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.2,
            "axes.linewidth": 0.75,
            "lines.linewidth": 1.2,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def _style_axis(axis: plt.Axes, *, xgrid: bool = False, ygrid: bool = False) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    axis.tick_params(length=3, width=0.7)
    axis.set_axisbelow(True)
    if xgrid:
        axis.xaxis.grid(True, color=GRID, linewidth=0.6)
    if ygrid:
        axis.yaxis.grid(True, color=GRID, linewidth=0.6)


def _panel_label(axis: plt.Axes, label: str, *, x: float = -0.13) -> None:
    axis.text(
        x,
        1.06,
        label,
        transform=axis.transAxes,
        fontsize=10.5,
        fontweight="bold",
        va="bottom",
        ha="left",
        color=INK,
    )


def _figure_header(
    figure: plt.Figure,
    title: str,
    subtitle: str,
    *,
    title_y: float = 0.985,
    subtitle_y: float = 0.955,
) -> None:
    figure.suptitle(
        title,
        x=0.06,
        y=title_y,
        ha="left",
        fontsize=12.2,
        fontweight="bold",
        color=INK,
    )
    figure.text(
        0.06,
        subtitle_y,
        subtitle,
        ha="left",
        va="top",
        fontsize=7.8,
        color=SECONDARY,
    )


def _save_figure(figure: plt.Figure, output_dir: Path, stem: str) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for suffix in ("pdf", "svg", "png"):
        path = output_dir / f"{stem}.{suffix}"
        kwargs: dict[str, Any] = {
            "bbox_inches": "tight",
            "facecolor": WHITE,
        }
        if suffix == "png":
            kwargs["dpi"] = 360
        figure.savefig(path, **kwargs)
        paths.append(path)
    plt.close(figure)
    return paths


def _deterministic_jitter(count: int, *, width: float = 0.075) -> np.ndarray:
    if count <= 1:
        return np.zeros(count)
    base = np.linspace(-width, width, count)
    return base[np.argsort(np.sin(np.arange(count) * 2.173))]


def _beeswarm_offsets(
    values: np.ndarray,
    *,
    width: float = 0.22,
    bins: int = 16,
) -> np.ndarray:
    """Return deterministic density-revealing offsets for a one-dimensional strip."""
    if values.size <= 1:
        return np.zeros(values.size)
    value_min = float(values.min())
    value_max = float(values.max())
    if math.isclose(value_min, value_max):
        return np.linspace(-width, width, values.size)
    bin_ids = np.floor(
        (values - value_min) / (value_max - value_min) * (bins - 1)
    ).astype(int)
    offsets = np.zeros(values.size)
    for bin_id in np.unique(bin_ids):
        members = np.flatnonzero(bin_ids == bin_id)
        order = members[np.argsort(values[members], kind="stable")]
        if order.size == 1:
            continue
        sequence = np.arange(order.size, dtype=float) - (order.size - 1) / 2.0
        offsets[order] = sequence / max(abs(sequence).max(), 1.0) * width
    return offsets


def _draw_scale_bar(
    axis: plt.Axes,
    *,
    length_km: float,
    label: str | None = None,
) -> None:
    """Draw a projected-distance scale bar and north arrow in axis coordinates."""
    x_min, x_max = axis.get_xlim()
    y_min, y_max = axis.get_ylim()
    x_start = x_min + 0.08 * (x_max - x_min)
    y = y_min + 0.09 * (y_max - y_min)
    axis.plot(
        [x_start, x_start + length_km],
        [y, y],
        color=INK,
        linewidth=1.4,
        solid_capstyle="butt",
        zorder=5,
    )
    for x in (x_start, x_start + length_km):
        axis.plot(
            [x, x],
            [y - 0.012 * (y_max - y_min), y + 0.012 * (y_max - y_min)],
            color=INK,
            linewidth=0.8,
            zorder=5,
        )
    axis.text(
        x_start + length_km / 2.0,
        y + 0.025 * (y_max - y_min),
        label or f"{int(length_km):,} km",
        ha="center",
        va="bottom",
        fontsize=6.2,
        color=INK,
        zorder=5,
    )
    axis.annotate(
        "N",
        xy=(0.93, 0.17),
        xytext=(0.93, 0.07),
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
        va="bottom",
        fontsize=6.4,
        color=INK,
        arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 0.8},
        zorder=5,
    )


def _label_map_reference(
    axis: plt.Axes,
    transformer: Transformer,
    longitude: float,
    latitude: float,
    label: str,
    *,
    fontsize: float = 6.4,
) -> None:
    x, y = transformer.transform(longitude, latitude)
    axis.text(
        x / 1000,
        y / 1000,
        label,
        ha="center",
        va="center",
        fontsize=fontsize,
        color="#777D82",
        fontstyle="italic",
        zorder=1,
    )


def _laea_transformer() -> Transformer:
    """North America-centred Lambert azimuthal equal-area transformer."""
    target = CRS.from_proj4(
        "+proj=laea +lat_0=45 +lon_0=-100 +datum=WGS84 +units=m +no_defs"
    )
    return Transformer.from_crs("EPSG:4326", target, always_xy=True)


def _geometry_exteriors(geometry: dict[str, Any]) -> list[np.ndarray]:
    """Return exterior rings from a GeoJSON Polygon or MultiPolygon."""
    coordinates = geometry["coordinates"]
    if geometry["type"] == "Polygon":
        polygons = [coordinates]
    elif geometry["type"] == "MultiPolygon":
        polygons = coordinates
    else:
        return []
    return [
        np.asarray(polygon[0], dtype=float)
        for polygon in polygons
        if polygon and len(polygon[0]) >= 3
    ]


def _north_america_polygons(transformer: Transformer) -> list[np.ndarray]:
    """Project Natural Earth country exteriors to kilometres."""
    data = _load_json(NATURAL_EARTH_PATH)
    projected: list[np.ndarray] = []
    for feature in data["features"]:
        if feature["properties"].get("CONTINENT") != "North America":
            continue
        for ring in _geometry_exteriors(feature["geometry"]):
            x, y = transformer.transform(ring[:, 0], ring[:, 1])
            points = np.column_stack((np.asarray(x) / 1000, np.asarray(y) / 1000))
            if np.isfinite(points).all():
                projected.append(points)
    return projected


def _draw_north_america(
    axis: plt.Axes,
    polygons: list[np.ndarray],
    *,
    facecolor: str = "#F3F3F0",
    edgecolor: str = "#B8BEC3",
) -> None:
    collection = PolyCollection(
        polygons,
        closed=True,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=0.45,
        zorder=0,
    )
    axis.add_collection(collection)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color("#C9CDD1")
        spine.set_linewidth(0.6)


def _projected_extent(
    transformer: Transformer,
    longitude_min: float,
    longitude_max: float,
    latitude_min: float,
    latitude_max: float,
    *,
    padding: float = 0.04,
) -> tuple[float, float, float, float]:
    samples = 80
    longitudes = np.concatenate(
        (
            np.linspace(longitude_min, longitude_max, samples),
            np.linspace(longitude_min, longitude_max, samples),
            np.full(samples, longitude_min),
            np.full(samples, longitude_max),
        )
    )
    latitudes = np.concatenate(
        (
            np.full(samples, latitude_min),
            np.full(samples, latitude_max),
            np.linspace(latitude_min, latitude_max, samples),
            np.linspace(latitude_min, latitude_max, samples),
        )
    )
    x, y = transformer.transform(longitudes, latitudes)
    x = np.asarray(x) / 1000
    y = np.asarray(y) / 1000
    x_pad = (float(x.max()) - float(x.min())) * padding
    y_pad = (float(y.max()) - float(y.min())) * padding
    return (
        float(x.min()) - x_pad,
        float(x.max()) + x_pad,
        float(y.min()) - y_pad,
        float(y.max()) + y_pad,
    )


def _fit_extent_aspect(
    extent: tuple[float, float, float, float],
    target_ratio: float,
) -> tuple[float, float, float, float]:
    """Expand an extent to a target width/height ratio without cropping."""
    x_min, x_max, y_min, y_max = extent
    x_mid = (x_min + x_max) / 2.0
    y_mid = (y_min + y_max) / 2.0
    x_span = x_max - x_min
    y_span = y_max - y_min
    if x_span / y_span < target_ratio:
        x_span = y_span * target_ratio
    else:
        y_span = x_span / target_ratio
    return (
        x_mid - x_span / 2.0,
        x_mid + x_span / 2.0,
        y_mid - y_span / 2.0,
        y_mid + y_span / 2.0,
    )


def _distribution(
    axis: plt.Axes,
    groups: list[np.ndarray],
    labels: list[str],
    summaries: list[dict[str, float]],
    colors: list[str],
) -> None:
    positions = np.arange(len(groups), dtype=float)
    boxes = axis.boxplot(
        groups,
        positions=positions,
        widths=0.34,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": INK, "linewidth": 1.1},
        whiskerprops={"color": GREY, "linewidth": 0.8},
        capprops={"color": GREY, "linewidth": 0.8},
    )
    for patch, color in zip(boxes["boxes"], colors, strict=True):
        patch.set_facecolor(mcolors.to_rgba(color, 0.18))
        patch.set_edgecolor(color)
        patch.set_linewidth(0.9)
    for position, values, summary, color in zip(
        positions, groups, summaries, colors, strict=True
    ):
        jitter = _deterministic_jitter(values.size)
        axis.scatter(
            position + jitter,
            values,
            s=22,
            facecolor=WHITE,
            edgecolor=color,
            linewidth=0.9,
            zorder=3,
        )
        mean = float(summary["mean"])
        lower = float(summary["ci_low"])
        upper = float(summary["ci_high"])
        axis.errorbar(
            position,
            mean,
            yerr=np.array([[mean - lower], [upper - mean]]),
            fmt="D",
            color=color,
            markerfacecolor=color,
            markeredgecolor=INK,
            markeredgewidth=0.5,
            markersize=5.2,
            capsize=3,
            elinewidth=1.2,
            zorder=4,
        )
    axis.axhline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis.set_xticks(positions, labels)
    axis.tick_params(axis="x", labelrotation=0)
    _style_axis(axis, ygrid=True)


def _summary_block(block: dict[str, Any]) -> dict[str, float]:
    interval = block["bootstrap_95_ci"]
    return {
        "mean": float(block["mean"]),
        "ci_low": float(interval[0]),
        "ci_high": float(interval[1]),
    }


def _figure_3_legacy(
    output_dir: Path,
    figure_data_dir: Path,
    m9c: dict[str, Any],
    m9d: dict[str, Any],
    m10: dict[str, Any],
) -> list[Path]:
    m9c_contrast = m9c["contrasts"]["genuine_vs_shuffled"]
    m9d_contrast = m9d["arm_contrasts_vs_m8"]["all_three"]
    external_rows = m10["per_bird_seed_averaged_effects"]

    m9c_by_bird = {
        str(row["bird"]): row for row in m9c_contrast["per_bird_seed_averaged"]
    }
    m9d_by_bird = {
        str(row["bird"]): row for row in m9d_contrast["per_bird_seed_averaged"]
    }
    development_birds = sorted(set(m9c_by_bird) & set(m9d_by_bird))
    if len(development_birds) != 6:
        raise RuntimeError("Expected six paired development birds")
    m9c_values = np.asarray(
        [float(m9c_by_bird[bird]["s2_nll"]) for bird in development_birds]
    )
    m9d_values = np.asarray(
        [float(m9d_by_bird[bird]["s2_nll"]) for bird in development_birds]
    )
    external_values = np.asarray(
        [float(row["s2_nll"]) for row in external_rows], dtype=float
    )

    m9c_summary = _summary_block(m9c_contrast["summary"]["s2_nll"])
    m9d_summary = _summary_block(m9d_contrast["summary"]["s2_nll"])
    external_summary = _summary_block(m10["summary"]["s2_nll"])

    effect_rows: list[dict[str, Any]] = []
    for layer, contrast, rows in (
        (
            "development_mechanism",
            "Genuine versus shuffled source signal",
            m9c_contrast["per_bird_seed_averaged"],
        ),
        (
            "development_source_composition",
            "Three-source transfer versus target-only",
            m9d_contrast["per_bird_seed_averaged"],
        ),
    ):
        for index, row in enumerate(rows, start=1):
            for metric in ("s1_nll", "s2_nll", "joint_nll", "s2_top1"):
                effect_rows.append(
                    {
                        "layer": layer,
                        "contrast": contrast,
                        "scope": "development",
                        "bird_display_id": f"Dev bird {index:02d}",
                        "metric": metric,
                        "effect": float(row[metric]),
                        "transitions": None,
                    }
                )
    external_order = sorted(
        range(len(external_rows)),
        key=lambda index: float(external_rows[index]["s2_nll"]),
    )
    external_display = {
        index: f"Bird {rank:02d}"
        for rank, index in enumerate(external_order, start=1)
    }
    for index, row in enumerate(external_rows):
        for metric in ("s1_nll", "s2_nll", "joint_nll", "s2_top1"):
            effect_rows.append(
                {
                    "layer": "external_validation",
                    "contrast": "Three-source transfer versus target-only",
                    "scope": "external_confirmation",
                    "bird_display_id": external_display[index],
                    "metric": metric,
                    "effect": float(row[metric]),
                    "transitions": int(row["transitions"]),
                }
            )
        effect_rows.append(
            {
                "layer": "external_validation",
                "contrast": "Three-source transfer versus target-only",
                "scope": "external_confirmation",
                "bird_display_id": external_display[index],
                "metric": "s2_ece_improvement",
                "effect": -float(row["s2_ece"]),
                "transitions": int(row["transitions"]),
            }
        )
    figure_data_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(effect_rows).write_csv(figure_data_dir / "fig03_bird_effects.csv")

    summary_rows: list[dict[str, Any]] = []
    for layer, contrast, metric_block, total in (
        (
            "development_mechanism",
            "Genuine versus shuffled source signal",
            m9c_contrast["summary"],
            6,
        ),
        (
            "development_source_composition",
            "Three-source transfer versus target-only",
            m9d_contrast["summary"],
            6,
        ),
        (
            "external_validation",
            "Three-source transfer versus target-only",
            m10["summary"],
            53,
        ),
    ):
        for metric, block in metric_block.items():
            mean = float(block["mean"])
            low, high = (float(value) for value in block["bootstrap_95_ci"])
            display_metric = metric
            if metric == "s2_ece":
                display_metric = "s2_ece_improvement"
                mean, low, high = -mean, -high, -low
            test = block.get("paired_test") or block.get("exact_sign_flip") or {}
            summary_rows.append(
                {
                    "layer": layer,
                    "contrast": contrast,
                    "metric": display_metric,
                    "mean": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "positive_birds": int(block["positive_birds"]),
                    "total_birds": total,
                    "test_method": test.get("method", "exact_sign_flip"),
                    "p_one_sided": test.get(
                        "one_sided_positive_p",
                        test.get("one_sided_positive_p"),
                    ),
                }
            )
    pl.DataFrame(summary_rows).write_csv(figure_data_dir / "fig03_summary.csv")

    figure = plt.figure(figsize=(7.2, 6.35))
    outer = figure.add_gridspec(
        2,
        2,
        left=0.085,
        right=0.98,
        bottom=0.09,
        top=0.90,
        height_ratios=[1.0, 0.96],
        width_ratios=[1.02, 0.98],
        wspace=0.34,
        hspace=0.38,
    )
    axis_a = figure.add_subplot(outer[0, 0])
    axis_b = figure.add_subplot(outer[0, 1])
    axis_c = figure.add_subplot(outer[1, 0])
    d_grid = outer[1, 1].subgridspec(2, 1, hspace=0.70)
    axis_d1 = figure.add_subplot(d_grid[0, 0])
    axis_d2 = figure.add_subplot(d_grid[1, 0])

    figure.suptitle(
        "Bird-level transfer effects",
        x=0.06,
        y=0.98,
        ha="left",
        fontsize=11.2,
        fontweight="bold",
    )

    positions = np.asarray([0.0, 1.0])
    for first, second in zip(m9c_values, m9d_values, strict=True):
        axis_a.plot(
            positions,
            [first, second],
            color="#B7BDC2",
            linewidth=0.8,
            zorder=1,
        )
        axis_a.scatter(
            positions,
            [first, second],
            s=26,
            facecolor=WHITE,
            edgecolor=BLUE,
            linewidth=1.0,
            zorder=2,
        )
    for position, summary in zip(
        positions, [m9c_summary, m9d_summary], strict=True
    ):
        mean = summary["mean"]
        axis_a.errorbar(
            position + 0.10,
            mean,
            yerr=np.asarray(
                [[mean - summary["ci_low"]], [summary["ci_high"] - mean]]
            ),
            fmt="D",
            color=BLUE,
            markerfacecolor=BLUE,
            markeredgecolor=INK,
            markeredgewidth=0.5,
            markersize=5.0,
            capsize=2.5,
            zorder=3,
        )
    axis_a.axhline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis_a.set_xticks(
        positions,
        [
            "Source signal\n(genuine − shuffled)",
            "Three-source transfer\n(vs target-only)",
        ],
    )
    axis_a.set_xlim(-0.25, 1.28)
    axis_a.set_title("Paired development-bird contrasts (n = 6)")
    axis_a.set_ylabel("S2 NLL improvement")
    _style_axis(axis_a, ygrid=True)
    _panel_label(axis_a, "A")

    jitter = _deterministic_jitter(external_values.size, width=0.18)
    axis_b.scatter(
        jitter,
        external_values,
        s=20,
        facecolor=WHITE,
        edgecolor=ORANGE,
        linewidth=0.9,
        alpha=0.95,
        zorder=2,
    )
    external_mean = external_summary["mean"]
    axis_b.errorbar(
        0.42,
        external_mean,
        yerr=np.asarray(
            [
                [external_mean - external_summary["ci_low"]],
                [external_summary["ci_high"] - external_mean],
            ]
        ),
        fmt="D",
        color=ORANGE,
        markerfacecolor=ORANGE,
        markeredgecolor=INK,
        markeredgewidth=0.5,
        markersize=5.4,
        capsize=3.0,
        elinewidth=1.2,
        zorder=3,
    )
    axis_b.axhline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis_b.set_xticks([0.0, 0.42], ["Birds", "Mean\n95% CI"])
    axis_b.set_xlim(-0.30, 0.65)
    axis_b.set_title("Locked external validation (n = 53)")
    axis_b.set_ylabel("S2 NLL improvement")
    _style_axis(axis_b, ygrid=True)
    _panel_label(axis_b, "B")

    transitions = np.asarray(
        [int(row["transitions"]) for row in external_rows], dtype=float
    )
    positive = external_values > 0
    axis_c.scatter(
        external_values[positive],
        transitions[positive],
        s=24,
        facecolor=ORANGE,
        edgecolor=INK,
        linewidth=0.4,
        alpha=0.85,
        zorder=3,
        label="Positive effect",
    )
    axis_c.scatter(
        external_values[~positive],
        transitions[~positive],
        s=24,
        marker="o",
        facecolor=WHITE,
        edgecolor=ORANGE,
        linewidth=1.0,
        zorder=3,
        label="Negative effect",
    )
    axis_c.axvline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis_c.set_xlabel("S2 NLL improvement")
    axis_c.set_ylabel("Valid transitions per bird")
    axis_c.set_title("External effect and information per bird")
    axis_c.legend(loc="upper right", frameon=False, handletextpad=0.3)
    _style_axis(axis_c, xgrid=True, ygrid=True)
    _panel_label(axis_c, "C")

    nll_metrics = [
        ("S1 NLL", "s1_nll"),
        ("S2 NLL", "s2_nll"),
        ("Joint NLL", "joint_nll"),
    ]
    y = np.arange(len(nll_metrics))[::-1]
    for position, (label, key) in zip(y, nll_metrics, strict=True):
        block = m10["summary"][key]
        mean = float(block["mean"])
        low, high = (float(value) for value in block["bootstrap_95_ci"])
        axis_d1.errorbar(
            mean,
            position,
            xerr=np.array([[mean - low], [high - mean]]),
            fmt="o",
            color=ORANGE,
            markeredgecolor=INK,
            markeredgewidth=0.45,
            markersize=4.8,
            capsize=2.5,
        )
    axis_d1.axvline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis_d1.set_yticks(y, [label for label, _ in nll_metrics])
    axis_d1.set_xlabel("NLL improvement")
    axis_d1.set_title("Probabilistic metrics")
    _style_axis(axis_d1, xgrid=True)
    _panel_label(axis_d1, "D")

    probability_metrics = [
        ("Top-1", "s2_top1", False),
        ("ECE", "s2_ece", True),
    ]
    y2 = np.arange(len(probability_metrics))[::-1]
    for position, (label, key, negate) in zip(
        y2, probability_metrics, strict=True
    ):
        block = m10["summary"][key]
        mean = float(block["mean"])
        low, high = (float(value) for value in block["bootstrap_95_ci"])
        if negate:
            mean, low, high = -mean, -high, -low
        axis_d2.errorbar(
            mean * 100.0,
            position,
            xerr=np.array(
                [[(mean - low) * 100.0], [(high - mean) * 100.0]]
            ),
            fmt="o",
            color=ORANGE,
            markerfacecolor=ORANGE if mean >= 0 else WHITE,
            markeredgecolor=INK if mean >= 0 else ORANGE,
            markeredgewidth=0.6,
            markersize=4.8,
            capsize=2.5,
        )
    axis_d2.axvline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis_d2.set_yticks(y2, ["Top-1", "ECE"])
    axis_d2.set_xlabel("Improvement (percentage points)")
    axis_d2.set_title("Classification and calibration")
    _style_axis(axis_d2, xgrid=True)
    _panel_label(axis_d2, "E")

    return _save_figure(figure, output_dir, "fig03_bird_level_evidence")


def _figure_3(
    output_dir: Path,
    figure_data_dir: Path,
    m9c: dict[str, Any],
    m9d: dict[str, Any],
    m10: dict[str, Any],
) -> list[Path]:
    """Render the compact main evidence figure and external diagnostics supplement."""
    m9c_contrast = m9c["contrasts"]["genuine_vs_shuffled"]
    m9d_contrast = m9d["arm_contrasts_vs_m8"]["all_three"]
    external_rows = m10["per_bird_seed_averaged_effects"]

    m9c_by_bird = {
        str(row["bird"]): row for row in m9c_contrast["per_bird_seed_averaged"]
    }
    m9d_by_bird = {
        str(row["bird"]): row for row in m9d_contrast["per_bird_seed_averaged"]
    }
    development_birds = sorted(set(m9c_by_bird) & set(m9d_by_bird))
    if len(development_birds) != 6:
        raise RuntimeError("Expected six paired development birds")
    m9c_values = np.asarray(
        [float(m9c_by_bird[bird]["s2_nll"]) for bird in development_birds]
    )
    m9d_values = np.asarray(
        [float(m9d_by_bird[bird]["s2_nll"]) for bird in development_birds]
    )
    external_values = np.asarray(
        [float(row["s2_nll"]) for row in external_rows], dtype=float
    )
    transitions = np.asarray(
        [int(row["transitions"]) for row in external_rows], dtype=float
    )

    development_display = {
        bird: f"Dev bird {index:02d}"
        for index, bird in enumerate(development_birds, start=1)
    }
    external_sorted = sorted(
        range(len(external_rows)),
        key=lambda index: str(external_rows[index]["bird"]),
    )
    external_display = {
        index: f"Ext bird {rank:02d}"
        for rank, index in enumerate(external_sorted, start=1)
    }
    effect_rows: list[dict[str, Any]] = []
    for layer, contrast, by_bird in (
        (
            "development_component_probe",
            "Genuine versus shuffled source signal",
            m9c_by_bird,
        ),
        (
            "development_transfer_contrast",
            "Three-source transfer versus target-only",
            m9d_by_bird,
        ),
    ):
        for bird in development_birds:
            row = by_bird[bird]
            for metric in ("s1_nll", "s2_nll", "joint_nll", "s2_top1"):
                effect_rows.append(
                    {
                        "layer": layer,
                        "contrast": contrast,
                        "scope": "development",
                        "bird_display_id": development_display[bird],
                        "metric": metric,
                        "effect": float(row[metric]),
                        "transitions": None,
                    }
                )
    for index, row in enumerate(external_rows):
        for metric in ("s1_nll", "s2_nll", "joint_nll", "s2_top1"):
            effect_rows.append(
                {
                    "layer": "external_validation",
                    "contrast": "Three-source transfer versus target-only",
                    "scope": "external_confirmation",
                    "bird_display_id": external_display[index],
                    "metric": metric,
                    "effect": float(row[metric]),
                    "transitions": int(row["transitions"]),
                }
            )
        effect_rows.append(
            {
                "layer": "external_validation",
                "contrast": "Three-source transfer versus target-only",
                "scope": "external_confirmation",
                "bird_display_id": external_display[index],
                "metric": "s2_ece_reduction",
                "effect": -float(row["s2_ece"]),
                "transitions": int(row["transitions"]),
            }
        )
    figure_data_dir.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(effect_rows).write_csv(figure_data_dir / "fig03_bird_effects.csv")

    summary_rows: list[dict[str, Any]] = []
    for layer, contrast, metric_block, total in (
        (
            "development_component_probe",
            "Genuine versus shuffled source signal",
            m9c_contrast["summary"],
            6,
        ),
        (
            "development_transfer_contrast",
            "Three-source transfer versus target-only",
            m9d_contrast["summary"],
            6,
        ),
        (
            "external_validation",
            "Three-source transfer versus target-only",
            m10["summary"],
            53,
        ),
    ):
        for metric, block in metric_block.items():
            mean = float(block["mean"])
            low, high = (float(value) for value in block["bootstrap_95_ci"])
            display_metric = metric
            if metric == "s2_ece":
                display_metric = "s2_ece_reduction"
                mean, low, high = -mean, -high, -low
            test = block.get("paired_test") or block.get("exact_sign_flip") or {}
            summary_rows.append(
                {
                    "layer": layer,
                    "contrast": contrast,
                    "metric": display_metric,
                    "mean": mean,
                    "ci_low": low,
                    "ci_high": high,
                    "positive_birds": int(block["positive_birds"]),
                    "total_birds": total,
                    "test_method": test.get("method", "exact_sign_flip"),
                    "p_one_sided": test.get("one_sided_positive_p"),
                }
            )
    pl.DataFrame(summary_rows).write_csv(figure_data_dir / "fig03_summary.csv")

    m9c_summary = _summary_block(m9c_contrast["summary"]["s2_nll"])
    m9d_summary = _summary_block(m9d_contrast["summary"]["s2_nll"])
    external_summary = _summary_block(m10["summary"]["s2_nll"])

    figure = plt.figure(figsize=(7.2, 3.55))
    grid = figure.add_gridspec(
        1,
        3,
        left=0.075,
        right=0.98,
        bottom=0.19,
        top=0.84,
        width_ratios=[1.22, 1.03, 0.88],
        wspace=0.46,
    )
    axis_a = figure.add_subplot(grid[0, 0])
    axis_b = figure.add_subplot(grid[0, 1])
    axis_c = figure.add_subplot(grid[0, 2])

    positions = np.asarray([0.0, 1.0])
    for position, values in zip(
        positions, [m9c_values, m9d_values], strict=True
    ):
        axis_a.scatter(
            position + _deterministic_jitter(values.size, width=0.07),
            values,
            s=26,
            facecolor=WHITE,
            edgecolor=BLUE,
            linewidth=1.0,
            zorder=2,
        )
    for position, summary in zip(
        positions, [m9c_summary, m9d_summary], strict=True
    ):
        mean = summary["mean"]
        axis_a.errorbar(
            position + 0.11,
            mean,
            yerr=np.asarray(
                [[mean - summary["ci_low"]], [summary["ci_high"] - mean]]
            ),
            fmt="D",
            color=BLUE,
            markerfacecolor=BLUE,
            markeredgecolor=INK,
            markeredgewidth=0.5,
            markersize=5.0,
            capsize=2.5,
            zorder=3,
        )
    axis_a.axhline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis_a.set_xticks(
        positions,
        ["Genuine − shuffled", "Transfer − target-only"],
    )
    axis_a.set_xlim(-0.25, 1.28)
    axis_a.set_title(
        "Two development-cohort contrasts",
        fontsize=8.6,
        fontweight="semibold",
    )
    axis_a.text(
        0.02,
        0.97,
        "n = 6 birds per contrast",
        transform=axis_a.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
        color=SECONDARY,
    )
    axis_a.set_ylabel("Mean bird-level ΔS2 NLL")
    _style_axis(axis_a, ygrid=True)
    _panel_label(axis_a, "A")

    axis_b.scatter(
        _beeswarm_offsets(external_values, width=0.22, bins=15),
        external_values,
        s=20,
        facecolor=WHITE,
        edgecolor=ORANGE,
        linewidth=0.9,
        alpha=0.95,
        zorder=2,
    )
    external_mean = external_summary["mean"]
    axis_b.errorbar(
        0.42,
        external_mean,
        yerr=np.asarray(
            [
                [external_mean - external_summary["ci_low"]],
                [external_summary["ci_high"] - external_mean],
            ]
        ),
        fmt="D",
        color=ORANGE,
        markerfacecolor=ORANGE,
        markeredgecolor=INK,
        markeredgewidth=0.5,
        markersize=5.4,
        capsize=3.0,
        elinewidth=1.2,
        zorder=3,
    )
    axis_b.axhline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis_b.set_xticks([0.0, 0.42], ["Individual birds", "Mean\n95% CI"])
    axis_b.set_xlim(-0.30, 0.65)
    axis_b.set_title(
        "Locked external S2 effects",
        fontsize=8.6,
        fontweight="semibold",
    )
    axis_b.text(
        0.02,
        0.97,
        "n = 53 · equal bird weights",
        transform=axis_b.transAxes,
        ha="left",
        va="top",
        fontsize=6.8,
        color=SECONDARY,
    )
    axis_b.set_ylabel("Mean bird-level ΔS2 NLL")
    _style_axis(axis_b, ygrid=True)
    _panel_label(axis_b, "B")

    nll_metrics = [("S1 guardrail", "s1_nll"), ("S2 primary", "s2_nll")]
    metric_positions = np.arange(len(nll_metrics))[::-1]
    for position, (label, key) in zip(
        metric_positions, nll_metrics, strict=True
    ):
        block = m10["summary"][key]
        mean = float(block["mean"])
        low, high = (float(value) for value in block["bootstrap_95_ci"])
        axis_c.errorbar(
            mean,
            position,
            xerr=np.array([[mean - low], [high - mean]]),
            fmt="o",
            color=ORANGE,
            markerfacecolor=ORANGE,
            markeredgecolor=INK,
            markeredgewidth=0.45,
            markersize=4.8,
            capsize=2.5,
        )
    axis_c.axvline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis_c.set_yticks(
        metric_positions, [label for label, _ in nll_metrics]
    )
    axis_c.set_xlabel("Mean ΔNLL")
    axis_c.set_title(
        "External NLL effects",
        fontsize=8.6,
        fontweight="semibold",
    )
    axis_c.text(
        0.98,
        0.97,
        "95% bird-bootstrap CI",
        transform=axis_c.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color=SECONDARY,
    )
    _style_axis(axis_c, xgrid=True)
    _panel_label(axis_c, "C")
    figure.text(
        0.52,
        0.055,
        "ΔNLL = comparator − transfer; right of zero favors transfer",
        ha="center",
        va="bottom",
        fontsize=7.0,
        color=SECONDARY,
    )
    paths = _save_figure(figure, output_dir, "fig03_bird_level_evidence")

    supplement = plt.figure(figsize=(7.2, 3.25))
    supplement_grid = supplement.add_gridspec(
        1,
        2,
        left=0.08,
        right=0.98,
        bottom=0.20,
        top=0.82,
        width_ratios=[1.25, 0.75],
        wspace=0.42,
    )
    diagnostic_axis = supplement.add_subplot(supplement_grid[0, 0])
    auxiliary_axis = supplement.add_subplot(supplement_grid[0, 1])
    diagnostic_axis.scatter(
        external_values,
        transitions,
        s=24,
        facecolor=WHITE,
        edgecolor=ORANGE,
        linewidth=0.9,
        alpha=0.9,
        zorder=3,
    )
    diagnostic_axis.axvline(
        0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8
    )
    diagnostic_axis.set_xlabel("Mean bird-level ΔS2 NLL")
    diagnostic_axis.set_ylabel("Valid transitions per bird")
    diagnostic_axis.set_title(
        "External effect versus available transitions",
        fontweight="semibold",
    )
    _style_axis(diagnostic_axis, xgrid=True, ygrid=True)
    _panel_label(diagnostic_axis, "A")

    probability_metrics = [
        ("Top-1 gain", "s2_top1", False),
        ("ECE reduction", "s2_ece", True),
    ]
    auxiliary_positions = np.arange(len(probability_metrics))[::-1]
    for position, (label, key, negate) in zip(
        auxiliary_positions, probability_metrics, strict=True
    ):
        block = m10["summary"][key]
        mean = float(block["mean"])
        low, high = (float(value) for value in block["bootstrap_95_ci"])
        if negate:
            mean, low, high = -mean, -high, -low
        auxiliary_axis.errorbar(
            mean * 100.0,
            position,
            xerr=np.array(
                [[(mean - low) * 100.0], [(high - mean) * 100.0]]
            ),
            fmt="o",
            color=ORANGE,
            markerfacecolor=ORANGE if mean >= 0 else WHITE,
            markeredgecolor=INK if mean >= 0 else ORANGE,
            markeredgewidth=0.6,
            markersize=4.8,
            capsize=2.5,
        )
    auxiliary_axis.axvline(
        0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8
    )
    auxiliary_axis.set_yticks(
        auxiliary_positions,
        [label for label, _, _ in probability_metrics],
    )
    auxiliary_axis.set_xlabel("Percentage-point change")
    auxiliary_axis.set_title(
        "External auxiliary metrics",
        fontweight="semibold",
    )
    auxiliary_axis.text(
        0.5,
        0.96,
        "← worse    better →",
        transform=auxiliary_axis.transAxes,
        ha="center",
        va="top",
        fontsize=6.8,
        color=SECONDARY,
    )
    _style_axis(auxiliary_axis, xgrid=True)
    _panel_label(auxiliary_axis, "B")
    paths.extend(
        _save_figure(
            supplement,
            output_dir,
            "figs03_external_diagnostics",
        )
    )
    return paths


def _forest(
    axis: plt.Axes,
    rows: list[dict[str, Any]],
    *,
    label_key: str = "label",
    annotate_key: str | None = None,
) -> None:
    positions = np.arange(len(rows))[::-1]
    for position, row in zip(positions, rows, strict=True):
        mean = float(row["mean"])
        low = float(row["ci_low"])
        high = float(row["ci_high"])
        color = str(row.get("color", BLUE))
        marker = str(row.get("marker", "o"))
        face = color if row.get("filled", True) else WHITE
        axis.errorbar(
            mean,
            position,
            xerr=np.array([[mean - low], [high - mean]]),
            fmt=marker,
            color=color,
            markerfacecolor=face,
            markeredgecolor=INK if face != WHITE else color,
            markeredgewidth=0.6,
            markersize=5.0,
            capsize=2.5,
            elinewidth=1.0,
        )
        if annotate_key is not None:
            axis.text(
                0.985,
                position,
                str(row[annotate_key]),
                transform=axis.get_yaxis_transform(),
                ha="right",
                va="center",
                fontsize=6.8,
                color=SECONDARY,
                bbox={
                    "facecolor": WHITE,
                    "edgecolor": "none",
                    "pad": 0.6,
                    "alpha": 0.90,
                },
            )
    axis.axvline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis.set_yticks(positions, [str(row[label_key]) for row in rows])
    _style_axis(axis, xgrid=True)


def _figure_4_legacy(
    output_dir: Path,
    figure_data_dir: Path,
    m9c: dict[str, Any],
    m9d: dict[str, Any],
    m9d_audit: dict[str, Any],
) -> list[Path]:
    mechanism_specs = [
        (
            "Genuine versus shuffled source",
            m9c["contrasts"]["genuine_vs_shuffled"],
            BLUE,
        ),
        (
            "Shared transfer + BirdFlow",
            m9c["contrasts"]["shared_only_vs_random_birdflow"],
            BLUE,
        ),
        (
            "Fine-scale transfer + BirdFlow",
            m9c["contrasts"]["fine_only_vs_random_birdflow"],
            GREY,
        ),
        (
            "BirdFlow × transfer (exploratory)",
            m9c["birdflow_interaction"],
            GREY,
        ),
    ]
    mechanism_rows: list[dict[str, Any]] = []
    for label, block, color in mechanism_specs:
        summary = block["summary"]["s2_nll"]
        mechanism_rows.append(
            {
                "section": "mechanism",
                "label": label,
                "mean": float(summary["mean"]),
                "ci_low": float(summary["bootstrap_95_ci"][0]),
                "ci_high": float(summary["bootstrap_95_ci"][1]),
                "positive_birds": int(summary["positive_birds"]),
                "total_birds": 6,
                "training_windows": None,
                "source_birds": None,
                "selected_arm": False,
                "color": color,
                "marker": "^" if "exploratory" in label else "o",
                "filled": "exploratory" not in label,
            }
        )

    profiles = {
        str(row["arm"]): row["profile"] for row in m9d_audit["arms"]
    }
    arm_order = [
        "single_amewoo",
        "single_turvul",
        "single_lobcur",
        "leave_out_amewoo",
        "leave_out_turvul",
        "leave_out_lobcur",
        "all_three",
        "all_three_size_matched",
    ]
    arm_labels = {
        "single_amewoo": "American Woodcock only",
        "single_turvul": "Turkey Vulture only",
        "single_lobcur": "Long-billed Curlew only",
        "leave_out_amewoo": "Without American Woodcock",
        "leave_out_turvul": "Without Turkey Vulture",
        "leave_out_lobcur": "Without Long-billed Curlew",
        "all_three": "Three-source model",
        "all_three_size_matched": "Three-source, size matched",
    }
    arm_rows: list[dict[str, Any]] = []
    for arm in arm_order:
        block = m9d["arm_contrasts_vs_m8"][arm]["summary"]["s2_nll"]
        profile = profiles[arm]
        selected = arm == m9d["selected_prospective_arm"]
        size_matched = arm == "all_three_size_matched"
        arm_rows.append(
            {
                "section": "multisource",
                "label": arm_labels[arm],
                "arm": arm,
                "mean": float(block["mean"]),
                "ci_low": float(block["bootstrap_95_ci"][0]),
                "ci_high": float(block["bootstrap_95_ci"][1]),
                "positive_birds": int(block["positive_birds"]),
                "total_birds": 6,
                "training_windows": int(profile["training_windows"]),
                "source_birds": int(profile["birds"]),
                "selected_arm": selected,
                "color": BLUE if selected else GREY,
                "marker": "^" if size_matched else "o",
                "filled": not size_matched,
                "design": f'{profile["training_windows"]} windows',
            }
        )

    diversity = m9d["diversity_control"]
    diversity_summary = diversity["summary"]["s2_nll"]
    diversity_values = np.asarray(
        [float(row["s2_nll"]) for row in diversity["per_bird_seed_averaged"]]
    )
    diversity_row = {
        "section": "diversity_control",
        "label": "Equal-size source-composition contrast",
        "mean": float(diversity_summary["mean"]),
        "ci_low": float(diversity_summary["bootstrap_95_ci"][0]),
        "ci_high": float(diversity_summary["bootstrap_95_ci"][1]),
        "positive_birds": int(diversity_summary["positive_birds"]),
        "total_birds": 6,
        "training_windows": 69,
        "source_birds": int(profiles["all_three_size_matched"]["birds"]),
        "selected_arm": False,
    }

    export_rows = []
    for row in mechanism_rows + arm_rows + [diversity_row]:
        export_rows.append(
            {
                key: value
                for key, value in row.items()
                if key not in {"color", "marker", "filled", "design"}
            }
        )
    pl.DataFrame(export_rows).write_csv(
        figure_data_dir / "fig04_contrast_summary.csv"
    )
    pl.DataFrame(
        {
            "bird_display_id": [
                f"Dev bird {index:02d}"
                for index in range(1, diversity_values.size + 1)
            ],
            "s2_nll_effect": diversity_values,
        }
    ).write_csv(figure_data_dir / "fig04_diversity_bird_effects.csv")

    figure = plt.figure(figsize=(7.2, 6.15))
    outer = figure.add_gridspec(
        2,
        2,
        left=0.38,
        right=0.98,
        bottom=0.09,
        top=0.90,
        height_ratios=[0.94, 1.16],
        wspace=0.50,
        hspace=0.52,
    )
    axis_a = figure.add_subplot(outer[0, 0])
    axis_c = figure.add_subplot(outer[0, 1])
    axis_b = figure.add_subplot(outer[1, :])

    figure.suptitle(
        "Transfer mechanism and source composition",
        x=0.055,
        y=0.98,
        ha="left",
        fontsize=11.2,
        fontweight="bold",
    )

    _forest(axis_a, mechanism_rows)
    axis_a.axhline(0.5, color=GRID, linewidth=0.8)
    axis_a.set_xlim(-0.30, 0.25)
    axis_a.set_xlabel("S2 NLL improvement (local scale)")
    axis_a.set_title("Transfer mechanism", loc="left", x=0.09)
    _panel_label(axis_a, "A", x=0.0)

    bird_positions = np.arange(diversity_values.size, 0, -1)
    axis_c.scatter(
        diversity_values,
        bird_positions,
        s=27,
        facecolor=WHITE,
        edgecolor=GREY,
        linewidth=1.0,
        zorder=3,
    )
    diversity_mean = float(diversity_summary["mean"])
    diversity_low, diversity_high = (
        float(value) for value in diversity_summary["bootstrap_95_ci"]
    )
    axis_c.errorbar(
        diversity_mean,
        0,
        xerr=np.asarray(
            [[diversity_mean - diversity_low], [diversity_high - diversity_mean]]
        ),
        fmt="D",
        color=BLUE,
        markerfacecolor=BLUE,
        markeredgecolor=INK,
        markeredgewidth=0.5,
        markersize=5.2,
        capsize=2.8,
        zorder=4,
    )
    axis_c.axvline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis_c.set_yticks(
        [*bird_positions, 0],
        [*[f"Bird {index}" for index in range(1, 7)], "Mean"],
    )
    axis_c.set_ylim(-0.75, 6.75)
    axis_c.set_xlim(-0.30, 0.25)
    axis_c.set_xlabel("S2 NLL improvement (local scale)")
    axis_c.set_title(
        "Equal-size composition",
        loc="left",
        x=0.09,
    )
    _style_axis(axis_c, xgrid=True)
    _panel_label(axis_c, "C", x=0.0)

    _forest(axis_b, arm_rows)
    axis_b.set_xlabel("S2 NLL improvement vs target-only (broader scale)")
    axis_b.set_title(
        "Source-composition models (6 development birds)",
        loc="left",
        x=0.055,
    )
    axis_b.set_xlim(-0.08, 0.68)
    axis_b.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=BLUE,
                markeredgecolor=INK,
                markersize=5,
                label="Pre-specified three-source model",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                linestyle="none",
                markerfacecolor=WHITE,
                markeredgecolor=GREY,
                markersize=5,
                label="Size-matched sensitivity",
            ),
        ],
        loc="lower right",
        frameon=False,
        handletextpad=0.4,
    )
    _panel_label(axis_b, "B", x=0.0)

    return _save_figure(figure, output_dir, "fig04_mechanism_and_sources")


def _figure_4(
    output_dir: Path,
    figure_data_dir: Path,
    m9c: dict[str, Any],
    m9d: dict[str, Any],
    m9d_audit: dict[str, Any],
) -> list[Path]:
    """Separate component probes, quantity controls, and composition sensitivity."""
    mechanism_specs = [
        (
            "Genuine vs shuffled source",
            m9c["contrasts"]["genuine_vs_shuffled"],
            "pre-specified",
        ),
        (
            "Shared transfer + BirdFlow",
            m9c["contrasts"]["shared_only_vs_random_birdflow"],
            "sensitivity",
        ),
        (
            "Fine-scale transfer + BirdFlow",
            m9c["contrasts"]["fine_only_vs_random_birdflow"],
            "sensitivity",
        ),
        (
            "BirdFlow × transfer",
            m9c["birdflow_interaction"],
            "exploratory",
        ),
    ]
    mechanism_rows: list[dict[str, Any]] = []
    for label, block, analysis_class in mechanism_specs:
        summary = block["summary"]["s2_nll"]
        mechanism_rows.append(
            {
                "section": "component_probe",
                "label": label,
                "analysis_class": analysis_class,
                "mean": float(summary["mean"]),
                "ci_low": float(summary["bootstrap_95_ci"][0]),
                "ci_high": float(summary["bootstrap_95_ci"][1]),
                "positive_birds": int(summary["positive_birds"]),
                "total_birds": 6,
                "training_windows": None,
                "source_birds": None,
                "selected_arm": analysis_class == "pre-specified",
                "color": BLUE if analysis_class == "pre-specified" else GREY,
                "marker": "^" if analysis_class == "exploratory" else "o",
                "filled": analysis_class == "pre-specified",
            }
        )
    mechanism_rows[-1]["color"] = ORANGE

    profiles = {
        str(row["arm"]): row["profile"] for row in m9d_audit["arms"]
    }
    arm_order = [
        "single_amewoo",
        "single_turvul",
        "single_lobcur",
        "leave_out_amewoo",
        "leave_out_turvul",
        "leave_out_lobcur",
        "all_three",
        "all_three_size_matched",
    ]
    arm_labels = {
        "single_amewoo": "American Woodcock only",
        "single_turvul": "Turkey Vulture only",
        "single_lobcur": "Long-billed Curlew only",
        "leave_out_amewoo": "Without American Woodcock",
        "leave_out_turvul": "Without Turkey Vulture",
        "leave_out_lobcur": "Without Long-billed Curlew",
        "all_three": "Three-source model",
        "all_three_size_matched": "Three-source, size matched",
    }
    arm_rows: list[dict[str, Any]] = []
    for arm in arm_order:
        block = m9d["arm_contrasts_vs_m8"][arm]["summary"]["s2_nll"]
        profile = profiles[arm]
        selected = arm == m9d["selected_prospective_arm"]
        arm_rows.append(
            {
                "section": "source_arm",
                "label": arm_labels[arm],
                "arm": arm,
                "analysis_class": "pre-specified" if selected else "sensitivity",
                "mean": float(block["mean"]),
                "ci_low": float(block["bootstrap_95_ci"][0]),
                "ci_high": float(block["bootstrap_95_ci"][1]),
                "positive_birds": int(block["positive_birds"]),
                "total_birds": 6,
                "training_windows": int(profile["training_windows"]),
                "source_birds": int(profile["birds"]),
                "selected_arm": selected,
                "color": BLUE if selected else GREY,
                "marker": "o",
                "filled": selected,
            }
        )

    diversity = m9d["diversity_control"]
    diversity_summary = diversity["summary"]["s2_nll"]
    diversity_by_bird = {
        str(row["bird"]): row for row in diversity["per_bird_seed_averaged"]
    }
    development_birds = sorted(diversity_by_bird)
    diversity_values = np.asarray(
        [float(diversity_by_bird[bird]["s2_nll"]) for bird in development_birds]
    )
    diversity_row = {
        "section": "quantity_composition_control",
        "label": "Equal-size composition contrast",
        "analysis_class": "sensitivity",
        "mean": float(diversity_summary["mean"]),
        "ci_low": float(diversity_summary["bootstrap_95_ci"][0]),
        "ci_high": float(diversity_summary["bootstrap_95_ci"][1]),
        "positive_birds": int(diversity_summary["positive_birds"]),
        "total_birds": 6,
        "training_windows": int(profiles["all_three_size_matched"]["training_windows"]),
        "source_birds": int(profiles["all_three_size_matched"]["birds"]),
        "selected_arm": False,
        "color": GREY,
        "marker": "o",
        "filled": False,
    }
    arm_by_name = {str(row["arm"]): row for row in arm_rows}
    quantity_rows = [
        {
            **arm_by_name["all_three"],
            "label": "Full three-source vs target-only",
            "section": "quantity_composition_control",
        },
        {
            **arm_by_name["all_three_size_matched"],
            "label": "Size-matched three-source vs target-only",
            "section": "quantity_composition_control",
        },
        diversity_row,
    ]

    export_rows = []
    for row in mechanism_rows + arm_rows + [diversity_row]:
        export_rows.append(
            {
                key: value
                for key, value in row.items()
                if key not in {"color", "marker", "filled"}
            }
        )
    pl.DataFrame(export_rows).write_csv(
        figure_data_dir / "fig04_contrast_summary.csv"
    )
    pl.DataFrame(
        {
            "bird_display_id": [
                f"Dev bird {index:02d}"
                for index in range(1, diversity_values.size + 1)
            ],
            "s2_nll_effect": diversity_values,
            "ordering": "prespecified_target_id",
        }
    ).write_csv(figure_data_dir / "fig04_diversity_bird_effects.csv")

    figure = plt.figure(figsize=(7.2, 5.35))
    axis_a = figure.add_axes([0.31, 0.56, 0.27, 0.29])
    axis_c = figure.add_axes([0.76, 0.56, 0.20, 0.29])
    axis_b = figure.add_axes([0.38, 0.16, 0.57, 0.25])

    figure.legend(
        handles=[
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=BLUE,
                markeredgecolor=INK,
                markersize=5,
                label="Pre-specified",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markerfacecolor=WHITE,
                markeredgecolor=GREY,
                markersize=5,
                label="Sensitivity",
            ),
            Line2D(
                [0],
                [0],
                marker="^",
                linestyle="none",
                markerfacecolor=WHITE,
                markeredgecolor=ORANGE,
                markersize=5,
                label="Exploratory",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.60, 0.985),
        ncol=3,
        frameon=False,
        columnspacing=1.4,
        handletextpad=0.4,
    )

    _forest(axis_a, mechanism_rows)
    axis_a.set_xlim(-0.30, 0.25)
    axis_a.set_xlabel("Mean bird-level ΔS2 NLL")
    axis_a.set_title(
        "Component probes",
        fontsize=8.6,
        fontweight="semibold",
    )
    _panel_label(axis_a, "A", x=-0.08)

    _forest(axis_b, quantity_rows)
    axis_b.set_xlim(-0.20, 0.58)
    axis_b.set_xlabel("Mean bird-level ΔS2 NLL")
    axis_b.set_title(
        "Quantity and composition controls",
        fontsize=8.6,
        fontweight="semibold",
    )
    _panel_label(axis_b, "B", x=-0.08)

    bird_positions = np.arange(diversity_values.size, 0, -1)
    axis_c.scatter(
        diversity_values,
        bird_positions,
        s=27,
        facecolor=WHITE,
        edgecolor=GREY,
        linewidth=1.0,
        zorder=3,
    )
    diversity_mean = float(diversity_summary["mean"])
    diversity_low, diversity_high = (
        float(value) for value in diversity_summary["bootstrap_95_ci"]
    )
    axis_c.errorbar(
        diversity_mean,
        0,
        xerr=np.asarray(
            [[diversity_mean - diversity_low], [diversity_high - diversity_mean]]
        ),
        fmt="D",
        color=GREY,
        markerfacecolor=WHITE,
        markeredgecolor=GREY,
        markeredgewidth=0.8,
        markersize=5.2,
        capsize=2.8,
        zorder=4,
    )
    axis_c.axvline(0.0, color=INK, linestyle=(0, (3, 2)), linewidth=0.8)
    axis_c.set_yticks(
        [*bird_positions, 0],
        [
            *[
                f"Dev bird {index:02d}"
                for index in range(1, diversity_values.size + 1)
            ],
            "Mean",
        ],
    )
    axis_c.set_ylim(-0.75, diversity_values.size + 0.75)
    axis_c.set_xlim(-0.30, 0.25)
    axis_c.set_xlabel("Mean bird-level ΔS2 NLL")
    axis_c.set_title(
        "Equal-size bird effects",
        fontsize=8.6,
        fontweight="semibold",
    )
    _style_axis(axis_c, xgrid=True)
    _panel_label(axis_c, "C", x=-0.08)
    figure.text(
        0.66,
        0.045,
        "Positive values favor the candidate; intervals resample birds (n = 6).",
        ha="center",
        va="bottom",
        fontsize=7.0,
        color=SECONDARY,
    )
    paths = _save_figure(figure, output_dir, "fig04_mechanism_and_sources")

    supplement = plt.figure(figsize=(7.2, 4.2))
    supplement_axis = supplement.add_axes([0.36, 0.16, 0.60, 0.70])
    _forest(
        supplement_axis,
        arm_rows,
        annotate_key="training_windows",
    )
    supplement_axis.set_xlim(-0.08, 0.68)
    supplement_axis.set_xlabel(
        "Mean bird-level ΔS2 NLL vs target-only"
    )
    supplement_axis.set_title(
        "Development-cohort source-composition arms",
        fontweight="semibold",
    )
    supplement_axis.text(
        0.985,
        0.98,
        "Source training windows",
        transform=supplement_axis.transAxes,
        ha="right",
        va="top",
        fontsize=6.8,
        color=SECONDARY,
    )
    _panel_label(supplement_axis, "A", x=-0.42)
    paths.extend(
        _save_figure(
            supplement,
            output_dir,
            "figs04_source_composition_arms",
        )
    )
    return paths


def _equal_bird_occupancy(
    frame: pl.DataFrame,
    *,
    facet: str,
) -> pl.DataFrame:
    bird_column = "individual-local-identifier"
    cohort_birds = frame[bird_column].n_unique()
    weekly_rows = frame.height
    counts = frame.group_by(
        bird_column, "spatial_coarse_id", "spatial_fine_id"
    ).len(name="cell_rows")
    totals = frame.group_by(bird_column).len(name="bird_rows")
    weighted = counts.join(totals, on=bird_column).with_columns(
        (pl.col("cell_rows") / pl.col("bird_rows")).alias("bird_occupancy")
    )
    return (
        weighted.group_by("spatial_coarse_id", "spatial_fine_id")
        .agg(
            pl.col("bird_occupancy").sum().alias("occupancy_sum"),
            pl.col(bird_column).n_unique().alias("n_birds_present"),
        )
        .with_columns(
            (pl.col("occupancy_sum") / cohort_birds).alias(
                "equal_bird_occupancy"
            ),
            pl.lit(facet).alias("facet"),
            pl.lit(cohort_birds).alias("cohort_birds"),
            pl.lit(weekly_rows).alias("weekly_rows"),
        )
        .select(
            "facet",
            "spatial_coarse_id",
            "spatial_fine_id",
            "equal_bird_occupancy",
            "n_birds_present",
            "cohort_birds",
            "weekly_rows",
        )
        .sort("spatial_coarse_id", "spatial_fine_id")
    )


def _grid_edges(config: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    coarse_bins = int(config["grid_coarse_bins_per_axis"])
    fine_bins = int(config["grid_fine_bins_per_axis"])
    total_bins = coarse_bins * fine_bins
    sin_min = math.sin(math.radians(float(config["grid_latitude_min"])))
    sin_max = math.sin(math.radians(float(config["grid_latitude_max"])))
    latitude_edges = np.degrees(
        np.arcsin(np.linspace(sin_min, sin_max, total_bins + 1))
    )
    longitude_edges = np.linspace(
        float(config["grid_longitude_min"]),
        float(config["grid_longitude_max"]),
        total_bins + 1,
    )
    return latitude_edges, longitude_edges


def _occupancy_grid(
    frame: pl.DataFrame,
    *,
    coarse_bins: int,
    fine_bins: int,
) -> np.ndarray:
    total_bins = coarse_bins * fine_bins
    grid = np.zeros((total_bins, total_bins), dtype=float)
    for row in frame.iter_rows(named=True):
        coarse = int(row["spatial_coarse_id"])
        fine = int(row["spatial_fine_id"])
        coarse_latitude, coarse_longitude = divmod(coarse, coarse_bins)
        fine_latitude, fine_longitude = divmod(fine, fine_bins)
        latitude_bin = coarse_latitude * fine_bins + fine_latitude
        longitude_bin = coarse_longitude * fine_bins + fine_longitude
        grid[latitude_bin, longitude_bin] = float(row["equal_bird_occupancy"])
    return grid


def _figure_2(
    output_dir: Path,
    figure_data_dir: Path,
    m8_audit: dict[str, Any],
    tokenizer_config: dict[str, Any],
) -> list[Path]:
    sources = pl.read_parquet(SOURCE_DATA_PATH)
    target = pl.read_parquet(TARGET_DATA_PATH)
    external = pl.read_parquet(EXTERNAL_DATA_PATH)
    primary_ids = m8_audit["split"]["nested_training_subsets"]["4"][
        "pseudonymous_bird_ids"
    ]
    facets = [
        (
            "Source · American Woodcock",
            sources.filter(pl.col("source_species_key") == "amewoo"),
        ),
        (
            "Source · Turkey Vulture",
            sources.filter(pl.col("source_species_key") == "turvul"),
        ),
        (
            "Source · Long-billed Curlew",
            sources.filter(pl.col("source_species_key") == "lobcur"),
        ),
        (
            "Target training · Bald Eagle",
            target.filter(
                pl.col("individual-local-identifier").is_in(primary_ids)
            ),
        ),
        (
            "Development · Bald Eagle",
            target.filter(pl.col("cohort_role") == "calibration"),
        ),
        ("External validation · Bald Eagle", external),
    ]
    expected_birds = [47, 36, 29, 4, 6, 53]
    occupancy_frames: list[pl.DataFrame] = []
    for (facet, frame), expected in zip(facets, expected_birds, strict=True):
        actual = frame["individual-local-identifier"].n_unique()
        if actual != expected:
            raise RuntimeError(
                f"{facet} expected {expected} birds but found {actual}"
            )
        occupancy_frames.append(_equal_bird_occupancy(frame, facet=facet))
    occupancy = pl.concat(occupancy_frames)
    occupancy.write_parquet(figure_data_dir / "fig02_spatial_occupancy.parquet")

    coarse_bins = int(tokenizer_config["grid_coarse_bins_per_axis"])
    fine_bins = int(tokenizer_config["grid_fine_bins_per_axis"])
    latitude_edges, longitude_edges = _grid_edges(tokenizer_config)
    grids = [
        _occupancy_grid(
            frame,
            coarse_bins=coarse_bins,
            fine_bins=fine_bins,
        )
        for frame in occupancy_frames
    ]
    maximum = max(float(grid.max()) for grid in grids)
    norm = mcolors.PowerNorm(gamma=0.5, vmin=0.0, vmax=maximum)
    cmap = mcolors.LinearSegmentedColormap.from_list(
        "occupancy_purple",
        ["#F2F1F4", "#D8CDE2", "#9A7EAE", "#4E2A64"],
    )
    cmap.set_under((1.0, 1.0, 1.0, 0.0))

    transformer = _laea_transformer()
    polygons = _north_america_polygons(transformer)
    longitude_mesh, latitude_mesh = np.meshgrid(
        longitude_edges, latitude_edges
    )
    x_mesh, y_mesh = transformer.transform(longitude_mesh, latitude_mesh)
    x_mesh = np.asarray(x_mesh) / 1000
    y_mesh = np.asarray(y_mesh) / 1000
    x_centers = (
        x_mesh[:-1, :-1]
        + x_mesh[1:, :-1]
        + x_mesh[:-1, 1:]
        + x_mesh[1:, 1:]
    ) / 4.0
    y_centers = (
        y_mesh[:-1, :-1]
        + y_mesh[1:, :-1]
        + y_mesh[:-1, 1:]
        + y_mesh[1:, 1:]
    ) / 4.0

    figure = plt.figure(figsize=(7.2, 6.55))
    layout = figure.add_gridspec(
        3,
        3,
        left=0.055,
        right=0.985,
        bottom=0.12,
        top=0.84,
        height_ratios=[1.28, 1.0, 1.0],
        hspace=0.38,
        wspace=0.10,
    )
    overview_axis = figure.add_subplot(layout[0, :])
    detail_axes = [
        figure.add_subplot(layout[row, column])
        for row in (1, 2)
        for column in range(3)
    ]
    continental_extent = _fit_extent_aspect(
        _projected_extent(transformer, -170, -50, 22, 72, padding=0.02),
        3.15,
    )
    _draw_north_america(overview_axis, polygons)
    overview_axis.set_xlim(continental_extent[0], continental_extent[1])
    overview_axis.set_ylim(continental_extent[2], continental_extent[3])
    overview_axis.set_title(
        "Continental overview",
        fontsize=8.8,
        fontweight="semibold",
    )
    for longitude, latitude, label in (
        (-106.0, 58.0, "Canada"),
        (-101.0, 38.5, "United States"),
        (-102.0, 23.5, "Mexico"),
    ):
        _label_map_reference(
            overview_axis,
            transformer,
            longitude,
            latitude,
            label,
            fontsize=6.7,
        )
    overview_axis.text(
        0.015,
        0.96,
        "A",
        transform=overview_axis.transAxes,
        ha="left",
        va="top",
        fontsize=10.2,
        fontweight="bold",
        bbox={
            "facecolor": "#F3F3F0",
            "edgecolor": "none",
            "pad": 1.0,
            "alpha": 0.90,
        },
    )

    overview_colors = [
        "#1F5A86",
        "#5B89AA",
        "#99B7CB",
        "#555B60",
        "#A0A5A9",
        ORANGE,
    ]
    overview_labels = [
        "Woodcock source",
        "Vulture source",
        "Curlew source",
        "Target training",
        "Development",
        "External validation",
    ]
    legend_handles: list[Line2D] = []
    for grid, color, label in zip(
        grids, overview_colors, overview_labels, strict=True
    ):
        occupied = grid > 0.0
        scaled = np.sqrt(grid[occupied] / maximum)
        overview_axis.scatter(
            x_centers[occupied],
            y_centers[occupied],
            s=3.0 + 16.0 * scaled,
            marker="s",
            color=color,
            alpha=0.48,
            edgecolors="none",
            rasterized=True,
            zorder=2,
        )
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="none",
                markerfacecolor=color,
                markeredgecolor="none",
                markersize=5,
                label=label,
            )
        )
    figure.legend(
        handles=legend_handles[:3],
        title="Source species",
        loc="upper left",
        bbox_to_anchor=(0.055, 0.985),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.4,
        fontsize=6.8,
        title_fontsize=7.0,
    )
    figure.legend(
        handles=legend_handles[3:],
        title="Bald Eagle cohorts",
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        ncol=3,
        frameon=False,
        columnspacing=1.2,
        handletextpad=0.4,
        fontsize=6.8,
        title_fontsize=7.0,
    )

    local_extents: list[tuple[float, float, float, float]] = []
    for grid in grids:
        occupied = grid > 0.0
        occupied_x = x_centers[occupied]
        occupied_y = y_centers[occupied]
        x_min, x_max = float(occupied_x.min()), float(occupied_x.max())
        y_min, y_max = float(occupied_y.min()), float(occupied_y.max())
        x_span = max(x_max - x_min, 850.0)
        y_span = max(y_max - y_min, 650.0)
        x_mid = (x_min + x_max) / 2.0
        y_mid = (y_min + y_max) / 2.0
        local_extents.append(
            _fit_extent_aspect(
                (
                    x_mid - x_span * 0.60,
                    x_mid + x_span * 0.60,
                    y_mid - y_span * 0.62,
                    y_mid + y_span * 0.62,
                ),
                1.55,
            )
        )
    target_occupied = np.logical_or.reduce([grid > 0.0 for grid in grids[3:]])
    target_x = x_centers[target_occupied]
    target_y = y_centers[target_occupied]
    target_x_min, target_x_max = float(target_x.min()), float(target_x.max())
    target_y_min, target_y_max = float(target_y.min()), float(target_y.max())
    shared_target_extent = _fit_extent_aspect(
        (
            target_x_min - 0.08 * (target_x_max - target_x_min),
            target_x_max + 0.08 * (target_x_max - target_x_min),
            target_y_min - 0.10 * (target_y_max - target_y_min),
            target_y_max + 0.10 * (target_y_max - target_y_min),
        ),
        1.55,
    )
    local_extents[3:] = [shared_target_extent] * 3

    panel_labels = "BCDEFG"
    facet_titles = [
        "American Woodcock",
        "Turkey Vulture",
        "Long-billed Curlew",
        "Target training",
        "Development",
        "External validation",
    ]
    last_mesh = None
    for panel_index, (axis, label, title, ((facet, frame), grid)) in enumerate(zip(
        detail_axes,
        panel_labels,
        facet_titles,
        zip(facets, grids, strict=True),
        strict=True,
    )):
        _draw_north_america(axis, polygons)
        last_mesh = axis.pcolormesh(
            x_mesh,
            y_mesh,
            np.ma.masked_less_equal(grid, 0.0),
            cmap=cmap,
            norm=norm,
            shading="flat",
            rasterized=True,
        )
        birds = frame["individual-local-identifier"].n_unique()
        axis.set_title(
            title,
            fontsize=8.0,
            fontweight="semibold",
            pad=12,
        )
        axis.text(
            0.50,
            1.01,
            f"{birds} birds · {frame.height:,} weekly locations",
            transform=axis.transAxes,
            ha="center",
            va="bottom",
            fontsize=6.4,
            color=SECONDARY,
        )
        local_extent = local_extents[panel_index]
        axis.set_xlim(local_extent[0], local_extent[1])
        axis.set_ylim(local_extent[2], local_extent[3])
        x_span = local_extent[1] - local_extent[0]
        scale_length = 1000.0 if x_span >= 3500 else 500.0 if x_span >= 1700 else 200.0
        _draw_scale_bar(axis, length_km=scale_length)
        axis.text(
            0.02,
            0.95,
            label,
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=9.2,
            fontweight="bold",
            color=INK,
            bbox={
                "facecolor": "#F3F3F0",
                "edgecolor": "none",
                "pad": 1.0,
                "alpha": 0.90,
            },
        )
    if last_mesh is None:
        raise RuntimeError("No spatial mesh was created")
    colorbar_axis = figure.add_axes([0.26, 0.055, 0.48, 0.018])
    colorbar = figure.colorbar(last_mesh, cax=colorbar_axis, orientation="horizontal")
    colorbar.set_label("Equal-bird mean occupancy (raw scale)")
    colorbar.outline.set_linewidth(0.6)
    figure.text(
        0.50,
        0.088,
        "Lambert azimuthal equal-area projection · colors use √x normalization; "
        "ticks report untransformed occupancy",
        ha="center",
        va="bottom",
        fontsize=6.8,
        color=SECONDARY,
    )
    return _save_figure(figure, output_dir, "fig02_cohort_spatial_coverage")


def _diagram_box(
    axis: plt.Axes,
    x: float,
    y: float,
    width: float,
    height: float,
    text: str,
    *,
    facecolor: str = WHITE,
    edgecolor: str = GREY,
    fontsize: float = 7.1,
    linewidth: float = 1.0,
    fontweight: str = "normal",
    boxstyle: str = "round,pad=0.012,rounding_size=0.018",
    linestyle: str = "solid",
) -> patches.FancyBboxPatch:
    box = patches.FancyBboxPatch(
        (x, y),
        width,
        height,
        boxstyle=boxstyle,
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=linewidth,
        linestyle=linestyle,
    )
    axis.add_patch(box)
    axis.text(
        x + width / 2,
        y + height / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        color=INK,
        fontweight=fontweight,
        linespacing=1.15,
    )
    return box


def _diagram_arrow(
    axis: plt.Axes,
    start: tuple[float, float],
    end: tuple[float, float],
    *,
    color: str = GREY,
    style: str = "-|>",
    connectionstyle: str = "arc3,rad=0",
    linewidth: float = 1.0,
) -> None:
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle=style,
            mutation_scale=9,
            color=color,
            linewidth=linewidth,
            connectionstyle=connectionstyle,
            shrinkA=2,
            shrinkB=2,
        )
    )


def _diagram_axis(axis: plt.Axes, title: str, label: str) -> None:
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_frame_on(False)
    axis.set_title(title, pad=7, loc="left", x=0.055)
    _panel_label(axis, label, x=0.0)


def _figure_1_legacy(output_dir: Path) -> list[Path]:
    figure = plt.figure(figsize=(7.2, 5.65))
    outer = figure.add_gridspec(
        2,
        2,
        left=0.055,
        right=0.985,
        bottom=0.07,
        top=0.87,
        height_ratios=[1.08, 0.92],
        width_ratios=[1.10, 0.90],
        wspace=0.18,
        hspace=0.28,
    )
    axis_a = figure.add_subplot(outer[0, :])
    axis_b = figure.add_subplot(outer[1, 0])
    axis_c = figure.add_subplot(outer[1, 1])
    figure.suptitle(
        "Selective-transfer study design",
        x=0.055,
        y=0.98,
        ha="left",
        fontsize=11.2,
        fontweight="bold",
    )
    figure.legend(
        handles=[
            patches.Patch(facecolor=BLUE_LIGHT, edgecolor=BLUE, label="Primary transfer"),
            patches.Patch(facecolor=GREY_LIGHT, edgecolor=GREY, label="Target/context"),
            patches.Patch(
                facecolor=ORANGE_LIGHT,
                edgecolor=ORANGE,
                label="Locked external validation",
            ),
        ],
        loc="upper right",
        bbox_to_anchor=(0.985, 0.975),
        ncol=3,
        frameon=False,
        handlelength=1.4,
        columnspacing=1.2,
    )

    _diagram_axis(axis_a, "Training, model lock, and external application", "A")
    _diagram_box(
        axis_a,
        0.01,
        0.63,
        0.14,
        0.19,
        "Source trajectories\n3 species · 112 birds",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        fontsize=7.0,
        fontweight="bold",
    )
    _diagram_box(
        axis_a,
        0.19,
        0.63,
        0.13,
        0.19,
        "Source\npretraining",
        facecolor=WHITE,
        edgecolor=BLUE,
        fontsize=7.2,
        boxstyle="square,pad=0.012",
    )
    _diagram_arrow(axis_a, (0.15, 0.725), (0.19, 0.725), color=BLUE)

    _diagram_box(
        axis_a,
        0.19,
        0.20,
        0.14,
        0.19,
        "Target cohort\n4 train · 6 development",
        facecolor=GREY_LIGHT,
        edgecolor=GREY,
        fontsize=7.0,
        fontweight="bold",
    )
    _diagram_box(
        axis_a,
        0.39,
        0.48,
        0.17,
        0.25,
        "Selective transfer\n+ joint fine-tuning\non 4 target birds",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        fontsize=7.1,
        fontweight="bold",
        boxstyle="square,pad=0.012",
    )
    _diagram_arrow(axis_a, (0.32, 0.725), (0.39, 0.63), color=BLUE)
    _diagram_arrow(axis_a, (0.33, 0.295), (0.39, 0.54), color=GREY)

    _diagram_box(
        axis_a,
        0.01,
        0.20,
        0.14,
        0.19,
        "BirdFlow prior\nderived from 52\neBird weekly layers",
        facecolor=WHITE,
        edgecolor=GREY,
        fontsize=6.9,
    )
    _diagram_arrow(
        axis_a,
        (0.15, 0.295),
        (0.39, 0.53),
        color=GREY,
        connectionstyle="arc3,rad=-0.13",
    )

    _diagram_box(
        axis_a,
        0.60,
        0.49,
        0.12,
        0.23,
        "Pre-specified\nmodel lock",
        facecolor=WHITE,
        edgecolor=BLUE,
        fontsize=7.1,
        fontweight="bold",
        boxstyle="square,pad=0.012",
        linestyle="dashed",
        linewidth=1.3,
    )
    _diagram_arrow(axis_a, (0.56, 0.605), (0.60, 0.605), color=BLUE)

    axis_a.plot(
        [0.76, 0.76],
        [0.11, 0.88],
        color=ORANGE,
        linewidth=1.2,
        linestyle=(0, (4, 3)),
    )
    axis_a.text(
        0.76,
        0.91,
        "LOCKED PROTOCOL BOUNDARY",
        ha="center",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color=ORANGE,
    )
    _diagram_box(
        axis_a,
        0.81,
        0.63,
        0.17,
        0.19,
        "External Argos data\n53 birds · 4,794\nweekly locations",
        facecolor=ORANGE_LIGHT,
        edgecolor=ORANGE,
        fontsize=6.9,
        fontweight="bold",
    )
    _diagram_box(
        axis_a,
        0.81,
        0.20,
        0.17,
        0.22,
        "External evaluation\n4,471 valid\nprediction instances",
        facecolor=ORANGE_LIGHT,
        edgecolor=ORANGE,
        fontsize=6.9,
        boxstyle="square,pad=0.012",
    )
    _diagram_arrow(axis_a, (0.895, 0.63), (0.895, 0.42), color=ORANGE)
    _diagram_arrow(
        axis_a,
        (0.72, 0.59),
        (0.81, 0.35),
        color=ORANGE,
        linewidth=1.2,
        style="-|>",
    )
    axis_a.text(
        0.755,
        0.48,
        "Apply frozen,\npre-specified model",
        ha="center",
        va="center",
        fontsize=6.5,
        color=ORANGE,
        bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 0.5},
    )

    _diagram_axis(axis_b, "Predictor assembly before fine-tuning", "B")
    _diagram_box(
        axis_b,
        0.02,
        0.64,
        0.31,
        0.24,
        "Source-pretrained\nS2 + Transformer",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        fontsize=6.8,
        fontweight="bold",
    )
    _diagram_box(
        axis_b,
        0.02,
        0.22,
        0.31,
        0.24,
        "Target-initialized\nS1 + BirdFlow",
        facecolor=GREY_LIGHT,
        edgecolor=GREY,
        fontsize=6.8,
        fontweight="bold",
    )
    _diagram_box(
        axis_b,
        0.41,
        0.43,
        0.30,
        0.24,
        "Hierarchical\ncoarse-to-fine predictor",
        facecolor=WHITE,
        edgecolor=BLUE,
        fontsize=7.0,
        linewidth=1.2,
        boxstyle="square,pad=0.012",
    )
    _diagram_box(
        axis_b,
        0.75,
        0.43,
        0.23,
        0.24,
        "Joint fine-tuning",
        facecolor=WHITE,
        edgecolor=INK,
        fontsize=6.5,
        fontweight="bold",
        boxstyle="square,pad=0.012",
    )
    _diagram_arrow(axis_b, (0.33, 0.76), (0.41, 0.58), color=BLUE)
    _diagram_arrow(axis_b, (0.33, 0.34), (0.41, 0.51), color=GREY)
    _diagram_arrow(axis_b, (0.71, 0.55), (0.75, 0.55), color=BLUE)

    _diagram_axis(axis_c, "Evidence hierarchy", "C")
    steps = [
        (0.68, "Mechanism validation", GREY_LIGHT, GREY),
        (0.50, "Source-composition sensitivity", GREY_LIGHT, GREY),
        (0.32, "Pre-specified model selection", BLUE_LIGHT, BLUE),
        (0.14, "Locked external validation", ORANGE_LIGHT, ORANGE),
    ]
    for y, text, face, edge in steps:
        _diagram_box(
            axis_c,
            0.08,
            y,
            0.84,
            0.13,
            text,
            facecolor=face,
            edgecolor=edge,
            fontsize=7.3,
            fontweight="bold" if "selection" in text else "normal",
            boxstyle="square,pad=0.010",
        )
    for index in range(len(steps) - 1):
        _diagram_arrow(
            axis_c,
            (0.50, steps[index][0]),
            (0.50, steps[index + 1][0] + 0.13),
            color=ORANGE if index == 2 else BLUE if index == 1 else GREY,
        )
    axis_c.text(
        0.50,
        0.04,
        "Bird-level seed averaging, bootstrap intervals, and sign tests",
        ha="center",
        va="bottom",
        fontsize=6.7,
        color=SECONDARY,
    )
    return _save_figure(figure, output_dir, "fig01_study_workflow")


def _figure_1(output_dir: Path) -> list[Path]:
    """Render the paper workflow with an explicit development/evaluation firewall."""
    figure = plt.figure(figsize=(7.2, 4.75))
    grid = figure.add_gridspec(
        2,
        2,
        left=0.055,
        right=0.985,
        bottom=0.07,
        top=0.87,
        height_ratios=[1.20, 0.80],
        width_ratios=[1.12, 0.88],
        wspace=0.20,
        hspace=0.28,
    )
    axis_a = figure.add_subplot(grid[0, :])
    axis_b = figure.add_subplot(grid[1, 0])
    axis_c = figure.add_subplot(grid[1, 1])
    figure.legend(
        handles=[
            patches.Patch(
                facecolor=BLUE_LIGHT,
                edgecolor=BLUE,
                label="Source / transferred stage",
            ),
            patches.Patch(
                facecolor=GREY_LIGHT,
                edgecolor=GREY,
                label="Target development",
            ),
            patches.Patch(
                facecolor=ORANGE_LIGHT,
                edgecolor=ORANGE,
                label="Locked external evaluation",
            ),
            Line2D(
                [0],
                [0],
                color=ORANGE,
                linestyle=(0, (4, 3)),
                label="Protocol lock",
            ),
        ],
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=4,
        frameon=False,
        handlelength=1.5,
        columnspacing=1.2,
        handletextpad=0.4,
        fontsize=6.8,
    )

    _diagram_axis(
        axis_a,
        "Training, model lock, and one-time external application",
        "A",
    )
    axis_a.set_title(
        "Training, model lock, and one-time external application",
        fontsize=8.4,
        fontweight="semibold",
        pad=6,
        loc="left",
        x=0.055,
    )
    axis_a.add_patch(
        patches.Rectangle(
            (0.0, 0.06),
            0.76,
            0.86,
            facecolor="#F6F8FA",
            edgecolor="none",
            zorder=-2,
        )
    )
    axis_a.add_patch(
        patches.Rectangle(
            (0.77, 0.06),
            0.23,
            0.86,
            facecolor="#FFF7F2",
            edgecolor="none",
            zorder=-2,
        )
    )
    axis_a.text(
        0.02,
        0.87,
        "Model development — external cohort inaccessible",
        ha="left",
        va="center",
        fontsize=7.0,
        fontweight="semibold",
        color=SECONDARY,
    )
    axis_a.text(
        0.885,
        0.87,
        "Locked external evaluation\nno adaptation or reselection",
        ha="center",
        va="center",
        fontsize=6.6,
        fontweight="semibold",
        color=ORANGE,
        linespacing=1.15,
    )

    _diagram_box(
        axis_a,
        0.02,
        0.56,
        0.13,
        0.18,
        "Source trajectories\n3 species · 112 birds",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        fontsize=6.7,
    )
    _diagram_box(
        axis_a,
        0.19,
        0.56,
        0.13,
        0.18,
        "Source\npretraining",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        fontsize=6.8,
        boxstyle="square,pad=0.012",
    )
    _diagram_arrow(axis_a, (0.15, 0.65), (0.19, 0.65), color=BLUE)

    _diagram_box(
        axis_a,
        0.02,
        0.18,
        0.14,
        0.18,
        "BirdFlow prior\n52 weekly layers",
        facecolor=GREY_LIGHT,
        edgecolor=GREY,
        fontsize=6.7,
    )
    _diagram_box(
        axis_a,
        0.19,
        0.18,
        0.13,
        0.18,
        "Target training\n4 birds",
        facecolor=GREY_LIGHT,
        edgecolor=GREY,
        fontsize=6.8,
    )
    _diagram_box(
        axis_a,
        0.39,
        0.42,
        0.16,
        0.23,
        "Selective transfer\n+ joint fine-tuning",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        fontsize=6.8,
        fontweight="semibold",
        boxstyle="square,pad=0.012",
    )
    _diagram_arrow(axis_a, (0.32, 0.65), (0.39, 0.57), color=BLUE)
    axis_a.text(
        0.355,
        0.69,
        "initialize S2 encoder",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=BLUE,
    )
    _diagram_arrow(
        axis_a,
        (0.16, 0.27),
        (0.39, 0.48),
        color=GREY,
        connectionstyle="arc3,rad=-0.10",
    )
    axis_a.text(
        0.285,
        0.42,
        "initialize S1 prior",
        ha="center",
        va="center",
        fontsize=6.0,
        color=GREY,
        bbox={"facecolor": "#F6F8FA", "edgecolor": "none", "pad": 0.3},
    )
    _diagram_arrow(axis_a, (0.32, 0.27), (0.39, 0.47), color=GREY)
    axis_a.text(
        0.365,
        0.33,
        "fine-tune on 4 target birds",
        ha="center",
        va="center",
        fontsize=6.0,
        color=GREY,
        bbox={"facecolor": "#F6F8FA", "edgecolor": "none", "pad": 0.3},
    )

    _diagram_box(
        axis_a,
        0.59,
        0.42,
        0.12,
        0.23,
        "Model selection\n6 development birds",
        facecolor=GREY_LIGHT,
        edgecolor=GREY,
        fontsize=6.5,
        boxstyle="square,pad=0.012",
    )
    _diagram_arrow(axis_a, (0.55, 0.535), (0.59, 0.535), color=BLUE)
    axis_a.text(
        0.57,
        0.68,
        "select once on 6 development birds",
        ha="center",
        va="bottom",
        fontsize=6.0,
        color=SECONDARY,
    )
    _diagram_box(
        axis_a,
        0.715,
        0.44,
        0.055,
        0.19,
        "Model\nlock",
        facecolor=WHITE,
        edgecolor=ORANGE,
        fontsize=5.2,
        fontweight="bold",
        boxstyle="square,pad=0.008",
        linestyle="dashed",
        linewidth=1.1,
    )
    _diagram_arrow(axis_a, (0.71, 0.535), (0.715, 0.535), color=BLUE)
    axis_a.plot(
        [0.77, 0.77],
        [0.08, 0.92],
        color=ORANGE,
        linewidth=1.2,
        linestyle=(0, (4, 3)),
    )

    _diagram_box(
        axis_a,
        0.81,
        0.57,
        0.16,
        0.17,
        "External Argos cohort\n53 birds · 4,794\nweekly locations",
        facecolor=ORANGE_LIGHT,
        edgecolor=ORANGE,
        fontsize=6.5,
    )
    _diagram_box(
        axis_a,
        0.81,
        0.18,
        0.16,
        0.20,
        "External evaluation\n4,471 valid transitions",
        facecolor=ORANGE_LIGHT,
        edgecolor=ORANGE,
        fontsize=6.5,
        boxstyle="square,pad=0.012",
    )
    _diagram_arrow(axis_a, (0.89, 0.57), (0.89, 0.38), color=ORANGE)
    _diagram_arrow(axis_a, (0.765, 0.535), (0.81, 0.30), color=ORANGE)
    axis_a.text(
        0.79,
        0.43,
        "Frozen model\napplied once",
        ha="center",
        va="center",
        fontsize=6.0,
        color=ORANGE,
        bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 0.4},
    )

    _diagram_axis(
        axis_b,
        "Predictor initialization and joint fine-tuning",
        "B",
    )
    axis_b.set_title(
        "Predictor initialization and joint fine-tuning",
        fontsize=8.4,
        fontweight="semibold",
        pad=6,
        loc="left",
        x=0.055,
    )
    _diagram_box(
        axis_b,
        0.02,
        0.58,
        0.28,
        0.24,
        "Transferred\nS2 + Transformer",
        facecolor=BLUE_LIGHT,
        edgecolor=BLUE,
        fontsize=6.8,
    )
    _diagram_box(
        axis_b,
        0.02,
        0.18,
        0.28,
        0.24,
        "Target-retained\nS1 + BirdFlow",
        facecolor=GREY_LIGHT,
        edgecolor=GREY,
        fontsize=6.8,
    )
    _diagram_box(
        axis_b,
        0.39,
        0.38,
        0.30,
        0.26,
        "Hierarchical\ncoarse-to-fine predictor",
        facecolor=WHITE,
        edgecolor=BLUE,
        fontsize=6.8,
        boxstyle="square,pad=0.012",
    )
    _diagram_box(
        axis_b,
        0.77,
        0.38,
        0.21,
        0.26,
        "Joint fine-tuning\n4 target birds",
        facecolor=WHITE,
        edgecolor=INK,
        fontsize=6.5,
        boxstyle="square,pad=0.012",
    )
    _diagram_arrow(axis_b, (0.30, 0.70), (0.39, 0.55), color=BLUE)
    _diagram_arrow(axis_b, (0.30, 0.30), (0.39, 0.47), color=GREY)
    _diagram_arrow(axis_b, (0.69, 0.51), (0.77, 0.51), color=BLUE)

    _diagram_axis(axis_c, "Analysis and validation sequence", "C")
    axis_c.set_title(
        "Analysis and validation sequence",
        fontsize=8.4,
        fontweight="semibold",
        pad=6,
        loc="left",
        x=0.055,
    )
    steps = [
        (0.72, "Development component probes", GREY_LIGHT, GREY),
        (0.51, "Development source sensitivity", GREY_LIGHT, GREY),
        (0.30, "Select and lock model once", BLUE_LIGHT, BLUE),
        (0.09, "Locked external evaluation", ORANGE_LIGHT, ORANGE),
    ]
    for y, text, face, edge in steps:
        _diagram_box(
            axis_c,
            0.08,
            y,
            0.84,
            0.14,
            text,
            facecolor=face,
            edgecolor=edge,
            fontsize=6.9,
            boxstyle="square,pad=0.010",
        )
    for index in range(len(steps) - 1):
        _diagram_arrow(
            axis_c,
            (0.50, steps[index][0]),
            (0.50, steps[index + 1][0] + 0.14),
            color=GREY if index < 2 else ORANGE,
        )
    return _save_figure(figure, output_dir, "fig01_study_workflow")


def _write_manifest(
    output_dir: Path,
    figure_data_dir: Path,
    inputs: list[Path],
    outputs: list[Path],
) -> Path:
    manifest = {
        "schema_version": 1,
        "script": str(Path(__file__).resolve().relative_to(PROJECT_ROOT)),
        "figure_spec": "paper/ecological_informatics/FIGURE_SPEC.md",
        "statistical_unit": "bird",
        "effect_direction": "positive values favor transfer",
        "ece_transformation": (
            "M10b candidate-minus-comparator ECE was negated for favorable-positive "
            "display"
        ),
        "inputs": [
            {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in inputs
        ],
        "figure_data": [
            {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in sorted(figure_data_dir.iterdir())
            if path.is_file()
        ],
        "outputs": [
            {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
            for path in outputs
        ],
    }
    path = output_dir / "figure_manifest.json"
    path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "paper/ecological_informatics/figures",
    )
    parser.add_argument(
        "--figure-data-dir",
        type=Path,
        default=PROJECT_ROOT / "paper/ecological_informatics/figure_data",
    )
    args = parser.parse_args()
    output_dir = args.output_dir.resolve()
    figure_data_dir = args.figure_data_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_data_dir.mkdir(parents=True, exist_ok=True)

    _configure()
    m9c = _load_json(M9C_PATH)
    m9d = _load_json(M9D_PATH)
    m10 = _load_json(M10_PATH)
    m8_audit = _load_json(M8_AUDIT_PATH)
    m9d_audit = _load_json(M9D_AUDIT_PATH)
    tokenizer_config = _load_json(TOKENIZER_CONFIG_PATH)

    outputs: list[Path] = []
    outputs.extend(_figure_3(output_dir, figure_data_dir, m9c, m9d, m10))
    outputs.extend(
        _figure_4(output_dir, figure_data_dir, m9c, m9d, m9d_audit)
    )
    outputs.extend(
        _figure_2(output_dir, figure_data_dir, m8_audit, tokenizer_config)
    )
    outputs.extend(_figure_1(output_dir))

    inputs = [
        M9C_PATH,
        M9D_PATH,
        M10_PATH,
        M8_AUDIT_PATH,
        M9D_AUDIT_PATH,
        TOKENIZER_CONFIG_PATH,
        SOURCE_DATA_PATH,
        TARGET_DATA_PATH,
        EXTERNAL_DATA_PATH,
        NATURAL_EARTH_PATH,
    ]
    manifest = _write_manifest(
        output_dir, figure_data_dir, inputs, outputs
    )
    print(f"Generated {len(outputs)} figure files in {output_dir}")
    print(f"Wrote provenance manifest: {manifest}")


if __name__ == "__main__":
    main()
