"""Telemetry feature encoding and dataset helpers for Qwen finetuning."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Iterator, List, Sequence

import polars as pl
import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

try:  # pragma: no cover - import path depends on h3 version
    from h3 import latlng_to_cell
except ImportError:  # pragma: no cover
    from h3.api.basic_int import latlng_to_cell  # type: ignore

EARTH_RADIUS_KM = 6371.0
MINUTES_PER_YEAR = 525600
MINUTES_PER_DAY = 1440

DEFAULT_SYSTEM_PROMPT = (
    "You are an expert migration analyst that reasons over hybrid geo tokens."
)
DEFAULT_USER_PROMPT = "请输出以下遥测窗口的标准化token表示。"


@dataclass
class HybridEncodingConfig:
    """Configuration for hybrid spatial-temporal feature construction."""

    h3_resolution: int = 6
    short_displacement_steps: int = 1
    medium_displacement_steps: int = 3
    delta_reference_hours: float = 2.0
    delta_hours_cap: float = 12.0
    eps: float = 1e-6


@dataclass
class SequenceWindowConfig:
    """Configuration for slicing telemetry tracks into language-model windows."""

    window_size: int = 64
    stride: int = 32
    min_window_size: int = 8


@dataclass
class SequenceWindow:
    """A single formatted telemetry chunk along with metadata."""

    text: str
    bird_id: str
    start: datetime
    end: datetime


class TelemetryFeatureEngineer:
    """Feature engineering pipeline to mirror the notebook preprocessing logic."""

    def __init__(self, config: HybridEncodingConfig | None = None) -> None:
        self.config = config or HybridEncodingConfig()

    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Return a dataframe enriched with hybrid geo features."""
        if df.is_empty():
            return df

        required = {"individual-local-identifier", "location-lat", "location-long", "datetime"}
        missing = required.difference(df.columns)
        if missing:
            missing_cols = ", ".join(sorted(missing))
            raise ValueError(f"Dataframe is missing required columns: {missing_cols}")

        sorted_df = df.sort(["individual-local-identifier", "datetime"])

        lat_rad = math.pi / 180 * pl.col("location-lat")
        lon_rad = math.pi / 180 * pl.col("location-long")
        lat_prev_short = lat_rad.shift(self.config.short_displacement_steps).over(
            "individual-local-identifier"
        )
        lon_prev_short = lon_rad.shift(self.config.short_displacement_steps).over(
            "individual-local-identifier"
        )
        lat_prev_medium = lat_rad.shift(self.config.medium_displacement_steps).over(
            "individual-local-identifier"
        )
        lon_prev_medium = lon_rad.shift(self.config.medium_displacement_steps).over(
            "individual-local-identifier"
        )

        timestamp_ms = pl.col("datetime").dt.epoch("ms")
        delta_hours = (
            (timestamp_ms - timestamp_ms.shift(1).over("individual-local-identifier"))
            / 1000
            / 3600
        )

        minute_of_day = (
            pl.col("datetime").dt.hour() * 60
            + pl.col("datetime").dt.minute()
            + pl.col("datetime").dt.second() / 60
        )
        minute_of_year = (
            (pl.col("datetime").dt.ordinal_day() - 1) * MINUTES_PER_DAY + minute_of_day
        )

        engineered = sorted_df.with_columns(
            [
                self._h3_expr().alias("h3_index"),
                delta_hours.alias("delta_hours"),
                self._haversine(lat_rad, lon_rad, lat_prev_short, lon_prev_short).alias("d1_km"),
                self._haversine(lat_rad, lon_rad, lat_prev_medium, lon_prev_medium).alias("d3_km"),
                minute_of_day.alias("minute_of_day"),
                minute_of_year.alias("minute_of_year"),
                (2 * math.pi * minute_of_year / MINUTES_PER_YEAR).sin().alias("year_sin"),
                (2 * math.pi * minute_of_year / MINUTES_PER_YEAR).cos().alias("year_cos"),
                (2 * math.pi * minute_of_day / MINUTES_PER_DAY).sin().alias("day_sin"),
                (2 * math.pi * minute_of_day / MINUTES_PER_DAY).cos().alias("day_cos"),
            ]
        )

        engineered = self._add_normalized_columns(engineered)
        return engineered

    def _h3_expr(self) -> pl.Expr:
        resolution = self.config.h3_resolution

        def _encode(point: dict) -> str | None:
            lat = point.get("location-lat")
            lon = point.get("location-long")
            if lat is None or lon is None:
                return None
            return latlng_to_cell(lat, lon, resolution)

        return pl.struct(["location-lat", "location-long"]).map_elements(_encode)

    @staticmethod
    def _haversine(
        lat_rad: pl.Expr,
        lon_rad: pl.Expr,
        prev_lat_rad: pl.Expr,
        prev_lon_rad: pl.Expr,
    ) -> pl.Expr:
        dlat = lat_rad - prev_lat_rad
        dlon = lon_rad - prev_lon_rad
        a = (dlat / 2).sin() ** 2 + prev_lat_rad.cos() * lat_rad.cos() * (dlon / 2).sin() ** 2
        a = a.clip(lower_bound=0.0, upper_bound=1.0)
        return 2 * EARTH_RADIUS_KM * a.sqrt().arcsin()

    def _add_normalized_columns(self, df: pl.DataFrame) -> pl.DataFrame:
        stats = {}
        for column in ["location-lat", "location-long", "d1_km", "d3_km", "delta_hours"]:
            if column in df.columns:
                series = df[column]
                mean = float(series.mean() or 0.0)
                std = float(series.std() or 0.0)
                stats[column] = (mean, std if std > self.config.eps else 1.0)

        lat_stats = stats.get("location-lat", (0.0, 1.0))
        lon_stats = stats.get("location-long", (0.0, 1.0))
        d1_stats = stats.get("d1_km", (0.0, 1.0))
        d3_stats = stats.get("d3_km", (0.0, 1.0))

        df = df.with_columns(
            [
                ((pl.col("location-lat") - lat_stats[0]) / lat_stats[1]).fill_null(0.0).alias("lat_norm"),
                ((pl.col("location-long") - lon_stats[0]) / lon_stats[1]).fill_null(0.0).alias("lon_norm"),
                ((pl.col("d1_km") - d1_stats[0]) / d1_stats[1]).fill_null(0.0).alias("d1_norm"),
                ((pl.col("d3_km") - d3_stats[0]) / d3_stats[1]).fill_null(0.0).alias("d3_norm"),
            ]
        )

        delta_norm = (pl.col("delta_hours") / self.config.delta_reference_hours).fill_null(0.0)
        delta_norm = delta_norm.clip(lower_bound=0.0, upper_bound=self.config.delta_hours_cap)
        df = df.with_columns(delta_norm.alias("delta_hours_clamped"))
        return df


def _format_record(row: dict) -> str:
    tokens = []
    h3_value = row.get("h3_index")
    if h3_value:
        tokens.append(f"<H3:{h3_value}>")

    tokens.append(
        f"<GEO lat={row.get('lat_norm', 0.0):+.4f} lon={row.get('lon_norm', 0.0):+.4f}>"
    )
    tokens.append(
        f"<DIST short={row.get('d1_norm', 0.0):+.3f} medium={row.get('d3_norm', 0.0):+.3f}>"
    )
    tokens.append(
        "<TIME "
        f"year_sin={row.get('year_sin', 0.0):+.3f} "
        f"year_cos={row.get('year_cos', 0.0):+.3f} "
        f"day_sin={row.get('day_sin', 0.0):+.3f} "
        f"day_cos={row.get('day_cos', 0.0):+.3f} "
        f"dt={row.get('delta_hours_clamped', 0.0):+.3f}>"
    )
    return " ".join(tokens)


def _build_sequence_windows(
    feature_df: pl.DataFrame,
    config: SequenceWindowConfig,
) -> List[SequenceWindow]:
    windows: List[SequenceWindow] = []
    if feature_df.is_empty():
        return windows

    sorted_df = feature_df.sort(["individual-local-identifier", "datetime"])
    groups = sorted_df.partition_by("individual-local-identifier", maintain_order=True)

    for group in groups:
        rows = group.to_dicts()
        if len(rows) < config.min_window_size:
            continue

        idx = 0
        while idx < len(rows):
            window = rows[idx : idx + config.window_size]
            if len(window) < config.min_window_size:
                break

            bird_id = window[0]["individual-local-identifier"]
            start = window[0]["datetime"]
            end = window[-1]["datetime"]
            text = " ".join(_format_record(row) for row in window)
            windows.append(SequenceWindow(text=text, bird_id=bird_id, start=start, end=end))
            idx += max(1, config.stride)

    return windows


class MigrationSequenceDataset(Dataset):
    """Torch dataset converting telemetry features into LM-friendly text windows."""

    def __init__(
        self,
        feature_df: pl.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        *,
        sequence_length: int = 512,
        window_config: SequenceWindowConfig | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.window_config = window_config or SequenceWindowConfig()
        self._windows = _build_sequence_windows(feature_df, self.window_config)

    def __len__(self) -> int:  # type: ignore[override]
        return len(self._windows)

    def __getitem__(self, index: int):  # type: ignore[override]
        window = self._windows[index]
        encoded = self.tokenizer(
            window.text,
            max_length=self.sequence_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        batch = {key: tensor.squeeze(0) for key, tensor in encoded.items()}
        if "labels" not in batch:
            batch["labels"] = batch["input_ids"].clone()
        return batch

    def window_metadata(self, index: int) -> SequenceWindow:
        return self._windows[index]

    def iter_windows(self) -> Iterator[SequenceWindow]:
        return iter(self._windows)


def export_llamafactory_dataset(
    dataset: MigrationSequenceDataset,
    *,
    dataset_dir: str | Path,
    dataset_name: str = "migration_pt",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    user_prompt: str = DEFAULT_USER_PROMPT,
) -> tuple[Path, Path]:
    """Write ShareGPT-style data + dataset_info.json for LLaMAFactory."""

    output_dir = Path(dataset_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = output_dir / f"{dataset_name}.json"
    records = []
    for window in dataset.iter_windows():
        records.append(
            {
                "conversations": [
                    {"from": "system", "value": system_prompt},
                    {"from": "human", "value": user_prompt},
                    {"from": "gpt", "value": window.text},
                ]
            }
        )

    data_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    dataset_info_path = output_dir / "dataset_info.json"
    dataset_info = {}
    if dataset_info_path.exists():
        dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))

    dataset_info[dataset_name] = {
        "file_name": data_path.name,
        "formatting": "sharegpt",
        "columns": {"messages": "conversations"},
    }

    dataset_info_path.write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return data_path, dataset_info_path


__all__ = [
    "HybridEncodingConfig",
    "SequenceWindowConfig",
    "TelemetryFeatureEngineer",
    "MigrationSequenceDataset",
    "export_llamafactory_dataset",
]
