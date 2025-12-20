"""Telemetry feature encoding and dataset helpers for migration language modeling.

The intended training objective is causal language modeling (distribution learning)
over telemetry-derived token sequences, evaluated via perplexity at inference time.
This module therefore avoids chat-style (system/user) formatting by default.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Literal

import polars as pl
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
    """A single telemetry token window along with metadata."""

    tokens: list[str]
    bird_id: str
    start: datetime
    end: datetime

    @property
    def text(self) -> str:
        return " ".join(self.tokens)


@dataclass(frozen=True)
class TelemetryTokenizationConfig:
    """Configuration for converting engineered telemetry rows into token sequences.

    Defaults are intentionally minimal (H3-only) for distribution learning and
    perplexity-based evaluation.
    """

    include_h3: bool = True
    include_geo: bool = False
    include_distance: bool = False
    include_time: bool = True
    geo_precision: int = 4
    distance_precision: int = 3
    time_precision: int = 3
    drop_rows_without_h3: bool = True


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


def _safe_float(value: object, default: float = 0.0) -> float:
    try:
        as_float = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default
    return as_float if math.isfinite(as_float) else default


def _float_to_char_tokens(value: object, *, precision: int) -> list[str]:
    rendered = f"{_safe_float(value):+.{precision}f}"
    return list(rendered)


def encode_row_tokens(row: dict, config: TelemetryTokenizationConfig) -> list[str]:
    """Encode one engineered row dict into a list of token strings."""

    tokens: list[str] = []

    h3_value = row.get("h3_index")
    if config.include_h3:
        if h3_value:
            tokens.append(f"<H3:{h3_value}>")
        elif config.drop_rows_without_h3:
            return []

    if config.include_geo:
        tokens.extend(
            [
                "<GEO",
                "lat=",
                *_float_to_char_tokens(row.get("lat_norm"), precision=config.geo_precision),
                "lon=",
                *_float_to_char_tokens(row.get("lon_norm"), precision=config.geo_precision),
                ">",
            ]
        )

    if config.include_distance:
        tokens.extend(
            [
                "<DIST",
                "short=",
                *_float_to_char_tokens(row.get("d1_norm"), precision=config.distance_precision),
                "medium=",
                *_float_to_char_tokens(row.get("d3_norm"), precision=config.distance_precision),
                ">",
            ]
        )

    if config.include_time:
        tokens.extend(
            [
                "<TIME",
                "year_sin=",
                *_float_to_char_tokens(row.get("year_sin"), precision=config.time_precision),
                "year_cos=",
                *_float_to_char_tokens(row.get("year_cos"), precision=config.time_precision),
                "day_sin=",
                *_float_to_char_tokens(row.get("day_sin"), precision=config.time_precision),
                "day_cos=",
                *_float_to_char_tokens(row.get("day_cos"), precision=config.time_precision),
                "dt=",
                *_float_to_char_tokens(row.get("delta_hours_clamped"), precision=config.time_precision),
                ">",
            ]
        )

    return tokens


def _build_sequence_windows(
    feature_df: pl.DataFrame,
    config: SequenceWindowConfig,
    token_config: TelemetryTokenizationConfig,
) -> list[SequenceWindow]:
    windows: list[SequenceWindow] = []
    if feature_df.is_empty():
        return windows

    sorted_df = feature_df.sort(["individual-local-identifier", "datetime"])
    groups = sorted_df.partition_by("individual-local-identifier", maintain_order=True)

    for group in groups:
        rows = group.to_dicts()

        encoded_rows: list[tuple[list[str], datetime]] = []
        for row in rows:
            tokens = encode_row_tokens(row, token_config)
            if not tokens:
                continue
            encoded_rows.append((tokens, row["datetime"]))

        if len(encoded_rows) < config.min_window_size:
            continue

        idx = 0
        while idx < len(encoded_rows):
            window = encoded_rows[idx : idx + config.window_size]
            if len(window) < config.min_window_size:
                break

            bird_id = str(rows[0]["individual-local-identifier"])
            start = window[0][1]
            end = window[-1][1]
            tokens: list[str] = []
            for record_tokens, _dt in window:
                tokens.extend(record_tokens)

            windows.append(SequenceWindow(tokens=tokens, bird_id=bird_id, start=start, end=end))
            idx += max(1, config.stride)

    return windows


class MigrationSequenceDataset(Dataset):
    """Torch dataset converting telemetry features into LM-friendly token windows."""

    def __init__(
        self,
        feature_df: pl.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        *,
        sequence_length: int = 512,
        window_config: SequenceWindowConfig | None = None,
        tokenization_config: TelemetryTokenizationConfig | None = None,
        add_bos_eos: bool = False,
    ) -> None:
        self.tokenizer = tokenizer
        self.sequence_length = sequence_length
        self.window_config = window_config or SequenceWindowConfig()
        self.tokenization_config = tokenization_config or TelemetryTokenizationConfig()
        self.add_bos_eos = add_bos_eos

        if self.tokenizer.pad_token_id is None:
            raise ValueError(
                "Tokenizer must define pad_token_id (set tokenizer.pad_token) for padding."
            )

        self._windows = _build_sequence_windows(
            feature_df, self.window_config, self.tokenization_config
        )

    def __len__(self) -> int:  # type: ignore[override]
        return len(self._windows)

    def __getitem__(self, index: int):  # type: ignore[override]
        window = self._windows[index]
        tokens = window.tokens
        if self.add_bos_eos and self.tokenizer.bos_token is not None:
            tokens = [self.tokenizer.bos_token, *tokens]
        if self.add_bos_eos and self.tokenizer.eos_token is not None:
            tokens = [*tokens, self.tokenizer.eos_token]

        encoded = self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=self.sequence_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        batch = {key: tensor.squeeze(0) for key, tensor in encoded.items()}

        labels = batch.get("labels")
        if labels is None:
            labels = batch["input_ids"].clone()
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            labels = labels.masked_fill(batch["input_ids"] == pad_id, -100)
        batch["labels"] = labels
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
    formatting: Literal["pretrain", "sharegpt"] = "pretrain",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    user_prompt: str = DEFAULT_USER_PROMPT,
) -> tuple[Path, Path]:
    """Write a LLaMAFactory dataset file + dataset_info.json.

    - ``formatting="pretrain"``: produces ``[{\"text\": \"...\"}, ...]``.
    - ``formatting="sharegpt"``: produces ShareGPT-style conversations (legacy).
    """

    output_dir = Path(dataset_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data_path = output_dir / f"{dataset_name}.json"
    records = []
    for window in dataset.iter_windows():
        if formatting == "sharegpt":
            records.append(
                {
                    "conversations": [
                        {"from": "system", "value": system_prompt},
                        {"from": "human", "value": user_prompt},
                        {"from": "gpt", "value": window.text},
                    ]
                }
            )
        else:
            records.append({"text": window.text})

    data_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    dataset_info_path = output_dir / "dataset_info.json"
    dataset_info = {}
    if dataset_info_path.exists():
        dataset_info = json.loads(dataset_info_path.read_text(encoding="utf-8"))

    dataset_info[dataset_name] = {
        "file_name": data_path.name,
        "formatting": formatting,
        "columns": (
            {"messages": "conversations"} if formatting == "sharegpt" else {"text": "text"}
        ),
    }

    dataset_info_path.write_text(
        json.dumps(dataset_info, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return data_path, dataset_info_path


__all__ = [
    "HybridEncodingConfig",
    "SequenceWindowConfig",
    "TelemetryTokenizationConfig",
    "encode_row_tokens",
    "TelemetryFeatureEngineer",
    "MigrationSequenceDataset",
    "export_llamafactory_dataset",
]
