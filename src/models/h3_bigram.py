"""Baseline H3 bigram model for per-individual perplexity.

This is a lightweight alternative to LLM-based perplexity: it bins lat/lon into
H3 cells, trains a Laplace-smoothed bigram transition model per individual, and
computes perplexity on a holdout tail of each track.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import polars as pl

try:  # pragma: no cover - import path depends on h3 version
    from h3 import latlng_to_cell
except ImportError:  # pragma: no cover
    from h3.api.basic_int import latlng_to_cell  # type: ignore


@dataclass(frozen=True)
class H3BigramConfig:
    h3_resolution: int = 6
    test_ratio: float = 0.2
    min_sequence_len: int = 10
    laplace_alpha: float = 1.0


def add_h3_index(
    df: pl.DataFrame,
    *,
    resolution: int = 6,
    lat_col: str = "location-lat",
    lon_col: str = "location-long",
    out_col: str = "h3_index",
) -> pl.DataFrame:
    """Return ``df`` with an added H3 cell column."""
    if df.is_empty():
        return df
    missing = {lat_col, lon_col}.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for H3 encoding: {sorted(missing)}")

    def _encode(point: dict) -> str | None:
        lat = point.get(lat_col)
        lon = point.get(lon_col)
        if lat is None or lon is None:
            return None
        return latlng_to_cell(lat, lon, resolution)

    return df.with_columns(
        pl.struct([lat_col, lon_col]).map_elements(_encode).alias(out_col)
    )


def compute_h3_bigram_perplexity_by_bird(
    df: pl.DataFrame,
    *,
    config: H3BigramConfig | None = None,
    id_col: str = "individual-local-identifier",
    time_col: str = "datetime",
    token_col: str = "h3_index",
) -> pl.DataFrame:
    """Compute a Laplace-smoothed H3 bigram perplexity per individual."""
    config = config or H3BigramConfig()

    if df.is_empty():
        return pl.DataFrame(
            schema={
                "bird_id": pl.Utf8,
                "train_steps": pl.Int64,
                "test_steps": pl.Int64,
                "vocab_size": pl.Int64,
                "avg_nll": pl.Float64,
                "perplexity": pl.Float64,
            }
        )

    required = {id_col, time_col, "location-lat", "location-long"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Dataframe is missing required columns: {', '.join(sorted(missing))}")

    if token_col not in df.columns:
        df = add_h3_index(
            df,
            resolution=config.h3_resolution,
            lat_col="location-lat",
            lon_col="location-long",
            out_col=token_col,
        )

    sorted_df = df.sort([id_col, time_col])
    grouped = sorted_df.group_by(id_col).agg(
        pl.col(token_col).drop_nulls().alias("tokens")
    )

    rows: List[dict] = []
    for bird_id, tokens in grouped.iter_rows():
        seq: List[str] = list(tokens or [])
        if len(seq) < config.min_sequence_len:
            continue

        split_idx = int(len(seq) * (1.0 - config.test_ratio))
        split_idx = max(2, min(split_idx, len(seq) - 2))
        train = seq[:split_idx]
        test = seq[split_idx - 1 :]

        bigram_counts, prev_counts, vocab = _train_bigram(train)
        vocab_size = len(vocab)
        if vocab_size == 0:
            continue

        nll_sum, transitions = _sequence_nll(
            test,
            bigram_counts,
            prev_counts,
            vocab_size=vocab_size,
            alpha=config.laplace_alpha,
        )
        if transitions == 0:
            continue

        avg_nll = nll_sum / transitions
        rows.append(
            {
                "bird_id": str(bird_id),
                "train_steps": len(train) - 1,
                "test_steps": transitions,
                "vocab_size": vocab_size,
                "avg_nll": avg_nll,
                "perplexity": math.exp(avg_nll),
            }
        )

    if not rows:
        return pl.DataFrame(
            schema={
                "bird_id": pl.Utf8,
                "train_steps": pl.Int64,
                "test_steps": pl.Int64,
                "vocab_size": pl.Int64,
                "avg_nll": pl.Float64,
                "perplexity": pl.Float64,
            }
        )

    return pl.DataFrame(rows).sort("perplexity", descending=True)


def _train_bigram(tokens: List[str]) -> Tuple[Dict[str, Dict[str, int]], Dict[str, int], List[str]]:
    bigram_counts: Dict[str, Dict[str, int]] = {}
    prev_counts: Dict[str, int] = {}
    vocab: Dict[str, None] = {}

    for prev, nxt in zip(tokens[:-1], tokens[1:]):
        vocab[prev] = None
        vocab[nxt] = None
        prev_counts[prev] = prev_counts.get(prev, 0) + 1
        bucket = bigram_counts.setdefault(prev, {})
        bucket[nxt] = bucket.get(nxt, 0) + 1

    return bigram_counts, prev_counts, list(vocab.keys())


def _sequence_nll(
    tokens: List[str],
    bigram_counts: Dict[str, Dict[str, int]],
    prev_counts: Dict[str, int],
    *,
    vocab_size: int,
    alpha: float,
) -> Tuple[float, int]:
    nll_sum = 0.0
    transitions = 0

    denom_default = alpha * vocab_size
    for prev, nxt in zip(tokens[:-1], tokens[1:]):
        prev_count = prev_counts.get(prev, 0)
        denom = prev_count + denom_default
        numer = bigram_counts.get(prev, {}).get(nxt, 0) + alpha
        p = numer / denom if denom > 0 else 1.0 / vocab_size
        p = min(max(p, 1e-12), 1.0)
        nll_sum += -math.log(p)
        transitions += 1

    return nll_sum, transitions

