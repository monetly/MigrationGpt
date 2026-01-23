"""MigrationGPT v2 encoding system with discrete token representation.

This module implements the v2 token encoding scheme for bird migration trajectories:
- Dual-layer H3 encoding (H3_6 + H3_5)
- Discrete time tokens (DOY, HOD, DT)
- Gap tokens for trajectory breaks
- Displacement encoding based on H3 grid distance
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal

import polars as pl
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

try:
    from h3 import latlng_to_cell, cell_to_parent, grid_distance
except ImportError:
    from h3.api.basic_int import latlng_to_cell, cell_to_parent, grid_distance


# ============================================================================
# Token Constants
# ============================================================================

# Gap tokens (Δt > 6h)
GAP_TOKENS = {
    "GAP_6H": (6, 12),      # 6 < Δt ≤ 12
    "GAP_12H": (12, 24),    # 12 < Δt ≤ 24
    "GAP_24H": (24, 48),    # 24 < Δt ≤ 48
    "GAP_48H": (48, 96),    # 48 < Δt ≤ 96
    "GAP_96H": (96, float("inf")),  # Δt > 96
}

# Time interval tokens (delta_hours)
DT_TOKENS = {
    "DT_2H": (0, 2),
    "DT_4H": (2, 4),
    "DT_6H": (4, 6),
    "DT_12H": (6, 12),
    "DT_24H": (12, 24),
    "DT_48H": (24, 48),
    "DT_48H+": (48, float("inf")),
}

# Displacement tokens (H3 grid distance)
DISPLACEMENT_TOKENS = {
    "D0": (0, 0),
    "D1": (1, 1),
    "D2": (2, 2),
    "D3_4": (3, 4),
    "D5_8": (5, 8),
    "D9_16": (9, 16),
    "D16+": (17, float("inf")),
}

# Day-of-year bucket count (36 buckets ≈ 10 days each)
DOY_BUCKETS = 36

# Hour-of-day bucket count (12 buckets = 2h each)
HOD_BUCKETS = 12

# Gap threshold in hours
GAP_THRESHOLD_HOURS = 6.0


# ============================================================================
# Configuration
# ============================================================================

@dataclass
class DiscreteEncodingConfig:
    """Configuration for v2 discrete token encoding."""
    
    h3_resolution_fine: int = 6    # H3_6 for fine-grained
    h3_resolution_coarse: int = 5  # H3_5 for cross-region generalization
    gap_threshold_hours: float = 6.0
    min_duration_days: int = 180
    
    # Resolution dropout for training robustness
    h3_dropout_rate: float = 0.0  # Set to 0.2 during training
    
    # Sampling configuration
    windows_per_bird: int = 30  # Max windows per bird per epoch


@dataclass
class SequenceWindowConfigV2:
    """Configuration for slicing trajectories into windows."""
    
    window_size: int = 512      # Max tokens per window
    stride: int = 128           # Stride for sliding window
    min_window_size: int = 128  # Minimum viable window size


# ============================================================================
# Token Encoding Functions
# ============================================================================

def get_doy_token(timestamp: datetime) -> str:
    """Get day-of-year token (36 buckets, ~10 days each)."""
    day_of_year = timestamp.timetuple().tm_yday  # 1-366
    bucket = min((day_of_year - 1) * DOY_BUCKETS // 366, DOY_BUCKETS - 1)
    return f"DOY_{bucket}"


def get_hod_token(timestamp: datetime) -> str:
    """Get hour-of-day token (12 buckets, 2h each)."""
    hour = timestamp.hour
    bucket = hour // 2
    return f"HOD_{bucket}"


def get_dt_token(delta_hours: float) -> str:
    """Get time interval token."""
    for token, (low, high) in DT_TOKENS.items():
        if low < delta_hours <= high:
            return token
    return "DT_2H"  # Default for Δt ≤ 2


def get_gap_token(delta_hours: float) -> str | None:
    """Get gap token if delta exceeds threshold, else None."""
    if delta_hours <= GAP_THRESHOLD_HOURS:
        return None
    for token, (low, high) in GAP_TOKENS.items():
        if low < delta_hours <= high:
            return token
    return "GAP_96H"


def get_displacement_token(grid_dist: int) -> str:
    """Get displacement token based on H3 grid distance."""
    for token, (low, high) in DISPLACEMENT_TOKENS.items():
        if low <= grid_dist <= high:
            return token
    return "D16+"


def compute_h3_grid_distance(h3_cell_1: str | None, h3_cell_2: str | None) -> int:
    """Compute H3 grid distance between two cells."""
    if h3_cell_1 is None or h3_cell_2 is None:
        return 0
    try:
        return grid_distance(h3_cell_1, h3_cell_2)
    except Exception:
        # Different base cells or invalid cells
        return 17  # Maps to D16+


def encode_h3_dual(lat: float, lon: float, res_fine: int = 6, res_coarse: int = 5) -> tuple[str, str]:
    """Encode location as dual-layer H3 tokens."""
    h3_fine = latlng_to_cell(lat, lon, res_fine)
    h3_coarse = cell_to_parent(h3_fine, res_coarse)
    return f"H3_6:{h3_fine}", f"H3_5:{h3_coarse}"


# ============================================================================
# Feature Engineering
# ============================================================================

class TelemetryFeatureEngineerV2:
    """Feature engineering for v2 discrete token encoding."""
    
    def __init__(self, config: DiscreteEncodingConfig | None = None) -> None:
        self.config = config or DiscreteEncodingConfig()
    
    def transform(self, df: pl.DataFrame) -> pl.DataFrame:
        """Transform raw trajectory data with v2 features."""
        if df.is_empty():
            return df
        
        required = {"individual-local-identifier", "location-lat", "location-long", "datetime"}
        missing = required.difference(df.columns)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
        
        # Sort by bird and time
        sorted_df = df.sort(["individual-local-identifier", "datetime"])
        
        # Cast coordinates to float if needed (some datasets have string types)
        if sorted_df["location-lat"].dtype == pl.Utf8:
            sorted_df = sorted_df.with_columns([
                pl.col("location-lat").cast(pl.Float64).alias("location-lat"),
                pl.col("location-long").cast(pl.Float64).alias("location-long"),
            ])
        
        # Add H3 indices (fine and coarse)
        res_fine = self.config.h3_resolution_fine
        res_coarse = self.config.h3_resolution_coarse
        
        def _compute_h3(row: dict) -> dict:
            lat = row.get("location-lat")
            lon = row.get("location-long")
            if lat is None or lon is None:
                return {"h3_6": None, "h3_5": None}
            try:
                # Ensure float types
                lat = float(lat)
                lon = float(lon)
                h3_fine = latlng_to_cell(lat, lon, res_fine)
                h3_coarse = cell_to_parent(h3_fine, res_coarse)
                return {"h3_6": h3_fine, "h3_5": h3_coarse}
            except Exception:
                return {"h3_6": None, "h3_5": None}
        
        # Compute H3 indices
        h3_struct = pl.struct(["location-lat", "location-long"]).map_elements(
            _compute_h3,
            return_dtype=pl.Struct({"h3_6": pl.Utf8, "h3_5": pl.Utf8})
        )
        
        engineered = sorted_df.with_columns([
            h3_struct.struct.field("h3_6").alias("h3_6"),
            h3_struct.struct.field("h3_5").alias("h3_5"),
        ])
        
        # Compute time differences (hours)
        timestamp_ms = pl.col("datetime").dt.epoch("ms")
        delta_hours = (
            (timestamp_ms - timestamp_ms.shift(1).over("individual-local-identifier"))
            / 1000 / 3600
        ).fill_null(0.0)
        
        # Compute shifted H3 for displacement
        h3_prev = pl.col("h3_6").shift(1).over("individual-local-identifier")
        
        engineered = engineered.with_columns([
            delta_hours.alias("delta_hours"),
            h3_prev.alias("h3_6_prev"),
        ])
        
        return engineered


# ============================================================================
# Token Sequence Builder
# ============================================================================

@dataclass
class TrajectorySegment:
    """A continuous segment of trajectory without gaps."""
    bird_id: str
    rows: list[dict]
    start_time: datetime
    end_time: datetime


def detect_gaps_and_segment(
    df: pl.DataFrame,
    gap_threshold_hours: float = 6.0,
) -> list[TrajectorySegment]:
    """Split trajectory data into continuous segments at gap points."""
    segments: list[TrajectorySegment] = []
    
    if df.is_empty():
        return segments
    
    sorted_df = df.sort(["individual-local-identifier", "datetime"])
    groups = sorted_df.partition_by("individual-local-identifier", maintain_order=True)
    
    for group in groups:
        rows = group.to_dicts()
        if not rows:
            continue
        
        bird_id = str(rows[0]["individual-local-identifier"])
        current_segment_rows: list[dict] = []
        
        for i, row in enumerate(rows):
            delta_hours = row.get("delta_hours", 0.0) or 0.0
            
            # Check for gap (new segment)
            if i > 0 and delta_hours > gap_threshold_hours:
                # Save current segment if non-empty
                if current_segment_rows:
                    segments.append(TrajectorySegment(
                        bird_id=bird_id,
                        rows=current_segment_rows,
                        start_time=current_segment_rows[0]["datetime"],
                        end_time=current_segment_rows[-1]["datetime"],
                    ))
                # Start new segment with gap marker
                row["_gap_before"] = True
                current_segment_rows = [row]
            else:
                row["_gap_before"] = False
                current_segment_rows.append(row)
        
        # Don't forget the last segment
        if current_segment_rows:
            segments.append(TrajectorySegment(
                bird_id=bird_id,
                rows=current_segment_rows,
                start_time=current_segment_rows[0]["datetime"],
                end_time=current_segment_rows[-1]["datetime"],
            ))
    
    return segments


def encode_row_to_tokens(
    row: dict,
    prev_h3_6: str | None = None,
    config: DiscreteEncodingConfig | None = None,
    apply_dropout: bool = False,
) -> list[str]:
    """Encode a single trajectory row to token sequence.
    
    Token order (fixed):
    [GAP_x (if gap), H3_6:<id>, H3_5:<id>, DOY_k, HOD_k, DT_k, D1_k]
    """
    config = config or DiscreteEncodingConfig()
    tokens: list[str] = []
    
    # 1. Gap token (if applicable)
    delta_hours = row.get("delta_hours", 0.0) or 0.0
    if row.get("_gap_before", False):
        gap_token = get_gap_token(delta_hours)
        if gap_token:
            tokens.append(gap_token)
    
    # 2. H3_6 token (with optional dropout)
    h3_6 = row.get("h3_6")
    if h3_6:
        if apply_dropout:
            import random
            if random.random() < config.h3_dropout_rate:
                tokens.append("H3_6:UNK")
            else:
                tokens.append(f"H3_6:{h3_6}")
        else:
            tokens.append(f"H3_6:{h3_6}")
    else:
        tokens.append("H3_6:UNK")
    
    # 3. H3_5 token (always preserved for cross-region generalization)
    h3_5 = row.get("h3_5")
    if h3_5:
        tokens.append(f"H3_5:{h3_5}")
    else:
        tokens.append("H3_5:UNK")
    
    # 4. DOY token (day of year)
    timestamp = row.get("datetime")
    if timestamp:
        tokens.append(get_doy_token(timestamp))
    else:
        tokens.append("DOY_0")
    
    # 5. HOD token (hour of day)
    if timestamp:
        tokens.append(get_hod_token(timestamp))
    else:
        tokens.append("HOD_0")
    
    # 6. DT token (time interval)
    tokens.append(get_dt_token(delta_hours))
    
    # 7. Displacement token
    h3_6_prev = row.get("h3_6_prev") or prev_h3_6
    grid_dist = compute_h3_grid_distance(h3_6, h3_6_prev)
    tokens.append(get_displacement_token(grid_dist))
    
    return tokens


# ============================================================================
# Sequence Window
# ============================================================================

@dataclass
class SequenceWindowV2:
    """A single trajectory token window with metadata."""
    tokens: list[str]
    bird_id: str
    start: datetime
    end: datetime
    segment_id: int = 0
    
    @property
    def text(self) -> str:
        return " ".join(self.tokens)


def build_windows_from_segments(
    segments: list[TrajectorySegment],
    config: DiscreteEncodingConfig,
    window_config: SequenceWindowConfigV2,
    apply_dropout: bool = False,
) -> list[SequenceWindowV2]:
    """Build sliding windows from trajectory segments.
    
    Windows never cross segment boundaries (gaps).
    """
    windows: list[SequenceWindowV2] = []
    
    for seg_idx, segment in enumerate(segments):
        # Encode all rows in segment
        segment_tokens: list[tuple[list[str], datetime]] = []
        prev_h3_6 = None
        
        for row in segment.rows:
            row_tokens = encode_row_to_tokens(
                row,
                prev_h3_6=prev_h3_6,
                config=config,
                apply_dropout=apply_dropout,
            )
            if row_tokens:
                segment_tokens.append((row_tokens, row["datetime"]))
            prev_h3_6 = row.get("h3_6")
        
        if len(segment_tokens) < window_config.min_window_size:
            continue
        
        # Sliding window over segment
        idx = 0
        while idx < len(segment_tokens):
            window_rows = segment_tokens[idx:idx + window_config.window_size]
            
            if len(window_rows) < window_config.min_window_size:
                break
            
            # Flatten tokens
            all_tokens: list[str] = []
            for row_tokens, _ in window_rows:
                all_tokens.extend(row_tokens)
            
            windows.append(SequenceWindowV2(
                tokens=all_tokens,
                bird_id=segment.bird_id,
                start=window_rows[0][1],
                end=window_rows[-1][1],
                segment_id=seg_idx,
            ))
            
            idx += max(1, window_config.stride)
    
    return windows


# ============================================================================
# Dataset
# ============================================================================

class MigrationSequenceDatasetV2(Dataset):
    """PyTorch Dataset for v2 discrete token sequences."""
    
    def __init__(
        self,
        feature_df: pl.DataFrame,
        tokenizer: PreTrainedTokenizerBase,
        *,
        encoding_config: DiscreteEncodingConfig | None = None,
        window_config: SequenceWindowConfigV2 | None = None,
        max_sequence_length: int = 512,
        apply_dropout: bool = False,
        add_bos_eos: bool = True,
    ) -> None:
        self.tokenizer = tokenizer
        self.encoding_config = encoding_config or DiscreteEncodingConfig()
        self.window_config = window_config or SequenceWindowConfigV2()
        self.max_sequence_length = max_sequence_length
        self.apply_dropout = apply_dropout
        self.add_bos_eos = add_bos_eos
        
        if self.tokenizer.pad_token_id is None:
            raise ValueError("Tokenizer must define pad_token_id")
        
        # Build segments and windows
        segments = detect_gaps_and_segment(
            feature_df,
            gap_threshold_hours=self.encoding_config.gap_threshold_hours,
        )
        
        self._windows = build_windows_from_segments(
            segments,
            self.encoding_config,
            self.window_config,
            apply_dropout=self.apply_dropout,
        )
        
        # Per-bird sampling if configured
        if self.encoding_config.windows_per_bird > 0:
            self._apply_per_bird_sampling()
    
    def _apply_per_bird_sampling(self) -> None:
        """Limit windows per bird to prevent long trajectories dominating."""
        import random
        from collections import defaultdict
        
        bird_windows: dict[str, list[SequenceWindowV2]] = defaultdict(list)
        for window in self._windows:
            bird_windows[window.bird_id].append(window)
        
        sampled: list[SequenceWindowV2] = []
        k = self.encoding_config.windows_per_bird
        
        for bird_id, windows in bird_windows.items():
            if len(windows) <= k:
                sampled.extend(windows)
            else:
                sampled.extend(random.sample(windows, k))
        
        self._windows = sampled
    
    def __len__(self) -> int:
        return len(self._windows)
    
    def __getitem__(self, index: int):
        window = self._windows[index]
        tokens = list(window.tokens)
        
        # Add BOS/EOS
        if self.add_bos_eos:
            if self.tokenizer.bos_token:
                tokens = [self.tokenizer.bos_token] + tokens
            if self.tokenizer.eos_token:
                tokens = tokens + [self.tokenizer.eos_token]
        
        # Tokenize
        encoded = self.tokenizer(
            tokens,
            is_split_into_words=True,
            max_length=self.max_sequence_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        
        batch = {key: tensor.squeeze(0) for key, tensor in encoded.items()}
        
        # Create labels (mask padding with -100)
        labels = batch["input_ids"].clone()
        pad_id = self.tokenizer.pad_token_id
        if pad_id is not None:
            labels = labels.masked_fill(batch["input_ids"] == pad_id, -100)
        batch["labels"] = labels
        
        return batch
    
    def window_metadata(self, index: int) -> SequenceWindowV2:
        return self._windows[index]
    
    def iter_windows(self):
        return iter(self._windows)


# ============================================================================
# Vocabulary Collection
# ============================================================================

def collect_v2_vocabulary(df: pl.DataFrame) -> dict[str, list[str]]:
    """Collect all tokens needed for v2 vocabulary.
    
    Returns:
        dict with keys: 'h3_6', 'h3_5', 'discrete', 'special'
    """
    vocab: dict[str, list[str]] = {
        "h3_6": [],
        "h3_5": [],
        "discrete": [],
        "special": [],
    }
    
    # Collect H3 tokens from data
    if "h3_6" in df.columns:
        h3_6_values = df["h3_6"].drop_nulls().unique().to_list()
        vocab["h3_6"] = [f"H3_6:{v}" for v in h3_6_values]
    
    if "h3_5" in df.columns:
        h3_5_values = df["h3_5"].drop_nulls().unique().to_list()
        vocab["h3_5"] = [f"H3_5:{v}" for v in h3_5_values]
    
    # Add all discrete tokens
    discrete_tokens = []
    
    # Gap tokens
    discrete_tokens.extend(GAP_TOKENS.keys())
    
    # DT tokens
    discrete_tokens.extend(DT_TOKENS.keys())
    
    # Displacement tokens
    discrete_tokens.extend(DISPLACEMENT_TOKENS.keys())
    
    # DOY tokens (0-35)
    discrete_tokens.extend([f"DOY_{i}" for i in range(DOY_BUCKETS)])
    
    # HOD tokens (0-11)
    discrete_tokens.extend([f"HOD_{i}" for i in range(HOD_BUCKETS)])
    
    vocab["discrete"] = discrete_tokens
    
    # Special tokens
    vocab["special"] = [
        "<PAD>",
        "<BOS>",
        "<EOS>",
        "H3_6:UNK",
        "H3_5:UNK",
    ]
    
    return vocab


# ============================================================================
# Exports
# ============================================================================

__all__ = [
    # Config
    "DiscreteEncodingConfig",
    "SequenceWindowConfigV2",
    # Token functions
    "get_doy_token",
    "get_hod_token",
    "get_dt_token",
    "get_gap_token",
    "get_displacement_token",
    "compute_h3_grid_distance",
    "encode_h3_dual",
    "encode_row_to_tokens",
    # Feature engineering
    "TelemetryFeatureEngineerV2",
    # Segmentation
    "TrajectorySegment",
    "detect_gaps_and_segment",
    # Windows
    "SequenceWindowV2",
    "build_windows_from_segments",
    # Dataset
    "MigrationSequenceDatasetV2",
    # Vocabulary
    "collect_v2_vocabulary",
]
