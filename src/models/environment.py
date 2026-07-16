"""Weekly environmental climatology indexed by S1 and ISO week."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl
import torch
from torch import Tensor


class WeeklyEnvironmentalClimatology:
    """Dense, leakage-safe environmental forcing for autoregressive rollout."""

    def __init__(
        self,
        values: Tensor,
        feature_names: Sequence[str],
    ) -> None:
        if values.ndim != 3:
            raise ValueError("values must have shape [week, S1, feature]")
        if values.shape[0] != 52:
            raise ValueError("environment climatology must contain 52 ISO weeks")
        if values.shape[-1] != len(feature_names):
            raise ValueError("feature names do not match environment tensor")
        if not feature_names:
            raise ValueError("at least one environmental feature is required")
        if not torch.isfinite(values).all():
            raise ValueError("environment climatology contains non-finite values")
        self.values = values.float().cpu()
        self.feature_names = tuple(str(name) for name in feature_names)

    @property
    def vocabulary_size(self) -> int:
        return self.values.shape[1]

    @property
    def feature_dim(self) -> int:
        return self.values.shape[2]

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        *,
        feature_names: Sequence[str],
        week_column: str = "iso_week",
        coarse_column: str = "spatial_coarse_id",
        vocabulary_size: int = 256,
    ) -> WeeklyEnvironmentalClimatology:
        frame = pl.read_parquet(path)
        required = {week_column, coarse_column, *feature_names}
        missing = required.difference(frame.columns)
        if missing:
            raise ValueError(f"environment table is missing: {sorted(missing)}")
        duplicate = (
            frame.group_by(week_column, coarse_column).len().filter(pl.col("len") != 1)
        )
        if not duplicate.is_empty():
            raise ValueError("environment table has duplicate week/S1 rows")
        expected_rows = 52 * vocabulary_size
        if frame.height != expected_rows:
            raise ValueError(
                f"environment table needs {expected_rows} rows, got {frame.height}"
            )
        values = torch.empty(52, vocabulary_size, len(feature_names))
        filled = torch.zeros(52, vocabulary_size, dtype=torch.bool)
        for row in frame.select(
            week_column,
            coarse_column,
            *feature_names,
        ).iter_rows(named=True):
            week = int(row[week_column])
            coarse = int(row[coarse_column])
            if not 1 <= week <= 52:
                raise ValueError("ISO week is outside 1..52")
            if not 0 <= coarse < vocabulary_size:
                raise ValueError("environment S1 is outside its vocabulary")
            values[week - 1, coarse] = torch.tensor(
                [float(row[name]) for name in feature_names]
            )
            filled[week - 1, coarse] = True
        if not filled.all():
            raise ValueError("environment table does not cover every week/S1 pair")
        return cls(values, feature_names)

    def lookup(self, coarse_ids: Tensor, iso_weeks: Tensor) -> Tensor:
        """Return raw environment features for paired S1 IDs and ISO weeks."""
        if coarse_ids.shape != iso_weeks.shape:
            raise ValueError("coarse IDs and weeks must have the same shape")
        coarse = coarse_ids.long().cpu()
        weeks = iso_weeks.long().cpu()
        if torch.any(coarse < 0) or torch.any(coarse >= self.vocabulary_size):
            raise ValueError("S1 ID is outside environment vocabulary")
        if torch.any(weeks < 1) or torch.any(weeks > 53):
            raise ValueError("ISO week must lie within 1..53")
        week_index = (weeks - 1).clamp_max(51)
        return self.values[week_index, coarse]


__all__ = ["WeeklyEnvironmentalClimatology"]
