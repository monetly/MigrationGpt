"""Deterministic benchmark design for sparse bird-tracking observations."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import polars as pl


@dataclass(frozen=True)
class SparseGap:
    """One fixed artificial gap in a focal bird trajectory."""

    bird_id: str
    gap_steps: int
    left_anchor_index: int
    first_hidden_index: int
    last_hidden_index: int
    right_anchor_index: int
    hidden_event_ids: tuple[str, ...]


def nested_bird_subsets(
    bird_ids: Iterable[str],
    fractions: Sequence[float] = (0.1, 0.25, 0.5, 1.0),
    *,
    seed: int = 42,
) -> dict[str, tuple[str, ...]]:
    """Create deterministic nested training-bird subsets from one ordering."""
    birds = sorted({str(value) for value in bird_ids})
    if not birds:
        raise ValueError("At least one training bird is required")
    normalized = sorted({float(value) for value in fractions})
    if not normalized or normalized[-1] > 1.0 or normalized[0] <= 0.0:
        raise ValueError("fractions must be within (0, 1]")
    random.Random(seed).shuffle(birds)
    result: dict[str, tuple[str, ...]] = {}
    previous_count = 0
    for fraction in normalized:
        count = max(1, round(len(birds) * fraction))
        count = max(previous_count, min(count, len(birds)))
        result[f"{fraction:.2f}"] = tuple(sorted(birds[:count]))
        previous_count = count
    return result


def sparse_observation_indices(
    point_count: int,
    retention_fraction: float,
    *,
    seed: int,
    keep_endpoints: bool = True,
) -> tuple[int, ...]:
    """Select a deterministic random subset of observed trajectory indices."""
    if point_count <= 0:
        raise ValueError("point_count must be positive")
    if not 0.0 < retention_fraction <= 1.0:
        raise ValueError("retention_fraction must be within (0, 1]")
    target = max(1, round(point_count * retention_fraction))
    required = {0, point_count - 1} if keep_endpoints and point_count > 1 else {0}
    target = max(target, len(required))
    candidates = [index for index in range(point_count) if index not in required]
    random.Random(seed).shuffle(candidates)
    selected = required.union(candidates[: max(0, target - len(required))])
    return tuple(sorted(selected))


def _stable_seed(seed: int, *parts: object) -> int:
    value = "::".join([str(seed), *(str(part) for part in parts)])
    digest = hashlib.sha256(value.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big", signed=False)


def build_fixed_gaps(
    frame: pl.DataFrame,
    *,
    gap_steps: Sequence[int] = (1, 2, 4, 8),
    gaps_per_bird: int = 1,
    seed: int = 42,
    bird_column: str = "individual-local-identifier",
    timestamp_column: str = "timestamp",
    event_id_column: str = "event-id",
) -> list[SparseGap]:
    """Build deterministic continuous gaps with anchors on both sides."""
    if gaps_per_bird <= 0:
        raise ValueError("gaps_per_bird must be positive")
    lengths = sorted({int(value) for value in gap_steps})
    if not lengths or lengths[0] <= 0:
        raise ValueError("gap_steps must contain positive integers")
    missing = {bird_column, timestamp_column}.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing gap columns: {sorted(missing)}")
    working = frame.with_columns(pl.col(bird_column).cast(pl.String))
    if event_id_column not in working.columns:
        working = working.with_row_index(event_id_column)
    working = working.with_columns(pl.col(event_id_column).cast(pl.String))

    gaps: list[SparseGap] = []
    for group in working.sort([bird_column, timestamp_column]).partition_by(
        bird_column, maintain_order=True
    ):
        bird_id = str(group[bird_column][0])
        event_ids = group[event_id_column].to_list()
        for length in lengths:
            possible = list(range(1, group.height - length))
            rng = random.Random(_stable_seed(seed, bird_id, length))
            rng.shuffle(possible)
            for first_hidden in sorted(possible[:gaps_per_bird]):
                last_hidden = first_hidden + length - 1
                gaps.append(
                    SparseGap(
                        bird_id=bird_id,
                        gap_steps=length,
                        left_anchor_index=first_hidden - 1,
                        first_hidden_index=first_hidden,
                        last_hidden_index=last_hidden,
                        right_anchor_index=last_hidden + 1,
                        hidden_event_ids=tuple(
                            str(value)
                            for value in event_ids[first_hidden : last_hidden + 1]
                        ),
                    )
                )
    return gaps


def validate_split_roles(
    training_birds: Iterable[str],
    calibration_birds: Iterable[str],
    test_birds: Iterable[str],
) -> None:
    """Fail if any individual appears in more than one benchmark role."""
    roles = {
        "training": {str(value) for value in training_birds},
        "calibration": {str(value) for value in calibration_birds},
        "test": {str(value) for value in test_birds},
    }
    for left, right in (
        ("training", "calibration"),
        ("training", "test"),
        ("calibration", "test"),
    ):
        overlap = roles[left].intersection(roles[right])
        if overlap:
            raise ValueError(f"{left}/{right} bird overlap: {sorted(overlap)}")


__all__ = [
    "SparseGap",
    "build_fixed_gaps",
    "nested_bird_subsets",
    "sparse_observation_indices",
    "validate_split_roles",
]
