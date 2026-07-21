from __future__ import annotations

from datetime import datetime, timedelta

import polars as pl

from scripts.build_m9d_balanced_sources import (
    select_segments_to_window_cap,
)


def test_segment_selection_is_deterministic_and_exact() -> None:
    rows = []
    for segment in range(8):
        for week in range(6):
            rows.append(
                {
                    "trajectory-segment-id": f"s{segment}",
                    "individual-local-identifier": f"b{segment}",
                    "pretraining_role": "training",
                    "timestamp": datetime(2020, 1, 1) + timedelta(weeks=week),
                    "location-lat": 40.0,
                    "location-long": -75.0,
                    "individual-taxon-canonical-name": "Test species",
                    "spatial_coarse_id": segment,
                    "spatial_fine_id": week,
                }
            )
    frame = pl.DataFrame(rows)
    first, audit = select_segments_to_window_cap(
        frame,
        source_key="test",
        role="training",
        cap=4,
        salt="salt::",
    )
    second, _ = select_segments_to_window_cap(
        frame,
        source_key="test",
        role="training",
        cap=4,
        salt="salt::",
    )
    assert first.equals(second)
    assert audit["observed_windows"] == 4
