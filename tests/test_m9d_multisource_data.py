from __future__ import annotations

import polars as pl

from scripts.build_m9d_multisource_data import filter_tracking_events


def test_filter_tracking_events_reports_every_exclusion_layer() -> None:
    frame = pl.DataFrame(
        {
            "event-id": [1, 2, 3, 4, 5, 6],
            "visible": [True, True, False, True, True, True],
            "timestamp": ["2020-01-01"] * 6,
            "location-long": [-75.0, -75.0, -75.0, None, -75.0, -75.0],
            "location-lat": [40.0, 40.0, 40.0, 40.0, 95.0, 40.0],
            "algorithm-marked-outlier": [None, None, None, None, None, "true"],
            "import-marked-outlier": [None] * 6,
            "manually-marked-outlier": [None] * 6,
            "individual-taxon-canonical-name": [
                "target",
                "other",
                "target",
                "target",
                "target",
                "target",
            ],
            "individual-local-identifier": ["a", "b", "c", "d", "e", "f"],
        }
    )
    accepted, audit = filter_tracking_events(frame, scientific_name="target")
    assert accepted["event-id"].to_list() == [1]
    assert audit["non_target_species_rows"] == 1
    assert audit["invisible_or_null_rows"] == 1
    assert audit["required_null_rows"] == 1
    assert audit["invalid_geodetic_rows"] == 1
    assert audit["outlier_flagged_rows"] == 1
