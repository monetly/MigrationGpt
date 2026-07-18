from __future__ import annotations

from scripts.screen_m8_movebank_ebird_pairs import (
    audit_post_release_events,
    build_study_pairs,
)


def _config() -> dict:
    return {
        "birdflow_collection_release_cutoff": "2026-04-15",
        "region": {
            "minimum_latitude": -60.0,
            "maximum_latitude": 80.0,
            "minimum_longitude": -170.0,
            "maximum_longitude": -30.0,
        },
        "accepted_location_sensors": {
            "653": "GPS",
            "82798": "Argos Doppler Shift",
        },
        "thresholds": {
            "minimum_study_individuals": 6,
            "minimum_study_locations": 500,
            "minimum_ebird_migration_quality": 2,
        },
    }


def _study(**updates: str) -> dict[str, str]:
    row = {
        "id": "10",
        "name": "Exact taxon study",
        "i_can_see_data": "true",
        "i_have_download_access": "true",
        "main_location_lat": "40",
        "main_location_long": "-100",
        "number_of_individuals": "8",
        "number_of_deployed_locations": "1000",
        "sensor_type_ids": "GPS",
        "taxon_ids": "Buteo platypterus",
        "timestamp_first_deployed_location": "2025-01-01 00:00:00.000",
        "timestamp_last_deployed_location": "2026-06-01 00:00:00.000",
        "license_type": "CC_BY",
    }
    row.update(updates)
    return row


def _ebird() -> dict[str, str]:
    return {
        "species_code": "brwhaw",
        "scientific_name": "Buteo platypterus",
        "common_name": "Broad-winged Hawk",
        "is_resident": "FALSE",
        "breeding_quality": "3",
        "nonbreeding_quality": "3",
        "postbreeding_migration_quality": "3",
        "prebreeding_migration_quality": "3",
    }


def test_exact_scientific_name_and_sensor_pair_passes() -> None:
    pairs = build_study_pairs(
        [_study()],
        [_ebird()],
        {"Buteo platypterus"},
        _config(),
    )
    assert len(pairs) == 1
    assert pairs[0]["scientific_name"] == "Buteo platypterus"
    assert pairs[0]["official_birdflow_2026_species"] is True
    assert pairs[0]["has_post_release_locations"] is True


def test_metadata_gate_rejects_wrong_sensor_and_hidden_data() -> None:
    studies = [
        _study(id="11", sensor_type_ids="Radio Transmitter"),
        _study(id="12", i_have_download_access="false"),
    ]
    assert build_study_pairs(studies, [_ebird()], set(), _config()) == []


def test_event_audit_counts_week_coverage_and_quality_failures() -> None:
    events = []
    for week in range(10):
        events.append(
            {
                "event_id": f"ok-{week}",
                "individual_local_identifier": "bird-a",
                "timestamp": (
                    f"2026-{4 + (week + 2) // 4:02d}-"
                    f"{15 + week % 4:02d} 12:00:00.000"
                ),
                "location_long": "-100",
                "location_lat": "40",
                "visible": "true",
                "individual_taxon_canonical_name": "Buteo platypterus",
            }
        )
    # Use known week-separated dates so the eligibility calculation is explicit.
    for index, date in enumerate(
        (
            "2026-04-16",
            "2026-04-23",
            "2026-04-30",
            "2026-05-07",
            "2026-05-14",
            "2026-05-21",
            "2026-05-28",
            "2026-06-04",
            "2026-06-11",
            "2026-06-18",
        )
    ):
        events.append(
            {
                "event_id": f"weekly-{index}",
                "individual_local_identifier": "bird-b",
                "timestamp": f"{date} 12:00:00.000",
                "location_long": "-99",
                "location_lat": "41",
                "visible": "true",
                "individual_taxon_canonical_name": "Buteo platypterus",
            }
        )
    events.extend(
        [
            {
                "event_id": "invalid-coordinate",
                "individual_local_identifier": "bird-a",
                "timestamp": "2026-06-18 12:00:00.000",
                "location_long": "-100",
                "location_lat": "100",
                "visible": "true",
                "individual_taxon_canonical_name": "Buteo platypterus",
            },
            {
                "event_id": "hidden",
                "individual_local_identifier": "bird-a",
                "timestamp": "2026-06-18 12:00:00.000",
                "location_long": "-100",
                "location_lat": "40",
                "visible": "false",
                "individual_taxon_canonical_name": "Buteo platypterus",
            },
        ]
    )

    summary, coverage = audit_post_release_events(
        events,
        scientific_name="Buteo platypterus",
        cutoff="2026-04-15",
        minimum_weeks=10,
    )
    assert summary["invalid_coordinate_rows"] == 1
    assert summary["invisible_rows"] == 1
    assert summary["birds_with_valid_events"] == 2
    assert summary["birds_meeting_week_threshold"] >= 1
    assert all("bird-a" not in row.values() for row in coverage)
