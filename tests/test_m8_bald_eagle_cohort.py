from __future__ import annotations

from datetime import datetime

import polars as pl
import pytest

from scripts.build_m8_bald_eagle_cohort import (
    _public_frame,
    add_consecutive_week_segments,
    attach_deployment_metadata,
    nested_training_subsets,
    pseudonymize_bird_id,
    segment_contract,
    select_m8_weekly_observations,
    split_development_birds,
    stable_observation_id,
    training_budget_profile,
    trajectory_window_count,
)


def _event_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "event-id": ["later", "earlier", "next"],
            "individual-local-identifier": ["bird-a"] * 3,
            "tag-local-identifier": ["tag-a"] * 3,
            "timestamp": [
                datetime(2026, 4, 17, 12),
                datetime(2026, 4, 15, 12),
                datetime(2026, 4, 23, 12),
            ],
            "location-long": [-120.0, -121.0, -119.0],
            "location-lat": [48.0, 47.0, 49.0],
            "manipulation_group": ["none"] * 3,
        }
    )


def test_weekly_selection_is_order_invariant_and_breaks_tie_earlier() -> None:
    frame = _event_frame()
    forward = select_m8_weekly_observations(frame)
    reverse = select_m8_weekly_observations(frame.reverse())

    assert forward.select("event-id").to_series().to_list() == [
        "earlier",
        "next",
    ]
    assert forward.select("event-id", "timestamp", "iso_year", "iso_week").equals(
        reverse.select("event-id", "timestamp", "iso_year", "iso_week")
    )


def test_week_53_is_explicit_in_weekly_output() -> None:
    frame = (
        _event_frame()
        .head(1)
        .with_columns(pl.lit(datetime(2020, 12, 31, 12)).alias("timestamp"))
    )
    selected = select_m8_weekly_observations(frame)
    assert selected["iso_year"].to_list() == [2020]
    assert selected["iso_week"].to_list() == [53]


def test_consecutive_segments_split_at_missing_iso_week() -> None:
    frame = pl.DataFrame(
        {
            "event-id": ["w1", "w2", "w4", "w5"],
            "individual-local-identifier": ["bird-a"] * 4,
            "tag-local-identifier": ["tag-a"] * 4,
            "timestamp": [
                datetime(2026, 1, 1, 12),
                datetime(2026, 1, 8, 12),
                datetime(2026, 1, 22, 12),
                datetime(2026, 1, 29, 12),
            ],
            "location-long": [-120.0] * 4,
            "location-lat": [48.0] * 4,
            "manipulation_group": ["none"] * 4,
        }
    )
    weekly = select_m8_weekly_observations(frame)
    segmented = add_consecutive_week_segments(weekly)

    assert segmented["__segment-index"].to_list() == [0, 0, 1, 1]
    assert segment_contract(segmented) == {
        "actual_segments": 2,
        "expected_segments": 2,
        "invalid_within_segment_pairs": 0,
        "passed": True,
    }

    broken = segmented.with_columns(pl.lit(0).alias("__segment-index"))
    assert segment_contract(broken)["passed"] is False


def test_pseudonyms_and_observation_ids_are_deterministic_and_separate() -> None:
    bird = pseudonymize_bird_id(" raw-bird ")
    assert bird == pseudonymize_bird_id("raw-bird")
    assert bird.startswith("m8-")
    observation = stable_observation_id(
        bird,
        datetime(2026, 4, 16, 12),
        48.123456789,
        -122.987654321,
    )
    assert observation.startswith("m8o-")
    assert observation != bird


def test_identifier_only_split_is_stable_to_input_order() -> None:
    birds = [f"bird-{index:02d}" for index in range(20)]
    forward = split_development_birds(
        birds,
        calibration_fraction=0.2,
        minimum_calibration_birds=4,
        minimum_training_birds=12,
        seed=20260718,
    )
    reverse = split_development_birds(
        list(reversed(birds)),
        calibration_fraction=0.2,
        minimum_calibration_birds=4,
        minimum_training_birds=12,
        seed=20260718,
    )
    assert forward == reverse
    assert len(forward[0]) == 16
    assert len(forward[1]) == 4
    assert not set(forward[0]).intersection(forward[1])


def test_identifier_only_split_hard_fails_below_frozen_gate() -> None:
    with pytest.raises(RuntimeError, match="Insufficient development birds"):
        split_development_birds(
            [f"bird-{index}" for index in range(15)],
            calibration_fraction=0.2,
            minimum_calibration_birds=4,
            minimum_training_birds=12,
            seed=20260718,
        )


def test_nested_training_subsets_are_stable_and_strictly_nested() -> None:
    birds = [f"bird-{index:02d}" for index in range(20)]
    forward = nested_training_subsets(birds, budgets=[4, 8, 12, 20], seed=20260720)
    reverse = nested_training_subsets(
        list(reversed(birds)), budgets=[20, 12, 8, 4], seed=20260720
    )

    assert forward == reverse
    assert [len(forward[str(value)]) for value in (4, 8, 12, 20)] == [
        4,
        8,
        12,
        20,
    ]
    assert all(
        set(forward[str(left)]).issubset(forward[str(right)])
        for left, right in zip((4, 8, 12), (8, 12, 20), strict=True)
    )


def test_nested_training_subsets_reject_incomplete_budget_schedule() -> None:
    with pytest.raises(ValueError, match="end at all birds"):
        nested_training_subsets(
            [f"bird-{index:02d}" for index in range(20)],
            budgets=[4, 8, 12],
            seed=20260720,
        )


@pytest.mark.parametrize(
    ("points", "expected"),
    [(4, 0), (5, 1), (65, 2), (66, 3), (100, 4)],
)
def test_trajectory_window_count_matches_dataset_contract(
    points: int, expected: int
) -> None:
    assert (
        trajectory_window_count(
            points,
            sequence_length=64,
            stride=32,
            min_sequence_length=4,
        )
        == expected
    )


def test_training_budget_profile_requires_five_points_per_segment() -> None:
    frame = pl.DataFrame(
        {
            "individual-local-identifier": ["bird-a"] * 4 + ["bird-b"] * 5,
            "trajectory-segment-id": ["a-seg"] * 4 + ["b-seg"] * 5,
            "cohort_role": ["training"] * 9,
        }
    )
    profile = training_budget_profile(
        frame,
        ["bird-a", "bird-b"],
        sequence_length=64,
        stride=32,
        min_sequence_length=4,
    )

    assert profile == {
        "birds": 2,
        "rows": 9,
        "segments": 2,
        "usable_segments": 1,
        "birds_with_usable_windows": 1,
        "predictor_windows": 1,
    }


def test_deployment_mapping_uses_compound_key_and_time_interval() -> None:
    events = _event_frame().head(1)
    deployments = pl.DataFrame(
        {
            "deployment-id": ["deployment-1"],
            "__deployment-key": ["tag-a_bird-a"],
            "manipulation_group": ["none"],
            "__deployment-start": [datetime(2026, 1, 1)],
            "__deployment-end": [datetime(2026, 12, 31)],
        }
    )
    attached = attach_deployment_metadata(events, deployments)
    assert attached["deployment-id"].to_list() == ["deployment-1"]
    assert attached["manipulation_group"].to_list() == ["none"]

    invalid = deployments.with_columns(
        pl.lit(datetime(2026, 4, 1)).alias("__deployment-end")
    )
    with pytest.raises(RuntimeError, match="temporally valid deployment"):
        attach_deployment_metadata(events, invalid)


def test_public_frame_removes_raw_identifiers_and_assigns_roles() -> None:
    frame = add_consecutive_week_segments(
        select_m8_weekly_observations(_event_frame()).with_columns(
            pl.lit("none").alias("manipulation_group")
        )
    )
    public = _public_frame(frame, {"bird-a": "training"})
    assert public["individual-local-identifier"][0].startswith("m8-")
    assert set(public["cohort_role"]) == {"training"}
    assert set(public["birdflow_species"]) == {"baleag"}
    assert "tag-local-identifier" not in public.columns
    assert all(value.startswith("m8o-") for value in public["event-id"])
    assert public["trajectory-segment-id"].n_unique() == 1
