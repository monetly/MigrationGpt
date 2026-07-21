from __future__ import annotations

from pathlib import Path

import polars as pl

from scripts.build_m10_external_cohort import eligible_birds, pseudonymize_bird_id
from scripts.download_m10_external import verify_bitstream


def test_whole_bird_eligibility_requires_total_and_segment_thresholds() -> None:
    frame = pl.DataFrame(
        {
            "individual-local-identifier": ["a"] * 10 + ["b"] * 12 + ["c"] * 9,
            "trajectory-segment-id": (
                ["a1"] * 5
                + ["a2"] * 5
                + ["b1"] * 4
                + ["b2"] * 4
                + ["b3"] * 4
                + ["c1"] * 9
            ),
        }
    )
    assert eligible_birds(
        frame,
        minimum_weekly=10,
        minimum_segment_points=5,
    ) == ["a"]


def test_m10_pseudonym_is_study_scoped_and_stable() -> None:
    first = pseudonymize_bird_id("bird-1", study_id="2943485")
    assert first == pseudonymize_bird_id("bird-1", study_id="2943485")
    assert first != pseudonymize_bird_id("bird-1", study_id="other")
    assert first.startswith("m10-") and len(first) == 20


def test_repository_verification_rejects_checksum_drift(tmp_path: Path) -> None:
    path = tmp_path / "x.bin"
    path.write_bytes(b"abc")
    expected = {
        "bytes": 3,
        "md5": "900150983cd24fb0d6963f7d28e17f72",
    }
    record = verify_bitstream(path, expected)
    assert record["bytes"] == 3
    path.write_bytes(b"abd")
    try:
        verify_bitstream(path, expected)
    except RuntimeError as error:
        assert "MD5 mismatch" in str(error)
    else:
        raise AssertionError("checksum drift was not rejected")
