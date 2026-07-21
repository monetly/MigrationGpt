from __future__ import annotations

import polars as pl

from scripts.run_m9c_mechanism_ablation import build_shuffled_source, exact_sign_flip


def test_shuffled_source_is_deterministic_and_preserves_segment_marginals() -> None:
    source = pl.DataFrame(
        {
            "trajectory-segment-id": ["a"] * 8 + ["b"] * 8,
            "spatial_coarse_id": [1] * 8 + [2] * 8,
            "spatial_fine_id": list(range(8)) + list(range(8, 16)),
            "timestamp": list(range(16)),
        }
    )
    first, audit = build_shuffled_source(
        source, salt="test::", minimum_changed_fraction=0.5
    )
    second, _ = build_shuffled_source(
        source, salt="test::", minimum_changed_fraction=0.5
    )
    assert first.equals(second)
    assert audit["within_segment_s2_marginal_preserved"] is True
    assert audit["all_non_s2_columns_exact"] is True
    assert first["spatial_fine_id"].to_list() != source["spatial_fine_id"].to_list()


def test_exact_sign_flip_enumerates_all_bird_signs() -> None:
    result = exact_sign_flip([1.0] * 6)
    assert result["one_sided_positive_p"] == 1 / 64
    assert result["two_sided_p"] == 2 / 64
