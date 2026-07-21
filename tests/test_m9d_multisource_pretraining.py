from __future__ import annotations

from scripts.run_m9d_multisource_pretraining import select_candidate


def test_candidate_selection_filters_gate_and_uses_maximum_s2() -> None:
    selected = select_candidate(
        {
            "b": {"passed": True, "s2_nll_improvement": 0.2},
            "a": {"passed": True, "s2_nll_improvement": 0.2},
            "c": {"passed": False, "s2_nll_improvement": 0.5},
        }
    )
    assert selected == "a"


def test_candidate_selection_can_return_none() -> None:
    assert select_candidate({"a": {"passed": False, "s2_nll_improvement": 0.5}}) is None
