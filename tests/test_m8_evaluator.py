from __future__ import annotations

import inspect
import sys
from pathlib import Path

import polars as pl
import pytest
import torch

from scripts import evaluate_m8_token_prediction as evaluator


def _benchmark() -> dict:
    matrix = [
        {"budget_birds": budget, "training_seed": seed, "model": model}
        for budget in (4, 8, 12, 20)
        for seed in (42, 43, 44, 45, 46)
        for model in evaluator.MODEL_NAMES
    ]
    gaps = []
    for bird_index in range(7):
        bird = f"m8-{bird_index:016x}"
        for horizon in (1, 2, 4, 8):
            gaps.append(
                {
                    "bird_id": bird,
                    "gap_steps": horizon,
                    "left_anchor_index": 0,
                    "first_hidden_index": 1,
                    "last_hidden_index": horizon,
                    "right_anchor_index": horizon + 1,
                    "hidden_event_ids": [
                        f"m8o-{bird_index}-{index}" for index in range(1, horizon + 1)
                    ],
                }
            )
    return {
        "expected_checkpoint_count": 40,
        "experiment_matrix": matrix,
        "continuous_gap_masks": gaps,
    }


def _external_frame() -> pl.DataFrame:
    rows = []
    for bird_index in range(7):
        for index in range(10):
            rows.append(
                {
                    evaluator.BIRD_COLUMN: f"m8-{bird_index:016x}",
                    "timestamp": f"2026-01-{index + 1:02d}T00:00:00",
                    evaluator.OBSERVATION_COLUMN: f"m8o-{bird_index}-{index}",
                    evaluator.MANIPULATION_COLUMN: (
                        "none" if bird_index < 4 else "reintroduction"
                    ),
                }
            )
    return pl.DataFrame(rows).with_columns(
        pl.col("timestamp").str.to_datetime(strict=True)
    )


def test_frozen_matrix_and_gap_design_imply_exactly_8400_rows() -> None:
    benchmark = _benchmark()
    assert len(evaluator._expected_experiment_keys(benchmark)) == 40
    hidden_tokens = sum(
        len(gap["hidden_event_ids"])
        for gap in benchmark["continuous_gap_masks"]
    )
    assert hidden_tokens == 7 * 15
    assert (
        40 * hidden_tokens * len(evaluator.LEVELS)
        == evaluator.EXPECTED_TOKEN_RECORDS
    )


def test_scoring_groups_reject_observation_id_drift() -> None:
    benchmark = _benchmark()
    frame = _external_frame()
    groups = evaluator._scoring_groups(frame, benchmark)
    assert len(groups) == 7

    benchmark["continuous_gap_masks"][0]["hidden_event_ids"] = ["changed"]
    with pytest.raises(RuntimeError, match="observation IDs drifted"):
        evaluator._scoring_groups(frame, benchmark)


def test_token_metrics_are_complete_and_finite() -> None:
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    targets = torch.tensor([0, 1])
    rows = evaluator._token_metric_rows(
        logits,
        targets,
        experiment=(4, 42, "observation_only"),
        level="S1",
        bird_id="m8-bird",
        manipulation_group="none",
        gap_steps=2,
        observation_ids=["one", "two"],
    )
    assert len(rows) == 2
    assert [row["gap_token_offset"] for row in rows] == [1, 2]
    assert all(row["correct"] for row in rows)
    assert all(0.0 < row["target_probability"] < 1.0 for row in rows)
    assert all(row["nll"] > 0.0 for row in rows)
    assert all(row["brier_score"] >= 0.0 for row in rows)


def test_formal_gate_runs_before_external_parquet_loader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened = False

    def fail_gate(_path: Path) -> evaluator.EvaluationGate:
        raise RuntimeError("blocked before C")

    def open_frame(_gate: evaluator.EvaluationGate) -> tuple[Path, pl.DataFrame]:
        nonlocal opened
        opened = True
        raise AssertionError("external test must remain unopened")

    monkeypatch.setattr(evaluator, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(evaluator, "_validate_formal_gate", fail_gate)
    monkeypatch.setattr(evaluator, "_load_external_frame", open_frame)
    monkeypatch.setattr(
        sys,
        "argv",
        ["evaluate_m8_token_prediction.py", "--output", "evaluation.json"],
    )
    with pytest.raises(RuntimeError, match="blocked before C"):
        evaluator.main()
    assert opened is False
    source = inspect.getsource(evaluator.main)
    assert source.index("_validate_formal_gate") < source.index("_load_external_frame")


def test_atomic_output_refuses_to_overwrite_completed_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(evaluator, "PROJECT_ROOT", tmp_path)
    output = tmp_path / "evaluation.json"
    output.write_text("frozen", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        evaluator._atomic_json(output, {"status": "complete"})
    assert output.read_text(encoding="utf-8") == "frozen"
