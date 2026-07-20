from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from scripts import freeze_m8_method as freeze


def _documents() -> tuple[dict, dict, dict, dict, dict]:
    protocol = {
        "status": "FROZEN_BEFORE_FIRST_BALD_EAGLE_MODEL_SCORE",
        "reproducibility_and_freeze": {
            "semantic_preprocess": {"required_before_method_freeze": True},
            "commit_sequence": {
                "external_test_may_be_opened_only_after_C_is_committed_and_clean": True
            },
        },
    }
    benchmark = {
        "status": "FROZEN_BEFORE_TRAINING_AND_EXTERNAL_SCORING",
        "experiment_matrix": [{} for _ in range(40)],
        "test_seal": {"performance_labels_scored": False},
        "inputs": [],
    }
    cohort = {"test_lock": {"performance_labels_scored": False}}
    preflight = {
        "status": "PASS_READY_FOR_METHOD_FREEZE_COMMIT",
        "hard_gates": {"semantic_preprocess_reproduction_passed": True},
        "test_seal": {"performance_labels_scored": False},
    }
    semantic = {
        "status": "PASS_SEMANTIC_BIRDFLOW_PREPROCESS_REPRODUCTION",
        "comparison": {"semantic_match": True},
    }
    return protocol, benchmark, cohort, preflight, semantic


def test_method_freeze_seals_all_new_m8_execution_components() -> None:
    required = set(freeze.REQUIRED_SEALED_PATHS)
    assert {
        "scripts/reproduce_m8_birdflow_preprocess.py",
        "scripts/evaluate_m8_token_prediction.py",
        "scripts/analyze_m8_token_results.py",
        "scripts/run_m8_token_experiment.py",
        "scripts/freeze_m8_method.py",
        "tests/test_m8_semantic_reproduction.py",
        "tests/test_m8_evaluator.py",
        "tests/test_m8_method_freeze.py",
    }.issubset(required)
    assert all((freeze.PROJECT_ROOT / path).is_file() for path in required)


def test_method_documents_require_semantic_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocol, benchmark, cohort, preflight, semantic = _documents()
    monkeypatch.setattr(freeze, "_input_record", lambda *_args: {})
    monkeypatch.setattr(freeze, "_assert_record", lambda *_args: None)
    freeze._validate_method_documents(
        protocol=protocol,
        benchmark=benchmark,
        cohort=cohort,
        preflight=preflight,
        semantic=semantic,
    )

    failed = deepcopy(semantic)
    failed["comparison"]["semantic_match"] = False
    with pytest.raises(RuntimeError, match="Semantic preprocessing"):
        freeze._validate_method_documents(
            protocol=protocol,
            benchmark=benchmark,
            cohort=cohort,
            preflight=preflight,
            semantic=failed,
        )


def test_method_freeze_refuses_to_overwrite_existing_manifest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(freeze, "PROJECT_ROOT", tmp_path)
    output = tmp_path / "freeze.json"
    output.write_text("frozen", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Refusing to overwrite"):
        freeze._write_manifest(output, {"status": "FROZEN_BEFORE_TRAINING"})
    assert output.read_text(encoding="utf-8") == "frozen"
