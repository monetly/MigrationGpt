from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from scripts import run_m8_token_experiment as runner
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor


def test_frozen_design_is_exactly_40_development_only_runs() -> None:
    design = runner._load_frozen_design()

    assert design.budgets == (4, 8, 12, 20)
    assert design.seeds == (42, 43, 44, 45, 46)
    assert len(runner._expected_keys(design)) == 40
    assert len(design.calibration_ids) == 6
    assert len(design.training_subsets[4]) == 4
    assert set(design.training_subsets[4]).issubset(design.training_subsets[8])
    assert set(design.training_subsets[8]).issubset(design.training_subsets[12])
    assert set(design.training_subsets[12]).issubset(design.training_subsets[20])
    assert "external_test" not in design.data_path.name


def test_train_and_calibration_commands_enforce_the_data_firewall() -> None:
    design = runner._load_frozen_design()
    output_root = runner.PROJECT_ROOT / "results" / "m8-command-test"
    forbidden = design.benchmark["test_seal"]["artifact"]["path"]

    for model_name in runner.MODEL_NAMES:
        experiment_dir = output_root / model_name
        stage_dir = runner._stage_dir(experiment_dir, model_name)
        train = runner._base_train_command(
            design,
            budget=4,
            seed=42,
            model_name=model_name,
            output_dir=experiment_dir,
            initialization_dir=output_root / "initialization" / model_name,
        )
        calibrate = runner._calibrate_command(
            design,
            model_name=model_name,
            stage_dir=stage_dir,
        )
        combined = " ".join(train + calibrate)
        assert "--development-only" in train
        assert "--development-only" in calibrate
        assert "--sequence-group-column" in train
        assert runner.SEQUENCE_GROUP_COLUMN in train
        assert "--checkpoint-selection-metric" in train
        assert "predictive_loss" in train
        assert "--test-bird-ids" not in train
        assert forbidden not in combined
        assert "evaluate_m8" not in combined

    treatment = runner._base_train_command(
        design,
        budget=4,
        seed=42,
        model_name="tracking_free_birdflow",
        output_dir=output_root / "treatment",
        initialization_dir=output_root / "initialization" / "treatment",
    )
    assert "--strict-birdflow-prior" in treatment
    assert "--fixed-birdflow-prior-scale" in treatment
    assert treatment[treatment.index("--birdflow-transition-weight") + 1] == "0.5"
    assert (
        treatment[treatment.index("--birdflow-prior-scale") + 1]
        == "0.04858735157374206"
    )


def test_paired_initialization_copies_every_common_parameter_exactly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    protocol = {
        "predictor": {
            "model_dim": 16,
            "layers": 1,
            "heads": 4,
            "feedforward_dim": 32,
            "dropout": 0.0,
            "sequence_length": 8,
        },
        "prior": {
            "birdflow_prior_scale": 0.04858735157374206,
            "fixed_birdflow_prior_scale": True,
        },
    }

    class _Prior:
        context_dim = 4

    root = tmp_path / "initialization"
    payload = runner._freeze_paired_initialization(
        root,
        budget=4,
        seed=42,
        protocol=protocol,
        prior=_Prior(),  # type: ignore[arg-type]
    )

    assert payload["budget_birds"] == 4
    assert payload["seed"] == 42
    assert payload["exact_match"] is True
    assert payload["common_parameter_tensors"] > 0
    control = HierarchicalTrajectoryPredictor.from_pretrained(
        root / "observation_only", map_location="cpu"
    )
    treatment = HierarchicalTrajectoryPredictor.from_pretrained(
        root / "tracking_free_birdflow", map_location="cpu"
    )
    control_state = control.state_dict()
    treatment_state = treatment.state_dict()
    assert all(
        torch.equal(control_state[name], treatment_state[name])
        for name in payload["common_parameter_names"]
    )
    resumed = runner._freeze_paired_initialization(
        root,
        budget=4,
        seed=42,
        protocol=protocol,
        prior=_Prior(),  # type: ignore[arg-type]
    )
    assert resumed == payload


def test_training_freeze_key_gate_rejects_partial_matrix() -> None:
    design = runner._load_frozen_design()
    records = [
        {**item, "status": "complete"} for item in design.benchmark["experiment_matrix"]
    ]
    manifest = {"experiments": records[:-1]}

    assert len(runner._completed_keys(manifest)) == 39
    assert runner._completed_keys(manifest) != runner._expected_keys(design)
    manifest["experiments"] = records
    assert runner._completed_keys(manifest) == runner._expected_keys(design)


def test_manifest_replacement_is_unique_and_sorted() -> None:
    manifest: dict[str, object] = {"experiments": []}
    record = {
        "budget_birds": 8,
        "training_seed": 44,
        "model": "observation_only",
        "status": "failed",
    }
    runner._replace_experiment(manifest, record)  # type: ignore[arg-type]
    replacement = {**record, "status": "complete"}
    runner._replace_experiment(manifest, replacement)  # type: ignore[arg-type]

    assert manifest["experiments"] == [replacement]


def test_paired_manifest_detects_checkpoint_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "PROJECT_ROOT", tmp_path)
    checkpoint = tmp_path / "checkpoint.bin"
    checkpoint.write_bytes(b"frozen")
    expected = runner._record(checkpoint)
    checkpoint.write_bytes(b"changed")

    with pytest.raises(RuntimeError, match="record changed"):
        runner._assert_record(expected, checkpoint, "checkpoint")


def test_dry_run_source_has_no_external_test_artifact_constant() -> None:
    source = (runner.PROJECT_ROOT / "scripts/run_m8_token_experiment.py").read_text(
        encoding="utf-8"
    )
    benchmark = json.loads(
        (runner.PROJECT_ROOT / runner.BENCHMARK_PATH).read_text(encoding="utf-8")
    )
    forbidden_name = Path(benchmark["test_seal"]["artifact"]["path"]).name

    assert forbidden_name not in source
