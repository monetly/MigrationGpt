#!/usr/bin/env python3
"""Run or resume the frozen, development-only M8 training experiment.

This process deliberately has no external-test data argument and never opens the
sealed external-test artifact.  It trains and calibrates all 40 checkpoints;
external scoring is a separate post-freeze process.
"""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch

from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_predictor import (
    HierarchicalTrajectoryPredictor,
    TrajectoryPredictorConfig,
)

PROTOCOL_PATH = Path("configs/m8_bald_eagle_paper_protocol.json")
BENCHMARK_PATH = Path("docs/research/M8_BALD_EAGLE_TOKEN_BENCHMARK.json")
COHORT_AUDIT_PATH = Path("docs/research/M8_BALD_EAGLE_COHORT_AUDIT.json")
PREFLIGHT_PATH = Path("docs/research/M8_BALD_EAGLE_METHOD_PREFLIGHT.json")
METHOD_FREEZE_PATH = Path("docs/research/M8_BALD_EAGLE_METHOD_FREEZE.json")
DEVELOPMENT_DATA_PATH = Path("data/derived/m8_bald_eagle_development_tokens.parquet")
BIRDFLOW_PRIOR_PATH = Path("data/derived/m8_bald_eagle_birdflow_s1_prior.npz")
DEFAULT_OUTPUT_ROOT = Path("results/m8_bald_eagle_token_experiment")
DEFAULT_TRAINING_FREEZE_PATH = Path("docs/research/M8_BALD_EAGLE_TRAINING_FREEZE.json")
SPECIES_COLUMN = "birdflow_species"
SEQUENCE_GROUP_COLUMN = "trajectory-segment-id"
BIRD_COLUMN = "individual-local-identifier"
MODEL_NAMES = ("observation_only", "tracking_free_birdflow")


@dataclass(frozen=True)
class FrozenDesign:
    protocol: dict[str, Any]
    benchmark: dict[str, Any]
    cohort: dict[str, Any]
    preflight: dict[str, Any]
    budgets: tuple[int, ...]
    seeds: tuple[int, ...]
    training_subsets: dict[int, tuple[str, ...]]
    calibration_ids: tuple[str, ...]
    data_path: Path
    prior_path: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError as error:
        message = f"M8 artifact must be inside the repository: {path}"
        raise ValueError(message) from error
    return resolved


def _relative(path: str | Path) -> str:
    return str(_repo_path(path).relative_to(PROJECT_ROOT.resolve()))


def _record(path: str | Path) -> dict[str, Any]:
    resolved = _repo_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "path": _relative(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _assert_record(expected: dict[str, Any], path: str | Path, label: str) -> None:
    actual = _record(path)
    expected_core = {
        key: expected[key] for key in ("path", "bytes", "sha256") if key in expected
    }
    if actual != expected_core:
        raise RuntimeError(
            f"Frozen {label} record changed: {actual} != {expected_core}"
        )


def _input_record(document: dict[str, Any], path: str | Path) -> dict[str, Any]:
    relative = _relative(path)
    matches = [item for item in document.get("inputs", []) if item["path"] == relative]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one frozen input record for {relative}")
    return matches[0]


def _read_json(path: str | Path) -> dict[str, Any]:
    return json.loads(_repo_path(path).read_text(encoding="utf-8"))


def _git(*arguments: str) -> str:
    return subprocess.check_output(
        ["git", *arguments], cwd=PROJECT_ROOT, text=True
    ).strip()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path = _repo_path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def _validate_negative_and_positive_gates(
    gates: dict[str, Any], *, negative: set[str], label: str
) -> None:
    for name, value in gates.items():
        expected = name not in negative
        if value is not expected:
            raise RuntimeError(
                f"{label} gate {name!r} must be {expected}, got {value!r}"
            )


def _expected_matrix(
    budgets: tuple[int, ...], seeds: tuple[int, ...]
) -> list[dict[str, Any]]:
    return [
        {"budget_birds": budget, "training_seed": seed, "model": model}
        for budget in budgets
        for seed in seeds
        for model in MODEL_NAMES
    ]


def _load_frozen_design() -> FrozenDesign:
    """Load only method/development artifacts; never touch external-test data."""
    protocol = _read_json(PROTOCOL_PATH)
    benchmark = _read_json(BENCHMARK_PATH)
    cohort = _read_json(COHORT_AUDIT_PATH)
    preflight = _read_json(PREFLIGHT_PATH)

    if protocol.get("status") != "FROZEN_BEFORE_FIRST_BALD_EAGLE_MODEL_SCORE":
        raise RuntimeError("M8 protocol is not frozen before model scoring")
    if benchmark.get("status") != "FROZEN_BEFORE_TRAINING_AND_EXTERNAL_SCORING":
        raise RuntimeError("M8 token benchmark is not frozen before training")
    if preflight.get("status") != "PASS_READY_FOR_METHOD_FREEZE_COMMIT":
        raise RuntimeError("M8 method preflight has not passed")

    _validate_negative_and_positive_gates(
        cohort["hard_gates"],
        negative={"performance_labels_scored"},
        label="cohort",
    )
    _validate_negative_and_positive_gates(
        benchmark["hard_gates"],
        negative={"external_performance_labels_scored"},
        label="benchmark",
    )
    _validate_negative_and_positive_gates(
        preflight["hard_gates"],
        negative={
            "external_test_file_training_access_allowed",
            "performance_labels_scored",
        },
        label="preflight",
    )

    for path, label in (
        (PROTOCOL_PATH, "protocol"),
        (COHORT_AUDIT_PATH, "cohort audit"),
        (PREFLIGHT_PATH, "method preflight"),
    ):
        _assert_record(_input_record(benchmark, path), path, label)

    predictor = protocol["predictor"]
    prior_config = protocol["prior"]
    budgets = tuple(int(item) for item in predictor["nested_training_bird_budgets"])
    seeds = tuple(int(item) for item in predictor["training_seeds"])
    if budgets != (4, 8, 12, 20) or seeds != (42, 43, 44, 45, 46):
        raise RuntimeError("Frozen M8 budget/seed design changed")
    if int(benchmark["expected_checkpoint_count"]) != 40:
        raise RuntimeError("Frozen benchmark does not require exactly 40 checkpoints")
    if benchmark["experiment_matrix"] != _expected_matrix(budgets, seeds):
        raise RuntimeError("Frozen M8 experiment matrix is not the exact 40-run design")
    if benchmark["training_seeds"] != list(seeds):
        raise RuntimeError("Protocol and benchmark training seeds differ")

    benchmark_subsets = benchmark["nested_training_subsets"]
    cohort_subsets = cohort["split"]["nested_training_subsets"]
    if benchmark_subsets != cohort_subsets:
        raise RuntimeError("Benchmark and cohort nested training subsets differ")
    training_subsets: dict[int, tuple[str, ...]] = {}
    previous: set[str] = set()
    for budget in budgets:
        item = benchmark_subsets[str(budget)]
        bird_ids = tuple(str(value) for value in item["pseudonymous_bird_ids"])
        if int(item["birds"]) != budget or len(bird_ids) != budget:
            raise RuntimeError(f"Invalid frozen {budget}-bird subset")
        current = set(bird_ids)
        if previous and not previous.issubset(current):
            raise RuntimeError("M8 training budgets are not nested")
        previous = current
        training_subsets[budget] = bird_ids

    expected_profiles = predictor["expected_training_budget_profiles"]
    if expected_profiles != cohort["split"]["training_budget_profiles"]:
        raise RuntimeError("Protocol and cohort training profiles differ")
    if benchmark["calibration_profile"] != predictor["expected_calibration_profile"]:
        raise RuntimeError("Protocol and benchmark calibration profiles differ")
    if preflight["calibration_profile"] != benchmark["calibration_profile"]:
        raise RuntimeError("Preflight and benchmark calibration profiles differ")

    data_path = _repo_path(DEVELOPMENT_DATA_PATH)
    prior_path = _repo_path(BIRDFLOW_PRIOR_PATH)
    _assert_record(
        preflight["development_training_input"], data_path, "development input"
    )
    _assert_record(
        _input_record(preflight, BIRDFLOW_PRIOR_PATH), prior_path, "strict prior"
    )
    forbidden_path = benchmark["test_seal"]["artifact"]["path"]
    if _relative(data_path) == forbidden_path:
        raise RuntimeError("Development input unexpectedly aliases the external test")
    if benchmark["test_seal"]["training_process_access_allowed"] is not False:
        raise RuntimeError("Benchmark does not forbid training access to the test file")

    frame = pl.read_parquet(data_path)
    required_columns = {
        BIRD_COLUMN,
        "cohort_role",
        SEQUENCE_GROUP_COLUMN,
        SPECIES_COLUMN,
        "spatial_coarse_id",
        "spatial_fine_id",
    }
    missing = required_columns.difference(frame.columns)
    if missing:
        raise RuntimeError(f"Development token input is missing {sorted(missing)}")
    roles = set(str(value) for value in frame["cohort_role"].unique().to_list())
    if roles != {"training", "calibration"}:
        raise RuntimeError(f"Development token input has forbidden roles: {roles}")
    species = set(str(value) for value in frame[SPECIES_COLUMN].unique().to_list())
    if species != {protocol["birdflow_rebuild"]["species_code"]}:
        raise RuntimeError(f"Development input has unexpected species: {species}")
    calibration_frame = frame.filter(pl.col("cohort_role") == "calibration")
    training_frame = frame.filter(pl.col("cohort_role") == "training")
    calibration_ids = tuple(
        sorted(
            str(value) for value in calibration_frame[BIRD_COLUMN].unique().to_list()
        )
    )
    calibration_profile = benchmark["calibration_profile"]
    if calibration_frame.height != int(calibration_profile["rows"]):
        raise RuntimeError("Calibration row count changed")
    if len(calibration_ids) != int(calibration_profile["birds"]):
        raise RuntimeError("Calibration bird count changed")
    observed_training_ids = set(
        str(value) for value in training_frame[BIRD_COLUMN].unique().to_list()
    )
    if observed_training_ids != set(training_subsets[budgets[-1]]):
        raise RuntimeError("Development training IDs differ from frozen 20-bird subset")
    if observed_training_ids.intersection(calibration_ids):
        raise RuntimeError("Development training and calibration birds overlap")

    transition_weight = float(prior_config["abundance_transition_weight"])
    if transition_weight != 0.5:
        raise RuntimeError("Frozen BirdFlow transition weight must be 0.5")
    if float(prior_config["birdflow_prior_scale"]) != 0.04858735157374206:
        raise RuntimeError("Frozen BirdFlow prior scale changed")
    if prior_config["fixed_birdflow_prior_scale"] is not True:
        raise RuntimeError("M8 requires a fixed BirdFlow prior scale")
    prior = BirdFlowPrior.from_npz(
        prior_path,
        strict=True,
        transition_weight=transition_weight,
    )
    if prior.species != (protocol["birdflow_rebuild"]["species_code"],):
        raise RuntimeError("Strict prior species differs from frozen protocol")
    if prior.week_count != 52 or prior.vocabulary_size != 256:
        raise RuntimeError("Strict prior dimensions differ from frozen protocol")
    if not prior.has_transitions:
        raise RuntimeError("M8 treatment requires transition rows")

    return FrozenDesign(
        protocol=protocol,
        benchmark=benchmark,
        cohort=cohort,
        preflight=preflight,
        budgets=budgets,
        seeds=seeds,
        training_subsets=training_subsets,
        calibration_ids=calibration_ids,
        data_path=data_path,
        prior_path=prior_path,
    )


def _predictor_config(
    protocol: dict[str, Any], *, prior: BirdFlowPrior | None
) -> TrajectoryPredictorConfig:
    predictor = protocol["predictor"]
    prior_config = protocol["prior"]
    return TrajectoryPredictorConfig(
        model_dim=int(predictor["model_dim"]),
        num_layers=int(predictor["layers"]),
        num_heads=int(predictor["heads"]),
        feedforward_dim=int(predictor["feedforward_dim"]),
        dropout=float(predictor["dropout"]),
        max_sequence_length=int(predictor["sequence_length"]),
        birdflow_context_dim=(prior.context_dim if prior is not None else 0),
        use_birdflow_context=prior is not None,
        birdflow_prior_scale=(
            float(prior_config["birdflow_prior_scale"])
            if prior is not None
            else TrajectoryPredictorConfig.birdflow_prior_scale
        ),
        learn_birdflow_prior_scale=(
            not bool(prior_config["fixed_birdflow_prior_scale"])
            if prior is not None
            else True
        ),
    )


def _freeze_paired_initialization(
    root: Path,
    *,
    budget: int,
    seed: int,
    protocol: dict[str, Any],
    prior: BirdFlowPrior,
) -> dict[str, Any]:
    manifest_path = root / "paired_initialization.json"
    if manifest_path.is_file():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        _verify_paired_initialization(root, payload)
        if payload["budget_birds"] != budget or payload["seed"] != seed:
            raise RuntimeError("Existing paired initialization belongs to another run")
        return payload

    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    control = HierarchicalTrajectoryPredictor(_predictor_config(protocol, prior=None))
    torch.manual_seed(seed + 10_000)
    treatment = HierarchicalTrajectoryPredictor(
        _predictor_config(protocol, prior=prior)
    )
    control_state = control.state_dict()
    treatment_state = treatment.state_dict()
    common_names = sorted(
        name
        for name, value in control_state.items()
        if name in treatment_state
        and value.shape == treatment_state[name].shape
        and "birdflow" not in name
    )
    if not common_names:
        raise RuntimeError("No shape-compatible paired parameters were found")
    for name in common_names:
        treatment_state[name] = control_state[name].clone()
    treatment.load_state_dict(treatment_state)
    if any(
        not torch.equal(control.state_dict()[name], treatment.state_dict()[name])
        for name in common_names
    ):
        raise RuntimeError("Paired common initialization is not exact")

    control_dir = control.save_pretrained(root / MODEL_NAMES[0])
    treatment_dir = treatment.save_pretrained(root / MODEL_NAMES[1])
    payload = {
        "schema_version": 1,
        "milestone": "M8",
        "budget_birds": budget,
        "seed": seed,
        "common_parameter_tensors": len(common_names),
        "common_parameter_names": common_names,
        "exact_match": True,
        "control_initialization_seed": seed,
        "treatment_only_initialization_seed": seed + 10_000,
        "checkpoints": {
            MODEL_NAMES[0]: [
                _record(control_dir / control.config_name),
                _record(control_dir / control.weights_name),
            ],
            MODEL_NAMES[1]: [
                _record(treatment_dir / treatment.config_name),
                _record(treatment_dir / treatment.weights_name),
            ],
        },
    }
    _atomic_json(manifest_path, payload)
    _verify_paired_initialization(root, payload)
    return payload


def _verify_paired_initialization(root: Path, payload: dict[str, Any]) -> None:
    if payload.get("exact_match") is not True:
        raise RuntimeError("Paired initialization manifest is not exact")
    for model_name in MODEL_NAMES:
        for expected in payload["checkpoints"][model_name]:
            _assert_record(expected, expected["path"], f"{model_name} initialization")
    control = HierarchicalTrajectoryPredictor.from_pretrained(
        root / MODEL_NAMES[0], map_location="cpu"
    )
    treatment = HierarchicalTrajectoryPredictor.from_pretrained(
        root / MODEL_NAMES[1], map_location="cpu"
    )
    control_state = control.state_dict()
    treatment_state = treatment.state_dict()
    common_names = payload["common_parameter_names"]
    if len(common_names) != int(payload["common_parameter_tensors"]):
        raise RuntimeError("Paired initialization tensor count changed")
    if any(
        name not in control_state
        or name not in treatment_state
        or not torch.equal(control_state[name], treatment_state[name])
        for name in common_names
    ):
        raise RuntimeError("Saved paired common initialization is not exact")


def _base_train_command(
    design: FrozenDesign,
    *,
    budget: int,
    seed: int,
    model_name: str,
    output_dir: Path,
    initialization_dir: Path,
) -> list[str]:
    predictor = design.protocol["predictor"]
    prior_config = design.protocol["prior"]
    stage = 1 if model_name == MODEL_NAMES[0] else 2
    command = [
        sys.executable,
        "scripts/train_trajectory_predictor.py",
        "--stage",
        str(stage),
        "--data-path",
        _relative(design.data_path),
        "--output-dir",
        _relative(output_dir),
        "--development-only",
        "--sequence-group-column",
        SEQUENCE_GROUP_COLUMN,
        "--sequence-length",
        str(predictor["sequence_length"]),
        "--stride",
        str(predictor["stride"]),
        "--min-sequence-length",
        str(predictor["min_sequence_length"]),
        "--model-dim",
        str(predictor["model_dim"]),
        "--layers",
        str(predictor["layers"]),
        "--heads",
        str(predictor["heads"]),
        "--feedforward-dim",
        str(predictor["feedforward_dim"]),
        "--dropout",
        str(predictor["dropout"]),
        "--epochs",
        str(predictor["epochs"]),
        "--batch-size",
        str(predictor["batch_size"]),
        "--learning-rate",
        str(predictor["learning_rate"]),
        "--weight-decay",
        str(predictor["weight_decay"]),
        "--grad-clip",
        str(predictor["grad_clip"]),
        "--num-workers",
        str(predictor["num_workers"]),
        "--device",
        "auto",
        "--seed",
        str(seed),
        "--initialize-from",
        _relative(initialization_dir),
        "--checkpoint-selection-metric",
        "predictive_loss",
        "--training-bird-ids",
        *design.training_subsets[budget],
        "--validation-bird-ids",
        *design.calibration_ids,
    ]
    if stage == 2:
        command.extend(
            [
                "--birdflow-prior",
                _relative(design.prior_path),
                "--species-column",
                SPECIES_COLUMN,
                "--strict-birdflow-prior",
                "--birdflow-transition-weight",
                str(prior_config["abundance_transition_weight"]),
                "--birdflow-prior-scale",
                str(prior_config["birdflow_prior_scale"]),
                "--fixed-birdflow-prior-scale",
            ]
        )
    return command


def _calibrate_command(
    design: FrozenDesign,
    *,
    model_name: str,
    stage_dir: Path,
) -> list[str]:
    predictor = design.protocol["predictor"]
    command = [
        sys.executable,
        "scripts/calibrate_trajectory_predictor.py",
        "--stage-dir",
        _relative(stage_dir),
        "--data-path",
        _relative(design.data_path),
        "--source-checkpoint-name",
        "best",
        "--output-checkpoint-name",
        "calibrated",
        "--batch-size",
        str(predictor["batch_size"]),
        "--num-workers",
        str(predictor["num_workers"]),
        "--device",
        "auto",
        "--development-only",
    ]
    if model_name == MODEL_NAMES[1]:
        command.extend(
            [
                "--birdflow-prior",
                _relative(design.prior_path),
                "--species-column",
                SPECIES_COLUMN,
            ]
        )
    return command


def _run(command: list[str], log_path: Path) -> None:
    log_path = _repo_path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n[{datetime.now(timezone.utc).isoformat()}] {' '.join(command)}\n")
        log.flush()
        subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def _stage_dir(experiment_dir: Path, model_name: str) -> Path:
    return experiment_dir / ("stage_1" if model_name == MODEL_NAMES[0] else "stage_2")


def _training_artifacts_ready(stage_dir: Path) -> bool:
    return all(
        path.is_file()
        for path in (
            stage_dir / "training_metrics.json",
            stage_dir / "best" / "trajectory_predictor_config.json",
            stage_dir / "best" / "trajectory_predictor.pt",
        )
    )


def _calibration_artifacts_ready(stage_dir: Path) -> bool:
    return all(
        path.is_file()
        for path in (
            stage_dir / "calibration_metrics.json",
            stage_dir / "calibrated" / "trajectory_predictor_config.json",
            stage_dir / "calibrated" / "trajectory_predictor.pt",
        )
    )


def _validate_experiment(
    design: FrozenDesign,
    *,
    budget: int,
    seed: int,
    model_name: str,
    experiment_dir: Path,
) -> dict[str, Any]:
    stage = 1 if model_name == MODEL_NAMES[0] else 2
    stage_dir = _stage_dir(experiment_dir, model_name)
    if not _training_artifacts_ready(stage_dir):
        raise RuntimeError(f"Incomplete training artifacts: {stage_dir}")
    if not _calibration_artifacts_ready(stage_dir):
        raise RuntimeError(f"Incomplete calibration artifacts: {stage_dir}")
    training_path = stage_dir / "training_metrics.json"
    calibration_path = stage_dir / "calibration_metrics.json"
    training = json.loads(training_path.read_text(encoding="utf-8"))
    calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    expected_profile = design.protocol["predictor"][
        "expected_training_budget_profiles"
    ][str(budget)]
    calibration_profile = design.benchmark["calibration_profile"]
    expected_training_ids = sorted(design.training_subsets[budget])
    expected_calibration_ids = sorted(design.calibration_ids)

    checks = {
        "stage": training.get("stage") == stage,
        "seed": training.get("seed") == seed,
        "development_only": training.get("development_only") is True,
        "sequence_group": training.get("sequence_group_column")
        == SEQUENCE_GROUP_COLUMN,
        "selection_metric": training.get("checkpoint_selection_metric")
        == "predictive_loss",
        "training_ids": training.get("training_bird_ids") == expected_training_ids,
        "calibration_ids": training.get("validation_bird_ids")
        == expected_calibration_ids,
        "test_ids_empty": training.get("test_bird_ids") == [],
        "test_rows_zero": training.get("test_rows") == 0,
        "test_birds_zero": training.get("test_birds") == 0,
        "training_rows": training.get("training_rows") == int(expected_profile["rows"]),
        "training_windows": training.get("training_windows")
        == int(expected_profile["predictor_windows"]),
        "calibration_rows": training.get("validation_rows")
        == int(calibration_profile["rows"]),
        "calibration_windows": training.get("validation_windows")
        == int(calibration_profile["windows"]),
        "calibration_ids_reused": calibration.get("calibration_bird_ids")
        == expected_calibration_ids,
        "calibration_test_ids_empty": calibration.get("test_bird_ids_excluded") == [],
        "calibration_rows_exact": calibration.get("calibration_rows")
        == int(calibration_profile["rows"]),
        "calibration_windows_exact": calibration.get("calibration_windows")
        == int(calibration_profile["windows"]),
    }
    if stage == 2:
        prior_config = design.protocol["prior"]
        checks.update(
            {
                "strict_prior": training.get("strict_birdflow_prior") is True,
                "transition_weight": training.get("birdflow_transition_weight")
                == float(prior_config["abundance_transition_weight"]),
                "fixed_prior_scale": training.get("learn_birdflow_prior_scale")
                is False,
                "prior_scale_initial": training.get("birdflow_prior_scale_initial")
                == float(prior_config["birdflow_prior_scale"]),
                "prior_scale_final": abs(
                    float(training.get("birdflow_prior_scale_final", float("nan")))
                    - float(prior_config["birdflow_prior_scale"])
                )
                <= 1e-8,
            }
        )
    failed = sorted(name for name, passed in checks.items() if not passed)
    if failed:
        raise RuntimeError(
            f"M8 run budget={budget} seed={seed} model={model_name} "
            f"failed frozen checks: {failed}"
        )

    model = HierarchicalTrajectoryPredictor.from_pretrained(
        stage_dir / "calibrated", map_location="cpu"
    )
    bounds = design.benchmark["temperature_calibration"]["temperature_bounds_inclusive"]
    low, high = float(bounds[0]), float(bounds[1])
    if not (
        low <= float(model.config.coarse_temperature) <= high
        and low <= float(model.config.fine_temperature) <= high
    ):
        raise RuntimeError("Calibrated checkpoint temperatures violate frozen bounds")

    return {
        "budget_birds": budget,
        "training_seed": seed,
        "model": model_name,
        "status": "complete",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "development_only": True,
        "external_test_scored": False,
        "training_metrics": _record(training_path),
        "calibration_metrics": _record(calibration_path),
        "calibrated_checkpoint": [
            _record(stage_dir / "calibrated" / model.config_name),
            _record(stage_dir / "calibrated" / model.weights_name),
        ],
    }


def _experiment_key(item: dict[str, Any]) -> tuple[int, int, str]:
    return (
        int(item["budget_birds"]),
        int(item["training_seed"]),
        str(item["model"]),
    )


def _expected_keys(design: FrozenDesign) -> set[tuple[int, int, str]]:
    return {
        (budget, seed, model)
        for budget in design.budgets
        for seed in design.seeds
        for model in MODEL_NAMES
    }


def _completed_keys(manifest: dict[str, Any]) -> set[tuple[int, int, str]]:
    return {
        _experiment_key(item)
        for item in manifest.get("experiments", [])
        if item.get("status") == "complete"
    }


def _assert_completed_record_unchanged(
    frozen: dict[str, Any], current: dict[str, Any]
) -> None:
    for key in (
        "budget_birds",
        "training_seed",
        "model",
        "status",
        "development_only",
        "external_test_scored",
        "training_metrics",
        "calibration_metrics",
        "calibrated_checkpoint",
    ):
        if frozen.get(key) != current.get(key):
            raise RuntimeError(f"Completed M8 artifact changed after manifest: {key}")


def _replace_experiment(manifest: dict[str, Any], record: dict[str, Any]) -> None:
    key = _experiment_key(record)
    experiments = [
        item for item in manifest.get("experiments", []) if _experiment_key(item) != key
    ]
    experiments.append(record)
    manifest["experiments"] = sorted(experiments, key=_experiment_key)


def _validate_method_freeze(path: Path) -> dict[str, Any]:
    if _git("status", "--porcelain"):
        raise RuntimeError("M8 formal training requires a clean worktree")
    freeze = _read_json(path)
    if freeze.get("status") != "FROZEN_BEFORE_TRAINING":
        raise RuntimeError("M8 method-freeze status is not FROZEN_BEFORE_TRAINING")
    source_commit = str(freeze.get("source_commit", ""))
    if not source_commit or _git("rev-parse", "HEAD^") != source_commit:
        raise RuntimeError("Method freeze must seal the parent of the current commit")
    changed = set(
        filter(None, _git("diff", "--name-only", f"{source_commit}..HEAD").splitlines())
    )
    if changed != {_relative(path)}:
        raise RuntimeError("The method-freeze commit must change only its own manifest")
    relative_freeze = _relative(path)
    _git("ls-files", "--error-unmatch", relative_freeze)
    committed_blob = subprocess.check_output(
        ["git", "show", f"HEAD:{relative_freeze}"], cwd=PROJECT_ROOT
    )
    if hashlib.sha256(committed_blob).hexdigest() != _sha256(path):
        raise RuntimeError("Method-freeze file differs from its committed HEAD blob")
    sealed_items = freeze.get("sealed_files", [])
    sealed = {item["path"]: item for item in sealed_items}
    if len(sealed) != len(sealed_items):
        raise RuntimeError("Method freeze contains duplicate sealed file records")
    required = {
        _relative(PROTOCOL_PATH),
        _relative(BENCHMARK_PATH),
        _relative(COHORT_AUDIT_PATH),
        _relative(PREFLIGHT_PATH),
        _relative(Path(__file__)),
        "scripts/evaluate_m8_token_prediction.py",
        "scripts/reproduce_m8_birdflow_preprocess.py",
        "scripts/freeze_m8_method.py",
        "scripts/analyze_m8_token_results.py",
        "scripts/train_trajectory_predictor.py",
        "scripts/calibrate_trajectory_predictor.py",
        "scripts/build_geographic_grid_tokenizer.py",
        "scripts/encode_kronos_spatial.py",
        "scripts/prepare_birdflow_prior.py",
        "src/models/birdflow.py",
        "src/models/kronos_spatial.py",
        "src/models/trajectory_prediction_data.py",
        "src/models/trajectory_predictor.py",
        "tests/test_m8_runner.py",
        "tests/test_m8_evaluator.py",
        "tests/test_m8_semantic_reproduction.py",
        "tests/test_m8_method_freeze.py",
        "tests/test_m8_analysis.py",
        "tests/test_kronos_spatial.py",
        "tests/test_trajectory_predictor.py",
    }
    missing = required.difference(sealed)
    if missing:
        raise RuntimeError(f"Method freeze omits runtime files: {sorted(missing)}")
    for relative in sorted(sealed):
        _assert_record(sealed[relative], relative, "method-freeze file")
    return freeze


def _new_manifest(
    design: FrozenDesign, *, method_freeze_path: Path, output_root: Path
) -> dict[str, Any]:
    return {
        "schema_version": 1,
        "milestone": "M8",
        "status": "training_incomplete",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": _git("rev-parse", "HEAD"),
        "output_root": _relative(output_root),
        "data_firewall": {
            "development_only": True,
            "external_test_file_opened": False,
            "external_scoring_in_this_process": False,
        },
        "inputs": [
            _record(PROTOCOL_PATH),
            _record(BENCHMARK_PATH),
            _record(COHORT_AUDIT_PATH),
            _record(PREFLIGHT_PATH),
            _record(method_freeze_path),
            _record(design.data_path),
            _record(design.prior_path),
        ],
        "expected_checkpoint_count": 40,
        "experiments": [],
    }


def _load_or_create_manifest(
    path: Path,
    *,
    design: FrozenDesign,
    method_freeze_path: Path,
    output_root: Path,
) -> dict[str, Any]:
    current = _new_manifest(
        design, method_freeze_path=method_freeze_path, output_root=output_root
    )
    if not path.is_file():
        _atomic_json(path, current)
        return current
    previous = json.loads(path.read_text(encoding="utf-8"))
    for key in (
        "schema_version",
        "milestone",
        "source_commit",
        "output_root",
        "data_firewall",
        "inputs",
        "expected_checkpoint_count",
    ):
        if previous.get(key) != current.get(key):
            raise RuntimeError(f"Existing M8 run manifest disagrees on {key}")
    keys = [_experiment_key(item) for item in previous.get("experiments", [])]
    if len(keys) != len(set(keys)):
        raise RuntimeError("Existing M8 run manifest has duplicate experiments")
    if not set(keys).issubset(_expected_keys(design)):
        raise RuntimeError("Existing M8 run manifest contains an unfrozen experiment")
    return previous


def _write_training_freeze(
    path: Path,
    *,
    design: FrozenDesign,
    manifest_path: Path,
    manifest: dict[str, Any],
    output_root: Path,
    method_freeze_path: Path,
) -> dict[str, Any]:
    expected_keys = _expected_keys(design)
    if _completed_keys(manifest) != expected_keys:
        raise RuntimeError("Training freeze requires all exact 40 checkpoints")
    if len(manifest["experiments"]) != 40:
        raise RuntimeError("Training freeze refuses duplicate or extra checkpoints")

    initialization_records: list[dict[str, Any]] = []
    for budget in design.budgets:
        for seed in design.seeds:
            root = output_root / f"budget_{budget}" / f"seed_{seed}" / "initialization"
            init_path = root / "paired_initialization.json"
            payload = json.loads(init_path.read_text(encoding="utf-8"))
            _verify_paired_initialization(root, payload)
            initialization_records.append(_record(init_path))

    experiments: list[dict[str, Any]] = []
    for frozen_item in design.benchmark["experiment_matrix"]:
        key = _experiment_key(frozen_item)
        matches = [
            item for item in manifest["experiments"] if _experiment_key(item) == key
        ]
        if len(matches) != 1 or matches[0].get("status") != "complete":
            raise RuntimeError(f"Missing completed frozen experiment: {key}")
        item = matches[0]
        for record_key in (
            "training_metrics",
            "calibration_metrics",
        ):
            _assert_record(item[record_key], item[record_key]["path"], record_key)
        for checkpoint_record in item["calibrated_checkpoint"]:
            _assert_record(
                checkpoint_record,
                checkpoint_record["path"],
                "calibrated checkpoint",
            )
        experiments.append(
            {
                key: item[key]
                for key in (
                    "budget_birds",
                    "training_seed",
                    "model",
                    "development_only",
                    "external_test_scored",
                    "training_metrics",
                    "calibration_metrics",
                    "calibrated_checkpoint",
                )
            }
        )

    payload = {
        "schema_version": 1,
        "milestone": "M8",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "ALL_40_CHECKPOINTS_FROZEN_BEFORE_EXTERNAL_SCORING",
        "paper_eligible": False,
        "source_commit": _git("rev-parse", "HEAD"),
        "expected_checkpoint_count": 40,
        "actual_checkpoint_count": len(experiments),
        "inputs": [
            _record(PROTOCOL_PATH),
            _record(BENCHMARK_PATH),
            _record(COHORT_AUDIT_PATH),
            _record(PREFLIGHT_PATH),
            _record(method_freeze_path),
            _record(manifest_path),
            _record(design.data_path),
            _record(design.prior_path),
        ],
        "paired_initializations": initialization_records,
        "experiments": experiments,
        "hard_gates": {
            "exact_forty_checkpoint_matrix_complete": True,
            "paired_initializations_exact": True,
            "development_only_training_and_calibration": True,
            "external_test_file_opened": False,
            "external_performance_scored": False,
            "partial_result_review_allowed": False,
        },
        "note": (
            "This report contains artifact identities only. External-test scoring "
            "must remain disabled until this complete training freeze is committed."
        ),
    }
    if path.is_file():
        previous = json.loads(path.read_text(encoding="utf-8"))
        comparable = dict(previous)
        comparable.pop("created_at", None)
        expected = dict(payload)
        expected.pop("created_at", None)
        if comparable != expected:
            raise RuntimeError("Existing M8 training freeze disagrees with artifacts")
        return previous
    _atomic_json(path, payload)
    return payload


def _mark_failed(
    manifest: dict[str, Any], *, budget: int, seed: int, model: str, error: Exception
) -> None:
    _replace_experiment(
        manifest,
        {
            "budget_birds": budget,
            "training_seed": seed,
            "model": model,
            "status": "failed",
            "failed_at": datetime.now(timezone.utc).isoformat(),
            "error_type": type(error).__name__,
            "error": str(error),
            "external_test_scored": False,
        },
    )


def _selected(
    values: list[int] | None, frozen: tuple[int, ...], label: str
) -> set[int]:
    if values is None:
        return set(frozen)
    selected = set(values)
    unknown = selected.difference(frozen)
    if unknown:
        raise ValueError(f"Unknown frozen {label}: {sorted(unknown)}")
    return selected


def _print_dry_run(
    design: FrozenDesign,
    *,
    output_root: Path,
    budgets: set[int],
    seeds: set[int],
) -> None:
    count = 0
    for budget in design.budgets:
        if budget not in budgets:
            continue
        for seed in design.seeds:
            if seed not in seeds:
                continue
            pair_root = output_root / f"budget_{budget}" / f"seed_{seed}"
            for model_name in MODEL_NAMES:
                experiment_dir = pair_root / model_name
                stage_dir = _stage_dir(experiment_dir, model_name)
                print(
                    "TRAIN",
                    " ".join(
                        _base_train_command(
                            design,
                            budget=budget,
                            seed=seed,
                            model_name=model_name,
                            output_dir=experiment_dir,
                            initialization_dir=pair_root
                            / "initialization"
                            / model_name,
                        )
                    ),
                )
                print(
                    "CALIBRATE",
                    " ".join(
                        _calibrate_command(
                            design, model_name=model_name, stage_dir=stage_dir
                        )
                    ),
                )
                count += 1
    print(f"DRY RUN: planned {count} of 40 frozen checkpoints; no files written")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--method-freeze", type=Path, default=METHOD_FREEZE_PATH)
    parser.add_argument(
        "--training-freeze", type=Path, default=DEFAULT_TRAINING_FREEZE_PATH
    )
    parser.add_argument("--budgets", nargs="*", type=int)
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate frozen inputs and print commands without writing or training.",
    )
    args = parser.parse_args()

    design = _load_frozen_design()
    output_root = _repo_path(args.output_root)
    selected_budgets = _selected(args.budgets, design.budgets, "budgets")
    selected_seeds = _selected(args.seeds, design.seeds, "seeds")
    if args.dry_run:
        _print_dry_run(
            design,
            output_root=output_root,
            budgets=selected_budgets,
            seeds=selected_seeds,
        )
        return

    method_freeze_path = _repo_path(args.method_freeze)
    _validate_method_freeze(method_freeze_path)
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "run_manifest.json"
    manifest = _load_or_create_manifest(
        manifest_path,
        design=design,
        method_freeze_path=method_freeze_path,
        output_root=output_root,
    )

    prior = BirdFlowPrior.from_npz(
        design.prior_path,
        strict=True,
        transition_weight=float(
            design.protocol["prior"]["abundance_transition_weight"]
        ),
    )
    for budget in design.budgets:
        if budget not in selected_budgets:
            continue
        for seed in design.seeds:
            if seed not in selected_seeds:
                continue
            pair_root = output_root / f"budget_{budget}" / f"seed_{seed}"
            initialization_root = pair_root / "initialization"
            initialization = _freeze_paired_initialization(
                initialization_root,
                budget=budget,
                seed=seed,
                protocol=design.protocol,
                prior=prior,
            )
            if initialization["exact_match"] is not True:
                raise RuntimeError("Paired initialization is not exact")
            for model_name in MODEL_NAMES:
                key = (budget, seed, model_name)
                completed = {
                    _experiment_key(item): item
                    for item in manifest.get("experiments", [])
                    if item.get("status") == "complete"
                }
                experiment_dir = pair_root / model_name
                if key in completed:
                    current = _validate_experiment(
                        design,
                        budget=budget,
                        seed=seed,
                        model_name=model_name,
                        experiment_dir=experiment_dir,
                    )
                    _assert_completed_record_unchanged(completed[key], current)
                    print(
                        f"SKIP complete: budget={budget} seed={seed} model={model_name}"
                    )
                    continue
                stage_dir = _stage_dir(experiment_dir, model_name)
                try:
                    if not _training_artifacts_ready(stage_dir):
                        _run(
                            _base_train_command(
                                design,
                                budget=budget,
                                seed=seed,
                                model_name=model_name,
                                output_dir=experiment_dir,
                                initialization_dir=initialization_root / model_name,
                            ),
                            experiment_dir / "train.log",
                        )
                    if not _calibration_artifacts_ready(stage_dir):
                        _run(
                            _calibrate_command(
                                design,
                                model_name=model_name,
                                stage_dir=stage_dir,
                            ),
                            experiment_dir / "calibrate.log",
                        )
                    record = _validate_experiment(
                        design,
                        budget=budget,
                        seed=seed,
                        model_name=model_name,
                        experiment_dir=experiment_dir,
                    )
                    record["paired_initialization_exact"] = True
                    _replace_experiment(manifest, record)
                    _atomic_json(manifest_path, manifest)
                except Exception as error:
                    _mark_failed(
                        manifest,
                        budget=budget,
                        seed=seed,
                        model=model_name,
                        error=error,
                    )
                    _atomic_json(manifest_path, manifest)
                    raise

    complete_count = len(_completed_keys(manifest))
    manifest["status"] = (
        "training_complete" if complete_count == 40 else "training_incomplete"
    )
    manifest["completed_checkpoint_count"] = complete_count
    _atomic_json(manifest_path, manifest)
    if complete_count == 40:
        _write_training_freeze(
            _repo_path(args.training_freeze),
            design=design,
            manifest_path=manifest_path,
            manifest=manifest,
            output_root=output_root,
            method_freeze_path=method_freeze_path,
        )
        print("All 40 M8 checkpoints are calibrated and frozen before scoring")
    else:
        print(
            f"Completed {complete_count}/40 M8 checkpoints; "
            "training freeze was not generated"
        )


if __name__ == "__main__":
    main()
