#!/usr/bin/env python3
"""Score all frozen M8 checkpoints once, after the committed training freeze.

This executable has no subset flags. It validates the A -> B -> C commit chain
and every checkpoint record before it first opens the external-test parquet.
The complete 8,400-row paired token result is assembled in memory and written
atomically; failures leave no partial evaluation artifact.
"""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from torch import Tensor
from torch.nn import functional as F

from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_prediction_data import (
    PredictionColumns,
    TrajectoryPredictionDataset,
)
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor

PROTOCOL_PATH = Path("configs/m8_bald_eagle_paper_protocol.json")
BENCHMARK_PATH = Path("docs/research/M8_BALD_EAGLE_TOKEN_BENCHMARK.json")
COHORT_AUDIT_PATH = Path("docs/research/M8_BALD_EAGLE_COHORT_AUDIT.json")
PREFLIGHT_PATH = Path("docs/research/M8_BALD_EAGLE_METHOD_PREFLIGHT.json")
METHOD_FREEZE_PATH = Path("docs/research/M8_BALD_EAGLE_METHOD_FREEZE.json")
TRAINING_FREEZE_PATH = Path("docs/research/M8_BALD_EAGLE_TRAINING_FREEZE.json")
BIRDFLOW_PRIOR_PATH = Path("data/derived/m8_bald_eagle_birdflow_s1_prior.npz")
DEFAULT_OUTPUT_PATH = Path(
    "results/paper/m8/M8_BALD_EAGLE_EXTERNAL_EVALUATION.json"
)
MODEL_NAMES = ("observation_only", "tracking_free_birdflow")
BIRD_COLUMN = "individual-local-identifier"
OBSERVATION_COLUMN = "m8_observation_id"
MANIPULATION_COLUMN = "manipulation_group"
SPECIES_COLUMN = "birdflow_species"
LEVELS = ("S1", "S2")
EXPECTED_TOKEN_RECORDS = 8_400


@dataclass(frozen=True)
class EvaluationGate:
    head_commit: str
    source_commit: str
    protocol: dict[str, Any]
    benchmark: dict[str, Any]
    cohort: dict[str, Any]
    preflight: dict[str, Any]
    method_freeze: dict[str, Any]
    training_freeze: dict[str, Any]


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
        "path": _relative(expected.get("path", path)),
        "bytes": int(expected["bytes"]),
        "sha256": str(expected["sha256"]),
    }
    if actual != expected_core:
        raise RuntimeError(f"Frozen {label} changed: {actual} != {expected_core}")


def _read_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(_repo_path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return payload


def _git(*arguments: str) -> str:
    return subprocess.check_output(
        ["git", *arguments], cwd=PROJECT_ROOT, text=True
    ).strip()


def _input_record(document: dict[str, Any], path: str | Path) -> dict[str, Any]:
    relative = _relative(path)
    matches = [
        item
        for item in document.get("inputs", [])
        if _relative(str(item["path"])) == relative
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one frozen input record for {relative}")
    return matches[0]


def _expected_experiment_keys(
    benchmark: dict[str, Any],
) -> list[tuple[int, int, str]]:
    keys = [
        (
            int(item["budget_birds"]),
            int(item["training_seed"]),
            str(item["model"]),
        )
        for item in benchmark["experiment_matrix"]
    ]
    expected = [
        (budget, seed, model)
        for budget in (4, 8, 12, 20)
        for seed in (42, 43, 44, 45, 46)
        for model in MODEL_NAMES
    ]
    if keys != expected or len(keys) != 40 or len(set(keys)) != 40:
        raise RuntimeError("Benchmark is not the exact ordered 40-checkpoint matrix")
    if int(benchmark.get("expected_checkpoint_count", -1)) != 40:
        raise RuntimeError("Benchmark checkpoint count changed")
    return keys


def _validate_boolean_gates(
    gates: dict[str, Any], *, false_gates: set[str], label: str
) -> None:
    for name, value in gates.items():
        expected = name not in false_gates
        if value is not expected:
            raise RuntimeError(
                f"{label} gate {name!r} must be {expected}, got {value!r}"
            )


def _validate_manifest_commit(
    *, path: Path, source_commit: str, head_commit: str, label: str
) -> None:
    if _git("rev-parse", f"{head_commit}^") != source_commit:
        raise RuntimeError(f"{label} must seal the parent of its commit")
    changed = set(
        filter(
            None,
            _git("diff", "--name-only", f"{source_commit}..{head_commit}").splitlines(),
        )
    )
    if changed != {_relative(path)}:
        raise RuntimeError(f"{label} commit must change only {_relative(path)}")
    relative = _relative(path)
    _git("ls-files", "--error-unmatch", relative)
    committed = subprocess.check_output(
        ["git", "show", f"{head_commit}:{relative}"], cwd=PROJECT_ROOT
    )
    if hashlib.sha256(committed).hexdigest() != _sha256(_repo_path(path)):
        raise RuntimeError(f"{label} differs from its committed blob")


def _checkpoint_directory(experiment: dict[str, Any]) -> Path:
    records = experiment.get("calibrated_checkpoint")
    if not isinstance(records, list) or len(records) != 2:
        raise RuntimeError("Each frozen experiment requires two checkpoint files")
    for record in records:
        _assert_record(record, str(record["path"]), "calibrated checkpoint")
    paths = [_repo_path(str(record["path"])) for record in records]
    parents = {path.parent for path in paths}
    names = {path.name for path in paths}
    expected_names = {
        HierarchicalTrajectoryPredictor.config_name,
        HierarchicalTrajectoryPredictor.weights_name,
    }
    if len(parents) != 1 or names != expected_names:
        raise RuntimeError("Frozen calibrated checkpoint file set is malformed")
    return parents.pop()


def _validate_training_matrix(
    training_freeze: dict[str, Any], benchmark: dict[str, Any]
) -> dict[tuple[int, int, str], dict[str, Any]]:
    expected = _expected_experiment_keys(benchmark)
    experiments = training_freeze.get("experiments")
    if not isinstance(experiments, list) or len(experiments) != 40:
        raise RuntimeError("Training freeze must contain exactly 40 experiments")
    observed = [
        (
            int(item["budget_birds"]),
            int(item["training_seed"]),
            str(item["model"]),
        )
        for item in experiments
    ]
    if observed != expected or len(set(observed)) != 40:
        raise RuntimeError("Training freeze matrix differs from the benchmark")
    by_key: dict[tuple[int, int, str], dict[str, Any]] = {}
    for key, item in zip(observed, experiments, strict=True):
        if item.get("development_only") is not True:
            raise RuntimeError(f"Checkpoint was not development-only: {key}")
        if item.get("external_test_scored") is not False:
            raise RuntimeError(f"Checkpoint was already externally scored: {key}")
        for record_name in ("training_metrics", "calibration_metrics"):
            record = item[record_name]
            _assert_record(record, str(record["path"]), record_name)
        _checkpoint_directory(item)
        by_key[key] = item
    return by_key


def _validate_formal_gate(training_freeze_path: Path) -> EvaluationGate:
    """Validate the complete commit/checkpoint gate without opening test data."""
    if _git("status", "--porcelain"):
        raise RuntimeError("M8 external evaluation requires a clean worktree")
    head_commit = _git("rev-parse", "HEAD")
    training_freeze = _read_json(training_freeze_path)
    if (
        training_freeze.get("status")
        != "ALL_40_CHECKPOINTS_FROZEN_BEFORE_EXTERNAL_SCORING"
    ):
        raise RuntimeError("Training freeze is not complete before external scoring")
    source_commit = str(training_freeze.get("source_commit", ""))
    if not source_commit:
        raise RuntimeError("Training freeze has no source commit")
    _validate_manifest_commit(
        path=training_freeze_path,
        source_commit=source_commit,
        head_commit=head_commit,
        label="training-freeze C",
    )
    _validate_boolean_gates(
        training_freeze["hard_gates"],
        false_gates={
            "external_test_file_opened",
            "external_performance_scored",
            "partial_result_review_allowed",
        },
        label="training freeze",
    )

    protocol = _read_json(PROTOCOL_PATH)
    benchmark = _read_json(BENCHMARK_PATH)
    cohort = _read_json(COHORT_AUDIT_PATH)
    preflight = _read_json(PREFLIGHT_PATH)
    method_freeze = _read_json(METHOD_FREEZE_PATH)
    for path, document, label in (
        (PROTOCOL_PATH, protocol, "protocol"),
        (BENCHMARK_PATH, benchmark, "benchmark"),
        (COHORT_AUDIT_PATH, cohort, "cohort audit"),
        (PREFLIGHT_PATH, preflight, "method preflight"),
        (METHOD_FREEZE_PATH, method_freeze, "method freeze"),
    ):
        del document
        _assert_record(
            _input_record(training_freeze, path), path, f"training-freeze {label}"
        )
    if protocol.get("status") != "FROZEN_BEFORE_FIRST_BALD_EAGLE_MODEL_SCORE":
        raise RuntimeError("M8 protocol is not frozen")
    if benchmark.get("status") != "FROZEN_BEFORE_TRAINING_AND_EXTERNAL_SCORING":
        raise RuntimeError("M8 benchmark is not frozen")
    if preflight.get("status") != "PASS_READY_FOR_METHOD_FREEZE_COMMIT":
        raise RuntimeError("M8 method preflight has not passed")
    if method_freeze.get("status") != "FROZEN_BEFORE_TRAINING":
        raise RuntimeError("M8 method freeze is not valid")
    method_source = str(method_freeze.get("source_commit", ""))
    if _git("rev-parse", f"{source_commit}^") != method_source:
        raise RuntimeError("Training source must be method-freeze commit B")
    _validate_manifest_commit(
        path=METHOD_FREEZE_PATH,
        source_commit=method_source,
        head_commit=source_commit,
        label="method-freeze B",
    )
    _validate_training_matrix(training_freeze, benchmark)
    for record in training_freeze.get("paired_initializations", []):
        _assert_record(record, str(record["path"]), "paired initialization")
    return EvaluationGate(
        head_commit=head_commit,
        source_commit=source_commit,
        protocol=protocol,
        benchmark=benchmark,
        cohort=cohort,
        preflight=preflight,
        method_freeze=method_freeze,
        training_freeze=training_freeze,
    )


def _load_external_frame(gate: EvaluationGate) -> tuple[Path, pl.DataFrame]:
    """First permitted open of the test artifact, after formal gate C passes."""
    seal = gate.benchmark["test_seal"]["artifact"]
    data_path = _repo_path(str(seal["path"]))
    _assert_record(seal, data_path, "external-test token artifact")
    _assert_record(
        gate.preflight["test_seal"]["artifact"],
        data_path,
        "preflight external-test token artifact",
    )
    frame = pl.read_parquet(data_path)
    required = {
        BIRD_COLUMN,
        OBSERVATION_COLUMN,
        MANIPULATION_COLUMN,
        SPECIES_COLUMN,
        "cohort_role",
        "timestamp",
        "location-lat",
        "location-long",
        "spatial_coarse_id",
        "spatial_fine_id",
    }
    missing = required.difference(frame.columns)
    if missing:
        raise RuntimeError(f"External test is missing columns: {sorted(missing)}")
    if frame.height != int(gate.cohort["test_lock"]["weekly"]["rows"]):
        raise RuntimeError("External-test row count changed")
    if frame[BIRD_COLUMN].n_unique() != 7:
        raise RuntimeError("External test must contain exactly seven birds")
    if set(frame["cohort_role"].unique().to_list()) != {"external_test"}:
        raise RuntimeError("External test contains a non-test role")
    if set(frame[SPECIES_COLUMN].unique().to_list()) != {
        gate.protocol["birdflow_rebuild"]["species_code"]
    }:
        raise RuntimeError("External-test BirdFlow species changed")
    return data_path, frame


def _scoring_groups(
    frame: pl.DataFrame, benchmark: dict[str, Any]
) -> dict[str, pl.DataFrame]:
    groups = {
        str(group[BIRD_COLUMN][0]): group
        for group in frame.with_columns(pl.col(BIRD_COLUMN).cast(pl.String))
        .sort([BIRD_COLUMN, "timestamp"])
        .partition_by(BIRD_COLUMN, maintain_order=True)
    }
    expected_birds = {
        str(gap["bird_id"]) for gap in benchmark["continuous_gap_masks"]
    }
    if set(groups) != expected_birds or len(groups) != 7:
        raise RuntimeError("Frozen gap birds differ from the external-test birds")
    seen: set[tuple[str, int]] = set()
    for gap in benchmark["continuous_gap_masks"]:
        bird_id = str(gap["bird_id"])
        horizon = int(gap["gap_steps"])
        key = (bird_id, horizon)
        if key in seen:
            raise RuntimeError(f"Duplicate frozen gap: {key}")
        seen.add(key)
        group = groups[bird_id]
        first = int(gap["first_hidden_index"])
        last = int(gap["last_hidden_index"])
        right = int(gap["right_anchor_index"])
        if not (0 < first <= last < right < group.height):
            raise RuntimeError(f"Frozen gap indices are invalid: {key}")
        if last - first + 1 != horizon or right != last + 1:
            raise RuntimeError(f"Frozen gap length drifted: {key}")
        observed = [
            str(value)
            for value in group[OBSERVATION_COLUMN][first : last + 1].to_list()
        ]
        if observed != [str(value) for value in gap["hidden_event_ids"]]:
            raise RuntimeError(f"Frozen observation IDs drifted: {key}")
        if group[MANIPULATION_COLUMN].n_unique() != 1:
            raise RuntimeError(f"Manipulation metadata drifts within bird {bird_id}")
    if len(seen) != 28:
        raise RuntimeError("M8 requires exactly 28 frozen gaps")
    return groups


@torch.no_grad()
def _score_gap(
    model: HierarchicalTrajectoryPredictor,
    group: pl.DataFrame,
    gap: dict[str, Any],
    *,
    prior: BirdFlowPrior | None,
    device: torch.device,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    last_hidden = int(gap["last_hidden_index"])
    gap_steps = int(gap["gap_steps"])
    causal_prefix = group.head(last_hidden + 1).tail(
        model.config.max_sequence_length + 1
    )
    dataset = TrajectoryPredictionDataset(
        causal_prefix,
        sequence_length=model.config.max_sequence_length,
        stride=model.config.max_sequence_length,
        min_sequence_length=1,
        birdflow_prior=prior,
        columns=PredictionColumns(species=SPECIES_COLUMN),
    )
    if not dataset:
        raise RuntimeError(f"No causal sequence for frozen gap {gap}")
    item = dataset[-1]
    padding_mask = item["padding_mask"].unsqueeze(0).to(device)
    valid_length = int((~padding_mask).sum())
    if gap_steps > valid_length:
        raise RuntimeError("Gap is longer than the available causal window")
    kwargs: dict[str, Tensor] = {}
    for name in ("birdflow_context", "birdflow_coarse_prior"):
        value = item.get(name)
        if isinstance(value, Tensor):
            kwargs[name] = value.unsqueeze(0).to(device)
    coarse_targets = item["coarse_targets"].unsqueeze(0).to(device)
    fine_targets = item["fine_targets"].unsqueeze(0).to(device)
    output = model(
        item["coarse_ids"].unsqueeze(0).to(device),
        item["fine_ids"].unsqueeze(0).to(device),
        padding_mask=padding_mask,
        coarse_targets=coarse_targets,
        fine_targets=fine_targets,
        **kwargs,
    )
    selected = slice(valid_length - gap_steps, valid_length)
    coarse_logits = model.calibrated_coarse_logits(output.coarse_logits[0, selected])
    fine_logits = model.calibrated_fine_logits(output.fine_logits[0, selected])
    return (
        coarse_logits.float().cpu(),
        coarse_targets[0, selected].long().cpu(),
        fine_logits.float().cpu(),
        fine_targets[0, selected].long().cpu(),
    )


def _token_metric_rows(
    logits: Tensor,
    targets: Tensor,
    *,
    experiment: tuple[int, int, str],
    level: str,
    bird_id: str,
    manipulation_group: str,
    gap_steps: int,
    observation_ids: list[str],
) -> list[dict[str, Any]]:
    if level not in LEVELS or logits.ndim != 2 or targets.ndim != 1:
        raise ValueError("Invalid token metric inputs")
    if logits.shape[0] != targets.numel() or targets.numel() != len(observation_ids):
        raise ValueError("Token metric lengths differ")
    if not torch.isfinite(logits).all():
        raise RuntimeError("Non-finite calibrated logits")
    probabilities = F.softmax(logits.float(), dim=-1)
    predictions = probabilities.argmax(dim=-1)
    confidence = probabilities.max(dim=-1).values
    target_probability = probabilities.gather(1, targets[:, None]).squeeze(1)
    brier = probabilities.square().sum(dim=-1) - 2.0 * target_probability + 1.0
    nll = -target_probability.clamp_min(1e-12).log()
    budget, seed, model_name = experiment
    rows: list[dict[str, Any]] = []
    for offset in range(targets.numel()):
        values = {
            "confidence": float(confidence[offset]),
            "target_probability": float(target_probability[offset]),
            "nll": float(nll[offset]),
            "brier_score": float(brier[offset]),
        }
        if not all(math.isfinite(value) for value in values.values()):
            raise RuntimeError("Non-finite external token metric")
        rows.append(
            {
                "budget_birds": budget,
                "training_seed": seed,
                "model": model_name,
                "bird_id": bird_id,
                "manipulation_group": manipulation_group,
                "gap_steps": gap_steps,
                "gap_token_offset": offset + 1,
                "observation_id": observation_ids[offset],
                "level": level,
                "target_id": int(targets[offset]),
                "prediction_id": int(predictions[offset]),
                "correct": bool(predictions[offset] == targets[offset]),
                **values,
            }
        )
    return rows


def _score_complete_matrix(
    gate: EvaluationGate,
    frame: pl.DataFrame,
    *,
    device: torch.device,
) -> list[dict[str, Any]]:
    groups = _scoring_groups(frame, gate.benchmark)
    experiments = _validate_training_matrix(
        gate.training_freeze, gate.benchmark
    )
    transition_weight = float(
        gate.protocol["prior"]["abundance_transition_weight"]
    )
    prior = BirdFlowPrior.from_npz(
        _repo_path(BIRDFLOW_PRIOR_PATH),
        strict=True,
        transition_weight=transition_weight,
    )
    rows: list[dict[str, Any]] = []
    for index, experiment in enumerate(
        _expected_experiment_keys(gate.benchmark), start=1
    ):
        budget, seed, model_name = experiment
        checkpoint_dir = _checkpoint_directory(experiments[experiment])
        model = (
            HierarchicalTrajectoryPredictor.from_pretrained(
                checkpoint_dir, map_location=device
            )
            .to(device)
            .eval()
        )
        treatment = model_name == MODEL_NAMES[1]
        if model.config.use_birdflow_context is not treatment:
            raise RuntimeError(
                f"Checkpoint role disagrees with frozen arm: {experiment}"
            )
        if model.config.context_dim != 0:
            raise RuntimeError("Frozen M8 checkpoint unexpectedly uses extra context")
        bounds = gate.benchmark["temperature_calibration"][
            "temperature_bounds_inclusive"
        ]
        low, high = float(bounds[0]), float(bounds[1])
        if not (
            low <= float(model.config.coarse_temperature) <= high
            and low <= float(model.config.fine_temperature) <= high
        ):
            raise RuntimeError("Checkpoint calibration temperature is out of bounds")
        model_prior = prior if treatment else None
        for gap in gate.benchmark["continuous_gap_masks"]:
            bird_id = str(gap["bird_id"])
            group = groups[bird_id]
            first = int(gap["first_hidden_index"])
            last = int(gap["last_hidden_index"])
            observation_ids = [
                str(value)
                for value in group[OBSERVATION_COLUMN][first : last + 1].to_list()
            ]
            manipulation = str(group[MANIPULATION_COLUMN][0])
            coarse_logits, coarse_targets, fine_logits, fine_targets = _score_gap(
                model,
                group,
                gap,
                prior=model_prior,
                device=device,
            )
            for level, logits, targets in (
                ("S1", coarse_logits, coarse_targets),
                ("S2", fine_logits, fine_targets),
            ):
                rows.extend(
                    _token_metric_rows(
                        logits,
                        targets,
                        experiment=experiment,
                        level=level,
                        bird_id=bird_id,
                        manipulation_group=manipulation,
                        gap_steps=int(gap["gap_steps"]),
                        observation_ids=observation_ids,
                    )
                )
        print(f"Validated and scored frozen checkpoint {index}/40")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len(rows) != EXPECTED_TOKEN_RECORDS:
        raise RuntimeError(
            f"Expected {EXPECTED_TOKEN_RECORDS} complete token records, got {len(rows)}"
        )
    return rows


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path = _repo_path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite external evaluation: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-freeze", type=Path, default=TRAINING_FREEZE_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    output_path = _repo_path(args.output)
    if output_path.exists():
        raise FileExistsError(
            f"Refusing to overwrite external evaluation: {output_path}"
        )
    gate = _validate_formal_gate(_repo_path(args.training_freeze))
    data_path, frame = _load_external_frame(gate)
    device_name = args.device
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    token_scores = _score_complete_matrix(gate, frame, device=device)
    payload = {
        "schema_version": 1,
        "milestone": "M8",
        "status": "COMPLETE_ALL_40_CHECKPOINTS_SCORED",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "evaluation": "causal_teacher_forced_frozen_external_gaps",
        "device": str(device),
        "checkpoint_count": 40,
        "token_score_count": len(token_scores),
        "partial_results_written": False,
        "method_note": (
            "The right anchor is excluded. Earlier hidden tokens are teacher-forced "
            "only for the frozen causal factorization. Calibrated S1/S2 temperatures "
            "from development birds are applied before every token score."
        ),
        "inputs": {
            "protocol": _record(PROTOCOL_PATH),
            "benchmark": _record(BENCHMARK_PATH),
            "cohort_audit": _record(COHORT_AUDIT_PATH),
            "method_preflight": _record(PREFLIGHT_PATH),
            "method_freeze": _record(METHOD_FREEZE_PATH),
            "training_freeze": _record(args.training_freeze),
            "external_test": _record(data_path),
            "birdflow_prior": _record(BIRDFLOW_PRIOR_PATH),
        },
        "commit_gate": {
            "training_freeze_commit": gate.head_commit,
            "training_source_commit": gate.source_commit,
            "worktree_clean_before_test_open": True,
            "training_freeze_manifest_only_commit": True,
            "method_freeze_manifest_only_parent": True,
        },
        "token_scores": token_scores,
    }
    _atomic_json(output_path, payload)
    print(f"Saved complete M8 external evaluation to {output_path}")


if __name__ == "__main__":
    main()
