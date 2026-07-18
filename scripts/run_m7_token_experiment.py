#!/usr/bin/env python3
"""Run or resume the frozen paired M7 token experiment."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_predictor import (
    HierarchicalTrajectoryPredictor,
    TrajectoryPredictorConfig,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _git(*arguments: str) -> str:
    return subprocess.check_output(
        ["git", *arguments], cwd=PROJECT_ROOT, text=True
    ).strip()


def _run(command: list[str], log_path: Path) -> None:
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


def _predictor_config(
    config: dict[str, Any], *, prior: BirdFlowPrior | None
) -> TrajectoryPredictorConfig:
    training = config["training"]
    treatment = config["treatment"]
    return TrajectoryPredictorConfig(
        model_dim=int(training["model_dim"]),
        num_layers=int(training["layers"]),
        num_heads=int(training["heads"]),
        feedforward_dim=int(training["feedforward_dim"]),
        dropout=float(training["dropout"]),
        max_sequence_length=int(training["sequence_length"]),
        birdflow_context_dim=(prior.context_dim if prior is not None else 0),
        use_birdflow_context=prior is not None,
        birdflow_prior_scale=(
            float(treatment["birdflow_prior_scale"])
            if prior is not None
            else TrajectoryPredictorConfig.birdflow_prior_scale
        ),
        learn_birdflow_prior_scale=(
            not bool(treatment["fixed_birdflow_prior_scale"])
            if prior is not None
            else True
        ),
    )


def _freeze_paired_initialization(
    root: Path,
    *,
    seed: int,
    config: dict[str, Any],
    prior: BirdFlowPrior,
) -> dict[str, Any]:
    manifest_path = root / "paired_initialization.json"
    if manifest_path.is_file():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    control = HierarchicalTrajectoryPredictor(_predictor_config(config, prior=None))
    torch.manual_seed(seed + 10_000)
    treatment = HierarchicalTrajectoryPredictor(_predictor_config(config, prior=prior))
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
    control_dir = control.save_pretrained(root / "observation_only")
    treatment_dir = treatment.save_pretrained(root / "tracking_free_birdflow")
    payload = {
        "schema_version": 1,
        "seed": seed,
        "common_parameter_tensors": len(common_names),
        "common_parameter_names": common_names,
        "exact_match": True,
        "treatment_only_initialization_seed": seed + 10_000,
        "checkpoints": {
            "observation_only": [
                _record(control_dir / control.config_name),
                _record(control_dir / control.weights_name),
            ],
            "tracking_free_birdflow": [
                _record(treatment_dir / treatment.config_name),
                _record(treatment_dir / treatment.weights_name),
            ],
        },
    }
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


def _base_train_command(
    config: dict[str, Any],
    benchmark: dict[str, Any],
    *,
    seed: int,
    model_name: str,
    output_dir: Path,
    initialization_dir: Path,
) -> list[str]:
    training = config["training"]
    split = benchmark["split"]
    stage = 1 if model_name == "observation_only" else 2
    command = [
        sys.executable,
        "scripts/train_trajectory_predictor.py",
        "--stage",
        str(stage),
        "--data-path",
        config["data_path"],
        "--output-dir",
        str(output_dir),
        "--sequence-length",
        str(training["sequence_length"]),
        "--stride",
        str(training["stride"]),
        "--min-sequence-length",
        str(training["min_sequence_length"]),
        "--model-dim",
        str(training["model_dim"]),
        "--layers",
        str(training["layers"]),
        "--heads",
        str(training["heads"]),
        "--feedforward-dim",
        str(training["feedforward_dim"]),
        "--dropout",
        str(training["dropout"]),
        "--epochs",
        str(training["epochs"]),
        "--batch-size",
        str(training["batch_size"]),
        "--learning-rate",
        str(training["learning_rate"]),
        "--weight-decay",
        str(training["weight_decay"]),
        "--grad-clip",
        str(training["grad_clip"]),
        "--num-workers",
        str(training["num_workers"]),
        "--device",
        training["device"],
        "--seed",
        str(seed),
        "--initialize-from",
        str(initialization_dir),
        "--validation-bird-ids",
        *split["calibration_bird_ids"],
        "--test-bird-ids",
        *split["external_test_bird_ids"],
    ]
    if stage == 2:
        treatment = config["treatment"]
        command.extend(
            [
                "--birdflow-prior",
                config["birdflow_prior"],
                "--species-column",
                config["species_column"],
                "--birdflow-prior-scale",
                str(treatment["birdflow_prior_scale"]),
            ]
        )
        if treatment["fixed_birdflow_prior_scale"]:
            command.append("--fixed-birdflow-prior-scale")
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/m7_token_experiment.json")
    )
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--seeds", nargs="*", type=int)
    args = parser.parse_args()
    if _git("status", "--porcelain") and not args.allow_dirty:
        raise RuntimeError("M7 formal experiment requires a clean worktree")

    config_path = (PROJECT_ROOT / args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    benchmark_path = PROJECT_ROOT / config["benchmark"]
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    data_path = PROJECT_ROOT / config["data_path"]
    prior_path = PROJECT_ROOT / config["birdflow_prior"]
    prior = BirdFlowPrior.from_npz(prior_path)
    output_root = PROJECT_ROOT / config["output_root"]
    output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = output_root / "run_manifest.json"
    current_manifest = {
        "schema_version": 1,
        "milestone": "M7",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": _git("rev-parse", "HEAD"),
        "git_dirty_at_start": bool(_git("status", "--porcelain")),
        "config": _record(config_path),
        "benchmark": _record(benchmark_path),
        "data": _record(data_path),
        "birdflow_prior": _record(prior_path),
        "experiments": [],
    }
    if manifest_path.is_file():
        previous = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in (
            "source_commit",
            "config",
            "benchmark",
            "data",
            "birdflow_prior",
        ):
            if previous[key] != current_manifest[key]:
                raise RuntimeError(f"Existing M7 run manifest disagrees on {key}")
        current_manifest = previous
    completed = {
        (int(item["training_seed"]), str(item["model"]))
        for item in current_manifest["experiments"]
        if item.get("status") == "complete"
    }

    for seed in benchmark["training_seeds"]:
        seed = int(seed)
        if args.seeds and seed not in args.seeds:
            continue
        initialization_root = output_root / f"seed_{seed}" / "initialization"
        initialization = _freeze_paired_initialization(
            initialization_root,
            seed=seed,
            config=config,
            prior=prior,
        )
        for model_name in ("observation_only", "tracking_free_birdflow"):
            key = (seed, model_name)
            experiment_dir = output_root / f"seed_{seed}" / model_name
            stage = 1 if model_name == "observation_only" else 2
            stage_dir = experiment_dir / f"stage_{stage}"
            evaluation_path = experiment_dir / "token_evaluation.json"
            if key in completed and evaluation_path.is_file():
                print(f"SKIP complete: seed={seed} model={model_name}")
                continue
            print(f"RUN seed={seed} model={model_name}", flush=True)
            checkpoint = stage_dir / "best" / "trajectory_predictor.pt"
            if not checkpoint.is_file():
                train_command = _base_train_command(
                    config,
                    benchmark,
                    seed=seed,
                    model_name=model_name,
                    output_dir=experiment_dir,
                    initialization_dir=initialization_root / model_name,
                )
                _run(train_command, experiment_dir / "train.log")

            calibration = config["calibration"]
            checkpoint_name = (
                str(calibration["checkpoint_name"])
                if calibration["enabled"]
                else "best"
            )
            checkpoint_dir = stage_dir / checkpoint_name
            if (
                calibration["enabled"]
                and not (checkpoint_dir / "trajectory_predictor.pt").is_file()
            ):
                calibrate_command = [
                    sys.executable,
                    "scripts/calibrate_trajectory_predictor.py",
                    "--stage-dir",
                    str(stage_dir),
                    "--data-path",
                    config["data_path"],
                    "--source-checkpoint-name",
                    "best",
                    "--output-checkpoint-name",
                    checkpoint_name,
                    "--batch-size",
                    str(config["training"]["batch_size"]),
                    "--num-workers",
                    str(config["training"]["num_workers"]),
                    "--device",
                    config["training"]["device"],
                ]
                if stage == 2:
                    calibrate_command.extend(
                        [
                            "--birdflow-prior",
                            config["birdflow_prior"],
                            "--species-column",
                            config["species_column"],
                        ]
                    )
                _run(calibrate_command, experiment_dir / "calibrate.log")

            if not evaluation_path.is_file():
                evaluate_command = [
                    sys.executable,
                    "scripts/evaluate_m7_token_prediction.py",
                    "--model-dir",
                    str(checkpoint_dir),
                    "--data-path",
                    config["data_path"],
                    "--benchmark",
                    config["benchmark"],
                    "--output",
                    str(evaluation_path),
                    "--model-name",
                    model_name,
                    "--seed",
                    str(seed),
                    "--training-metrics",
                    str(stage_dir / "training_metrics.json"),
                    "--device",
                    config["training"]["device"],
                ]
                if stage == 2:
                    evaluate_command.extend(
                        [
                            "--birdflow-prior",
                            config["birdflow_prior"],
                            "--species-column",
                            config["species_column"],
                        ]
                    )
                _run(evaluate_command, experiment_dir / "evaluate.log")

            current_manifest["experiments"] = [
                item
                for item in current_manifest["experiments"]
                if (int(item["training_seed"]), str(item["model"])) != key
            ]
            current_manifest["experiments"].append(
                {
                    "training_seed": seed,
                    "model": model_name,
                    "status": "complete",
                    "completed_at": datetime.now(timezone.utc).isoformat(),
                    "paired_initialization_exact": initialization["exact_match"],
                    "evaluation": _record(evaluation_path),
                }
            )
            manifest_path.write_text(
                json.dumps(current_manifest, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
    print(f"Completed {len(current_manifest['experiments'])} M7 experiments")


if __name__ == "__main__":
    main()
