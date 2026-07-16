#!/usr/bin/env python3
"""Run or resume the frozen M6 sparse token experiment matrix."""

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


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=PROJECT_ROOT, text=True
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


def _fraction_slug(value: str) -> str:
    return value.replace(".", "p")


def _base_training_args(
    experiment: dict[str, Any], config: dict[str, Any], output_dir: Path
) -> list[str]:
    training = config["training"]
    return [
        sys.executable,
        "scripts/train_trajectory_predictor.py",
        "--data-path",
        config["data_path"],
        "--output-dir",
        str(output_dir),
        "--sparse-benchmark",
        config["benchmark"],
        "--training-fraction",
        experiment["training_fraction"],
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
        str(experiment["training_seed"]),
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/m6_sparse_token_experiments.json", type=Path
    )
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--seeds", nargs="*", type=int)
    parser.add_argument("--fractions", nargs="*")
    args = parser.parse_args()

    if _git("status", "--porcelain") and not args.allow_dirty:
        raise RuntimeError("M6 formal matrix requires a clean worktree")
    config_path = (PROJECT_ROOT / args.config).resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    benchmark_path = PROJECT_ROOT / config["benchmark"]
    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    output_root = PROJECT_ROOT / config["output_root"]
    output_root.mkdir(parents=True, exist_ok=True)
    run_manifest_path = output_root / "run_manifest.json"
    run_manifest = {
        "milestone": "M6",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": _git("rev-parse", "HEAD"),
        "git_dirty_at_start": bool(_git("status", "--porcelain")),
        "config": {
            "path": str(config_path.relative_to(PROJECT_ROOT)),
            "sha256": _sha256(config_path),
        },
        "benchmark": {
            "path": str(benchmark_path.relative_to(PROJECT_ROOT)),
            "sha256": _sha256(benchmark_path),
        },
        "experiments": [],
    }
    if run_manifest_path.exists():
        previous = json.loads(run_manifest_path.read_text(encoding="utf-8"))
        for key in ("source_commit", "config", "benchmark"):
            if previous[key] != run_manifest[key]:
                raise RuntimeError(f"Existing run manifest disagrees on {key}")
        run_manifest = previous
    completed = {
        (item["training_seed"], item["training_fraction"], item["model"])
        for item in run_manifest["experiments"]
        if item.get("status") == "complete"
    }

    for experiment in benchmark["experiment_matrix"]:
        seed = int(experiment["training_seed"])
        fraction = str(experiment["training_fraction"])
        model_name = str(experiment["model"])
        if args.seeds and seed not in args.seeds:
            continue
        if args.fractions and fraction not in args.fractions:
            continue
        key = (seed, fraction, model_name)
        experiment_dir = (
            output_root
            / f"seed_{seed}"
            / f"fraction_{_fraction_slug(fraction)}"
            / model_name
        )
        stage = 1 if model_name == "observation_only" else 2
        stage_dir = experiment_dir / f"stage_{stage}"
        evaluation_path = experiment_dir / "token_evaluation.json"
        if key in completed and evaluation_path.is_file():
            print(f"SKIP complete: seed={seed} fraction={fraction} model={model_name}")
            continue
        print(f"RUN seed={seed} fraction={fraction} model={model_name}", flush=True)
        train_command = _base_training_args(experiment, config, experiment_dir)
        train_command.extend(["--stage", str(stage)])
        if stage == 2:
            treatment = config["treatment"]
            train_command.extend(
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
                train_command.append("--fixed-birdflow-prior-scale")
        if not (stage_dir / "best/trajectory_predictor.pt").is_file():
            _run(train_command, experiment_dir / "train.log")

        calibration = config.get("calibration", {})
        checkpoint_name = (
            str(calibration.get("checkpoint_name", "calibrated"))
            if calibration.get("enabled", False)
            else "best"
        )
        checkpoint_dir = stage_dir / checkpoint_name
        if calibration.get("enabled", False) and not (
            checkpoint_dir / "trajectory_predictor.pt"
        ).is_file():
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

        evaluate_command = [
            sys.executable,
            "scripts/evaluate_m6_token_prediction.py",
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
            "--training-fraction",
            fraction,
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
        if not evaluation_path.is_file():
            _run(evaluate_command, experiment_dir / "evaluate.log")
        run_manifest["experiments"] = [
            item
            for item in run_manifest["experiments"]
            if (
                item["training_seed"],
                item["training_fraction"],
                item["model"],
            )
            != key
        ]
        run_manifest["experiments"].append(
            {
                "training_seed": seed,
                "training_fraction": fraction,
                "model": model_name,
                "status": "complete",
                "completed_at": datetime.now(timezone.utc).isoformat(),
                "evaluation": str(evaluation_path.relative_to(PROJECT_ROOT)),
                "evaluation_sha256": _sha256(evaluation_path),
            }
        )
        run_manifest_path.write_text(
            json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8"
        )
    print(f"Completed {len(run_manifest['experiments'])} experiments")


if __name__ == "__main__":
    main()
