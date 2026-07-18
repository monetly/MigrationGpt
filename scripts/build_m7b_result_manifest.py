#!/usr/bin/env python3
"""Freeze M7b posthoc training, evaluation, and descriptive analysis artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT_ROOT / "docs/research/M7B_RESULT_MANIFEST.json"
RESULT_ROOT = PROJECT_ROOT / "results/paper/m7b/geographic_smoothed_token"
TRACKED_INPUTS = (
    "configs/m7b_token_experiment.json",
    "docs/research/M7B_DESIGN_MANIFEST.json",
    "docs/research/M7B_TOKEN_BENCHMARK.json",
    "docs/research/M7B_PRIOR_SMOOTHING_SELECTION.json",
    "docs/research/M7B_GEOGRAPHIC_PREFLIGHT.json",
    "docs/research/M7B_EXPLORATORY_RESULTS.json",
    "docs/research/M7B_EXPLORATORY_EFFECTS.csv",
    "docs/research/M7B_EXPLORATORY_REPORT.md",
    "scripts/run_m7b_token_experiment.py",
    "scripts/analyze_m7_token_results.py",
    "scripts/build_m7b_result_manifest.py",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    path = path.resolve()
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _experiment_artifacts(run_manifest: dict[str, Any]) -> list[dict[str, Any]]:
    paths: set[Path] = {RESULT_ROOT / "run_manifest.json"}
    for item in run_manifest["experiments"]:
        seed = int(item["training_seed"])
        model = str(item["model"])
        stage = 1 if model == "observation_only" else 2
        seed_root = RESULT_ROOT / f"seed_{seed}"
        model_root = seed_root / model
        stage_root = model_root / f"stage_{stage}"
        paths.update(
            {
                seed_root / "initialization/paired_initialization.json",
                Path(item["evaluation"]["path"]),
                stage_root / "training_metrics.json",
                stage_root / "best/trajectory_predictor_config.json",
                stage_root / "best/trajectory_predictor.pt",
                stage_root / "calibrated/trajectory_predictor_config.json",
                stage_root / "calibrated/trajectory_predictor.pt",
            }
        )
    return [_record(path) for path in sorted(paths)]


def main() -> None:
    run_manifest_path = RESULT_ROOT / "run_manifest.json"
    results_path = PROJECT_ROOT / "docs/research/M7B_EXPLORATORY_RESULTS.json"
    run_manifest = _read(run_manifest_path)
    results = _read(results_path)

    if run_manifest["milestone"] != "M7b":
        raise RuntimeError("Run manifest is not labeled M7b")
    if run_manifest["confirmatory_use_allowed"]:
        raise RuntimeError("M7b run cannot permit confirmatory use")
    experiments = run_manifest["experiments"]
    if len(experiments) != 10 or any(
        item["status"] != "complete" for item in experiments
    ):
        raise RuntimeError("M7b five-seed paired matrix is incomplete")
    if any(not item["paired_initialization_exact"] for item in experiments):
        raise RuntimeError("M7b paired initialization check failed")
    for item in experiments:
        evaluation_path = PROJECT_ROOT / item["evaluation"]["path"]
        if item["evaluation"]["sha256"] != _sha256(evaluation_path):
            raise RuntimeError(f"Evaluation hash changed: {evaluation_path}")
        evaluation = _read(evaluation_path)
        if not evaluation["descriptive_only"]:
            raise RuntimeError("M7b evaluation is not marked descriptive-only")
        if evaluation["confirmatory_use_allowed"]:
            raise RuntimeError("M7b evaluation permits confirmatory use")

    if results["milestone"] != "M7b" or not results["descriptive_only"]:
        raise RuntimeError("M7b aggregate is not descriptive-only")
    if results["decision"]["evaluated"]:
        raise RuntimeError("M7b aggregate performed a confirmatory decision")
    if results["decision"]["strong_claim_supported"] is not None:
        raise RuntimeError("M7b aggregate contains a strong-claim decision")
    if not all(results["validation_checks"].values()):
        raise RuntimeError("M7b aggregate validation checks failed")
    seed_agreement = results["seed_agreement"]
    if seed_agreement != {"nll_improvement_positive": 5, "seed_count": 5}:
        raise RuntimeError("Unexpected M7b NLL seed agreement")

    payload = {
        "schema_version": 1,
        "milestone": "M7b",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "COMPLETE_POSTHOC_FAVORABLE_POINT_ESTIMATE_UNCERTAIN",
        "confirmatory_use_allowed": False,
        "source_training_commit": run_manifest["source_commit"],
        "summary": {
            "observation_only_s1_nll": results["model_metrics"][
                "observation_only"
            ]["nll"],
            "birdflow_s1_nll": results["model_metrics"][
                "tracking_free_birdflow"
            ]["nll"],
            "nll_improvement": results["overall_paired_effects"][
                "nll_improvement"
            ],
            "positive_nll_seeds": seed_agreement["nll_improvement_positive"],
            "seed_count": seed_agreement["seed_count"],
            "confirmatory_decision_evaluated": False,
        },
        "tracked_inputs_and_reports": [
            _record(PROJECT_ROOT / path) for path in TRACKED_INPUTS
        ],
        "frozen_training_and_evaluation_artifacts": _experiment_artifacts(
            run_manifest
        ),
        "next_step": (
            "Register the frozen M7b method on a new untouched independent "
            "telemetry cohort before making any confirmatory BirdFlow claim."
        ),
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Saved {OUTPUT} with "
        f"{len(payload['frozen_training_and_evaluation_artifacts'])} run artifacts"
    )


if __name__ == "__main__":
    main()
