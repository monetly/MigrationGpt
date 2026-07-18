#!/usr/bin/env python3
"""Freeze the M7b smoothing, preflight, and exploratory training design."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT_ROOT / "docs/research/M7B_DESIGN_MANIFEST.json"
TRACKED_INPUTS = (
    "configs/m7b_prior_smoothing.json",
    "configs/m7b_geographic_preflight.json",
    "configs/m7b_token_experiment.json",
    "docs/research/M7B_PRIOR_SMOOTHING_SELECTION.json",
    "docs/research/M7B_GEOGRAPHIC_PREFLIGHT.json",
    "docs/research/M7B_TOKEN_BENCHMARK.json",
    "docs/research/M7B_SMOOTHED_PRIOR_PROTOCOL.md",
    "scripts/build_m7b_smoothed_prior.py",
    "scripts/audit_m7a_geographic_preflight.py",
    "scripts/build_m7b_token_benchmark.py",
    "scripts/build_m7b_design_manifest.py",
    "scripts/run_m7b_token_experiment.py",
    "scripts/run_m7_token_experiment.py",
    "scripts/train_trajectory_predictor.py",
    "scripts/calibrate_trajectory_predictor.py",
    "scripts/evaluate_m7_token_prediction.py",
    "scripts/analyze_m7_token_results.py",
    "src/models/birdflow.py",
    "src/models/kronos_spatial.py",
    "src/models/trajectory_predictor.py",
    "tests/test_m7b_prior_smoothing.py",
)
FROZEN_ARTIFACTS = (
    "data/derived/m7a_independent_amewoo_geographic_tokens.parquet",
    "data/derived/birdflow_loo_geographic_s1_prior.npz",
    "data/derived/birdflow_loo_geographic_s1_prior_smoothed.npz",
    "data/derived/birdflow_loo_geographic_s1_projection.provenance.json",
    "results/paper/m7a/amewoo_geographic_tokenizer/"
    "geographic_tokenizer_contract.json",
    "results/paper/m7a/amewoo_geographic_tokenizer/best/"
    "spatial_tokenizer_config.json",
    "results/paper/m7a/amewoo_geographic_tokenizer/best/spatial_tokenizer.pt",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(relative_path: str) -> dict[str, Any]:
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": relative_path,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _read_json(relative_path: str) -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))


def main() -> None:
    selection = _read_json("docs/research/M7B_PRIOR_SMOOTHING_SELECTION.json")
    preflight = _read_json("docs/research/M7B_GEOGRAPHIC_PREFLIGHT.json")
    benchmark = _read_json("docs/research/M7B_TOKEN_BENCHMARK.json")
    experiment = _read_json("configs/m7b_token_experiment.json")
    prior_path = PROJECT_ROOT / experiment["birdflow_prior"]

    if selection["status"] != "PASS_DEVELOPMENT_ONLY_SMOOTHING_SELECTION":
        raise RuntimeError("M7b smoothing selection has not passed")
    if selection["external_test_labels_used"]:
        raise RuntimeError("External labels entered M7b smoothing selection")
    if selection["output_prior"]["sha256"] != _sha256(prior_path):
        raise RuntimeError("M7b smoothed prior does not match selection report")
    if preflight["status"] != (
        "PASS_GEOGRAPHIC_PREFLIGHT_READY_FOR_EXPLORATORY_TRAINING"
    ):
        raise RuntimeError("M7b geographic preflight is not ready")
    if not preflight["ready_for_predictor_training"]:
        raise RuntimeError("M7b preflight blocks predictor training")
    if preflight["external_test_labels_scored"]:
        raise RuntimeError("M7b preflight scored external labels")
    if preflight["confirmatory_use_allowed"]:
        raise RuntimeError("M7b cannot permit confirmatory use")
    if benchmark["confirmatory_success_rule"] is not None:
        raise RuntimeError("M7b benchmark must not define confirmatory success")
    if not experiment["inference"]["descriptive_only"]:
        raise RuntimeError("M7b exposed-cohort inference must be descriptive")

    selected_mixture = selection["selected_uniform_background_mixture"]
    selected_scale = selection["fusion"]["selected_fixed_scale"]
    treatment = experiment["treatment"]
    if treatment["uniform_background_mixture"] != selected_mixture:
        raise RuntimeError("Experiment smoothing differs from selection")
    if treatment["birdflow_prior_scale"] != selected_scale:
        raise RuntimeError("Experiment fusion scale differs from selection")
    if not treatment["fixed_birdflow_prior_scale"]:
        raise RuntimeError("M7b fusion scale must remain fixed")

    payload = {
        "schema_version": 1,
        "milestone": "M7b",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_READY_FOR_POSTHOC_EXPLORATORY_TRAINING",
        "confirmatory_use_allowed": False,
        "gates": {
            "development_only_smoothing_selection": "PASS",
            "strict_geographic_tokenizer": "PASS",
            "training_calibration_prior_support": "PASS",
            "external_labels_used_for_method_selection": False,
            "predictor_training_ready": True,
        },
        "frozen_treatment": {
            "uniform_background_mixture": selected_mixture,
            "minimum_probability_floor": selection["minimum_probability_floor"],
            "fixed_birdflow_prior_scale": selected_scale,
            "maximum_relative_prior_logit_range": selection["fusion"][
                "actual_maximum_logit_range"
            ],
        },
        "tracked_inputs_and_reports": [_record(path) for path in TRACKED_INPUTS],
        "frozen_workspace_artifacts": [
            _record(path) for path in FROZEN_ARTIFACTS
        ],
        "next_step": (
            "Run the frozen five-seed paired M7b matrix and report the exposed "
            "external cohort descriptively only."
        ),
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Saved {OUTPUT} with {len(FROZEN_ARTIFACTS)} frozen workspace artifacts"
    )


if __name__ == "__main__":
    main()
