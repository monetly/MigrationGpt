#!/usr/bin/env python3
"""Validate M7b development contracts, then run the paired M7 machinery."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts import run_m7_token_experiment


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _validate_contract(config_path: Path) -> dict[str, Any]:
    config = _load(config_path)
    if config.get("milestone") != "M7b":
        raise RuntimeError("Runner requires an M7b configuration")
    if config.get("status") != "POSTHOC_EXPLORATORY_DESIGN_NOT_CONFIRMATORY":
        raise RuntimeError("M7b configuration is not frozen as posthoc")
    if not config["inference"]["descriptive_only"]:
        raise RuntimeError("M7b exposed-cohort analysis must be descriptive only")

    benchmark = _load(PROJECT_ROOT / config["benchmark"])
    preflight = _load(PROJECT_ROOT / config["preflight"])
    selection = _load(PROJECT_ROOT / config["prior_selection"])
    prior_path = PROJECT_ROOT / config["birdflow_prior"]
    if benchmark["status"] != "POSTHOC_EXPLORATORY_DESIGN_FROZEN_NOT_TRAINED":
        raise RuntimeError("M7b benchmark is not frozen for posthoc training")
    if benchmark["confirmatory_success_rule"] is not None:
        raise RuntimeError("M7b benchmark contains a confirmatory success rule")
    if not preflight["ready_for_predictor_training"]:
        raise RuntimeError("M7b preflight blocks predictor training")
    if preflight["confirmatory_use_allowed"]:
        raise RuntimeError("M7b preflight incorrectly permits confirmatory use")
    if preflight["external_test_labels_scored"]:
        raise RuntimeError("M7b preflight scored external-test labels")
    if selection["external_test_labels_used"]:
        raise RuntimeError("M7b prior selection used external-test labels")
    if selection["output_prior"]["sha256"] != _sha256(prior_path):
        raise RuntimeError("Selected prior artifact hash does not match config")

    treatment = config["treatment"]
    selected_mixture = float(selection["selected_uniform_background_mixture"])
    selected_scale = float(selection["fusion"]["selected_fixed_scale"])
    if float(treatment["uniform_background_mixture"]) != selected_mixture:
        raise RuntimeError("Configured smoothing differs from frozen selection")
    if float(treatment["birdflow_prior_scale"]) != selected_scale:
        raise RuntimeError("Configured prior scale differs from frozen selection")
    if not treatment["fixed_birdflow_prior_scale"]:
        raise RuntimeError("M7b requires the frozen bounded prior scale")
    if (
        float(selection["fusion"]["actual_maximum_logit_range"])
        > float(treatment["maximum_relative_prior_logit_range"])
    ):
        raise RuntimeError("Frozen prior fusion exceeds its logit guardrail")
    return config


def _finalize_m7b_metadata(config: dict[str, Any]) -> None:
    """Replace legacy M7 labels without changing any predicted token scores."""
    manifest_path = PROJECT_ROOT / config["output_root"] / "run_manifest.json"
    manifest = _load(manifest_path)
    for experiment in manifest["experiments"]:
        evaluation_path = PROJECT_ROOT / experiment["evaluation"]["path"]
        evaluation = _load(evaluation_path)
        evaluation["milestone"] = "M7b"
        evaluation["descriptive_only"] = True
        evaluation["confirmatory_use_allowed"] = False
        evaluation["inference_boundary"] = config["inference_boundary"]
        evaluation_path.write_text(
            json.dumps(evaluation, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        experiment["evaluation"] = _record(evaluation_path)
    manifest["milestone"] = "M7b"
    manifest["experimental_role"] = config["status"]
    manifest["confirmatory_use_allowed"] = False
    manifest["inference_boundary"] = config["inference_boundary"]
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m7b_token_experiment.json"),
    )
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--seeds", nargs="*", type=int)
    args = parser.parse_args()
    _validate_contract((PROJECT_ROOT / args.config).resolve())

    delegated = [
        "run_m7_token_experiment.py",
        "--config",
        str(args.config),
    ]
    if args.allow_dirty:
        delegated.append("--allow-dirty")
    if args.seeds:
        delegated.extend(["--seeds", *[str(seed) for seed in args.seeds]])
    original_argv = sys.argv
    try:
        sys.argv = delegated
        run_m7_token_experiment.main()
        finalized_config = _validate_contract(
            (PROJECT_ROOT / args.config).resolve()
        )
        _finalize_m7b_metadata(finalized_config)
    finally:
        sys.argv = original_argv


if __name__ == "__main__":
    main()
