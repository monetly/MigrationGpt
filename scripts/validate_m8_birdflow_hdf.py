#!/usr/bin/env python3
"""Validate the frozen M8 tracking-free Bald Eagle BirdFlow rebuild."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.validate_birdflow_hdf import validate_birdflow_hdf


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _verify_frozen_inputs(config: dict[str, Any], project_root: Path) -> None:
    records = [
        *config["source_inputs"],
        config["preprocessing"]["pipeline_assets"]["americas_clip"],
        config["preprocessing"]["pipeline_assets"]["americas_crs"],
        config["preprocessing"]["script"],
        config["preprocessed_artifact"],
        config["tracking_free_selection"]["source"],
    ]
    for record in records:
        path = project_root / record["path"]
        if not path.is_file():
            raise FileNotFoundError(f"Missing frozen M8 input: {path}")
        if path.stat().st_size != int(record["bytes"]):
            raise RuntimeError(f"Frozen input byte count changed: {path}")
        if _sha256(path) != record["sha256"]:
            raise RuntimeError(f"Frozen input hash changed: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-path", type=Path, required=True)
    parser.add_argument(
        "--config-path",
        type=Path,
        default=Path("configs/m8_bald_eagle_birdflow_rebuild.json"),
    )
    parser.add_argument(
        "--output-path",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_BIRDFLOW_REBUILD.json"),
    )
    args = parser.parse_args()

    config_path = args.config_path.resolve()
    input_path = args.input_path.resolve()
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("status") != "FROZEN_PRETRAINING_TRACKING_FREE_REBUILD":
        raise RuntimeError("M8 BirdFlow config was not frozen before training")
    selection = config["tracking_free_selection"]
    if selection["train_n_tracking"] or selection["test_n_tracking"]:
        raise RuntimeError("Bald Eagle parameter selection contains tracking data")
    if selection.get("external_test_labels_used") is not False:
        raise RuntimeError("External-test label exclusion is not explicit")
    _verify_frozen_inputs(config, PROJECT_ROOT)
    qa = validate_birdflow_hdf(input_path, config)

    payload = {
        "schema_version": 1,
        "milestone": "M8",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_TRACKING_FREE_BALD_EAGLE_MODEL_REBUILT",
        "paper_eligible": False,
        "config": _record(config_path),
        "artifact": _record(input_path),
        "tracking_free_selection": selection,
        "qa": qa,
        "hard_gates": {
            "parameter_selection_tracking_intervals_zero": True,
            "external_test_labels_used": False,
            "frozen_input_hashes_match": True,
            "weeks_52": qa["unique_weeks"] == 52,
            "active_cells_match": (
                qa["active_cells"] == config["model"]["active_cells"]
            ),
            "noncircular_flow_continuity_passed": (
                qa["noncircular_flow_continuity_l1_max"]
                <= config["validation"]["noncircular_flow_continuity_l1_max"]
            ),
            "loss_finite_and_decreased": qa["loss_total_decreased"],
        },
        "note": (
            "This gate validates only the tracking-free population model. "
            "Paper eligibility additionally requires portable export, strict "
            "geographic tokenizer/prior QA, frozen predictor design, and "
            "external scoring."
        ),
    }
    if not all(
        value
        for key, value in payload["hard_gates"].items()
        if key != "external_test_labels_used"
    ):
        raise RuntimeError("M8 BirdFlow validation hard gate failed")
    args.output_path.parent.mkdir(parents=True, exist_ok=True)
    args.output_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Validated M8 Bald Eagle BirdFlow to {args.output_path}")


if __name__ == "__main__":
    main()
