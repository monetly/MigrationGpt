#!/usr/bin/env python3
"""Run and summarize the complete development-only M9 direct-S2 matrix."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_PATH = PROJECT_ROOT / "configs/m9_direct_s2_birdflow_protocol.json"
TRAINING_FREEZE_PATH = (
    PROJECT_ROOT / "docs/research/M8_BALD_EAGLE_TRAINING_FREEZE.json"
)
PROJECTION_PATH = PROJECT_ROOT / "docs/research/M9_BALD_EAGLE_S2_PRIOR_PROJECTION.json"
DEVELOPMENT_DATA_PATH = (
    PROJECT_ROOT / "data/derived/m8_bald_eagle_development_tokens.parquet"
)
S1_PRIOR_PATH = PROJECT_ROOT / "data/derived/m8_bald_eagle_birdflow_s1_prior.npz"
S2_PRIOR_PATH = (
    PROJECT_ROOT / "data/derived/m9_bald_eagle_birdflow_s1_s2_prior.npz"
)
DEFAULT_RESULT_ROOT = PROJECT_ROOT / "results/m9_direct_s2"
DEFAULT_ANALYSIS_PATH = (
    PROJECT_ROOT / "docs/research/M9_DIRECT_S2_DEVELOPMENT_ANALYSIS.json"
)
MODEL_NAME = "tracking_free_birdflow"


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _verify_record(expected: dict[str, Any], path: str | Path, label: str) -> None:
    observed = _record(path)
    if int(expected["bytes"]) != observed["bytes"] or expected["sha256"] != observed[
        "sha256"
    ]:
        raise RuntimeError(f"{label} changed after M8 freeze: {path}")


def _load_inputs() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    protocol = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    if protocol["status"] != "DEVELOPMENT_PROTOCOL_NOT_EXTERNAL_FREEZE":
        raise RuntimeError("M9 protocol status is not development-only")
    training_freeze = json.loads(TRAINING_FREEZE_PATH.read_text(encoding="utf-8"))
    if training_freeze["status"] != "ALL_40_CHECKPOINTS_FROZEN_BEFORE_EXTERNAL_SCORING":
        raise RuntimeError("M8 training freeze is not complete")
    projection = json.loads(PROJECTION_PATH.read_text(encoding="utf-8"))
    _verify_record(projection["artifact"], S2_PRIOR_PATH, "M9 S2 prior")

    frozen_inputs = {
        Path(item["path"]).name: item for item in training_freeze["inputs"]
    }
    _verify_record(
        frozen_inputs[DEVELOPMENT_DATA_PATH.name],
        DEVELOPMENT_DATA_PATH,
        "M8 development data",
    )
    _verify_record(
        frozen_inputs[S1_PRIOR_PATH.name],
        S1_PRIOR_PATH,
        "M8 S1 prior",
    )
    experiments = [
        item
        for item in training_freeze["experiments"]
        if item["model"] == MODEL_NAME
    ]
    expected = protocol["experiment_dimensions"]
    expected_pairs = {
        (budget, seed)
        for budget in expected["budgets"]
        for seed in expected["seeds"]
    }
    observed_pairs = {
        (int(item["budget_birds"]), int(item["training_seed"]))
        for item in experiments
    }
    if observed_pairs != expected_pairs or len(experiments) != 20:
        raise RuntimeError("M8 BirdFlow checkpoint matrix is incomplete")
    for experiment in experiments:
        _verify_record(
            experiment["training_metrics"],
            PROJECT_ROOT / experiment["training_metrics"]["path"],
            "M8 training metrics",
        )
        for checkpoint in experiment["calibrated_checkpoint"]:
            _verify_record(
                checkpoint,
                PROJECT_ROOT / checkpoint["path"],
                "M8 calibrated checkpoint",
            )
    return protocol, sorted(
        experiments,
        key=lambda item: (item["budget_birds"], item["training_seed"]),
    )


def _calibration_command(
    experiment: dict[str, Any],
    output_path: Path,
    *,
    device: str,
    num_workers: int,
) -> list[str]:
    checkpoint_config = Path(experiment["calibrated_checkpoint"][0]["path"])
    checkpoint_dir = checkpoint_config.parent
    return [
        sys.executable,
        "scripts/calibrate_m9_direct_s2_prior.py",
        "--checkpoint-dir",
        str(checkpoint_dir),
        "--training-metrics",
        str(experiment["training_metrics"]["path"]),
        "--data-path",
        str(DEVELOPMENT_DATA_PATH.relative_to(PROJECT_ROOT)),
        "--birdflow-prior",
        str(S1_PRIOR_PATH.relative_to(PROJECT_ROOT)),
        "--birdflow-fine-prior",
        str(S2_PRIOR_PATH.relative_to(PROJECT_ROOT)),
        "--output-path",
        str(output_path.relative_to(PROJECT_ROOT)),
        "--development-only",
        "--device",
        device,
        "--num-workers",
        str(num_workers),
    ]


def _aggregate_budget(records: list[dict[str, Any]]) -> dict[str, Any]:
    if len(records) != 5:
        raise RuntimeError("each M9 budget requires five seeds")
    bird_ids = sorted(records[0]["paired_bird_effects"])
    if any(sorted(record["paired_bird_effects"]) != bird_ids for record in records):
        raise RuntimeError("calibration bird IDs differ across seeds")
    per_bird = {
        bird_id: {
            metric: statistics.fmean(
                record["paired_bird_effects"][bird_id][metric]
                for record in records
            )
            for metric in (
                "s2_nll_improvement",
                "s2_top1_improvement",
                "s2_ece15_improvement",
            )
        }
        for bird_id in bird_ids
    }
    loo_by_bird: dict[str, list[float]] = {bird_id: [] for bird_id in bird_ids}
    for record in records:
        for item in record["leave_one_bird_out"]:
            loo_by_bird[item["held_out_bird_id"]].append(float(item["beta"]))
    median_loo_beta = {
        bird_id: statistics.median(values)
        for bird_id, values in loo_by_bird.items()
    }
    return {
        "seeds": [
            int(
                record["arguments"]["checkpoint_dir"]
                .split("seed_")[1]
                .split("/")[0]
            )
            for record in records
        ],
        "mean_beta": statistics.fmean(record["fit"]["beta"] for record in records),
        "mean_s2_nll_improvement": statistics.fmean(
            record["mean_s2_nll_improvement"] for record in records
        ),
        "mean_joint_nll_improvement": statistics.fmean(
            record["mean_joint_nll_improvement"] for record in records
        ),
        "mean_s2_top1_improvement": statistics.fmean(
            record["direct_s2"]["top1"] - record["baseline"]["top1"]
            for record in records
        ),
        "mean_s2_ece15_increase": statistics.fmean(
            record["direct_s2"]["ece15"] - record["baseline"]["ece15"]
            for record in records
        ),
        "birds_with_positive_s2_nll_effect": sum(
            values["s2_nll_improvement"] > 0.0 for values in per_bird.values()
        ),
        "per_bird": per_bird,
        "median_leave_one_bird_out_beta": median_loo_beta,
        "birds_with_positive_median_leave_one_out_beta": sum(
            value > 0.0 for value in median_loo_beta.values()
        ),
    }


def _primary_gate(
    summary: dict[str, Any],
    protocol: dict[str, Any],
) -> dict[str, Any]:
    gate = protocol["development_advance_gate"]
    checks = {
        "mean_s2_nll_improvement_positive": (
            summary["mean_s2_nll_improvement"] > 0.0
        ),
        "minimum_birds_with_positive_s2_nll_effect": (
            summary["birds_with_positive_s2_nll_effect"]
            >= gate["minimum_birds_with_positive_s2_nll_effect"]
        ),
        "mean_joint_nll_improvement_positive": (
            summary["mean_joint_nll_improvement"] > 0.0
        ),
        "s1_logits_bitwise_identical": True,
        "maximum_s2_top1_decline": (
            summary["mean_s2_top1_improvement"]
            >= -gate["maximum_s2_top1_decline"]
        ),
        "maximum_s2_ece15_increase": (
            summary["mean_s2_ece15_increase"]
            <= gate["maximum_s2_ece15_increase"]
        ),
        "minimum_positive_beta_leave_one_bird_out_fits": (
            summary["birds_with_positive_median_leave_one_out_beta"]
            >= gate["minimum_positive_beta_leave_one_bird_out_fits"]
        ),
    }
    return {"passed": all(checks.values()), "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-root", default=str(DEFAULT_RESULT_ROOT))
    parser.add_argument("--analysis-path", default=str(DEFAULT_ANALYSIS_PATH))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    protocol, experiments = _load_inputs()
    result_root = Path(args.result_root).resolve()
    outputs: list[tuple[dict[str, Any], Path]] = []
    for experiment in experiments:
        budget = int(experiment["budget_birds"])
        seed = int(experiment["training_seed"])
        output_path = (
            result_root
            / f"budget_{budget}"
            / f"seed_{seed}"
            / "calibration.json"
        )
        command = _calibration_command(
            experiment,
            output_path,
            device=args.device,
            num_workers=args.num_workers,
        )
        if args.dry_run:
            print(" ".join(command))
        elif args.force or not output_path.is_file():
            print(f"Calibrating budget={budget} seed={seed}")
            subprocess.run(command, cwd=PROJECT_ROOT, check=True)
        outputs.append((experiment, output_path))
    if args.dry_run:
        return

    records_by_budget: dict[int, list[dict[str, Any]]] = {}
    output_records: list[dict[str, Any]] = []
    for experiment, output_path in outputs:
        if not output_path.is_file():
            raise RuntimeError(f"missing M9 calibration output: {output_path}")
        record = json.loads(output_path.read_text(encoding="utf-8"))
        if record["status"] != "development_calibration_complete":
            raise RuntimeError(f"incomplete M9 calibration output: {output_path}")
        if any(
            record[name]
            for name in (
                "checkpoint_weights_changed",
                "s1_logits_changed",
                "s1_temperature_changed",
                "s2_temperature_changed",
            )
        ):
            raise RuntimeError("M9 direct-S2 changed a frozen invariant")
        budget = int(experiment["budget_birds"])
        records_by_budget.setdefault(budget, []).append(record)
        output_records.append(_record(output_path))

    budget_summaries = {
        str(budget): _aggregate_budget(records)
        for budget, records in sorted(records_by_budget.items())
    }
    primary_budget = str(
        protocol["experiment_dimensions"]["primary_development_budget"]
    )
    primary_gate = _primary_gate(budget_summaries[primary_budget], protocol)
    analysis = {
        "schema_version": 1,
        "milestone": "M9-direct-S2",
        "status": "development_analysis_complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "external_labels_used": False,
        "m8_external_results_used_for_selection": False,
        "calibrations": len(output_records),
        "derived_arm_evaluations": len(output_records) * 2,
        "budgets": budget_summaries,
        "primary_budget": int(primary_budget),
        "advance_to_new_external_freeze": primary_gate,
        "inputs": [
            _record(PROTOCOL_PATH),
            _record(TRAINING_FREEZE_PATH),
            _record(PROJECTION_PATH),
            _record(DEVELOPMENT_DATA_PATH),
            _record(S1_PRIOR_PATH),
            _record(S2_PRIOR_PATH),
        ],
        "outputs": output_records,
    }
    analysis_path = Path(args.analysis_path).resolve()
    analysis_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = analysis_path.with_name(analysis_path.name + ".tmp")
    temporary.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary.replace(analysis_path)
    print(
        f"Saved M9 development analysis to {analysis_path}; "
        f"advance={primary_gate['passed']}"
    )


if __name__ == "__main__":
    main()
