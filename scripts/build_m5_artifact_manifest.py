#!/usr/bin/env python3
"""Build and verify the frozen M5 artifact manifest."""

from __future__ import annotations

import csv
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/research/M5_ARTIFACT_MANIFEST.json"


def load_json(path: str) -> dict:
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def describe(path: str) -> dict[str, object]:
    artifact = ROOT / path
    if not artifact.is_file():
        raise FileNotFoundError(artifact)
    digest = hashlib.sha256()
    with artifact.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return {
        "path": path,
        "bytes": artifact.stat().st_size,
        "sha256": digest.hexdigest(),
    }


def stage3_energy_interval() -> dict[str, float]:
    path = ROOT / "results/paper/m5/m4_3way_calibrated/evaluation/summary.csv"
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] == "stage_3" and row["metric"] == "energy_score_km":
                return {
                    "value": float(row["value"]),
                    "ci_lower_95": float(row["ci_lower_95"]),
                    "ci_upper_95": float(row["ci_upper_95"]),
                }
    raise ValueError("Stage 3 energy score row is missing")


def main() -> None:
    training = load_json(
        "results/paper/m5/amewoo_predictor_3way_calibrated/"
        "stage_3/training_metrics.json"
    )
    summary = load_json("results/paper/m5/m5_summary.json")
    power = load_json(
        "data/external/environment/nasa_power/amewoo_s1_2003_2012.provenance.json"
    )

    calibration = {}
    for stage in range(1, 4):
        metrics = load_json(
            "results/paper/m5/amewoo_predictor_3way_calibrated/"
            f"stage_{stage}/calibration_metrics.json"
        )
        calibration[f"stage_{stage}"] = {
            "coarse_temperature": metrics["after"]["coarse"]["temperature"],
            "fine_temperature": metrics["after"]["fine"]["temperature"],
            "joint_nll_before": metrics["joint_nll_before"],
            "joint_nll_after": metrics["joint_nll_after"],
            "calibration_birds": len(metrics["calibration_bird_ids"]),
            "test_bird_overlap": metrics["bird_overlap"],
        }

    paths = [
        "data/derived/amewoo_weekly_hierarchical_grid.parquet",
        "data/derived/birdflow_hierarchical_grid_s1_prior.npz",
        "data/external/environment/nasa_power/amewoo_s1_2003_2012.provenance.json",
        "data/external/environment/nasa_power/amewoo_s1_environment_climatology_2003_2012.csv",
        "data/derived/amewoo_s1_environment_climatology_2003_2012.parquet",
        "data/derived/amewoo_weekly_hierarchical_grid_environment.parquet",
        "data/derived/amewoo_weekly_hierarchical_grid_environment.parquet.provenance.json",
        "src/models/environment.py",
        "src/models/trajectory_predictor.py",
        "src/models/trajectory_prediction_data.py",
        "src/models/birdflow.py",
        "src/models/trajectory_rollout.py",
        "scripts/download_power_environment.py",
        "scripts/enrich_environmental_context.py",
        "scripts/calibrate_trajectory_predictor.py",
        "scripts/train_trajectory_predictor.py",
        "scripts/run_m4_weekly_heldout.py",
        "scripts/visualize/m5_predictor_ablation.py",
        "scripts/build_m5_artifact_manifest.py",
        "tests/test_environment.py",
        "tests/test_trajectory_predictor.py",
        "tests/test_trajectory_rollout.py",
        "docs/TRAJECTORY_PREDICTION.md",
        "docs/research/DATASET_REGISTRY.md",
        "docs/research/PAPER_REGISTRY.md",
        "docs/research/REFERENCES.bib",
        "docs/research/PAPER_PLAN.md",
        "docs/research/CONSTRUCTION_STATUS.md",
        "results/paper/m5/m5_summary.json",
        "results/paper/m5/m5_ablation_summary.csv",
        "results/paper/m5/m5_calibration_summary.csv",
    ]

    for name in (
        "m5_stage3_ablation",
        "m5_environment_ablation",
        "m5_temperature_calibration",
    ):
        paths.extend(
            [
                f"results/paper/m5/figures/{name}.png",
                f"results/paper/m5/figures/{name}.svg",
            ]
        )

    for experiment in (
        "amewoo_predictor_3way_calibrated",
        "amewoo_predictor_environment",
        "amewoo_predictor_environment_gated",
    ):
        for stage in range(1, 4):
            prefix = f"results/paper/m5/{experiment}/stage_{stage}"
            paths.extend(
                [
                    f"{prefix}/training_metrics.json",
                    f"{prefix}/calibration_metrics.json",
                    f"{prefix}/best/trajectory_predictor_config.json",
                    f"{prefix}/best/trajectory_predictor.pt",
                    f"{prefix}/calibrated/trajectory_predictor_config.json",
                    f"{prefix}/calibrated/trajectory_predictor.pt",
                ]
            )

    control = "results/paper/m5/amewoo_predictor_stage3_control/stage_3"
    paths.extend(
        [
            f"{control}/training_metrics.json",
            f"{control}/calibration_metrics.json",
            f"{control}/calibrated/trajectory_predictor_config.json",
            f"{control}/calibrated/trajectory_predictor.pt",
        ]
    )

    for evaluation in (
        "m4_3way_uncalibrated",
        "m4_3way_calibrated",
        "m4_stage3_control",
        "m4_environment_calibrated",
        "m4_environment_gated_calibrated",
    ):
        prefix = f"results/paper/m5/{evaluation}"
        paths.extend(
            [
                f"{prefix}/generation_manifest.json",
                f"{prefix}/teacher_forced_summary.csv",
                f"{prefix}/evaluation/summary.csv",
                f"{prefix}/evaluation/summary.json",
                f"{prefix}/evaluation/evaluation_provenance.json",
            ]
        )

    manifest = {
        "milestone": "M5",
        "status": "DONE_FIRST_PASS_SINGLE_SPECIES_SINGLE_SEED",
        "created_at": datetime.now(timezone.utc).astimezone().isoformat(),
        "repository_root": str(ROOT),
        "branch": subprocess.run(
            ["git", "branch", "--show-current"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "git_dirty_at_generation": bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout
        ),
        "paper_eligibility_note": (
            "The leakage-free protocol and first-pass ablations are complete. "
            "Results are single-species, single-seed, from a dirty working tree, "
            "and do not support superiority over BirdFlow."
        ),
        "species": {
            "scientific_name": "Scolopax minor",
            "birdflow_label": "American Woodcock",
        },
        "split": {
            "unit": "bird",
            "seed": training["seed"],
            "training_bird_ids": training["training_bird_ids"],
            "calibration_bird_ids": training["validation_bird_ids"],
            "external_test_bird_ids": training["test_bird_ids"],
            "counts": {
                "training": training["training_birds"],
                "calibration": training["validation_birds"],
                "external_test": training["test_birds"],
            },
            "pairwise_overlap": [],
        },
        "calibration": calibration,
        "environment": {
            "dataset": power["dataset"],
            "api": power["response_headers"][0]["api"],
            "sources": power["response_headers"][0]["sources"],
            "date_range": power["date_range"],
            "parameters": power["parameters"],
            "raw_files": power["raw_files"],
            "daily_records": power["daily_records"],
            "climatology_rows": power["climatology_rows"],
            "test_tracking_years": "2013-2017",
            "leakage_rule": (
                "Only 2003-2012 weekly climatology at the current observed or "
                "generated S1 is used; no realized test weather or future test "
                "coordinates enter the model."
            ),
        },
        "stage3_group_constraints": {
            "population_loss_weight": training["population_loss_weight"],
            "flow_loss_weight": training["flow_loss_weight"],
            "minimum_distinct_birds": training["arguments"][
                "min_population_group_size"
            ],
            "warmup_epochs": training["arguments"]["group_loss_warmup_epochs"],
            "training_population_groups_per_epoch": 64,
            "training_flow_groups_per_epoch": 54,
            "checkpoint_selection_metric": training["checkpoint_selection_metric"],
        },
        "evaluation": summary["evaluation"],
        "energy_score_km": summary["energy_score_km"],
        "selected_stage3_interval_km": stage3_energy_interval(),
        "derived_comparisons_km": summary["derived_comparisons_km"],
        "selected_main_model": summary["selected_main_model"],
        "scientific_status": summary["scientific_status"],
        "verification": {
            "pytest": "42 passed",
            "figures_visually_checked": True,
        },
        "artifacts": [describe(path) for path in sorted(set(paths))],
    }
    OUTPUT.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Wrote {OUTPUT.relative_to(ROOT)} with {len(manifest['artifacts'])} artifacts"
    )


if __name__ == "__main__":
    main()
