#!/usr/bin/env python3
"""Run the frozen M9b 8/12/20-bird development-only expansion."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch

from scripts.run_m9b_cross_species_pretraining import (
    _atomic_json,
    _collect_bird_logits,
    _complete_stage,
    _load_json,
    _loo_records,
    _record,
    _require_record,
    _run,
    _target_command,
    _verified_m8_baseline_metrics,
    create_selective_initialization,
    development_gate,
)
from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor


def _verify_expansion(
    expansion: dict[str, Any], primary_protocol: dict[str, Any]
) -> None:
    if expansion.get("status") != (
        "FROZEN_AFTER_PRIMARY_PASS_BEFORE_EXPANSION_SCORES"
    ):
        raise RuntimeError("M9b expansion protocol is not frozen")
    if expansion["expansion"]["method_changes_allowed"] is not False:
        raise RuntimeError("M9b expansion unexpectedly permits method changes")
    if expansion["analysis"]["external_test_scoring_allowed"] is not False:
        raise RuntimeError("M9b expansion permits external-test scoring")
    if expansion["expansion"]["training_seeds"] != primary_protocol["experiment"][
        "training_seeds"
    ]:
        raise RuntimeError("M9b expansion seeds differ from the primary screen")
    if expansion["expansion"]["budgets_birds"] != [8, 12, 20]:
        raise RuntimeError("M9b expansion budgets changed")


def _mean_effects(
    records: list[dict[str, Any]],
    *,
    seeds: list[int],
    birds: list[str],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    lookup = {
        (row["seed"], row["held_out_bird"], row["method"]): row for row in records
    }
    paired: list[dict[str, Any]] = []
    for seed in seeds:
        for bird in birds:
            baseline = lookup[(seed, bird, "m8_tracking_free_birdflow")]
            candidate = lookup[(seed, bird, "m9b_selective_pretraining")]
            paired.append(
                {
                    "seed": seed,
                    "bird": bird,
                    "s1_nll_improvement": baseline["coarse"]["nll"]
                    - candidate["coarse"]["nll"],
                    "s2_nll_improvement": baseline["fine"]["nll"]
                    - candidate["fine"]["nll"],
                    "joint_nll_improvement": baseline["joint_nll"]
                    - candidate["joint_nll"],
                    "s2_top1_change": candidate["fine"]["top1_accuracy"]
                    - baseline["fine"]["top1_accuracy"],
                    "s2_ece_change": candidate["fine"]["ece_15"]
                    - baseline["fine"]["ece_15"],
                }
            )
    per_bird: list[dict[str, Any]] = []
    metrics = (
        "s1_nll_improvement",
        "s2_nll_improvement",
        "joint_nll_improvement",
        "s2_top1_change",
        "s2_ece_change",
    )
    for bird in birds:
        rows = [row for row in paired if row["bird"] == bird]
        per_bird.append(
            {
                "bird": bird,
                **{
                    metric: sum(float(row[metric]) for row in rows) / len(rows)
                    for metric in metrics
                },
            }
        )
    return paired, per_bird


def _analyze_budget(
    *,
    budget: int,
    seeds: list[int],
    frame: pl.DataFrame,
    prior: BirdFlowPrior,
    m8_root: Path,
    output_root: Path,
    gate_config: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    records: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for seed in seeds:
        baseline_stage = (
            m8_root
            / f"budget_{budget}"
            / f"seed_{seed}"
            / "tracking_free_birdflow"
            / "stage_2"
        )
        candidate_stage = (
            output_root
            / f"budget_{budget}"
            / f"seed_{seed}"
            / "target_finetune"
            / "stage_2"
        )
        baseline_metrics = _verified_m8_baseline_metrics(
            m8_root, budget=budget, seed=seed
        )
        candidate_metrics = _load_json(candidate_stage / "training_metrics.json")
        for method, stage, metrics in (
            ("m8_tracking_free_birdflow", baseline_stage, baseline_metrics),
            ("m9b_selective_pretraining", candidate_stage, candidate_metrics),
        ):
            checkpoint = stage / "best"
            model = HierarchicalTrajectoryPredictor.from_pretrained(checkpoint)
            by_bird = _collect_bird_logits(
                model,
                frame,
                prior=prior,
                training_metrics=metrics,
                device=device,
            )
            records.extend(_loo_records(by_bird, method=method, seed=seed))
            inputs.extend(
                (
                    _record(stage / "training_metrics.json"),
                    _record(checkpoint / model.config_name),
                    _record(checkpoint / model.weights_name),
                )
            )
    birds = sorted(
        str(value)
        for value in frame["individual-local-identifier"].unique().to_list()
    )
    paired, per_bird = _mean_effects(records, seeds=seeds, birds=birds)
    gate = development_gate(per_bird, gate_config)
    return {
        "budget_birds": budget,
        "status": "PASS_BUDGET_CHECKS" if gate["passed"] else "FAIL_BUDGET_CHECKS",
        "gate": gate,
        "per_bird_seed_averaged_effects": per_bird,
        "paired_seed_bird_effects": paired,
        "leave_one_bird_out_records": records,
        "inputs": inputs,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--expansion-protocol",
        default="configs/m9b_cross_species_pretraining_expansion.json",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument(
        "--report-path",
        default="docs/research/M9B_CROSS_SPECIES_PRETRAINING_EXPANSION.json",
    )
    args = parser.parse_args()

    expansion_path = PROJECT_ROOT / args.expansion_protocol
    expansion = _load_json(expansion_path)
    primary_result_path = _require_record(expansion["parent_primary_result"])
    primary_protocol_path = _require_record(expansion["parent_protocol"])
    _require_record(expansion["source_audit"])
    primary_result = _load_json(primary_result_path)
    if primary_result.get("advance") is not True:
        raise RuntimeError("M9b primary screen did not authorize expansion")
    primary_protocol = _load_json(primary_protocol_path)
    _verify_expansion(expansion, primary_protocol)

    config = expansion["expansion"]
    output_root = PROJECT_ROOT / config["output_root"]
    source_root = PROJECT_ROOT / config["source_pretraining_root"]
    firewall = primary_protocol["target_data_firewall"]
    m8_root = PROJECT_ROOT / firewall["frozen_m8_results_root"]
    transfer = primary_protocol["experiment"]["transfer_policy"]
    budgets = [int(value) for value in config["budgets_birds"]]
    seeds = [int(value) for value in config["training_seeds"]]
    if not args.analysis_only:
        for budget in budgets:
            for seed in seeds:
                source_checkpoint = (
                    source_root
                    / f"seed_{seed}"
                    / "source_pretraining"
                    / "stage_1"
                    / "best"
                )
                primary_initialization_manifest = _load_json(
                    source_root
                    / f"seed_{seed}"
                    / "selective_initialization"
                    / "selective_initialization.json"
                )
                for expected in primary_initialization_manifest[
                    "source_checkpoint"
                ]:
                    _require_record(expected)
                baseline_metrics = _verified_m8_baseline_metrics(
                    m8_root, budget=budget, seed=seed
                )
                m8_initialization = (
                    m8_root
                    / f"budget_{budget}"
                    / f"seed_{seed}"
                    / "initialization"
                    / "tracking_free_birdflow"
                )
                seed_root = output_root / f"budget_{budget}" / f"seed_{seed}"
                initialization = seed_root / "selective_initialization"
                create_selective_initialization(
                    source_checkpoint=source_checkpoint,
                    m8_initialization=m8_initialization,
                    output_dir=initialization,
                    copied_prefixes=[
                        str(value) for value in transfer["copied_prefixes"]
                    ],
                    protected_prefixes=[
                        str(value)
                        for value in transfer["must_remain_m8_exact_prefixes"]
                    ],
                    seed=seed,
                )
                target_root = seed_root / "target_finetune"
                if not _complete_stage(target_root / "stage_2"):
                    _run(
                        _target_command(
                            baseline_metrics=baseline_metrics,
                            output_dir=target_root,
                            initialization=initialization,
                            device=args.device,
                            num_workers=int(config["execution_num_workers"]),
                        ),
                        seed_root / "target_finetune.log",
                    )
                print(f"budget={budget} seed={seed} complete", flush=True)

    development_path = _require_record(firewall["development_tokens"])
    prior_path = _require_record(firewall["m8_prior"])
    frame = pl.read_parquet(development_path).filter(
        pl.col("cohort_role") == firewall["calibration_role"]
    )
    prior = BirdFlowPrior.from_npz(prior_path, strict=True, transition_weight=0.5)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    budget_results = [
        _analyze_budget(
            budget=budget,
            seeds=seeds,
            frame=frame,
            prior=prior,
            m8_root=m8_root,
            output_root=output_root,
            gate_config=expansion["analysis"]["per_budget_checks"],
            device=device,
        )
        for budget in budgets
    ]
    passing = sum(result["gate"]["passed"] for result in budget_results)
    minimum = int(expansion["analysis"]["minimum_passing_expansion_budgets"])
    robust = passing >= minimum
    report = {
        "schema_version": 1,
        "milestone": "M9b-expansion",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": (
            "PASS_DEVELOPMENT_BUDGET_ROBUSTNESS"
            if robust
            else "FAIL_DEVELOPMENT_BUDGET_ROBUSTNESS"
        ),
        "development_budget_robust": robust,
        "passing_expansion_budgets": passing,
        "required_passing_expansion_budgets": minimum,
        "external_test_opened": False,
        "external_test_scored": False,
        "interpretation": expansion["analysis"]["interpretation"],
        "budget_results": budget_results,
        "inputs": [
            _record(expansion_path),
            _record(primary_result_path),
            _record(primary_protocol_path),
            _record(development_path),
            _record(prior_path),
        ],
    }
    report_path = PROJECT_ROOT / args.report_path
    _atomic_json(report_path, report)
    _atomic_json(output_root / "development_expansion_analysis.json", report)
    print(
        f"M9b expansion {report['status']}: passed budgets={passing}/{len(budgets)}",
        flush=True,
    )
    for result in budget_results:
        gate = result["gate"]
        print(
            f"budget={result['budget_birds']} S2_NLL="
            f"{gate['mean_bird_s2_nll_improvement']:.6f} "
            f"positive={gate['positive_birds']}/{gate['total_birds']} "
            f"pass={gate['passed']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
