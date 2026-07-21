#!/usr/bin/env python3
"""Run frozen M9d single-, multi-, and leave-one-source pretraining arms."""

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
    _complete_stage,
    _load_json,
    _pretraining_command,
    _record,
    _require_record,
    _run,
    _target_command,
    _verified_m8_baseline_metrics,
    create_selective_initialization,
)
from scripts.run_m9c_mechanism_ablation import (
    _bootstrap,
    _collect_bird_logits,
    _contrast,
    _loo_records,
    exact_sign_flip,
)
from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor


def _arm_gate(contrast: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    summary = contrast["summary"]
    checks = {
        "s2_nll_positive": summary["s2_nll"]["mean"] > 0.0,
        "minimum_positive_s2_birds": summary["s2_nll"]["positive_birds"]
        >= int(gate["minimum_positive_s2_birds"]),
        "s1_nll_guardrail": summary["s1_nll"]["mean"]
        >= float(gate["s1_nll_improvement_floor"]),
        "joint_nll_positive": summary["joint_nll"]["mean"] > 0.0,
        "s2_top1_guardrail": summary["s2_top1"]["mean"]
        >= float(gate["s2_top1_change_floor"]),
    }
    return {"checks": checks, "passed": all(checks.values())}


def select_candidate(arm_gates: dict[str, dict[str, Any]]) -> str | None:
    """Apply the frozen eligibility and maximum-S2 selection rule."""
    eligible = [
        (float(result["s2_nll_improvement"]), arm)
        for arm, result in arm_gates.items()
        if result["passed"]
    ]
    if not eligible:
        return None
    best_value = max(value for value, _ in eligible)
    return sorted(arm for value, arm in eligible if value == best_value)[0]


def _panel_contrast(
    lookup: dict[tuple[int, str, str], dict[str, Any]],
    *,
    seeds: list[int],
    birds: list[str],
    candidate: str,
    panel: list[str],
    replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    paired = []
    for seed in seeds:
        for bird in birds:
            candidate_row = lookup[(seed, bird, candidate)]
            panel_rows = [lookup[(seed, bird, arm)] for arm in panel]
            paired.append(
                {
                    "seed": seed,
                    "bird": bird,
                    "s1_nll": sum(row["s1"]["nll"] for row in panel_rows)
                    / len(panel_rows)
                    - candidate_row["s1"]["nll"],
                    "s2_nll": sum(row["s2"]["nll"] for row in panel_rows)
                    / len(panel_rows)
                    - candidate_row["s2"]["nll"],
                    "joint_nll": sum(row["joint_nll"] for row in panel_rows)
                    / len(panel_rows)
                    - candidate_row["joint_nll"],
                    "s2_top1": candidate_row["s2"]["top1_accuracy"]
                    - sum(row["s2"]["top1_accuracy"] for row in panel_rows)
                    / len(panel_rows),
                }
            )
    per_bird = []
    metrics = ("s1_nll", "s2_nll", "joint_nll", "s2_top1")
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
    summary = {}
    for index, metric in enumerate(metrics):
        values = [float(row[metric]) for row in per_bird]
        summary[metric] = {
            "mean": sum(values) / len(values),
            "positive_birds": sum(value > 0.0 for value in values),
            "bootstrap_95_ci": _bootstrap(
                values,
                replicates=replicates,
                seed=bootstrap_seed + index,
            ),
            "exact_sign_flip": exact_sign_flip(values),
        }
    return {
        "candidate": candidate,
        "equal_weight_panel": panel,
        "summary": summary,
        "per_bird_seed_averaged": per_bird,
        "paired_seed_bird": paired,
    }


def analyze(
    protocol: dict[str, Any], *, report_path: Path, device_name: str
) -> dict[str, Any]:
    m9b = _load_json(_require_record(protocol["frozen_inputs"]["m9b_protocol"]))
    firewall = m9b["target_data_firewall"]
    frame = pl.read_parquet(_require_record(firewall["development_tokens"])).filter(
        pl.col("cohort_role") == firewall["calibration_role"]
    )
    birds = sorted(
        str(value) for value in frame["individual-local-identifier"].unique().to_list()
    )
    if len(birds) != 6:
        raise RuntimeError("M9d expected six development calibration birds")
    prior = BirdFlowPrior.from_npz(
        _require_record(firewall["m8_prior"]), strict=True, transition_weight=0.5
    )
    device = torch.device(
        "cuda"
        if device_name == "auto" and torch.cuda.is_available()
        else ("cpu" if device_name == "auto" else device_name)
    )
    experiment = protocol["experiment"]
    seeds = [int(value) for value in experiment["training_seeds"]]
    budget = int(experiment["budget_birds"])
    m8_root = PROJECT_ROOT / firewall["frozen_m8_results_root"]
    output_root = PROJECT_ROOT / experiment["output_root"]
    records: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for seed in seeds:
        baseline_metrics = _verified_m8_baseline_metrics(
            m8_root, budget=budget, seed=seed
        )
        baseline_stage = (
            m8_root / f"budget_{budget}/seed_{seed}/tracking_free_birdflow/stage_2"
        )
        specs: list[tuple[str, Path, dict[str, Any]]] = [
            ("random_birdflow", baseline_stage, baseline_metrics)
        ]
        for arm in protocol["source_arms"]:
            stage = output_root / f"seed_{seed}/{arm}/target_finetune/stage_2"
            specs.append((arm, stage, _load_json(stage / "training_metrics.json")))
        for arm, stage, metrics in specs:
            model = HierarchicalTrajectoryPredictor.from_pretrained(stage / "best")
            by_bird = _collect_bird_logits(
                model,
                frame,
                prior=prior,
                training_metrics=metrics,
                device=device,
            )
            records.extend(_loo_records(by_bird, arm=arm, seed=seed))
            inputs.extend(
                (
                    _record(stage / "training_metrics.json"),
                    _record(stage / "best" / model.config_name),
                    _record(stage / "best" / model.weights_name),
                )
            )
    lookup = {(row["seed"], row["bird"], row["arm"]): row for row in records}
    evaluation = protocol["evaluation"]
    arm_contrasts = {}
    arm_gates = {}
    for index, arm in enumerate(protocol["source_arms"]):
        contrast = _contrast(
            lookup,
            seeds=seeds,
            birds=birds,
            candidate=arm,
            comparator="random_birdflow",
            bootstrap_replicates=int(evaluation["bootstrap_replicates"]),
            bootstrap_seed=int(evaluation["bootstrap_seed"]) + index * 10,
        )
        arm_contrasts[arm] = contrast
        gate = _arm_gate(contrast, evaluation["arm_gate"])
        gate["s2_nll_improvement"] = contrast["summary"]["s2_nll"]["mean"]
        arm_gates[arm] = gate
    pair_specs = {
        "all_three_vs_single_amewoo": ("all_three", "single_amewoo"),
        "all_three_vs_leave_out_amewoo": ("all_three", "leave_out_amewoo"),
        "all_three_vs_leave_out_turvul": ("all_three", "leave_out_turvul"),
        "all_three_vs_leave_out_lobcur": ("all_three", "leave_out_lobcur"),
    }
    pair_contrasts = {
        name: _contrast(
            lookup,
            seeds=seeds,
            birds=birds,
            candidate=candidate,
            comparator=comparator,
            bootstrap_replicates=int(evaluation["bootstrap_replicates"]),
            bootstrap_seed=int(evaluation["bootstrap_seed"]) + 200 + index * 10,
        )
        for index, (name, (candidate, comparator)) in enumerate(pair_specs.items())
    }
    diversity_control = _panel_contrast(
        lookup,
        seeds=seeds,
        birds=birds,
        candidate="all_three_size_matched",
        panel=["single_amewoo", "single_turvul", "single_lobcur"],
        replicates=int(evaluation["bootstrap_replicates"]),
        bootstrap_seed=int(evaluation["bootstrap_seed"]) + 300,
    )
    selected = select_candidate(arm_gates)
    report = {
        "schema_version": 1,
        "milestone": "M9d",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "SELECTED_PROSPECTIVE_CANDIDATE" if selected else "NO_ELIGIBLE_ARM",
        "scope": "development_only_exploratory_source_species_evidence",
        "external_target_opened": False,
        "external_target_scored": False,
        "arm_contrasts_vs_m8": arm_contrasts,
        "arm_gates": arm_gates,
        "pair_contrasts": pair_contrasts,
        "diversity_control": diversity_control,
        "selected_prospective_arm": selected,
        "selection_rule": protocol["prospective_candidate_selection"],
        "leave_one_bird_out_records": records,
        "inputs": [
            _record(PROJECT_ROOT / "configs/m9d_multisource_pretraining_protocol.json"),
            *inputs,
        ],
    }
    _atomic_json(report_path, report)
    _atomic_json(output_root / "development_analysis.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", default="configs/m9d_multisource_pretraining_protocol.json"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument(
        "--report-path", default="docs/research/M9D_MULTISOURCE_DEVELOPMENT.json"
    )
    args = parser.parse_args()
    protocol_path = PROJECT_ROOT / args.protocol
    protocol = _load_json(protocol_path)
    if protocol.get("status") != "FROZEN_BEFORE_FIRST_M9D_TARGET_SCORE":
        raise RuntimeError("M9d target protocol is not frozen")
    for expected in protocol["frozen_inputs"].values():
        _require_record(expected)
    sources = {
        arm: _require_record(spec["artifact"])
        for arm, spec in protocol["source_arms"].items()
    }
    m9b = _load_json(_require_record(protocol["frozen_inputs"]["m9b_protocol"]))
    firewall = m9b["target_data_firewall"]
    _require_record(firewall["development_tokens"])
    _require_record(firewall["m8_prior"])
    experiment = protocol["experiment"]
    output_root = PROJECT_ROOT / experiment["output_root"]
    m8_root = PROJECT_ROOT / firewall["frozen_m8_results_root"]
    budget = int(experiment["budget_birds"])
    transfer = experiment["transfer_policy"]
    if not args.analysis_only:
        for seed_value in experiment["training_seeds"]:
            seed = int(seed_value)
            baseline_metrics = _verified_m8_baseline_metrics(
                m8_root, budget=budget, seed=seed
            )
            m8_initialization = (
                m8_root
                / f"budget_{budget}/seed_{seed}/initialization/tracking_free_birdflow"
            )
            for arm, source_path in sources.items():
                arm_root = output_root / f"seed_{seed}/{arm}"
                source_root = arm_root / "source_pretraining"
                source_stage = source_root / "stage_1"
                source_frame = pl.read_parquet(source_path)
                validation_ids = sorted(
                    str(value)
                    for value in source_frame.filter(
                        pl.col("pretraining_role") == "validation"
                    )["individual-local-identifier"]
                    .unique()
                    .to_list()
                )
                if not _complete_stage(source_stage):
                    _run(
                        _pretraining_command(
                            protocol,
                            seed=seed,
                            source_path=source_path,
                            output_dir=source_root,
                            validation_ids=validation_ids,
                            device=args.device,
                        ),
                        arm_root / "source_pretraining.log",
                    )
                initialization = arm_root / "selective_initialization"
                create_selective_initialization(
                    source_checkpoint=source_stage / "best",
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
                target_root = arm_root / "target_finetune"
                if not _complete_stage(target_root / "stage_2"):
                    _run(
                        _target_command(
                            baseline_metrics=baseline_metrics,
                            output_dir=target_root,
                            initialization=initialization,
                            device=args.device,
                            num_workers=int(experiment["execution_num_workers"]),
                        ),
                        arm_root / "target_finetune.log",
                    )
                print(f"seed={seed} arm={arm} complete", flush=True)
    report = analyze(
        protocol,
        report_path=PROJECT_ROOT / args.report_path,
        device_name=args.device,
    )
    print(
        f"M9d {report['status']}: selected={report['selected_prospective_arm']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
