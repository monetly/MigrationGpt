#!/usr/bin/env python3
"""Freeze M10 calibration and score the locked independent external cohort."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from scripts.run_m9b_cross_species_pretraining import (
    _atomic_json,
    _fit_temperature,
    _load_json,
    _metrics,
    _record,
    _require_record,
)
from scripts.run_m9c_mechanism_ablation import _bootstrap, exact_sign_flip
from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_prediction_data import (
    PredictionColumns,
    TrajectoryPredictionDataset,
)
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor

DRAFT_STATUS = "DRAFT_METADATA_ONLY"
FROZEN_STATUS = "FROZEN_BEFORE_EXTERNAL_EVENT_DOWNLOAD"


def evaluation_chunks(frame: pl.DataFrame, *, sequence_length: int) -> pl.DataFrame:
    """Split segments so every next-token target occurs in exactly one chunk."""
    if sequence_length <= 0:
        raise ValueError("sequence_length must be positive")
    required = {"trajectory-segment-id", "timestamp"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"frame is missing chunking columns: {sorted(missing)}")
    chunks: list[pl.DataFrame] = []
    for segment in frame.partition_by("trajectory-segment-id", maintain_order=True):
        ordered = segment.sort("timestamp")
        segment_id = str(ordered["trajectory-segment-id"][0])
        for chunk_index, start in enumerate(
            range(0, ordered.height - 1, sequence_length)
        ):
            end = min(start + sequence_length + 1, ordered.height)
            chunks.append(
                ordered.slice(start, end - start).with_columns(
                    pl.lit(f"{segment_id}::eval-{chunk_index:04d}").alias(
                        "m10-evaluation-chunk-id"
                    )
                )
            )
    if not chunks:
        raise RuntimeError("No M10 evaluation chunks were available")
    output = pl.concat(chunks, how="vertical")
    expected = sum(
        max(0, part.height - 1) for part in frame.partition_by("trajectory-segment-id")
    )
    actual = sum(
        max(0, part.height - 1)
        for part in output.partition_by("m10-evaluation-chunk-id")
    )
    if actual != expected:
        raise RuntimeError("M10 evaluation chunking duplicated or omitted transitions")
    return output


@torch.no_grad()
def collect_bird_logits(
    model: HierarchicalTrajectoryPredictor,
    frame: pl.DataFrame,
    *,
    prior: BirdFlowPrior,
    sequence_length: int,
    species_column: str,
    device: torch.device,
) -> dict[str, tuple[Tensor, Tensor, Tensor, Tensor]]:
    """Collect exactly-once transition logits separately for every bird."""
    chunked = evaluation_chunks(frame, sequence_length=sequence_length)
    bird_column = "individual-local-identifier"
    result: dict[str, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
    model = model.to(device).eval()
    for bird in sorted(str(value) for value in chunked[bird_column].unique().to_list()):
        dataset = TrajectoryPredictionDataset(
            chunked.filter(pl.col(bird_column) == bird),
            sequence_length=sequence_length,
            stride=sequence_length,
            min_sequence_length=1,
            birdflow_prior=prior,
            columns=PredictionColumns(species=species_column),
            sequence_group_column="m10-evaluation-chunk-id",
        )
        loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
        collected: tuple[list[Tensor], list[Tensor], list[Tensor], list[Tensor]] = (
            [],
            [],
            [],
            [],
        )
        for batch in loader:
            padding_mask = batch["padding_mask"].to(device)
            output = model(
                batch["coarse_ids"].to(device),
                batch["fine_ids"].to(device),
                padding_mask=padding_mask,
                birdflow_context=batch["birdflow_context"].to(device),
                birdflow_coarse_prior=batch["birdflow_coarse_prior"].to(device),
                coarse_targets=batch["coarse_targets"].to(device),
                fine_targets=batch["fine_targets"].to(device),
            )
            valid_cpu = (~padding_mask).cpu()
            collected[0].append(output.coarse_logits[~padding_mask].float().cpu())
            collected[1].append(batch["coarse_targets"][valid_cpu].long())
            collected[2].append(output.fine_logits[~padding_mask].float().cpu())
            collected[3].append(batch["fine_targets"][valid_cpu].long())
        if not collected[0]:
            raise RuntimeError(f"M10 bird has no scored transitions: {bird}")
        result[bird] = tuple(torch.cat(values) for values in collected)  # type: ignore[assignment]
    return result


def _stage(protocol: dict[str, Any], *, arm: str, seed: int) -> Path:
    selection = protocol["development_selection"]
    key = (
        "candidate_stage_template"
        if arm == selection["candidate_label"]
        else "comparator_stage_template"
    )
    return PROJECT_ROOT / str(selection[key]).format(seed=seed)


def _verified_stage(
    protocol: dict[str, Any], *, arm: str, seed: int
) -> tuple[Path, dict[str, Any], list[dict[str, Any]]]:
    stage = _stage(protocol, arm=arm, seed=seed)
    metrics_path = stage / "training_metrics.json"
    metrics = _load_json(metrics_path)
    checkpoint = stage / "best"
    model = HierarchicalTrajectoryPredictor.from_pretrained(checkpoint)
    records = [
        _record(metrics_path),
        _record(checkpoint / model.config_name),
        _record(checkpoint / model.weights_name),
    ]
    recorded = metrics.get("best_checkpoint") or []
    by_name = {Path(item["path"]).name: item for item in recorded}
    for actual in records[1:]:
        expected = by_name.get(Path(actual["path"]).name)
        if (
            expected is None
            or expected["bytes"] != actual["bytes"]
            or expected["sha256"] != actual["sha256"]
        ):
            raise RuntimeError(f"Checkpoint record mismatch for {arm}, seed {seed}")
    return stage, metrics, records


def freeze_calibration(
    protocol: dict[str, Any], *, output_path: Path, device_name: str
) -> dict[str, Any]:
    """Fit development-only temperatures before external event acquisition."""
    if protocol.get("status") != DRAFT_STATUS:
        raise RuntimeError("Calibration freeze requires the metadata-only draft")
    if output_path.exists():
        raise RuntimeError(f"Calibration artifact already exists: {output_path}")
    selection = protocol["development_selection"]
    development_report = _load_json(_require_record(selection["report"]))
    _require_record(selection["protocol"])
    if development_report.get("status") != selection["required_report_status"]:
        raise RuntimeError("M9d development report status changed")
    if (
        development_report.get("selected_prospective_arm")
        != selection["required_selected_arm"]
    ):
        raise RuntimeError("M9d selected arm changed")
    frame = pl.read_parquet(
        _require_record(protocol["frozen_inputs"]["development_tokens"])
    ).filter(pl.col("cohort_role") == "calibration")
    if frame["individual-local-identifier"].n_unique() != 6:
        raise RuntimeError("M10 expected six frozen development calibration birds")
    prior = BirdFlowPrior.from_npz(
        _require_record(protocol["frozen_inputs"]["birdflow_prior"]),
        strict=True,
        transition_weight=0.5,
    )
    device = torch.device(
        "cuda"
        if device_name == "auto" and torch.cuda.is_available()
        else ("cpu" if device_name == "auto" else device_name)
    )
    sequence_length = int(protocol["calibration"]["evaluation_sequence_length"])
    arms = (selection["comparator_label"], selection["candidate_label"])
    rows: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    transition_counts: dict[str, int] | None = None
    for seed_value in selection["training_seeds"]:
        seed = int(seed_value)
        for arm in arms:
            stage, metrics, records = _verified_stage(protocol, arm=arm, seed=seed)
            model = HierarchicalTrajectoryPredictor.from_pretrained(stage / "best")
            by_bird = collect_bird_logits(
                model,
                frame,
                prior=prior,
                sequence_length=sequence_length,
                species_column=str(metrics["arguments"]["species_column"]),
                device=device,
            )
            counts = {bird: int(values[1].numel()) for bird, values in by_bird.items()}
            if transition_counts is None:
                transition_counts = counts
            elif counts != transition_counts:
                raise RuntimeError(
                    "M10 development transition counts drifted across models"
                )
            s1_temperature = _fit_temperature(
                torch.cat([values[0] for values in by_bird.values()]),
                torch.cat([values[1] for values in by_bird.values()]),
            )
            s2_temperature = _fit_temperature(
                torch.cat([values[2] for values in by_bird.values()]),
                torch.cat([values[3] for values in by_bird.values()]),
            )
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "s1_temperature": s1_temperature,
                    "s2_temperature": s2_temperature,
                    "development_birds": len(by_bird),
                    "development_transitions": sum(counts.values()),
                    "checkpoint": records,
                }
            )
            inputs.extend(records)
    report = {
        "schema_version": 1,
        "milestone": str(protocol.get("milestone", "M10")),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_DEVELOPMENT_ONLY_TEMPERATURES",
        "external_event_payload_opened": False,
        "selected_candidate": selection["candidate_label"],
        "comparator": selection["comparator_label"],
        "calibration_birds": sorted(
            str(value)
            for value in frame["individual-local-identifier"].unique().to_list()
        ),
        "transition_counts_by_bird": transition_counts,
        "sequence_length": sequence_length,
        "temperatures": rows,
        "inputs": [
            _record(PROJECT_ROOT / "configs/m10_external_confirmation_protocol.json"),
            _record(PROJECT_ROOT / selection["report"]["path"]),
            _record(PROJECT_ROOT / selection["protocol"]["path"]),
            _record(
                PROJECT_ROOT / protocol["frozen_inputs"]["development_tokens"]["path"]
            ),
            _record(PROJECT_ROOT / protocol["frozen_inputs"]["birdflow_prior"]["path"]),
            *inputs,
        ],
    }
    _atomic_json(output_path, report)
    return report


def _temperature_lookup(
    calibration: dict[str, Any],
) -> dict[tuple[int, str], tuple[float, float]]:
    lookup = {
        (int(row["seed"]), str(row["arm"])): (
            float(row["s1_temperature"]),
            float(row["s2_temperature"]),
        )
        for row in calibration["temperatures"]
    }
    return lookup


def exact_binomial_sign_test(values: list[float]) -> dict[str, float | int]:
    """Return an exact paired sign test, excluding exact-zero ties."""
    nonzero = [value for value in values if value != 0.0]
    positive = sum(value > 0.0 for value in nonzero)
    total = len(nonzero)
    if total == 0:
        return {
            "positive": 0,
            "negative": 0,
            "ties": len(values),
            "nonzero": 0,
            "positive_fraction": 0.0,
            "one_sided_positive_p": 1.0,
            "two_sided_p": 1.0,
        }
    denominator = 2**total
    upper = sum(math.comb(total, count) for count in range(positive, total + 1))
    lower = sum(math.comb(total, count) for count in range(0, positive + 1))
    return {
        "positive": positive,
        "negative": total - positive,
        "ties": len(values) - total,
        "nonzero": total,
        "positive_fraction": positive / total,
        "one_sided_positive_p": upper / denominator,
        "two_sided_p": min(1.0, 2.0 * min(upper, lower) / denominator),
    }


def _summarize_effects(
    per_bird: list[dict[str, Any]],
    *,
    evaluation: dict[str, Any],
    paired_test_method: str,
) -> dict[str, Any]:
    metrics = ("s1_nll", "s2_nll", "joint_nll", "s2_top1", "s2_ece")
    summary: dict[str, Any] = {}
    inference = evaluation["inference"]
    for index, metric in enumerate(metrics):
        values = [float(row[metric]) for row in per_bird]
        if paired_test_method == "exact_binomial_sign_test":
            paired_test = exact_binomial_sign_test(values)
        elif paired_test_method == "exhaustive_mean_sign_flip":
            paired_test = exact_sign_flip(values)
        else:
            raise RuntimeError(f"Unsupported M10 paired test: {paired_test_method}")
        summary[metric] = {
            "mean": sum(values) / len(values),
            "positive_birds": sum(value > 0.0 for value in values),
            "total_birds": len(values),
            "bootstrap_95_ci": _bootstrap(
                values,
                replicates=int(inference["bootstrap_replicates"]),
                seed=int(inference["bootstrap_seed"]) + index,
            ),
            "paired_test": {
                "method": paired_test_method,
                **paired_test,
            },
        }
    return summary


def confirmation_gate(summary: dict[str, Any], gate: dict[str, Any]) -> dict[str, Any]:
    """Apply the single frozen M10 confirmatory decision rule."""
    s2 = summary["s2_nll"]
    fraction = s2["positive_birds"] / s2["total_birds"]
    checks = {
        "mean_s2_nll_positive": s2["mean"] > 0.0,
        "s2_bootstrap_lower_positive": s2["bootstrap_95_ci"][0] > 0.0,
        "s2_exact_one_sided_p": s2["paired_test"]["one_sided_positive_p"]
        <= float(gate["s2_exact_one_sided_sign_flip_p_max"]),
        "positive_s2_bird_fraction": fraction
        >= float(gate["minimum_positive_s2_bird_fraction"]),
        "s1_nll_guardrail": summary["s1_nll"]["mean"]
        >= float(gate["mean_s1_nll_improvement_floor"]),
        "joint_nll_positive": summary["joint_nll"]["mean"] > 0.0,
        "s2_top1_guardrail": summary["s2_top1"]["mean"]
        >= float(gate["mean_s2_top1_change_floor"]),
    }
    return {
        "checks": checks,
        "positive_s2_bird_fraction": fraction,
        "passed": all(checks.values()),
    }


def score_external(
    protocol: dict[str, Any],
    *,
    protocol_path: Path,
    report_path: Path,
    device_name: str,
    amendment_path: Path | None,
) -> dict[str, Any]:
    """Score the untouched external cohort using only locked models and temperatures."""
    if protocol.get("status") != FROZEN_STATUS:
        raise RuntimeError("M10 protocol is not frozen before external download")
    calibration_path = _require_record(protocol["calibration"]["artifact"])
    calibration = _load_json(calibration_path)
    if calibration.get("status") != "FROZEN_DEVELOPMENT_ONLY_TEMPERATURES":
        raise RuntimeError("M10 calibration artifact is not frozen")
    audit_path = PROJECT_ROOT / protocol["cohort"]["audit_path"]
    audit = _load_json(audit_path)
    if audit.get("status") != "PASS_FROZEN_EXTERNAL_COHORT":
        raise RuntimeError("M10 external cohort audit did not pass")
    protocol_record = _record(protocol_path)
    if audit.get("frozen_protocol") != protocol_record:
        raise RuntimeError("M10 cohort was not built under the current frozen protocol")
    if report_path.exists():
        raise RuntimeError(f"M10 result artifact already exists: {report_path}")
    amendment_record = None
    paired_test_method = "exhaustive_mean_sign_flip"
    if amendment_path is not None:
        amendment = _load_json(amendment_path)
        if amendment.get("status") != "FROZEN_BLINDED_BEFORE_RESULT_DISCLOSURE":
            raise RuntimeError("M10 statistical amendment is not frozen and blinded")
        if amendment.get("frozen_protocol") != protocol_record:
            raise RuntimeError("M10 statistical amendment protocol hash mismatch")
        if amendment.get("frozen_cohort_audit") != _record(audit_path):
            raise RuntimeError("M10 statistical amendment cohort hash mismatch")
        disclosure = amendment["result_disclosure_state"]
        if disclosure.get("artifact_existed_at_amendment") is not False:
            raise RuntimeError("M10 statistical amendment was not made before results")
        paired_test_method = "exact_binomial_sign_test"
        amendment_record = _record(amendment_path)
    frame = pl.read_parquet(_require_record(audit["artifact"]))
    prior = BirdFlowPrior.from_npz(
        _require_record(protocol["frozen_inputs"]["birdflow_prior"]),
        strict=True,
        transition_weight=0.5,
    )
    device = torch.device(
        "cuda"
        if device_name == "auto" and torch.cuda.is_available()
        else ("cpu" if device_name == "auto" else device_name)
    )
    selection = protocol["development_selection"]
    sequence_length = int(protocol["calibration"]["evaluation_sequence_length"])
    temperatures = _temperature_lookup(calibration)
    arms = (selection["comparator_label"], selection["candidate_label"])
    records: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for seed_value in selection["training_seeds"]:
        seed = int(seed_value)
        for arm in arms:
            stage, metrics, stage_records = _verified_stage(
                protocol, arm=arm, seed=seed
            )
            model = HierarchicalTrajectoryPredictor.from_pretrained(stage / "best")
            by_bird = collect_bird_logits(
                model,
                frame,
                prior=prior,
                sequence_length=sequence_length,
                species_column=str(metrics["arguments"]["species_column"]),
                device=device,
            )
            s1_temperature, s2_temperature = temperatures[(seed, arm)]
            for bird, values in by_bird.items():
                s1 = _metrics(values[0], values[1], s1_temperature)
                s2 = _metrics(values[2], values[3], s2_temperature)
                records.append(
                    {
                        "seed": seed,
                        "arm": arm,
                        "bird": bird,
                        "transitions": int(values[1].numel()),
                        "s1": s1,
                        "s2": s2,
                        "joint_nll": s1["nll"] + s2["nll"],
                    }
                )
            inputs.extend(stage_records)
    lookup = {(row["seed"], row["bird"], row["arm"]): row for row in records}
    birds = sorted(
        str(value) for value in frame["individual-local-identifier"].unique().to_list()
    )
    paired: list[dict[str, Any]] = []
    for seed_value in selection["training_seeds"]:
        seed = int(seed_value)
        for bird in birds:
            base = lookup[(seed, bird, selection["comparator_label"])]
            candidate = lookup[(seed, bird, selection["candidate_label"])]
            paired.append(
                {
                    "seed": seed,
                    "bird": bird,
                    "transitions": base["transitions"],
                    "s1_nll": base["s1"]["nll"] - candidate["s1"]["nll"],
                    "s2_nll": base["s2"]["nll"] - candidate["s2"]["nll"],
                    "joint_nll": base["joint_nll"] - candidate["joint_nll"],
                    "s2_top1": candidate["s2"]["top1_accuracy"]
                    - base["s2"]["top1_accuracy"],
                    "s2_ece": candidate["s2"]["ece_15"] - base["s2"]["ece_15"],
                }
            )
    per_bird = []
    for bird in birds:
        rows = [row for row in paired if row["bird"] == bird]
        per_bird.append(
            {
                "bird": bird,
                "transitions": rows[0]["transitions"],
                **{
                    metric: sum(float(row[metric]) for row in rows) / len(rows)
                    for metric in ("s1_nll", "s2_nll", "joint_nll", "s2_top1", "s2_ece")
                },
            }
        )
    evaluation = protocol["evaluation"]
    summary = _summarize_effects(
        per_bird,
        evaluation=evaluation,
        paired_test_method=paired_test_method,
    )
    gate = confirmation_gate(summary, evaluation["confirmation_gate"])
    report = {
        "schema_version": 1,
        "milestone": str(protocol.get("milestone", "M10")),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_INDEPENDENT_EXTERNAL_CONFIRMATION"
        if gate["passed"]
        else "FAIL_INDEPENDENT_EXTERNAL_CONFIRMATION",
        "advance": gate["passed"],
        "prospective_scope": protocol["interpretation"],
        "blinded_statistical_amendment": amendment_record,
        "paired_test_method": paired_test_method,
        "candidate": selection["candidate_label"],
        "comparator": selection["comparator_label"],
        "external_study": protocol["external_source"],
        "eligible_birds": len(birds),
        "gate": gate,
        "summary": summary,
        "per_bird_seed_averaged_effects": per_bird,
        "paired_seed_bird_effects": paired,
        "model_metric_records": records,
        "inputs": [
            protocol_record,
            _record(calibration_path),
            _record(audit_path),
            _record(PROJECT_ROOT / audit["artifact"]["path"]),
            *([amendment_record] if amendment_record is not None else []),
            *inputs,
        ],
    }
    _atomic_json(report_path, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", default="configs/m10_external_confirmation_protocol.json"
    )
    parser.add_argument("--device", default="auto")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--freeze-calibration", action="store_true")
    mode.add_argument("--score", action="store_true")
    parser.add_argument(
        "--calibration-output", default="docs/research/M10_CALIBRATION_FREEZE.json"
    )
    parser.add_argument(
        "--report-path", default="docs/research/M10_EXTERNAL_CONFIRMATION.json"
    )
    parser.add_argument("--statistical-amendment")
    args = parser.parse_args()
    protocol_path = PROJECT_ROOT / args.protocol
    protocol = _load_json(protocol_path)
    if args.freeze_calibration:
        report = freeze_calibration(
            protocol,
            output_path=PROJECT_ROOT / args.calibration_output,
            device_name=args.device,
        )
        print(f"Frozen {len(report['temperatures'])} M10 calibration rows")
    else:
        report = score_external(
            protocol,
            protocol_path=protocol_path,
            report_path=PROJECT_ROOT / args.report_path,
            device_name=args.device,
            amendment_path=(
                PROJECT_ROOT / args.statistical_amendment
                if args.statistical_amendment
                else None
            ),
        )
        s2_mean = report["summary"]["s2_nll"]["mean"]
        print(f"{report['status']}: birds={report['eligible_birds']} S2={s2_mean:.6f}")


if __name__ == "__main__":
    main()
