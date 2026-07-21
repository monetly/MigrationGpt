#!/usr/bin/env python3
"""Run and analyze the frozen M9b selective cross-species pretraining screen."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch
from torch import Tensor
from torch.nn import functional as F
from torch.utils.data import DataLoader

from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_prediction_data import (
    PredictionColumns,
    TrajectoryPredictionDataset,
)
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _relative(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(resolved)


def _record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    return {
        "path": _relative(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _load_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected JSON object: {path}")
    return payload


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def _require_record(expected: dict[str, Any]) -> Path:
    path = PROJECT_ROOT / expected["path"]
    actual = _record(path)
    if actual["bytes"] != expected["bytes"] or actual["sha256"] != expected["sha256"]:
        raise RuntimeError(f"Frozen input changed: {expected['path']}")
    return path


def _verify_protocol(protocol: dict[str, Any]) -> None:
    if protocol.get("status") != "FROZEN_BEFORE_FIRST_M9B_TARGET_MODEL_SCORE":
        raise RuntimeError("M9b protocol is not frozen")
    firewall = protocol["target_data_firewall"]
    if firewall["training_may_read_external_test"] is not False:
        raise RuntimeError("M9b protocol does not forbid external-test training access")
    if firewall["analysis_may_read_external_test"] is not False:
        raise RuntimeError("M9b protocol does not forbid external-test analysis access")
    if protocol["experiment"]["primary_budget_birds"] != 4:
        raise RuntimeError("M9b primary budget must remain four birds")


def _run(command: list[str], log_path: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print("RUN", " ".join(command), flush=True)
    with log_path.open("w", encoding="utf-8") as handle:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
            text=True,
        )
    if completed.returncode:
        tail = log_path.read_text(encoding="utf-8").splitlines()[-30:]
        raise RuntimeError(
            f"Command failed with exit={completed.returncode}:\n" + "\n".join(tail)
        )


def _complete_stage(stage_dir: Path) -> bool:
    return all(
        path.is_file()
        for path in (
            stage_dir / "training_metrics.json",
            stage_dir / "best" / HierarchicalTrajectoryPredictor.config_name,
            stage_dir / "best" / HierarchicalTrajectoryPredictor.weights_name,
        )
    )


def _verified_m8_baseline_metrics(
    m8_root: Path,
    *,
    budget: int,
    seed: int,
) -> dict[str, Any]:
    """Verify the frozen M8 comparator records before reuse."""
    run_manifest = _load_json(m8_root / "run_manifest.json")
    if run_manifest.get("status") != "training_complete":
        raise RuntimeError("Frozen M8 training manifest is incomplete")
    matches = [
        item
        for item in run_manifest["experiments"]
        if item["budget_birds"] == budget
        and item["training_seed"] == seed
        and item["model"] == "tracking_free_birdflow"
    ]
    if len(matches) != 1 or matches[0].get("status") != "complete":
        raise RuntimeError(
            f"Missing frozen M8 comparator for budget={budget}, seed={seed}"
        )
    experiment = matches[0]
    metrics_path = _require_record(experiment["training_metrics"])
    metrics = _load_json(metrics_path)
    for expected in metrics["best_checkpoint"]:
        _require_record(expected)
    initialization = (
        m8_root
        / f"budget_{budget}"
        / f"seed_{seed}"
        / "initialization"
        / "paired_initialization.json"
    )
    initialization_manifest = _load_json(initialization)
    if initialization_manifest.get("exact_match") is not True:
        raise RuntimeError("Frozen M8 comparator initialization is not paired-exact")
    for expected in initialization_manifest["checkpoints"][
        "tracking_free_birdflow"
    ]:
        _require_record(expected)
    return metrics


def _pretraining_command(
    protocol: dict[str, Any],
    *,
    seed: int,
    source_path: Path,
    output_dir: Path,
    validation_ids: list[str],
    device: str,
) -> list[str]:
    config = protocol["experiment"]["pretraining"]
    return [
        sys.executable,
        "scripts/train_trajectory_predictor.py",
        "--stage",
        "1",
        "--data-path",
        _relative(source_path),
        "--output-dir",
        _relative(output_dir),
        "--species-column",
        "individual-taxon-canonical-name",
        "--sequence-length",
        str(config["sequence_length"]),
        "--stride",
        str(config["stride"]),
        "--min-sequence-length",
        str(config["min_sequence_length"]),
        "--model-dim",
        str(config["model_dim"]),
        "--layers",
        str(config["layers"]),
        "--heads",
        str(config["heads"]),
        "--feedforward-dim",
        str(config["feedforward_dim"]),
        "--dropout",
        str(config["dropout"]),
        "--epochs",
        str(config["epochs"]),
        "--batch-size",
        str(config["batch_size"]),
        "--learning-rate",
        str(config["learning_rate"]),
        "--weight-decay",
        str(config["weight_decay"]),
        "--grad-clip",
        str(config["grad_clip"]),
        "--validation-bird-ids",
        *validation_ids,
        "--sequence-group-column",
        "trajectory-segment-id",
        "--split-unit",
        "bird",
        "--checkpoint-selection-metric",
        str(config["checkpoint_selection_metric"]),
        "--num-workers",
        str(config["num_workers"]),
        "--device",
        device,
        "--seed",
        str(seed),
    ]


def create_selective_initialization(
    *,
    source_checkpoint: Path,
    m8_initialization: Path,
    output_dir: Path,
    copied_prefixes: list[str],
    protected_prefixes: list[str],
    seed: int,
) -> dict[str, Any]:
    """Copy only frozen fine/shared tensors into an exact M8 stage-2 shell."""
    source = HierarchicalTrajectoryPredictor.from_pretrained(source_checkpoint)
    target = HierarchicalTrajectoryPredictor.from_pretrained(m8_initialization)
    source_state = source.state_dict()
    original_target_state = {
        name: value.clone() for name, value in target.state_dict().items()
    }
    target_state = target.state_dict()
    copied_names = sorted(
        name
        for name in target_state
        if any(name.startswith(prefix) for prefix in copied_prefixes)
    )
    if not copied_names:
        raise RuntimeError("M9b transfer whitelist selected no tensors")
    for name in copied_names:
        if (
            name not in source_state
            or source_state[name].shape != target_state[name].shape
        ):
            raise RuntimeError(f"Incompatible M9b transfer tensor: {name}")
        target_state[name] = source_state[name].clone()
    target.load_state_dict(target_state)
    final_state = target.state_dict()
    if any(
        not torch.equal(final_state[name], source_state[name])
        for name in copied_names
    ):
        raise RuntimeError("Transferred M9b tensors are not exact source copies")
    protected_names = sorted(
        name
        for name in final_state
        if any(name.startswith(prefix) for prefix in protected_prefixes)
    )
    missing_protected = [
        prefix
        for prefix in protected_prefixes
        if not any(name.startswith(prefix) for name in protected_names)
    ]
    if missing_protected:
        raise RuntimeError(
            f"Protected M8 prefixes matched no tensors: {missing_protected}"
        )
    changed_unlisted = sorted(
        name
        for name in final_state
        if name not in copied_names
        and not torch.equal(final_state[name], original_target_state[name])
    )
    if changed_unlisted:
        raise RuntimeError(
            f"Unlisted tensors changed during M9b transfer: {changed_unlisted}"
        )
    if any(
        not torch.equal(final_state[name], original_target_state[name])
        for name in protected_names
    ):
        raise RuntimeError("M9b transfer changed a protected M8 tensor")
    target.save_pretrained(output_dir)
    manifest = {
        "schema_version": 1,
        "milestone": "M9b",
        "seed": seed,
        "transfer_policy": "fine_local_plus_shared_temporal",
        "copied_tensor_count": len(copied_names),
        "copied_parameter_count": sum(
            int(final_state[name].numel()) for name in copied_names
        ),
        "copied_tensor_names": copied_names,
        "protected_tensor_count": len(protected_names),
        "protected_tensor_names": protected_names,
        "unlisted_changed_tensors": changed_unlisted,
        "source_checkpoint": [
            _record(source_checkpoint / source.config_name),
            _record(source_checkpoint / source.weights_name),
        ],
        "m8_initialization": [
            _record(m8_initialization / target.config_name),
            _record(m8_initialization / target.weights_name),
        ],
        "artifact": [
            _record(output_dir / target.config_name),
            _record(output_dir / target.weights_name),
        ],
    }
    _atomic_json(output_dir / "selective_initialization.json", manifest)
    return manifest


def _target_command(
    *,
    baseline_metrics: dict[str, Any],
    output_dir: Path,
    initialization: Path,
    device: str,
    num_workers: int,
) -> list[str]:
    args = baseline_metrics["arguments"]
    command = [
        sys.executable,
        "scripts/train_trajectory_predictor.py",
        "--stage",
        "2",
        "--data-path",
        str(args["data_path"]),
        "--output-dir",
        _relative(output_dir),
        "--birdflow-prior",
        str(args["birdflow_prior"]),
        "--birdflow-prior-scale",
        str(args["birdflow_prior_scale"]),
        "--fixed-birdflow-prior-scale",
        "--species-column",
        str(args["species_column"]),
        "--sequence-length",
        str(args["sequence_length"]),
        "--stride",
        str(args["stride"]),
        "--min-sequence-length",
        str(args["min_sequence_length"]),
        "--model-dim",
        str(args["model_dim"]),
        "--layers",
        str(args["layers"]),
        "--heads",
        str(args["heads"]),
        "--feedforward-dim",
        str(args["feedforward_dim"]),
        "--dropout",
        str(args["dropout"]),
        "--epochs",
        str(args["epochs"]),
        "--batch-size",
        str(args["batch_size"]),
        "--learning-rate",
        str(args["learning_rate"]),
        "--weight-decay",
        str(args["weight_decay"]),
        "--grad-clip",
        str(args["grad_clip"]),
        "--validation-bird-ids",
        *[str(value) for value in args["validation_bird_ids"]],
        "--training-bird-ids",
        *[str(value) for value in args["training_bird_ids"]],
        "--development-only",
        "--sequence-group-column",
        str(args["sequence_group_column"]),
        "--strict-birdflow-prior",
        "--birdflow-transition-weight",
        str(args["birdflow_transition_weight"]),
        "--split-unit",
        str(args["split_unit"]),
        "--initialize-from",
        _relative(initialization),
        "--checkpoint-selection-metric",
        str(args["checkpoint_selection_metric"]),
        "--num-workers",
        str(num_workers),
        "--device",
        device,
        "--seed",
        str(args["seed"]),
    ]
    return command


def _fit_temperature(logits: Tensor, targets: Tensor) -> float:
    logits = logits.double()
    targets = targets.long()
    log_temperature = torch.zeros((), dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.LBFGS(
        [log_temperature],
        lr=0.25,
        max_iter=100,
        tolerance_grad=1e-10,
        tolerance_change=1e-12,
        line_search_fn="strong_wolfe",
    )

    def closure() -> Tensor:
        optimizer.zero_grad()
        temperature = log_temperature.exp().clamp(0.05, 20.0)
        loss = F.cross_entropy(logits / temperature, targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    temperature = float(log_temperature.detach().exp().clamp(0.05, 20.0))
    if not math.isfinite(temperature):
        raise RuntimeError("M9b temperature fit was non-finite")
    return temperature


def _ece(logits: Tensor, targets: Tensor, bins: int = 15) -> float:
    probabilities = F.softmax(logits.float(), dim=-1)
    confidence, prediction = probabilities.max(dim=-1)
    correct = prediction.eq(targets).float()
    value = torch.zeros((), dtype=torch.float32)
    boundaries = torch.linspace(0.0, 1.0, bins + 1)
    for lower, upper in zip(boundaries[:-1], boundaries[1:], strict=True):
        selected = (confidence > lower) & (confidence <= upper)
        if selected.any():
            value += selected.float().mean() * (
                confidence[selected].mean() - correct[selected].mean()
            ).abs()
    return float(value)


def _metrics(logits: Tensor, targets: Tensor, temperature: float) -> dict[str, float]:
    scaled = logits.float() / temperature
    prediction = scaled.argmax(dim=-1)
    return {
        "temperature": temperature,
        "nll": float(F.cross_entropy(scaled, targets)),
        "top1_accuracy": float(prediction.eq(targets).float().mean()),
        "ece_15": _ece(scaled, targets),
    }


@torch.no_grad()
def _collect_bird_logits(
    model: HierarchicalTrajectoryPredictor,
    frame: pl.DataFrame,
    *,
    prior: BirdFlowPrior,
    training_metrics: dict[str, Any],
    device: torch.device,
) -> dict[str, tuple[Tensor, Tensor, Tensor, Tensor]]:
    train_args = training_metrics["arguments"]
    result: dict[str, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
    bird_column = "individual-local-identifier"
    for bird in sorted(str(value) for value in frame[bird_column].unique().to_list()):
        bird_frame = frame.filter(pl.col(bird_column) == bird)
        dataset = TrajectoryPredictionDataset(
            bird_frame,
            sequence_length=int(train_args["sequence_length"]),
            stride=int(train_args["stride"]),
            min_sequence_length=int(train_args["min_sequence_length"]),
            birdflow_prior=prior,
            columns=PredictionColumns(species=str(train_args["species_column"])),
            sequence_group_column=str(train_args["sequence_group_column"]),
        )
        loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
        coarse_logits: list[Tensor] = []
        coarse_targets: list[Tensor] = []
        fine_logits: list[Tensor] = []
        fine_targets: list[Tensor] = []
        model = model.to(device).eval()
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
            valid = ~padding_mask
            coarse_logits.append(output.coarse_logits[valid].float().cpu())
            coarse_targets.append(batch["coarse_targets"][valid.cpu()].long())
            fine_logits.append(output.fine_logits[valid].float().cpu())
            fine_targets.append(batch["fine_targets"][valid.cpu()].long())
        if not coarse_logits:
            raise RuntimeError(f"Calibration bird has no M9b windows: {bird}")
        result[bird] = (
            torch.cat(coarse_logits),
            torch.cat(coarse_targets),
            torch.cat(fine_logits),
            torch.cat(fine_targets),
        )
    return result


def _loo_records(
    by_bird: dict[str, tuple[Tensor, Tensor, Tensor, Tensor]],
    *,
    method: str,
    seed: int,
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    birds = sorted(by_bird)
    for held_out in birds:
        calibration = [by_bird[bird] for bird in birds if bird != held_out]
        coarse_temperature = _fit_temperature(
            torch.cat([values[0] for values in calibration]),
            torch.cat([values[1] for values in calibration]),
        )
        fine_temperature = _fit_temperature(
            torch.cat([values[2] for values in calibration]),
            torch.cat([values[3] for values in calibration]),
        )
        coarse_logits, coarse_targets, fine_logits, fine_targets = by_bird[held_out]
        coarse = _metrics(coarse_logits, coarse_targets, coarse_temperature)
        fine = _metrics(fine_logits, fine_targets, fine_temperature)
        records.append(
            {
                "seed": seed,
                "method": method,
                "held_out_bird": held_out,
                "tokens": int(coarse_targets.numel()),
                "coarse": coarse,
                "fine": fine,
                "joint_nll": coarse["nll"] + fine["nll"],
            }
        )
    return records


def development_gate(
    per_bird: list[dict[str, Any]], gate: dict[str, Any]
) -> dict[str, Any]:
    """Apply the frozen M9b development gate to bird-averaged effects."""
    mean_s2 = sum(row["s2_nll_improvement"] for row in per_bird) / len(per_bird)
    mean_s1 = sum(row["s1_nll_improvement"] for row in per_bird) / len(per_bird)
    mean_joint = sum(row["joint_nll_improvement"] for row in per_bird) / len(per_bird)
    mean_top1 = sum(row["s2_top1_change"] for row in per_bird) / len(per_bird)
    positive_birds = sum(row["s2_nll_improvement"] > 0.0 for row in per_bird)
    checks = {
        "primary_s2_nll_positive": mean_s2 > 0.0,
        "minimum_positive_birds": positive_birds
        >= int(gate["minimum_positive_birds"]),
        "s1_nll_guardrail": mean_s1 >= float(gate["s1_nll_improvement_floor"]),
        "joint_nll_positive": mean_joint > 0.0,
        "s2_top1_guardrail": mean_top1 >= float(gate["s2_top1_change_floor"]),
    }
    return {
        "mean_bird_s2_nll_improvement": mean_s2,
        "mean_bird_s1_nll_improvement": mean_s1,
        "mean_bird_joint_nll_improvement": mean_joint,
        "mean_bird_s2_top1_change": mean_top1,
        "positive_birds": positive_birds,
        "total_birds": len(per_bird),
        "checks": checks,
        "passed": all(checks.values()),
    }


def analyze(
    protocol: dict[str, Any],
    *,
    output_root: Path,
    report_path: Path,
    device_name: str,
) -> dict[str, Any]:
    firewall = protocol["target_data_firewall"]
    development_path = _require_record(firewall["development_tokens"])
    prior_path = _require_record(firewall["m8_prior"])
    frame = pl.read_parquet(development_path).filter(
        pl.col("cohort_role") == firewall["calibration_role"]
    )
    if frame["individual-local-identifier"].n_unique() != 6:
        raise RuntimeError("M9b expected exactly six M8 calibration birds")
    prior = BirdFlowPrior.from_npz(prior_path, strict=True, transition_weight=0.5)
    if device_name == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_name)
    budget = int(protocol["experiment"]["primary_budget_birds"])
    m8_root = PROJECT_ROOT / firewall["frozen_m8_results_root"]
    records: list[dict[str, Any]] = []
    input_records: list[dict[str, Any]] = []
    for seed in protocol["experiment"]["training_seeds"]:
        baseline_stage = (
            m8_root
            / f"budget_{budget}"
            / f"seed_{seed}"
            / "tracking_free_birdflow"
            / "stage_2"
        )
        candidate_stage = output_root / f"seed_{seed}" / "target_finetune" / "stage_2"
        baseline_metrics = _verified_m8_baseline_metrics(
            m8_root,
            budget=budget,
            seed=int(seed),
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
            records.extend(_loo_records(by_bird, method=method, seed=int(seed)))
            input_records.extend(
                (
                    _record(stage / "training_metrics.json"),
                    _record(checkpoint / model.config_name),
                    _record(checkpoint / model.weights_name),
                )
            )

    lookup = {
        (row["seed"], row["held_out_bird"], row["method"]): row for row in records
    }
    birds = sorted(frame["individual-local-identifier"].unique().to_list())
    seeds = [int(value) for value in protocol["experiment"]["training_seeds"]]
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
    for bird in birds:
        rows = [row for row in paired if row["bird"] == bird]
        per_bird.append(
            {
                "bird": bird,
                **{
                    name: sum(float(row[name]) for row in rows) / len(rows)
                    for name in (
                        "s1_nll_improvement",
                        "s2_nll_improvement",
                        "joint_nll_improvement",
                        "s2_top1_change",
                        "s2_ece_change",
                    )
                },
            }
        )
    gate_result = development_gate(per_bird, protocol["development_gate"])
    report = {
        "schema_version": 1,
        "milestone": "M9b",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": (
            "PASS_DEVELOPMENT_GATE"
            if gate_result["passed"]
            else "FAIL_DEVELOPMENT_GATE"
        ),
        "advance": gate_result["passed"],
        "budget_birds": budget,
        "seeds": seeds,
        "external_test_opened": False,
        "external_test_scored": False,
        "evaluation": protocol["development_gate"]["evaluation"],
        "gate": gate_result,
        "per_bird_seed_averaged_effects": per_bird,
        "paired_seed_bird_effects": paired,
        "leave_one_bird_out_records": records,
        "inputs": [
            _record(
                PROJECT_ROOT
                / "configs/m9b_cross_species_pretraining_protocol.json"
            ),
            _record(development_path),
            _record(prior_path),
            *input_records,
        ],
    }
    _atomic_json(report_path, report)
    _atomic_json(output_root / "development_analysis.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="configs/m9b_cross_species_pretraining_protocol.json",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument(
        "--report-path",
        default="docs/research/M9B_CROSS_SPECIES_PRETRAINING_DEVELOPMENT.json",
    )
    args = parser.parse_args()
    protocol_path = PROJECT_ROOT / args.protocol
    protocol = _load_json(protocol_path)
    _verify_protocol(protocol)
    source_input = _require_record(protocol["source_data"]["weekly_input"])
    del source_input
    firewall = protocol["target_data_firewall"]
    _require_record(firewall["development_tokens"])
    _require_record(firewall["m8_benchmark"])
    _require_record(firewall["m8_prior"])
    source_path = PROJECT_ROOT / protocol["source_data"]["output_path"]
    source_audit_path = (
        PROJECT_ROOT / "docs/research/M9B_CROSS_SPECIES_PRETRAINING_AUDIT.json"
    )
    source_audit = _load_json(source_audit_path)
    if source_audit.get("status") != "PASS_SOURCE_ONLY_PRETRAINING_FIREWALL":
        raise RuntimeError("M9b source audit did not pass")
    actual_source = _record(source_path)
    expected_source = source_audit["artifact"]
    if (
        actual_source["bytes"] != expected_source["bytes"]
        or actual_source["sha256"] != expected_source["sha256"]
    ):
        raise RuntimeError("M9b pretraining artifact changed after its audit")
    source_frame = pl.read_parquet(source_path)
    validation_ids = sorted(
        str(value)
        for value in source_frame.filter(pl.col("pretraining_role") == "validation")[
            "individual-local-identifier"
        ]
        .unique()
        .to_list()
    )
    experiment = protocol["experiment"]
    output_root = PROJECT_ROOT / experiment["output_root"]
    budget = int(experiment["primary_budget_birds"])
    m8_root = PROJECT_ROOT / firewall["frozen_m8_results_root"]
    transfer = experiment["transfer_policy"]
    if not args.analysis_only:
        for seed in experiment["training_seeds"]:
            seed = int(seed)
            seed_root = output_root / f"seed_{seed}"
            pretraining_root = seed_root / "source_pretraining"
            pretraining_stage = pretraining_root / "stage_1"
            if not _complete_stage(pretraining_stage):
                _run(
                    _pretraining_command(
                        protocol,
                        seed=seed,
                        source_path=source_path,
                        output_dir=pretraining_root,
                        validation_ids=validation_ids,
                        device=args.device,
                    ),
                    seed_root / "source_pretraining.log",
                )
            print(f"seed={seed} source pretraining complete", flush=True)
            m8_pair_root = m8_root / f"budget_{budget}" / f"seed_{seed}"
            m8_initialization = (
                m8_pair_root / "initialization" / "tracking_free_birdflow"
            )
            baseline_metrics = _verified_m8_baseline_metrics(
                m8_root,
                budget=budget,
                seed=seed,
            )
            initialization = seed_root / "selective_initialization"
            create_selective_initialization(
                source_checkpoint=pretraining_stage / "best",
                m8_initialization=m8_initialization,
                output_dir=initialization,
                copied_prefixes=[str(value) for value in transfer["copied_prefixes"]],
                protected_prefixes=[
                    str(value) for value in transfer["must_remain_m8_exact_prefixes"]
                ],
                seed=seed,
            )
            target_root = seed_root / "target_finetune"
            target_stage = target_root / "stage_2"
            if not _complete_stage(target_stage):
                _run(
                    _target_command(
                        baseline_metrics=baseline_metrics,
                        output_dir=target_root,
                        initialization=initialization,
                        device=args.device,
                        num_workers=int(experiment["execution_num_workers"]),
                    ),
                    seed_root / "target_finetune.log",
                )
            print(f"seed={seed} target fine-tuning complete", flush=True)
    report = analyze(
        protocol,
        output_root=output_root,
        report_path=PROJECT_ROOT / args.report_path,
        device_name=args.device,
    )
    gate = report["gate"]
    print(
        f"M9b {report['status']}: S2 NLL improvement="
        f"{gate['mean_bird_s2_nll_improvement']:.6f}, "
        f"positive birds={gate['positive_birds']}/{gate['total_birds']}, "
        f"advance={report['advance']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
