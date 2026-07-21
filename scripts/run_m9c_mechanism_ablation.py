#!/usr/bin/env python3
"""Run the frozen M9c development-only mechanism ablation."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import itertools
import random
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import polars as pl
import torch
from torch import Tensor
from torch.utils.data import DataLoader

from scripts.run_m9b_cross_species_pretraining import (
    _atomic_json,
    _complete_stage,
    _fit_temperature,
    _load_json,
    _metrics,
    _pretraining_command,
    _record,
    _require_record,
    _run,
    create_selective_initialization,
)
from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_prediction_data import (
    PredictionColumns,
    TrajectoryPredictionDataset,
)
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor

FROZEN_STATUS = "FROZEN_BEFORE_FIRST_NEW_M9C_ABLATION_MODEL_SCORE"


def _verify_protocol(protocol: dict[str, Any]) -> None:
    if protocol.get("status") != FROZEN_STATUS:
        raise RuntimeError("M9c protocol is not frozen")
    firewall = protocol["target_data_firewall"]
    if firewall["training_may_read_external_test"] is not False:
        raise RuntimeError("M9c training firewall is open")
    if firewall["analysis_may_read_external_test"] is not False:
        raise RuntimeError("M9c analysis firewall is open")
    if int(protocol["experiment"]["budget_birds"]) != 4:
        raise RuntimeError("M9c is frozen to the four-bird target budget")


def build_shuffled_source(
    source: pl.DataFrame, *, salt: str, minimum_changed_fraction: float
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Deterministically destroy within-segment S2 order but preserve its marginal."""
    required = {"trajectory-segment-id", "spatial_fine_id"}
    missing = required.difference(source.columns)
    if missing:
        raise ValueError(f"source is missing shuffle columns: {sorted(missing)}")
    indexed = source.with_row_index("__m9c_row")
    replacements: list[pl.DataFrame] = []
    for segment in indexed.partition_by("trajectory-segment-id", maintain_order=True):
        segment_id = str(segment["trajectory-segment-id"][0])
        values = [int(value) for value in segment["spatial_fine_id"].to_list()]
        shuffled = list(values)
        seed = int(hashlib.sha256(f"{salt}{segment_id}".encode()).hexdigest()[:16], 16)
        random.Random(seed).shuffle(shuffled)
        replacements.append(
            pl.DataFrame(
                {
                    "__m9c_row": segment["__m9c_row"],
                    "__m9c_shuffled_fine": shuffled,
                }
            )
        )
    mapping = pl.concat(replacements)
    output = (
        indexed.join(mapping, on="__m9c_row", how="left", validate="1:1")
        .with_columns(pl.col("__m9c_shuffled_fine").alias("spatial_fine_id"))
        .drop("__m9c_row", "__m9c_shuffled_fine")
    )
    original_values = source["spatial_fine_id"].to_list()
    shuffled_values = output["spatial_fine_id"].to_list()
    changed = sum(
        left != right
        for left, right in zip(original_values, shuffled_values, strict=True)
    )
    changed_fraction = changed / source.height
    marginal_preserved = sorted(original_values) == sorted(shuffled_values)
    segment_marginal_preserved = all(
        sorted(before["spatial_fine_id"].to_list())
        == sorted(after["spatial_fine_id"].to_list())
        for before, after in zip(
            source.partition_by("trajectory-segment-id", maintain_order=True),
            output.partition_by("trajectory-segment-id", maintain_order=True),
            strict=True,
        )
    )
    unchanged_columns = [name for name in source.columns if name != "spatial_fine_id"]
    non_s2_exact = source.select(unchanged_columns).equals(
        output.select(unchanged_columns)
    )
    if not marginal_preserved or not segment_marginal_preserved or not non_s2_exact:
        raise RuntimeError("M9c shuffled-source preservation contract failed")
    if changed_fraction < minimum_changed_fraction:
        raise RuntimeError("M9c shuffled source changed too few S2 tokens")
    return output, {
        "rows": source.height,
        "segments": source["trajectory-segment-id"].n_unique(),
        "changed_s2_rows": changed,
        "changed_fraction": changed_fraction,
        "global_s2_marginal_preserved": marginal_preserved,
        "within_segment_s2_marginal_preserved": segment_marginal_preserved,
        "all_non_s2_columns_exact": non_s2_exact,
    }


def _verified_m8_metrics(
    root: Path, *, budget: int, seed: int, arm: str
) -> tuple[dict[str, Any], Path]:
    manifest = _load_json(root / "run_manifest.json")
    matches = [
        item
        for item in manifest["experiments"]
        if item["budget_birds"] == budget
        and item["training_seed"] == seed
        and item["model"] == arm
    ]
    if len(matches) != 1 or matches[0].get("status") != "complete":
        raise RuntimeError(f"Missing frozen M8 arm={arm}, budget={budget}, seed={seed}")
    metrics_path = _require_record(matches[0]["training_metrics"])
    metrics = _load_json(metrics_path)
    for expected in metrics["best_checkpoint"]:
        _require_record(expected)
    stage = (
        root
        / f"budget_{budget}"
        / f"seed_{seed}"
        / arm
        / f"stage_{metrics['arguments']['stage']}"
    )
    return metrics, stage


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
        str(args["stage"]),
        "--data-path",
        str(args["data_path"]),
        "--output-dir",
        str(output_dir.relative_to(PROJECT_ROOT)),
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
        "--split-unit",
        str(args["split_unit"]),
        "--population-loss-weight",
        str(args["population_loss_weight"]),
        "--flow-loss-weight",
        str(args["flow_loss_weight"]),
        "--min-population-group-size",
        str(args["min_population_group_size"]),
        "--group-loss-warmup-epochs",
        str(args["group_loss_warmup_epochs"]),
        "--initialize-from",
        str(initialization.relative_to(PROJECT_ROOT)),
        "--checkpoint-selection-metric",
        str(args["checkpoint_selection_metric"]),
        "--num-workers",
        str(num_workers),
        "--device",
        device,
        "--seed",
        str(args["seed"]),
    ]
    if args["birdflow_prior"] is not None:
        command.extend(
            [
                "--birdflow-prior",
                str(args["birdflow_prior"]),
                "--birdflow-prior-scale",
                str(args["birdflow_prior_scale"]),
                "--fixed-birdflow-prior-scale",
                "--strict-birdflow-prior",
                "--birdflow-transition-weight",
                str(args["birdflow_transition_weight"]),
            ]
        )
    return command


@torch.no_grad()
def _collect_bird_logits(
    model: HierarchicalTrajectoryPredictor,
    frame: pl.DataFrame,
    *,
    prior: BirdFlowPrior | None,
    training_metrics: dict[str, Any],
    device: torch.device,
) -> dict[str, tuple[Tensor, Tensor, Tensor, Tensor]]:
    train_args = training_metrics["arguments"]
    result: dict[str, tuple[Tensor, Tensor, Tensor, Tensor]] = {}
    bird_column = "individual-local-identifier"
    for bird in sorted(str(value) for value in frame[bird_column].unique().to_list()):
        dataset = TrajectoryPredictionDataset(
            frame.filter(pl.col(bird_column) == bird),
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
            kwargs: dict[str, Tensor] = {
                "padding_mask": padding_mask,
                "coarse_targets": batch["coarse_targets"].to(device),
                "fine_targets": batch["fine_targets"].to(device),
            }
            if prior is not None:
                kwargs.update(
                    birdflow_context=batch["birdflow_context"].to(device),
                    birdflow_coarse_prior=batch["birdflow_coarse_prior"].to(device),
                )
            output = model(
                batch["coarse_ids"].to(device),
                batch["fine_ids"].to(device),
                **kwargs,
            )
            valid = ~padding_mask
            coarse_logits.append(output.coarse_logits[valid].float().cpu())
            coarse_targets.append(batch["coarse_targets"][valid.cpu()].long())
            fine_logits.append(output.fine_logits[valid].float().cpu())
            fine_targets.append(batch["fine_targets"][valid.cpu()].long())
        result[bird] = (
            torch.cat(coarse_logits),
            torch.cat(coarse_targets),
            torch.cat(fine_logits),
            torch.cat(fine_targets),
        )
    return result


def _loo_records(
    by_bird: dict[str, tuple[Tensor, Tensor, Tensor, Tensor]], *, arm: str, seed: int
) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    birds = sorted(by_bird)
    for held_out in birds:
        calibration = [by_bird[bird] for bird in birds if bird != held_out]
        s1_temperature = _fit_temperature(
            torch.cat([row[0] for row in calibration]),
            torch.cat([row[1] for row in calibration]),
        )
        s2_temperature = _fit_temperature(
            torch.cat([row[2] for row in calibration]),
            torch.cat([row[3] for row in calibration]),
        )
        s1_logits, s1_targets, s2_logits, s2_targets = by_bird[held_out]
        s1 = _metrics(s1_logits, s1_targets, s1_temperature)
        s2 = _metrics(s2_logits, s2_targets, s2_temperature)
        records.append(
            {
                "seed": seed,
                "arm": arm,
                "bird": held_out,
                "tokens": int(s1_targets.numel()),
                "s1": s1,
                "s2": s2,
                "joint_nll": s1["nll"] + s2["nll"],
            }
        )
    return records


def exact_sign_flip(values: list[float]) -> dict[str, float]:
    """Return exhaustive sign-flip p-values for a mean paired effect."""
    observed = sum(values) / len(values)
    permutations = [
        sum(sign * value for sign, value in zip(signs, values, strict=True))
        / len(values)
        for signs in itertools.product((-1.0, 1.0), repeat=len(values))
    ]
    tolerance = 1e-12
    return {
        "observed_mean": observed,
        "one_sided_positive_p": sum(
            value >= observed - tolerance for value in permutations
        )
        / len(permutations),
        "two_sided_p": sum(
            abs(value) >= abs(observed) - tolerance for value in permutations
        )
        / len(permutations),
    }


def _bootstrap(values: list[float], *, replicates: int, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    indices = rng.integers(0, len(array), size=(replicates, len(array)))
    means = array[indices].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def _contrast(
    lookup: dict[tuple[int, str, str], dict[str, Any]],
    *,
    seeds: list[int],
    birds: list[str],
    candidate: str,
    comparator: str,
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    paired: list[dict[str, Any]] = []
    for seed in seeds:
        for bird in birds:
            base = lookup[(seed, bird, comparator)]
            test = lookup[(seed, bird, candidate)]
            paired.append(
                {
                    "seed": seed,
                    "bird": bird,
                    "s1_nll": base["s1"]["nll"] - test["s1"]["nll"],
                    "s2_nll": base["s2"]["nll"] - test["s2"]["nll"],
                    "joint_nll": base["joint_nll"] - test["joint_nll"],
                    "s2_top1": test["s2"]["top1_accuracy"]
                    - base["s2"]["top1_accuracy"],
                }
            )
    per_bird: list[dict[str, Any]] = []
    for bird in birds:
        rows = [row for row in paired if row["bird"] == bird]
        per_bird.append(
            {
                "bird": bird,
                **{
                    metric: sum(float(row[metric]) for row in rows) / len(rows)
                    for metric in ("s1_nll", "s2_nll", "joint_nll", "s2_top1")
                },
            }
        )
    summary: dict[str, Any] = {}
    for index, metric in enumerate(("s1_nll", "s2_nll", "joint_nll", "s2_top1")):
        values = [float(row[metric]) for row in per_bird]
        summary[metric] = {
            "mean": sum(values) / len(values),
            "positive_birds": sum(value > 0.0 for value in values),
            "bootstrap_95_ci": _bootstrap(
                values,
                replicates=bootstrap_replicates,
                seed=bootstrap_seed + index,
            ),
            "exact_sign_flip": exact_sign_flip(values),
        }
    return {
        "candidate": candidate,
        "comparator": comparator,
        "positive_nll_favors": candidate,
        "summary": summary,
        "per_bird_seed_averaged": per_bird,
        "paired_seed_bird": paired,
    }


def _interaction(
    lookup: dict[tuple[int, str, str], dict[str, Any]],
    *,
    seeds: list[int],
    birds: list[str],
    bootstrap_replicates: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    paired: list[dict[str, Any]] = []
    for seed in seeds:
        for bird in birds:
            rows = {
                arm: lookup[(seed, bird, arm)]
                for arm in (
                    "random_birdflow",
                    "full_birdflow",
                    "random_no_birdflow",
                    "full_no_birdflow",
                )
            }
            paired.append(
                {
                    "seed": seed,
                    "bird": bird,
                    "s1_nll": (
                        rows["random_birdflow"]["s1"]["nll"]
                        - rows["full_birdflow"]["s1"]["nll"]
                    )
                    - (
                        rows["random_no_birdflow"]["s1"]["nll"]
                        - rows["full_no_birdflow"]["s1"]["nll"]
                    ),
                    "s2_nll": (
                        rows["random_birdflow"]["s2"]["nll"]
                        - rows["full_birdflow"]["s2"]["nll"]
                    )
                    - (
                        rows["random_no_birdflow"]["s2"]["nll"]
                        - rows["full_no_birdflow"]["s2"]["nll"]
                    ),
                    "joint_nll": (
                        rows["random_birdflow"]["joint_nll"]
                        - rows["full_birdflow"]["joint_nll"]
                    )
                    - (
                        rows["random_no_birdflow"]["joint_nll"]
                        - rows["full_no_birdflow"]["joint_nll"]
                    ),
                    "s2_top1": (
                        rows["full_birdflow"]["s2"]["top1_accuracy"]
                        - rows["random_birdflow"]["s2"]["top1_accuracy"]
                    )
                    - (
                        rows["full_no_birdflow"]["s2"]["top1_accuracy"]
                        - rows["random_no_birdflow"]["s2"]["top1_accuracy"]
                    ),
                }
            )
    per_bird = []
    for bird in birds:
        rows = [row for row in paired if row["bird"] == bird]
        per_bird.append(
            {
                "bird": bird,
                **{
                    metric: sum(row[metric] for row in rows) / len(rows)
                    for metric in ("s1_nll", "s2_nll", "joint_nll", "s2_top1")
                },
            }
        )
    summary = {}
    for index, metric in enumerate(("s1_nll", "s2_nll", "joint_nll", "s2_top1")):
        values = [float(row[metric]) for row in per_bird]
        summary[metric] = {
            "mean": sum(values) / len(values),
            "positive_birds": sum(value > 0 for value in values),
            "bootstrap_95_ci": _bootstrap(
                values,
                replicates=bootstrap_replicates,
                seed=bootstrap_seed + 100 + index,
            ),
            "exact_sign_flip": exact_sign_flip(values),
        }
    return {
        "definition": (
            "pretraining effect with BirdFlow minus pretraining effect "
            "without BirdFlow"
        ),
        "summary": summary,
        "per_bird_seed_averaged": per_bird,
        "paired_seed_bird": paired,
    }


def analyze(
    protocol: dict[str, Any], *, device_name: str, report_path: Path
) -> dict[str, Any]:
    m9b = _load_json(_require_record(protocol["frozen_inputs"]["m9b_protocol"]))
    firewall = m9b["target_data_firewall"]
    frame = pl.read_parquet(_require_record(firewall["development_tokens"])).filter(
        pl.col("cohort_role") == protocol["target_data_firewall"]["calibration_role"]
    )
    birds = sorted(
        str(value) for value in frame["individual-local-identifier"].unique().to_list()
    )
    if len(birds) != int(protocol["target_data_firewall"]["expected_birds"]):
        raise RuntimeError("M9c calibration-bird count changed")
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
    m9c_root = PROJECT_ROOT / experiment["output_root"]
    records: list[dict[str, Any]] = []
    inputs: list[dict[str, Any]] = []
    for seed in seeds:
        random_no_metrics, random_no_stage = _verified_m8_metrics(
            m8_root, budget=budget, seed=seed, arm="observation_only"
        )
        random_bf_metrics, random_bf_stage = _verified_m8_metrics(
            m8_root, budget=budget, seed=seed, arm="tracking_free_birdflow"
        )
        arm_specs = {
            "random_no_birdflow": (random_no_stage, random_no_metrics, None),
            "random_birdflow": (random_bf_stage, random_bf_metrics, prior),
            "full_birdflow": (
                PROJECT_ROOT
                / "results/m9b_cross_species_pretraining"
                / f"seed_{seed}/target_finetune/stage_2",
                None,
                prior,
            ),
            "fine_only_birdflow": (
                m9c_root / f"seed_{seed}/fine_only_birdflow/stage_2",
                None,
                prior,
            ),
            "shared_only_birdflow": (
                m9c_root / f"seed_{seed}/shared_only_birdflow/stage_2",
                None,
                prior,
            ),
            "shuffled_full_birdflow": (
                m9c_root / f"seed_{seed}/shuffled_full_birdflow/stage_2",
                None,
                prior,
            ),
            "full_no_birdflow": (
                m9c_root / f"seed_{seed}/full_no_birdflow/stage_1",
                None,
                None,
            ),
        }
        for arm, (stage, metrics, arm_prior) in arm_specs.items():
            if metrics is None:
                metrics = _load_json(stage / "training_metrics.json")
            model = HierarchicalTrajectoryPredictor.from_pretrained(stage / "best")
            by_bird = _collect_bird_logits(
                model, frame, prior=arm_prior, training_metrics=metrics, device=device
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
    contrast_pairs = {
        "genuine_vs_shuffled": ("full_birdflow", "shuffled_full_birdflow"),
        "full_vs_random_birdflow": ("full_birdflow", "random_birdflow"),
        "fine_only_vs_random_birdflow": ("fine_only_birdflow", "random_birdflow"),
        "shared_only_vs_random_birdflow": ("shared_only_birdflow", "random_birdflow"),
        "shuffled_vs_random_birdflow": ("shuffled_full_birdflow", "random_birdflow"),
        "full_vs_random_no_birdflow": ("full_no_birdflow", "random_no_birdflow"),
        "birdflow_with_full_transfer": ("full_birdflow", "full_no_birdflow"),
        "birdflow_with_random_init": ("random_birdflow", "random_no_birdflow"),
    }
    contrasts = {
        name: _contrast(
            lookup,
            seeds=seeds,
            birds=birds,
            candidate=candidate,
            comparator=comparator,
            bootstrap_replicates=int(evaluation["bird_bootstrap_replicates"]),
            bootstrap_seed=int(evaluation["bootstrap_seed"]) + index * 10,
        )
        for index, (name, (candidate, comparator)) in enumerate(contrast_pairs.items())
    }
    interaction = _interaction(
        lookup,
        seeds=seeds,
        birds=birds,
        bootstrap_replicates=int(evaluation["bird_bootstrap_replicates"]),
        bootstrap_seed=int(evaluation["bootstrap_seed"]),
    )
    primary = contrasts["genuine_vs_shuffled"]["summary"]["s2_nll"]
    primary_pass = primary["mean"] > 0 and primary["positive_birds"] >= 4
    report = {
        "schema_version": 1,
        "milestone": "M9c",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_PRIMARY_MECHANISM_RULE"
        if primary_pass
        else "FAIL_PRIMARY_MECHANISM_RULE",
        "scope": "development_only_exploratory_mechanism_evidence",
        "external_test_opened": False,
        "external_test_scored": False,
        "primary_mechanism_passed": primary_pass,
        "primary_success_rule": evaluation["primary_success_rule"],
        "contrasts": contrasts,
        "birdflow_interaction": interaction,
        "leave_one_bird_out_records": records,
        "inputs": [
            _record(PROJECT_ROOT / "configs/m9c_mechanism_ablation_protocol.json"),
            *inputs,
        ],
    }
    _atomic_json(report_path, report)
    _atomic_json(m9c_root / "mechanism_analysis.json", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol", default="configs/m9c_mechanism_ablation_protocol.json"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--analysis-only", action="store_true")
    parser.add_argument(
        "--report-path", default="docs/research/M9C_MECHANISM_ABLATION.json"
    )
    args = parser.parse_args()
    protocol = _load_json(PROJECT_ROOT / args.protocol)
    _verify_protocol(protocol)
    for expected in protocol["frozen_inputs"].values():
        _require_record(expected)
    experiment = protocol["experiment"]
    source_path = _require_record(protocol["frozen_inputs"]["source_tokens"])
    shuffle_spec = experiment["shuffled_negative_control"]
    shuffled_path = PROJECT_ROOT / shuffle_spec["output_path"]
    source = pl.read_parquet(source_path)
    shuffled, shuffle_audit = build_shuffled_source(
        source,
        salt=str(shuffle_spec["salt"]),
        minimum_changed_fraction=float(shuffle_spec["minimum_changed_fraction"]),
    )
    shuffled_path.parent.mkdir(parents=True, exist_ok=True)
    shuffled.write_parquet(shuffled_path)
    shuffle_report = {
        "schema_version": 1,
        "milestone": "M9c",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_SHUFFLED_NEGATIVE_CONTROL_CONTRACT",
        "transformation": shuffle_spec["rule"],
        "audit": shuffle_audit,
        "input": _record(source_path),
        "artifact": _record(shuffled_path),
    }
    _atomic_json(
        PROJECT_ROOT / "docs/research/M9C_SHUFFLED_SOURCE_AUDIT.json", shuffle_report
    )
    m9b = _load_json(_require_record(protocol["frozen_inputs"]["m9b_protocol"]))
    firewall = m9b["target_data_firewall"]
    m8_root = PROJECT_ROOT / firewall["frozen_m8_results_root"]
    output_root = PROJECT_ROOT / experiment["output_root"]
    budget = int(experiment["budget_birds"])
    if not args.analysis_only:
        for seed_value in experiment["training_seeds"]:
            seed = int(seed_value)
            seed_root = output_root / f"seed_{seed}"
            shuffled_pretrain = seed_root / "shuffled_source_pretraining"
            if not _complete_stage(shuffled_pretrain / "stage_1"):
                validation_ids = sorted(
                    str(value)
                    for value in shuffled.filter(
                        pl.col("pretraining_role") == "validation"
                    )["individual-local-identifier"]
                    .unique()
                    .to_list()
                )
                _run(
                    _pretraining_command(
                        m9b,
                        seed=seed,
                        source_path=shuffled_path,
                        output_dir=shuffled_pretrain,
                        validation_ids=validation_ids,
                        device=args.device,
                    ),
                    seed_root / "shuffled_source_pretraining.log",
                )
            genuine_checkpoint = (
                PROJECT_ROOT
                / "results/m9b_cross_species_pretraining"
                / f"seed_{seed}/source_pretraining/stage_1/best"
            )
            sources = {
                "fine_only_birdflow": genuine_checkpoint,
                "shared_only_birdflow": genuine_checkpoint,
                "full_no_birdflow": genuine_checkpoint,
                "shuffled_full_birdflow": shuffled_pretrain / "stage_1/best",
            }
            for arm, source_checkpoint in sources.items():
                shell = (
                    "observation_only"
                    if arm == "full_no_birdflow"
                    else "tracking_free_birdflow"
                )
                baseline_metrics, _ = _verified_m8_metrics(
                    m8_root, budget=budget, seed=seed, arm=shell
                )
                shell_initialization = (
                    m8_root / f"budget_{budget}/seed_{seed}/initialization/{shell}"
                )
                arm_root = seed_root / arm
                initialization = arm_root / "initialization"
                create_selective_initialization(
                    source_checkpoint=source_checkpoint,
                    m8_initialization=shell_initialization,
                    output_dir=initialization,
                    copied_prefixes=[
                        str(value) for value in experiment["transfer_prefixes"][arm]
                    ],
                    protected_prefixes=[
                        str(value)
                        for value in experiment["protected_prefixes"][
                            "no_birdflow" if shell == "observation_only" else "birdflow"
                        ]
                    ],
                    seed=seed,
                )
                target_stage = (
                    arm_root / f"stage_{baseline_metrics['arguments']['stage']}"
                )
                if not _complete_stage(target_stage):
                    _run(
                        _target_command(
                            baseline_metrics=baseline_metrics,
                            output_dir=arm_root,
                            initialization=initialization,
                            device=args.device,
                            num_workers=int(experiment["execution_num_workers"]),
                        ),
                        seed_root / f"{arm}.log",
                    )
                print(f"seed={seed} arm={arm} complete", flush=True)
    report = analyze(
        protocol, device_name=args.device, report_path=PROJECT_ROOT / args.report_path
    )
    primary = report["contrasts"]["genuine_vs_shuffled"]["summary"]["s2_nll"]
    print(
        f"M9c {report['status']}: genuine-vs-shuffled S2 NLL="
        f"{primary['mean']:.6f}, positive birds={primary['positive_birds']}/6",
        flush=True,
    )


if __name__ == "__main__":
    main()
