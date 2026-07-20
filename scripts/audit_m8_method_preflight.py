#!/usr/bin/env python3
"""Audit M8 tokenizer, strict prior, segmented windows, and test sealing."""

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

import numpy as np
import polars as pl
import torch

from scripts.project_birdflow_to_s1 import encode_coordinates_to_s1
from src.models.birdflow import BirdFlowPrior
from src.models.kronos_spatial import KronosSpatialTokenizer
from src.models.trajectory_prediction_data import (
    PredictionColumns,
    TrajectoryPredictionDataset,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    try:
        display_path = str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        display_path = str(resolved)
    return {
        "path": display_path,
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _load(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return payload


def _record_matches(path: Path, record: dict[str, Any]) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == int(record.get("bytes", -1))
        and _sha256(path) == record.get("sha256")
    )


def _tokenizer_cross_path_metrics(
    frame: pl.DataFrame,
    tokenizer: KronosSpatialTokenizer,
) -> dict[str, int]:
    latitude = frame["location-lat"].cast(pl.Float64).to_numpy()
    longitude = frame["location-long"].cast(pl.Float64).to_numpy()
    direct_coarse, direct_fine = tokenizer.encode_latlon(
        torch.from_numpy(latitude), torch.from_numpy(longitude)
    )
    projected_coarse = encode_coordinates_to_s1(
        tokenizer,
        latitude,
        longitude,
        batch_size=8192,
        device="cpu",
    )
    stored_coarse = frame["spatial_coarse_id"].cast(pl.Int64).to_numpy()
    stored_fine = frame["spatial_fine_id"].cast(pl.Int64).to_numpy()
    return {
        "rows": frame.height,
        "direct_s1_mismatches": int(
            np.count_nonzero(direct_coarse.numpy() != stored_coarse)
        ),
        "direct_s2_mismatches": int(
            np.count_nonzero(direct_fine.numpy() != stored_fine)
        ),
        "birdflow_projection_s1_mismatches": int(
            np.count_nonzero(projected_coarse != stored_coarse)
        ),
        "out_of_domain_rows": 0,
    }


def _dataset(
    frame: pl.DataFrame,
    prior: BirdFlowPrior,
    protocol: dict[str, Any],
) -> TrajectoryPredictionDataset:
    predictor = protocol["predictor"]
    return TrajectoryPredictionDataset(
        frame,
        sequence_length=int(predictor["sequence_length"]),
        stride=int(predictor["stride"]),
        min_sequence_length=int(predictor["min_sequence_length"]),
        birdflow_prior=prior,
        columns=PredictionColumns(species="birdflow_species"),
        sequence_group_column="trajectory-segment-id",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/m8_bald_eagle_paper_protocol.json"),
    )
    parser.add_argument(
        "--cohort-audit",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_COHORT_AUDIT.json"),
    )
    parser.add_argument(
        "--portable-export-audit",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_BIRDFLOW_PORTABLE_EXPORT.json"),
    )
    parser.add_argument(
        "--tokenizer-audit",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_GEOGRAPHIC_TOKENIZER_CONTRACT.json"),
    )
    parser.add_argument(
        "--projection-audit",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_PRIOR_PROJECTION_AUDIT.json"),
    )
    parser.add_argument(
        "--prior-audit",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_STRICT_PRIOR_AUDIT.json"),
    )
    parser.add_argument(
        "--semantic-preprocess-audit",
        type=Path,
        default=Path(
            "docs/research/M8_BALD_EAGLE_SEMANTIC_PREPROCESS_AUDIT.json"
        ),
    )
    parser.add_argument(
        "--development-tokens",
        type=Path,
        default=Path("data/derived/m8_bald_eagle_development_tokens.parquet"),
    )
    parser.add_argument(
        "--external-test-tokens",
        type=Path,
        default=Path("data/derived/m8_bald_eagle_external_test_tokens.parquet"),
    )
    parser.add_argument(
        "--prior",
        type=Path,
        default=Path("data/derived/m8_bald_eagle_birdflow_s1_prior.npz"),
    )
    parser.add_argument(
        "--tokenizer-dir",
        type=Path,
        default=Path(
            "data/external/birdflow/rebuild_baleag_2023_150km/geographic_tokenizer/best"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_METHOD_PREFLIGHT.json"),
    )
    args = parser.parse_args()

    protocol = _load(args.protocol)
    cohort = _load(args.cohort_audit)
    portable = _load(args.portable_export_audit)
    tokenizer_audit = _load(args.tokenizer_audit)
    projection = _load(args.projection_audit)
    prior_audit = _load(args.prior_audit)
    semantic_preprocess = _load(args.semantic_preprocess_audit)
    development_stats_path = args.development_tokens.with_suffix(
        args.development_tokens.suffix + ".stats.json"
    )
    test_stats_path = args.external_test_tokens.with_suffix(
        args.external_test_tokens.suffix + ".stats.json"
    )
    development_stats = _load(development_stats_path)
    test_stats = _load(test_stats_path)

    development = pl.read_parquet(args.development_tokens)
    external_test = pl.read_parquet(args.external_test_tokens)
    tokenizer = KronosSpatialTokenizer.from_pretrained(
        args.tokenizer_dir, map_location="cpu"
    ).eval()
    transition_weight = float(protocol["prior"]["abundance_transition_weight"])
    prior = BirdFlowPrior.from_npz(
        args.prior,
        strict=True,
        transition_weight=transition_weight,
    )

    with np.load(args.prior, allow_pickle=False) as archive:
        mixture = float(np.asarray(archive["uniform_background_mixture"]).item())
        fallback_count = int(np.asarray(archive["transition_fallback_count"]).item())
        fallback_mask_count = int(
            np.asarray(archive["transition_fallback_mask"], dtype=bool).sum()
        )
        abundance = np.asarray(archive["abundance"], dtype=np.float64)
        transitions = np.asarray(archive["transitions"], dtype=np.float64)

    budget_results: dict[str, dict[str, int]] = {}
    for budget, entry in cohort["split"]["nested_training_subsets"].items():
        subset = development.filter(
            pl.col("individual-local-identifier").is_in(entry["pseudonymous_bird_ids"])
        )
        budget_results[budget] = {
            "rows": subset.height,
            "birds": subset["individual-local-identifier"].n_unique(),
            "windows": len(_dataset(subset, prior, protocol)),
        }
    expected_budget_results = {
        budget: {
            "rows": int(profile["rows"]),
            "birds": int(profile["birds"]),
            "windows": int(profile["predictor_windows"]),
        }
        for budget, profile in protocol["predictor"][
            "expected_training_budget_profiles"
        ].items()
    }
    calibration = development.filter(pl.col("cohort_role") == "calibration")
    calibration_profile = {
        "rows": calibration.height,
        "birds": calibration["individual-local-identifier"].n_unique(),
        "windows": len(_dataset(calibration, prior, protocol)),
    }

    cross_path = {
        "development": _tokenizer_cross_path_metrics(development, tokenizer),
        "external_test": _tokenizer_cross_path_metrics(external_test, tokenizer),
    }
    source_week = torch.tensor([52])
    target_week = torch.tensor([1])
    closure = prior.sequence_context(
        "baleag", source_week, target_week, torch.tensor([0])
    )
    prior_config = protocol["prior"]
    tokenizer_contract = tokenizer_audit["domain_contract_metrics"]
    full_contract = tokenizer_audit["full_vocabulary_contract_metrics"]
    projection_artifact_hashes = {
        item["sha256"] for item in projection.get("artifacts", [])
    }
    prior_input_hashes = {item["sha256"] for item in prior_audit.get("inputs", [])}
    tokenizer_artifact_hashes = {
        item["sha256"] for item in tokenizer_audit.get("artifacts", [])
    }
    projection_tokenizer_hashes = {
        item["sha256"] for item in projection.get("tokenizer", [])
    }
    hard_gates = {
        "protocol_frozen_before_score": (
            protocol.get("status") == "FROZEN_BEFORE_FIRST_BALD_EAGLE_MODEL_SCORE"
        ),
        "cohort_performance_labels_unscored": (
            cohort["test_lock"]["performance_labels_scored"] is False
        ),
        "portable_export_passed": (
            portable.get("status") == "PASS_TRACKING_FREE_BALD_EAGLE_PORTABLE_EXPORT"
        ),
        "tokenizer_contract_passed": (
            tokenizer_audit.get("status") == "PASS_STRICT_GEOGRAPHIC_TOKENIZER_CONTRACT"
        ),
        "tokenizer_domain_mismatches_zero": all(
            tokenizer_contract[key] == 0
            for key in (
                "round_trip_mismatches",
                "source_outside_encoded_cell",
                "decoded_center_outside_encoded_cell",
                "cell_error_bound_violations",
            )
        ),
        "tokenizer_full_vocabulary_mismatches_zero": (
            full_contract["round_trip_mismatches"] == 0
            and full_contract["decoded_centers_outside_cell"] == 0
        ),
        "projection_is_52_week_archive": (
            projection.get("input_mode") == "birdflow_archive"
            and projection.get("week_count") == 52
            and projection.get("s1_vocabulary_size") == 256
        ),
        "portable_tokenizer_projection_prior_chain_matches": (
            tokenizer_audit["input"]["sha256"] == portable["artifact"]["sha256"]
            and projection["inputs"][0]["sha256"] == portable["artifact"]["sha256"]
            and projection_tokenizer_hashes == tokenizer_artifact_hashes
            and prior_input_hashes == projection_artifact_hashes
        ),
        "strict_prior_audit_passed": (
            prior_audit.get("status") == "PASS_STRICT_BIRDFLOW_PRIOR_PREPARATION"
            and _record_matches(args.prior, prior_audit["artifact"])
        ),
        "semantic_preprocess_reproduction_passed": (
            semantic_preprocess.get("status")
            == "PASS_SEMANTIC_BIRDFLOW_PREPROCESS_REPRODUCTION"
            and semantic_preprocess.get("comparison", {}).get("semantic_match") is True
            and semantic_preprocess.get("hard_gates", {}).get(
                "frozen_hdf_unchanged"
            )
            is True
            and semantic_preprocess.get("hard_gates", {}).get(
                "dataset_shapes_dtypes_values_and_attributes_match"
            )
            is True
            and semantic_preprocess.get("credentials_serialized") is False
        ),
        "prior_species_weeks_vocabulary_match": (
            prior.species == ("baleag",)
            and prior.week_count == 52
            and prior.vocabulary_size == 256
            and prior.has_transitions
        ),
        "prior_mixture_matches": (
            mixture == float(prior_config["uniform_background_mixture"])
        ),
        "prior_fallback_count_and_mask_match": (
            fallback_count
            == int(prior_config["expected_structural_transition_fallback_rows"])
            == fallback_mask_count
        ),
        "prior_full_support": bool(
            np.isfinite(abundance).all()
            and np.isfinite(transitions).all()
            and np.all(abundance > float(prior_config["support_gate_probability"]))
            and np.all(transitions > float(prior_config["support_gate_probability"]))
        ),
        "week_52_to_1_is_consecutive": bool(closure.flow_mask[0]),
        "encoded_inputs_match_cohort_artifacts": (
            development_stats["input"]["sha256"]
            == cohort["artifacts"]["development"]["sha256"]
            and test_stats["input"]["sha256"]
            == cohort["artifacts"]["external_test"]["sha256"]
        ),
        "encoded_artifact_hashes_match": (
            _record_matches(args.development_tokens, development_stats["artifact"])
            and _record_matches(args.external_test_tokens, test_stats["artifact"])
        ),
        "development_roles_only": (
            set(development["cohort_role"].unique().to_list())
            == {"training", "calibration"}
        ),
        "external_test_role_only": (
            set(external_test["cohort_role"].unique().to_list()) == {"external_test"}
        ),
        "development_external_birds_disjoint": not set(
            development["individual-local-identifier"]
        ).intersection(set(external_test["individual-local-identifier"])),
        "all_tracking_cross_path_mismatches_zero": all(
            value == 0
            for metrics in cross_path.values()
            for key, value in metrics.items()
            if key != "rows"
        ),
        "segmented_budget_windows_match": (budget_results == expected_budget_results),
        "calibration_profile_matches": (
            calibration_profile == protocol["predictor"]["expected_calibration_profile"]
        ),
        "external_test_file_training_access_allowed": False,
        "performance_labels_scored": False,
    }
    if not all(
        value
        for key, value in hard_gates.items()
        if key
        not in {
            "external_test_file_training_access_allowed",
            "performance_labels_scored",
        }
    ):
        failed = sorted(key for key, value in hard_gates.items() if not value)
        raise RuntimeError(f"M8 method preflight failed: {failed}")

    payload = {
        "schema_version": 1,
        "milestone": "M8",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_READY_FOR_METHOD_FREEZE_COMMIT",
        "paper_eligible": False,
        "cross_path_tokenizer": cross_path,
        "segmented_training_budgets": budget_results,
        "calibration_profile": calibration_profile,
        "prior": {
            "species": list(prior.species),
            "weeks": prior.week_count,
            "vocabulary_size": prior.vocabulary_size,
            "transition_weight": prior.transition_weight,
            "uniform_background_mixture": mixture,
            "structural_fallback_rows": fallback_count,
            "minimum_abundance_probability": float(abundance.min()),
            "minimum_transition_probability": float(transitions.min()),
        },
        "test_seal": {
            "artifact": _record(args.external_test_tokens),
            "training_process_access_allowed": False,
            "performance_labels_scored": False,
        },
        "hard_gates": hard_gates,
        "inputs": [
            _record(args.protocol),
            _record(args.cohort_audit),
            _record(args.portable_export_audit),
            _record(args.tokenizer_audit),
            _record(args.projection_audit),
            _record(args.prior_audit),
            _record(args.semantic_preprocess_audit),
            _record(development_stats_path),
            _record(test_stats_path),
            _record(args.development_tokens),
            _record(args.prior),
            _record(args.tokenizer_dir / tokenizer.config_name),
            _record(args.tokenizer_dir / tokenizer.weights_name),
        ],
        "development_training_input": _record(args.development_tokens),
        "note": (
            "This preflight computes no predictor performance metric. Training may "
            "start only after protocol, code, and this audit are committed and a "
            "method-freeze manifest seals that commit."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"M8 method preflight passed; wrote {args.output}")


if __name__ == "__main__":
    main()
