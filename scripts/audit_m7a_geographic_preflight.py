#!/usr/bin/env python3
"""Audit the strict M7a geographic-token and BirdFlow-prior interface."""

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

import polars as pl
import torch

from scripts.audit_m7_prior_support import _score_indices, _summarize_scores
from scripts.project_birdflow_to_s1 import encode_coordinates_to_s1
from src.models.birdflow import BirdFlowPrior
from src.models.kronos_spatial import (
    EARTH_RADIUS_KM,
    KronosSpatialTokenizer,
    latlon_to_unit_sphere,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _distance_summary(values: torch.Tensor) -> dict[str, float]:
    return {
        "mean": float(values.mean()),
        "p95": float(torch.quantile(values, 0.95)),
        "maximum": float(values.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/m7a_geographic_preflight.json"),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    config = json.loads(args.config.read_text(encoding="utf-8"))
    benchmark_path = Path(config["benchmark"])
    data_path = Path(config["data_path"])
    source_data_path = Path(config["source_data_path"])
    tokenizer_dir = Path(config["tokenizer_dir"])
    contract_path = Path(config["tokenizer_contract"])
    prior_path = Path(config["birdflow_prior"])
    archive_path = Path(config["birdflow_archive"])
    projection_path = Path(config["birdflow_projection_provenance"])
    output_path = args.output or Path(config["output"])

    benchmark = json.loads(benchmark_path.read_text(encoding="utf-8"))
    tokenizer_contract = json.loads(contract_path.read_text(encoding="utf-8"))
    frame = pl.read_parquet(data_path).sort(
        ["individual-local-identifier", "timestamp"]
    )
    model = KronosSpatialTokenizer.from_pretrained(tokenizer_dir)
    if not model.config.hierarchical_grid_geography:
        raise RuntimeError("M7a requires hierarchical_grid_geography")
    prior = BirdFlowPrior.from_npz(prior_path)

    latitude = torch.from_numpy(frame["location-lat"].to_numpy().copy()).double()
    longitude = torch.from_numpy(frame["location-long"].to_numpy().copy()).double()
    direct_coarse, direct_fine = model.encode_latlon(latitude, longitude)
    stored_coarse = torch.from_numpy(
        frame["spatial_coarse_id"].to_numpy().copy()
    ).long()
    stored_fine = torch.from_numpy(frame["spatial_fine_id"].to_numpy().copy()).long()
    decoded_latitude, decoded_longitude = model.decode_latlon(
        direct_coarse, direct_fine
    )
    recovered_coarse, recovered_fine = model.encode_latlon(
        decoded_latitude, decoded_longitude
    )
    lat_lo, lat_hi, lon_lo, lon_hi = model.geographic_cell_bounds(
        direct_coarse, direct_fine
    )
    tolerance = 1e-5
    source_in_cell = (
        (latitude >= lat_lo - tolerance)
        & (latitude <= lat_hi + tolerance)
        & (longitude >= lon_lo - tolerance)
        & (longitude <= lon_hi + tolerance)
    )
    decoded_in_cell = (
        (decoded_latitude >= lat_lo - tolerance)
        & (decoded_latitude <= lat_hi + tolerance)
        & (decoded_longitude >= lon_lo - tolerance)
        & (decoded_longitude <= lon_hi + tolerance)
    )
    source_sphere = latlon_to_unit_sphere(latitude.double(), longitude.double())
    decoded_sphere = latlon_to_unit_sphere(
        decoded_latitude.double(), decoded_longitude.double()
    )
    error_km = (
        torch.acos(
            (source_sphere * decoded_sphere).sum(dim=-1).clamp(-1.0, 1.0)
        )
        * EARTH_RADIUS_KM
    )
    center_error_bound_km = model.geographic_cell_center_error_bound_km(
        direct_coarse, direct_fine
    )
    diameter_km = model.geographic_cell_diameter_km(direct_coarse, direct_fine)
    within_error_bound = error_km <= center_error_bound_km + tolerance
    projected_coarse = torch.from_numpy(
        encode_coordinates_to_s1(
            model,
            frame["location-lat"].to_numpy(),
            frame["location-long"].to_numpy(),
        )
    )

    tokenizer_checks = {
        "coordinate_rows": frame.height,
        "stored_vs_direct_s1_mismatches": int(
            (stored_coarse != direct_coarse).sum()
        ),
        "stored_vs_direct_s2_mismatches": int((stored_fine != direct_fine).sum()),
        "tracking_vs_birdflow_projection_s1_mismatches": int(
            (projected_coarse != direct_coarse).sum()
        ),
        "decode_encode_round_trip_mismatches": int(
            (
                (recovered_coarse != direct_coarse)
                | (recovered_fine != direct_fine)
            ).sum()
        ),
        "source_outside_encoded_cell": int((~source_in_cell).sum()),
        "decoded_center_outside_encoded_cell": int((~decoded_in_cell).sum()),
        "cell_error_bound_violations": int((~within_error_bound).sum()),
        "unique_s1_codes": int(torch.unique(direct_coarse).numel()),
        "unique_s2_codes": int(torch.unique(direct_fine).numel()),
        "reconstruction_error_km": _distance_summary(error_km),
        "represented_cell_center_error_bound_km": _distance_summary(
            center_error_bound_km
        ),
        "represented_cell_diameter_km": _distance_summary(diameter_km),
    }
    required_zero_checks = (
        "stored_vs_direct_s1_mismatches",
        "stored_vs_direct_s2_mismatches",
        "tracking_vs_birdflow_projection_s1_mismatches",
        "decode_encode_round_trip_mismatches",
        "source_outside_encoded_cell",
        "decoded_center_outside_encoded_cell",
        "cell_error_bound_violations",
    )
    tokenizer_passed = all(tokenizer_checks[key] == 0 for key in required_zero_checks)

    groups = {
        str(group["individual-local-identifier"][0]): group
        for group in frame.partition_by(
            "individual-local-identifier", maintain_order=True
        )
    }
    role_keys = {
        "training": "training_bird_ids",
        "calibration": "calibration_bird_ids",
        "external_test_posthoc": "external_test_bird_ids",
    }
    role_scores: dict[str, Any] = {}
    for role, key in role_keys.items():
        items = [
            _score_indices(
                groups[bird_id], list(range(1, groups[bird_id].height)), prior
            )
            for bird_id in benchmark["split"][key]
        ]
        role_scores[role] = _summarize_scores(items)

    frozen_items = [
        _score_indices(
            groups[str(gap["bird_id"])],
            list(
                range(
                    int(gap["first_hidden_index"]),
                    int(gap["last_hidden_index"]) + 1,
                )
            ),
            prior,
        )
        for gap in benchmark["continuous_gap_masks"]
    ]
    frozen_external_scores = _summarize_scores(frozen_items)
    support_gate_roles = config["contract"]["prior_support_gate_roles"]
    support_zeros = {
        role: role_scores[role]["coarse_prior_target_probability"][
            "at_or_below_1e-12_count"
        ]
        for role in support_gate_roles
    }
    support_passed = not any(support_zeros.values())
    ready = tokenizer_passed and support_passed
    if not tokenizer_passed:
        status = "FAIL_GEOGRAPHIC_TOKENIZER_CONTRACT"
    elif not support_passed:
        status = "PASS_TOKENIZER_BLOCKED_PRIOR_SUPPORT_REMEDIATION"
    else:
        status = "PASS_GEOGRAPHIC_PREFLIGHT_READY_FOR_EXPLORATORY_TRAINING"

    output = {
        "schema_version": 1,
        "milestone": "M7a",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "ready_for_predictor_training": ready,
        "confirmatory_use_allowed": False,
        "tokenizer_contract_passed": tokenizer_passed,
        "prior_support_gate_passed": support_passed,
        "prior_support_gate_zero_counts": support_zeros,
        "tokenizer_checks": tokenizer_checks,
        "tokenizer_domain_contract": tokenizer_contract,
        "all_adjacent_transitions_by_role": role_scores,
        "frozen_external_gap_transitions_posthoc": frozen_external_scores,
        "interpretation": (
            "The strict coordinate-only S1/S2 interface is validated independently "
            "of trajectory history. Any remaining zero prior targets are a BirdFlow "
            "support/fusion issue, not a geographic tokenizer mismatch."
        ),
        "required_next_action": (
            "Specify nonzero prior smoothing and fusion strength using training and "
            "calibration birds only, rerun this preflight, and keep the exposed M7 "
            "external birds out of confirmatory method selection."
            if not support_passed
            else "Freeze the exploratory predictor configuration before training."
        ),
        "inputs": [
            _record(args.config),
            _record(benchmark_path),
            _record(source_data_path),
            _record(data_path),
            _record(archive_path),
            _record(prior_path),
            _record(projection_path),
            _record(contract_path),
            _record(tokenizer_dir / model.config_name),
            _record(tokenizer_dir / model.weights_name),
        ],
        "inference_boundary": config["inference_boundary"],
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
