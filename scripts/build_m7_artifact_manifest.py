#!/usr/bin/env python3
"""Freeze M7 design, formal results, diagnostics, and content hashes."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT_ROOT / "docs/research/M7_ARTIFACT_MANIFEST.json"
TRACKED_INPUTS = (
    "configs/m7_token_experiment.json",
    "configs/m7_birdflow_loo_rebuild.json",
    "docs/research/M7_BIRDFLOW_LOO_PARAMETER_AUDIT.json",
    "docs/research/M7_BIRDFLOW_LOO_REBUILD.json",
    "docs/research/M7_DRYAD_TRACKING_AUDIT.json",
    "docs/research/M7_FORMAL_TOKEN_EFFECTS.csv",
    "docs/research/M7_FORMAL_TOKEN_REPORT.md",
    "docs/research/M7_FORMAL_TOKEN_RESULTS.json",
    "docs/research/M7_INDEPENDENT_TRACKING_PROTOCOL.md",
    "docs/research/M7_PRIOR_SUPPORT_AUDIT.json",
    "docs/research/M7_TOKEN_BENCHMARK.json",
    "scripts/analyze_m7_token_results.py",
    "scripts/audit_m7_prior_support.py",
    "scripts/build_m7_artifact_manifest.py",
    "scripts/build_m7_token_benchmark.py",
    "scripts/evaluate_m7_token_prediction.py",
    "scripts/export_birdflow_rds.py",
    "scripts/prepare_birdflow_prior.py",
    "scripts/preprocess_m7_birdflow_loo.R",
    "scripts/project_birdflow_to_s1.py",
    "scripts/run_m7_token_experiment.py",
    "scripts/validate_birdflow_hdf.py",
)
FORMAL_EVALUATIONS = tuple(
    "results/paper/m7/formal_token/"
    f"seed_{seed}/{model}/token_evaluation.json"
    for seed in (42, 43, 44, 45, 46)
    for model in ("observation_only", "tracking_free_birdflow")
)
FROZEN_ARTIFACTS = (
    "data/external/birdflow/pipeline_assets/americas_clip.rda",
    "data/external/birdflow/pipeline_assets/americas_crs.rda",
    "data/external/ebirdst/2023/amewoo/config.json",
    "data/external/ebirdst/2023/amewoo/weekly/amewoo_abundance_lower_27km_2023.tif",
    "data/external/ebirdst/2023/amewoo/weekly/amewoo_abundance_median_27km_2023.tif",
    "data/external/ebirdst/2023/amewoo/weekly/amewoo_abundance_upper_27km_2023.tif",
    "data/external/birdflow/rebuild_loo_2023_150km/amewoo_2023_150km.hdf5",
    "data/external/birdflow/rebuild_loo_2023_150km/amewoo_2023_150km_obs1.0_ent0.001443_dist0.008658_pow0.2.hdf5",
    "data/external/birdflow/models/amewoo_2023_150km_loo_st098_ll.Rds",
    "data/external/birdflow/models/amewoo_2023_150km_loo_st098_ll_portable.npz",
    "data/external/birdflow/models/amewoo_2023_150km_loo_st098_ll_portable.provenance.json",
    "data/derived/birdflow_loo_s1_abundance.parquet",
    "data/derived/birdflow_loo_s1_transitions.parquet",
    "data/derived/birdflow_loo_s1_projection.provenance.json",
    "data/derived/birdflow_loo_s1_prior.npz",
    "data/derived/m7_independent_amewoo_tokens.parquet",
    "data/derived/m7_independent_amewoo_weekly.parquet",
    "results/paper/m2/amewoo_kronos_tokenizer/best/spatial_tokenizer_config.json",
    "results/paper/m2/amewoo_kronos_tokenizer/best/spatial_tokenizer.pt",
    "results/paper/m7/formal_token/run_manifest.json",
    *FORMAL_EVALUATIONS,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(relative_path: str) -> dict[str, Any]:
    path = PROJECT_ROOT / relative_path
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": relative_path,
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _read_json(relative_path: str) -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / relative_path).read_text(encoding="utf-8"))


def main() -> None:
    gate_a = _read_json("docs/research/M7_BIRDFLOW_LOO_REBUILD.json")
    gate_b = _read_json("docs/research/M7_DRYAD_TRACKING_AUDIT.json")
    formal_result = _read_json("docs/research/M7_FORMAL_TOKEN_RESULTS.json")
    support_audit = _read_json("docs/research/M7_PRIOR_SUPPORT_AUDIT.json")
    if gate_a["status"] != "PASS_TRACKING_FREE_LOO_MODEL_REBUILT":
        raise RuntimeError("M7 Gate A has not passed")
    if not gate_b["independent_test_gate_passed"]:
        raise RuntimeError("M7 Gate B has not passed")
    if formal_result["counts"]["seeds"] != 5:
        raise RuntimeError("M7 formal experiment does not contain all frozen seeds")
    if not formal_result["validation_checks"]["complete_matrix"]:
        raise RuntimeError("M7 formal experiment matrix is incomplete")

    strong_claim_supported = formal_result["decision"]["strong_claim_supported"]
    status = (
        "FORMAL_EXPERIMENT_COMPLETE_STRONG_CLAIM_SUPPORTED"
        if strong_claim_supported
        else "FORMAL_EXPERIMENT_COMPLETE_STRONG_CLAIM_NOT_SUPPORTED"
    )

    payload = {
        "schema_version": 1,
        "milestone": "M7",
        "status": status,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "gates": {
            "tracking_free_prior": gate_a["status"],
            "independent_tracking": gate_b["eligibility"],
            "performance_result_available": True,
        },
        "formal_decision": formal_result["decision"],
        "post_run_diagnosis": support_audit["status"],
        "tracked_inputs_and_reports": [_record(path) for path in TRACKED_INPUTS],
        "frozen_workspace_artifacts": [_record(path) for path in FROZEN_ARTIFACTS],
        "next_step": (
            "Replace the causal-prefix/stationary-prototype token mismatch with a "
            "coordinate-local geographic token interface, pass support checks on "
            "training/calibration data, and use a new untouched independent cohort "
            "for any confirmatory claim."
        ),
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUTPUT} with {len(FROZEN_ARTIFACTS)} frozen workspace artifacts")


if __name__ == "__main__":
    main()
