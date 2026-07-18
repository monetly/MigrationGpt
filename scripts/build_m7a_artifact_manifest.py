#!/usr/bin/env python3
"""Freeze M7a geographic tokenizer and preflight artifacts."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT_ROOT / "docs/research/M7A_ARTIFACT_MANIFEST.json"
TRACKED_INPUTS = (
    "configs/m7a_geographic_preflight.json",
    "docs/research/M7A_GEOGRAPHIC_PREFLIGHT.json",
    "docs/research/M7A_GEOGRAPHIC_TOKENIZER_PROTOCOL.md",
    "scripts/audit_m7a_geographic_preflight.py",
    "scripts/build_geographic_grid_tokenizer.py",
    "scripts/build_m7a_artifact_manifest.py",
    "scripts/encode_kronos_spatial.py",
    "scripts/prepare_birdflow_prior.py",
    "scripts/project_birdflow_to_s1.py",
    "src/models/kronos_spatial.py",
    "tests/test_kronos_spatial.py",
)
FROZEN_ARTIFACTS = (
    "data/external/birdflow/models/"
    "amewoo_2023_150km_loo_st098_ll_portable.npz",
    "data/derived/m7_independent_amewoo_weekly.parquet",
    "data/derived/m7a_independent_amewoo_geographic_tokens.parquet",
    "data/derived/m7a_independent_amewoo_geographic_tokens.parquet.stats.json",
    "data/derived/birdflow_loo_geographic_s1_abundance.parquet",
    "data/derived/birdflow_loo_geographic_s1_transitions.parquet",
    "data/derived/birdflow_loo_geographic_s1_projection.provenance.json",
    "data/derived/birdflow_loo_geographic_s1_prior.npz",
    "results/paper/m7a/amewoo_geographic_tokenizer/"
    "geographic_tokenizer_contract.json",
    "results/paper/m7a/amewoo_geographic_tokenizer/best/"
    "spatial_tokenizer_config.json",
    "results/paper/m7a/amewoo_geographic_tokenizer/best/spatial_tokenizer.pt",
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
    preflight = _read_json("docs/research/M7A_GEOGRAPHIC_PREFLIGHT.json")
    contract = _read_json(
        "results/paper/m7a/amewoo_geographic_tokenizer/"
        "geographic_tokenizer_contract.json"
    )
    if contract["status"] != "PASS_STRICT_GEOGRAPHIC_TOKENIZER_CONTRACT":
        raise RuntimeError("Strict geographic tokenizer contract has not passed")
    if not preflight["tokenizer_contract_passed"]:
        raise RuntimeError("M7a geographic interface preflight has not passed")
    if preflight["confirmatory_use_allowed"]:
        raise RuntimeError("Exposed M7 birds cannot become confirmatory M7a evidence")

    payload = {
        "schema_version": 1,
        "milestone": "M7a",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": preflight["status"],
        "gates": {
            "strict_geographic_tokenizer": contract["status"],
            "tracking_birdflow_token_interface": (
                "PASS" if preflight["tokenizer_contract_passed"] else "FAIL"
            ),
            "prior_support": (
                "PASS" if preflight["prior_support_gate_passed"] else "BLOCKED"
            ),
            "ready_for_predictor_training": preflight[
                "ready_for_predictor_training"
            ],
            "confirmatory_use_allowed": preflight["confirmatory_use_allowed"],
        },
        "grid": contract["grid"],
        "full_vocabulary_contract_metrics": contract[
            "full_vocabulary_contract_metrics"
        ],
        "tracked_inputs_and_reports": [_record(path) for path in TRACKED_INPUTS],
        "frozen_workspace_artifacts": [_record(path) for path in FROZEN_ARTIFACTS],
        "next_step": preflight["required_next_action"],
    }
    OUTPUT.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"Saved {OUTPUT} with {len(FROZEN_ARTIFACTS)} frozen workspace artifacts"
    )


if __name__ == "__main__":
    main()
