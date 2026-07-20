#!/usr/bin/env python3
"""Seal committed M8 method sources into the manifest-only B commit payload."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PROTOCOL_PATH = Path("configs/m8_bald_eagle_paper_protocol.json")
BENCHMARK_PATH = Path("docs/research/M8_BALD_EAGLE_TOKEN_BENCHMARK.json")
COHORT_AUDIT_PATH = Path("docs/research/M8_BALD_EAGLE_COHORT_AUDIT.json")
PREFLIGHT_PATH = Path("docs/research/M8_BALD_EAGLE_METHOD_PREFLIGHT.json")
SEMANTIC_AUDIT_PATH = Path(
    "docs/research/M8_BALD_EAGLE_SEMANTIC_PREPROCESS_AUDIT.json"
)
DEFAULT_OUTPUT_PATH = Path("docs/research/M8_BALD_EAGLE_METHOD_FREEZE.json")

REQUIRED_SEALED_PATHS = (
    "configs/m8_bald_eagle_birdflow_rebuild.json",
    "configs/m8_bald_eagle_paper_protocol.json",
    "docs/research/M8_BALD_EAGLE_PAPER_PROTOCOL.md",
    "scripts/analyze_m8_token_results.py",
    "scripts/audit_m8_method_preflight.py",
    "scripts/build_geographic_grid_tokenizer.py",
    "scripts/build_m8_bald_eagle_cohort.py",
    "scripts/calibrate_trajectory_predictor.py",
    "scripts/encode_kronos_spatial.py",
    "scripts/evaluate_m8_token_prediction.py",
    "scripts/export_birdflow_rds.py",
    "scripts/export_m8_bald_eagle_birdflow.py",
    "scripts/export_m8_bald_eagle_birdflow_rds.R",
    "scripts/freeze_m8_method.py",
    "scripts/freeze_m8_token_benchmark.py",
    "scripts/prepare_birdflow_prior.py",
    "scripts/preprocess_m8_bald_eagle_birdflow.R",
    "scripts/project_birdflow_to_s1.py",
    "scripts/reproduce_m8_birdflow_preprocess.py",
    "scripts/run_m8_token_experiment.py",
    "scripts/train_trajectory_predictor.py",
    "scripts/validate_m8_birdflow_hdf.py",
    "src/evaluation/token_metrics.py",
    "src/models/birdflow.py",
    "src/models/kronos_spatial.py",
    "src/models/kronos_spatial_data.py",
    "src/models/sparse_observation.py",
    "src/models/trajectory_prediction_data.py",
    "src/models/trajectory_predictor.py",
    "tests/test_birdflow_export.py",
    "tests/test_birdflow_projection.py",
    "tests/test_kronos_spatial.py",
    "tests/test_m8_analysis.py",
    "tests/test_m8_bald_eagle_cohort.py",
    "tests/test_m8_evaluator.py",
    "tests/test_m8_method_freeze.py",
    "tests/test_m8_runner.py",
    "tests/test_m8_semantic_reproduction.py",
    "tests/test_tracking_data_quality.py",
    "tests/test_trajectory_predictor.py",
)


def _sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    resolved = candidate.resolve()
    try:
        resolved.relative_to(PROJECT_ROOT.resolve())
    except ValueError as error:
        message = f"M8 method file must be inside the repository: {path}"
        raise ValueError(message) from error
    return resolved


def _relative(path: str | Path) -> str:
    return str(_repo_path(path).relative_to(PROJECT_ROOT.resolve()))


def _record(path: str | Path) -> dict[str, Any]:
    resolved = _repo_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "path": _relative(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _read_json(path: str | Path) -> dict[str, Any]:
    payload = json.loads(_repo_path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return payload


def _git(*arguments: str) -> str:
    return subprocess.check_output(
        ["git", *arguments], cwd=PROJECT_ROOT, text=True
    ).strip()


def _input_record(document: dict[str, Any], path: str | Path) -> dict[str, Any]:
    relative = _relative(path)
    matches = [
        item
        for item in document.get("inputs", [])
        if _relative(str(item["path"])) == relative
    ]
    if len(matches) != 1:
        raise RuntimeError(f"Expected one frozen input record for {relative}")
    return matches[0]


def _assert_record(expected: dict[str, Any], path: str | Path, label: str) -> None:
    actual = _record(path)
    expected_core = {
        "path": _relative(str(expected.get("path", path))),
        "bytes": int(expected["bytes"]),
        "sha256": str(expected["sha256"]),
    }
    if actual != expected_core:
        raise RuntimeError(f"Frozen {label} changed: {actual} != {expected_core}")


def _sealed_paths(output_path: Path) -> tuple[str, ...]:
    discovered_audits = {
        _relative(path)
        for path in (PROJECT_ROOT / "docs/research").glob(
            "M8_BALD_EAGLE_*.json"
        )
        if path.resolve() != output_path.resolve()
        and path.name != "M8_BALD_EAGLE_TRAINING_FREEZE.json"
    }
    return tuple(sorted(set(REQUIRED_SEALED_PATHS).union(discovered_audits)))


def _committed_record(path: str | Path, source_commit: str) -> dict[str, Any]:
    relative = _relative(path)
    _git("ls-files", "--error-unmatch", relative)
    committed = subprocess.check_output(
        ["git", "show", f"{source_commit}:{relative}"], cwd=PROJECT_ROOT
    )
    working = _record(relative)
    if len(committed) != int(working["bytes"]):
        raise RuntimeError(f"Committed byte count differs for {relative}")
    if _sha256_bytes(committed) != working["sha256"]:
        raise RuntimeError(f"Working file differs from commit A: {relative}")
    return working


def _validate_method_documents(
    *,
    protocol: dict[str, Any],
    benchmark: dict[str, Any],
    cohort: dict[str, Any],
    preflight: dict[str, Any],
    semantic: dict[str, Any],
) -> None:
    if protocol.get("status") != "FROZEN_BEFORE_FIRST_BALD_EAGLE_MODEL_SCORE":
        raise RuntimeError("M8 protocol is not frozen before score")
    reproducibility = protocol.get("reproducibility_and_freeze", {})
    if (
        reproducibility.get("semantic_preprocess", {}).get(
            "required_before_method_freeze"
        )
        is not True
    ):
        raise RuntimeError("Protocol does not require semantic reproduction")
    if (
        reproducibility.get("commit_sequence", {}).get(
            "external_test_may_be_opened_only_after_C_is_committed_and_clean"
        )
        is not True
    ):
        raise RuntimeError("Protocol does not freeze the A-B-C test firewall")
    if benchmark.get("status") != "FROZEN_BEFORE_TRAINING_AND_EXTERNAL_SCORING":
        raise RuntimeError("M8 token benchmark is not frozen")
    if len(benchmark.get("experiment_matrix", [])) != 40:
        raise RuntimeError("M8 benchmark does not contain exactly 40 checkpoints")
    if preflight.get("status") != "PASS_READY_FOR_METHOD_FREEZE_COMMIT":
        raise RuntimeError("M8 method preflight has not passed")
    if (
        preflight.get("hard_gates", {}).get(
            "semantic_preprocess_reproduction_passed"
        )
        is not True
    ):
        raise RuntimeError("Method preflight did not seal semantic reproduction")
    if (
        semantic.get("status")
        != "PASS_SEMANTIC_BIRDFLOW_PREPROCESS_REPRODUCTION"
        or semantic.get("comparison", {}).get("semantic_match") is not True
    ):
        raise RuntimeError("Semantic preprocessing reproduction has not passed")
    if cohort.get("test_lock", {}).get("performance_labels_scored") is not False:
        raise RuntimeError("External performance labels were already scored")
    if benchmark.get("test_seal", {}).get("performance_labels_scored") is not False:
        raise RuntimeError("Benchmark says external labels were already scored")
    if preflight.get("test_seal", {}).get("performance_labels_scored") is not False:
        raise RuntimeError("Preflight says external labels were already scored")
    for path, label in (
        (PROTOCOL_PATH, "protocol"),
        (COHORT_AUDIT_PATH, "cohort audit"),
        (PREFLIGHT_PATH, "method preflight"),
    ):
        _assert_record(_input_record(benchmark, path), path, label)


def _write_manifest(path: Path, payload: dict[str, Any]) -> None:
    path = _repo_path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite method freeze: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args()

    output_path = _repo_path(args.output)
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite method freeze: {output_path}")
    if _git("status", "--porcelain"):
        raise RuntimeError("Commit A must exist with a clean worktree before freeze B")
    source_commit = _git("rev-parse", "HEAD")
    protocol = _read_json(PROTOCOL_PATH)
    benchmark = _read_json(BENCHMARK_PATH)
    cohort = _read_json(COHORT_AUDIT_PATH)
    preflight = _read_json(PREFLIGHT_PATH)
    semantic = _read_json(SEMANTIC_AUDIT_PATH)
    _validate_method_documents(
        protocol=protocol,
        benchmark=benchmark,
        cohort=cohort,
        preflight=preflight,
        semantic=semantic,
    )
    sealed_files = [
        _committed_record(path, source_commit)
        for path in _sealed_paths(output_path)
    ]
    if len(sealed_files) != len({item["path"] for item in sealed_files}):
        raise RuntimeError("Method freeze contains duplicate sealed paths")
    payload = {
        "schema_version": 1,
        "milestone": "M8",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "FROZEN_BEFORE_TRAINING",
        "paper_eligible": False,
        "source_commit": source_commit,
        "source_branch": _git("branch", "--show-current"),
        "sealed_file_count": len(sealed_files),
        "sealed_files": sealed_files,
        "hard_gates": {
            "source_commit_A_clean_before_generation": True,
            "all_sealed_files_tracked_in_A": True,
            "all_working_files_match_A": True,
            "semantic_preprocess_reproduction_passed": True,
            "method_preflight_passed": True,
            "exact_forty_checkpoint_design_frozen": True,
            "external_performance_labels_scored": False,
            "formal_training_started": False,
        },
        "next_commit_contract": (
            "Commit B must contain only this manifest. Formal training validates "
            "that B is the current clean HEAD and that its parent is source_commit."
        ),
    }
    _write_manifest(output_path, payload)
    print(f"Wrote M8 method freeze for commit A {source_commit}: {output_path}")


if __name__ == "__main__":
    main()
