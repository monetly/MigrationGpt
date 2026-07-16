#!/usr/bin/env python3
"""Freeze M6 calibrated diagnostic artifacts and provenance."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT_ROOT / "docs/research/M6_ARTIFACT_MANIFEST.json"
RESULT_ROOT = PROJECT_ROOT / "results/paper/m6/formal_calibrated"
REQUIRED = (
    PROJECT_ROOT / "configs/m6_sparse_token_experiments.json",
    PROJECT_ROOT / "docs/research/M6_SPARSE_BENCHMARK.json",
    PROJECT_ROOT / "docs/research/M6_FIRST_PASS_RESULTS.md",
    RESULT_ROOT / "run_manifest.json",
    RESULT_ROOT / "paired_summary.json",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=PROJECT_ROOT, text=True
    ).strip()


def main() -> None:
    run_manifest = json.loads(
        (RESULT_ROOT / "run_manifest.json").read_text(encoding="utf-8")
    )
    if len(run_manifest["experiments"]) != 40:
        raise RuntimeError("M6 run manifest does not contain 40 experiments")
    patterns = (
        "seed_*/fraction_*/*/token_evaluation.json",
        "seed_*/fraction_*/*/stage_*/training_metrics.json",
        "seed_*/fraction_*/*/stage_*/calibration_metrics.json",
        "seed_*/fraction_*/*/stage_*/best/trajectory_predictor_config.json",
        "seed_*/fraction_*/*/stage_*/best/trajectory_predictor.pt",
        "seed_*/fraction_*/*/stage_*/calibrated/trajectory_predictor_config.json",
        "seed_*/fraction_*/*/stage_*/calibrated/trajectory_predictor.pt",
    )
    result_files = sorted(
        {path for pattern in patterns for path in RESULT_ROOT.glob(pattern)}
    )
    counts = {pattern: len(list(RESULT_ROOT.glob(pattern))) for pattern in patterns}
    if any(count != 40 for count in counts.values()):
        raise RuntimeError(f"Incomplete M6 result family: {counts}")
    payload = {
        "milestone": "M6",
        "status": "DONE_DIAGNOSTIC_NOT_PAPER_ELIGIBLE_TRACKING_REUSE",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": _git("rev-parse", "HEAD"),
        "git_dirty_at_generation": bool(_git("status", "--porcelain")),
        "paper_eligibility_blocker": (
            "Official amewoo_prebreeding hyperparameters were selected with the same "
            "10.5441/001/1.8764q39q tracking dataset used by this benchmark."
        ),
        "completion": {
            "experiments": 40,
            "paired_bird_gap_seed_rows": 600,
            "result_family_counts": counts,
        },
        "required_inputs_and_summaries": [_record(path) for path in REQUIRED],
        "result_artifacts": [_record(path) for path in result_files],
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUTPUT} with {len(result_files)} result artifacts")


if __name__ == "__main__":
    main()
