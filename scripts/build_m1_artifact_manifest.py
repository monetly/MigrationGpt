#!/usr/bin/env python3
"""Freeze the M1 research-record infrastructure manifest."""

from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT_ROOT / "docs/research/M1_ARTIFACT_MANIFEST.json"
FILES = (
    "docs/research/PAPER_PLAN.md",
    "docs/research/DATASET_REGISTRY.md",
    "docs/research/PAPER_REGISTRY.md",
    "docs/research/REFERENCES.bib",
    "docs/research/CONSTRUCTION_STATUS.md",
    "docs/research/MILESTONE_PROVENANCE_POLICY.md",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(relative: str) -> dict[str, Any]:
    path = PROJECT_ROOT / relative
    if not path.is_file():
        raise FileNotFoundError(path)
    return {"path": relative, "bytes": path.stat().st_size, "sha256": _sha256(path)}


def _git(*args: str) -> str:
    return subprocess.check_output(
        ["git", *args], cwd=PROJECT_ROOT, text=True
    ).strip()


def main() -> None:
    payload = {
        "milestone": "M1",
        "status": "DONE_INFRASTRUCTURE_WITH_PENDING_CITATIONS",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_commit": _git("rev-parse", "HEAD"),
        "git_dirty_at_generation": bool(_git("status", "--porcelain")),
        "scope_note": (
            "M1 freezes the research-record infrastructure. Dataset rows still marked "
            "pending citation or license remain ineligible for paper experiments."
        ),
        "files": [_record(path) for path in FILES],
    }
    OUTPUT.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
