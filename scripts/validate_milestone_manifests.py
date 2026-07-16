#!/usr/bin/env python3
"""Validate frozen milestone artifacts while reporting source evolution separately."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SOURCE_PREFIXES = ("scripts/", "src/", "tests/")
LIVING_RESEARCH_RECORDS = {
    "docs/research/CONSTRUCTION_STATUS.md",
    "docs/research/DATASET_REGISTRY.md",
    "docs/research/PAPER_PLAN.md",
    "docs/research/PAPER_REGISTRY.md",
    "docs/research/REFERENCES.bib",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _records(value: Any) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    if isinstance(value, dict):
        if isinstance(value.get("path"), str) and (
            "sha256" in value or "bytes" in value
        ):
            found.append(value)
        for child in value.values():
            found.extend(_records(child))
    elif isinstance(value, list):
        for child in value:
            found.extend(_records(child))
    return found


def _changed_scripts(payload: dict[str, Any]) -> list[dict[str, str]]:
    scripts = payload.get("changed_script_sha256", {})
    if not isinstance(scripts, dict):
        return []
    return [
        {"path": str(path), "sha256": str(digest)}
        for path, digest in scripts.items()
    ]


def _is_source(path: str) -> bool:
    normalized = path.replace("\\", "/")
    return (
        normalized.startswith(SOURCE_PREFIXES)
        or normalized in LIVING_RESEARCH_RECORDS
    )


def validate(manifest_path: Path) -> dict[str, Any]:
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = _records(payload) + _changed_scripts(payload)
    seen: set[tuple[str, str | None, int | None]] = set()
    artifact_failures: list[dict[str, Any]] = []
    source_drift: list[dict[str, Any]] = []
    checked = 0
    for record in records:
        path_text = str(record["path"])
        expected_hash = record.get("sha256")
        expected_bytes = record.get("bytes")
        key = (path_text, expected_hash, expected_bytes)
        if key in seen:
            continue
        seen.add(key)
        checked += 1
        path = Path(path_text)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        issues: list[str] = []
        if not path.exists():
            issues.append("missing")
        else:
            if expected_bytes is not None and path.stat().st_size != expected_bytes:
                issues.append("bytes")
            if expected_hash is not None and _sha256(path) != expected_hash:
                issues.append("sha256")
        if issues:
            finding = {"path": path_text, "issues": issues}
            if _is_source(path_text):
                source_drift.append(finding)
            else:
                artifact_failures.append(finding)
    return {
        "manifest": str(manifest_path),
        "milestone": payload.get("milestone"),
        "checked_records": checked,
        "artifact_failures": artifact_failures,
        "source_drift": source_drift,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "manifests",
        nargs="*",
        type=Path,
        default=sorted(
            (PROJECT_ROOT / "docs/research").glob("M*_ARTIFACT_MANIFEST.json")
        ),
    )
    parser.add_argument("--strict-source", action="store_true")
    args = parser.parse_args()
    results = [validate(path) for path in args.manifests]
    print(json.dumps(results, indent=2))
    artifact_failed = any(item["artifact_failures"] for item in results)
    source_failed = args.strict_source and any(item["source_drift"] for item in results)
    raise SystemExit(1 if artifact_failed or source_failed else 0)


if __name__ == "__main__":
    main()
