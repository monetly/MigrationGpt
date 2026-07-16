#!/usr/bin/env python3
"""Freeze and execute the paper trajectory-evaluation configuration."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EVALUATION_SCRIPT = PROJECT_ROOT / "scripts" / "evaluate_ecological_trajectories.py"


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _git_output(*args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=PROJECT_ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _resolve_path(value: str, base: Path) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (base / path).resolve()


def _load_config(path: Path) -> dict[str, Any]:
    config = json.loads(path.read_text(encoding="utf-8"))
    if config.get("schema_version") != 1:
        raise ValueError("paper experiment config requires schema_version=1")
    if not isinstance(config.get("predictions"), list) or not config["predictions"]:
        raise ValueError("config requires a non-empty predictions list")
    return config


def _resolved_config(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    base = config_path.parent
    observations = _resolve_path(str(config["observations"]), base)
    if not observations.is_file():
        raise ValueError(f"observation file does not exist: {observations}")
    predictions: list[dict[str, str]] = []
    names: set[str] = set()
    for item in config["predictions"]:
        name = str(item["name"])
        if name in names:
            raise ValueError(f"duplicate model name in config: {name}")
        names.add(name)
        prediction_path = _resolve_path(str(item["path"]), base)
        if not prediction_path.is_file():
            raise ValueError(f"prediction file does not exist: {prediction_path}")
        predictions.append({"name": name, "path": str(prediction_path)})
    output_dir = _resolve_path(str(config["output_dir"]), base)
    return {
        "schema_version": 1,
        "observations": str(observations),
        "predictions": predictions,
        "output_dir": str(output_dir),
        "coverage_levels": config.get("coverage_levels", [0.5, 0.95]),
        "stopover_speed_km_per_day": config.get(
            "stopover_speed_km_per_day",
            20.0,
        ),
        "min_stopover_steps": config.get("min_stopover_steps", 2),
        "bootstrap_replicates": config.get("bootstrap_replicates", 1000),
        "bootstrap_seed": config.get("bootstrap_seed", 42),
    }


def _evaluation_command(config: dict[str, Any]) -> list[str]:
    command = [
        sys.executable,
        str(EVALUATION_SCRIPT),
        "--observations",
        config["observations"],
        "--output-dir",
        config["output_dir"],
        "--coverage-levels",
        *[str(value) for value in config["coverage_levels"]],
        "--stopover-speed-km-per-day",
        str(config["stopover_speed_km_per_day"]),
        "--min-stopover-steps",
        str(config["min_stopover_steps"]),
        "--bootstrap-replicates",
        str(config["bootstrap_replicates"]),
        "--bootstrap-seed",
        str(config["bootstrap_seed"]),
    ]
    for item in config["predictions"]:
        command.extend(("--prediction", f"{item['name']}={item['path']}"))
    return command


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Resolve paths, freeze data hashes and git state, then run the exact "
            "paper evaluation matrix."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    config_path = Path(args.config).resolve()
    config = _resolved_config(_load_config(config_path), config_path)
    output_dir = Path(config["output_dir"])
    command = _evaluation_command(config)
    if args.dry_run:
        print(json.dumps({"resolved_config": config, "command": command}, indent=2))
        return

    dirty = bool(_git_output("status", "--porcelain"))
    if dirty and not args.allow_dirty:
        raise RuntimeError(
            "working tree is dirty; commit the experiment code or pass "
            "--allow-dirty for a non-paper smoke run"
        )
    if output_dir.exists() and any(output_dir.iterdir()) and not args.force:
        raise FileExistsError(
            f"output directory is not empty: {output_dir}; use --force to overwrite"
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    input_paths = [Path(config["observations"])] + [
        Path(item["path"]) for item in config["predictions"]
    ]
    output_paths = sorted(
        path
        for path in output_dir.iterdir()
        if path.is_file() and path.name != "experiment_manifest.json"
    )
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_config": _file_record(config_path),
        "resolved_config": config,
        "git_commit": _git_output("rev-parse", "HEAD"),
        "git_dirty": dirty,
        "command": command,
        "inputs": [_file_record(path) for path in input_paths],
        "outputs": [_file_record(path) for path in output_paths],
        "paper_eligible": not dirty,
    }
    manifest_path = output_dir / "experiment_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved frozen experiment manifest to {manifest_path}")


if __name__ == "__main__":
    main()
