#!/usr/bin/env python3
"""Export the validated tracking-free M8 Bald Eagle BirdFlow model."""

# ruff: noqa: E402 - project root is inserted before local imports.

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.export_birdflow_rds import export_birdflow_rds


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


def _load_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return payload


def _assert_record(path: Path, record: dict[str, Any], name: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name}: {path}")
    if path.stat().st_size != int(record["bytes"]):
        raise RuntimeError(f"{name} byte count changed")
    if _sha256(path) != record["sha256"]:
        raise RuntimeError(f"{name} hash changed")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-rds", type=Path, required=True)
    parser.add_argument("--fitted-hdf", type=Path, required=True)
    parser.add_argument(
        "--rebuild-report",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_BIRDFLOW_REBUILD.json"),
    )
    parser.add_argument(
        "--rebuild-config",
        type=Path,
        default=Path("configs/m8_bald_eagle_birdflow_rebuild.json"),
    )
    parser.add_argument(
        "--rds-script",
        type=Path,
        default=Path("scripts/export_m8_bald_eagle_birdflow_rds.R"),
    )
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument(
        "--provenance-path",
        type=Path,
        default=Path("docs/research/M8_BALD_EAGLE_BIRDFLOW_PORTABLE_EXPORT.json"),
    )
    args = parser.parse_args()

    input_rds = args.input_rds.resolve()
    fitted_hdf = args.fitted_hdf.resolve()
    rebuild_report_path = args.rebuild_report.resolve()
    rebuild_config_path = args.rebuild_config.resolve()
    rds_script_path = args.rds_script.resolve()
    output_path = args.output_path.resolve()
    provenance_path = args.provenance_path.resolve()
    rebuild_report = _load_object(rebuild_report_path)
    rebuild_config = _load_object(rebuild_config_path)

    if rebuild_report.get("status") != "PASS_TRACKING_FREE_BALD_EAGLE_MODEL_REBUILT":
        raise RuntimeError("M8 rebuild report has not passed")
    if rebuild_config.get("status") != "FROZEN_PRETRAINING_TRACKING_FREE_REBUILD":
        raise RuntimeError("M8 rebuild configuration is not frozen")
    if (
        rebuild_report["tracking_free_selection"].get("external_test_labels_used")
        is not False
    ):
        raise RuntimeError("Rebuild report does not exclude external test labels")
    _assert_record(fitted_hdf, rebuild_report["artifact"], "fitted HDF5")
    _assert_record(rebuild_config_path, rebuild_report["config"], "rebuild config")
    if not input_rds.is_file() or not rds_script_path.is_file():
        raise FileNotFoundError("M8 RDS interchange or conversion script is missing")

    _, temporary_provenance = export_birdflow_rds(
        input_rds,
        output_path,
        provenance_path=provenance_path,
        official_model_url=None,
    )
    base = _load_object(temporary_provenance)
    if "official_model_url" in base:
        raise RuntimeError("M8 export must not inherit American Woodcock provenance")

    with np.load(output_path, allow_pickle=False) as archive:
        keys = set(archive.files)
        transition_keys = sorted(key for key in keys if key.startswith("transition_"))
        species_code = str(archive["species_code"][0])
        scientific_name = str(archive["scientific_name"][0])
        abundance = np.asarray(archive["abundance"], dtype=np.float64)
        dynamic_mask = np.asarray(archive["dynamic_mask"], dtype=bool)
        hard_gates = {
            "species_code_baleag": species_code == "baleag",
            "scientific_name_matches": (scientific_name == "Haliaeetus leucocephalus"),
            "active_cells_896": abundance.shape[0] == 896,
            "weeks_52": abundance.shape == (896, 52),
            "dynamic_mask_matches": dynamic_mask.shape == (896, 52),
            "transition_marginals_52": len(transition_keys) == 52,
            "finite_nonnegative_abundance": bool(
                np.isfinite(abundance).all() and np.all(abundance >= 0.0)
            ),
            "weekly_abundance_normalized": bool(
                np.allclose(abundance.sum(axis=0), 1.0, rtol=1e-8, atol=1e-8)
            ),
            "external_test_labels_used": False,
            "american_woodcock_provenance_absent": True,
        }
    if not all(
        value for key, value in hard_gates.items() if key != "external_test_labels_used"
    ):
        failed = sorted(key for key, value in hard_gates.items() if not value)
        raise RuntimeError(f"M8 portable export hard gate failed: {failed}")

    payload = {
        "schema_version": 1,
        "milestone": "M8",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_TRACKING_FREE_BALD_EAGLE_PORTABLE_EXPORT",
        "paper_eligible": False,
        "format": base["format"],
        "source_chain": {
            "fitted_hdf": _record(fitted_hdf),
            "rebuild_report": _record(rebuild_report_path),
            "rebuild_config": _record(rebuild_config_path),
            "rds_conversion_script": _record(rds_script_path),
            "rds_interchange": _record(input_rds),
            "generic_exporter": _record(
                PROJECT_ROOT / "scripts/export_birdflow_rds.py"
            ),
        },
        "artifact": _record(output_path),
        "archive_metadata": base["archive_metadata"],
        "week_abundance_mass_range": base["week_abundance_mass_range"],
        "week_joint_mass_range": base["week_joint_mass_range"],
        "hard_gates": hard_gates,
        "note": (
            "The RDS is an interchange generated from the validated fitted HDF5; "
            "it is not an official hosted American Woodcock model."
        ),
    }
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Exported M8 portable BirdFlow archive to {output_path}")
    print(f"Wrote M8 export audit to {provenance_path}")


if __name__ == "__main__":
    main()
