#!/usr/bin/env python3
"""Project tracking-free BirdFlow abundance to a conditional Kronos S2 prior."""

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
import torch

from scripts.project_birdflow_to_s1 import _read_birdflow_archive
from src.models.kronos_spatial import KronosSpatialTokenizer


def _sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _path_record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


@torch.no_grad()
def encode_coordinates_to_s1_s2(
    tokenizer: KronosSpatialTokenizer,
    latitude: np.ndarray,
    longitude: np.ndarray,
    *,
    batch_size: int = 8192,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Encode unique BirdFlow cell centers with the frozen grid tokenizer."""
    if not tokenizer.config.hierarchical_grid_geography:
        raise ValueError("M9 direct-S2 projection requires the geographic grid")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    latitude = np.asarray(latitude, dtype=np.float64)
    longitude = np.asarray(longitude, dtype=np.float64)
    if latitude.ndim != 1 or longitude.shape != latitude.shape:
        raise ValueError("latitude and longitude must be equal-length vectors")
    if not np.isfinite(latitude).all() or not np.isfinite(longitude).all():
        raise ValueError("coordinates must be finite")

    coordinates = np.column_stack((latitude, longitude))
    unique_coordinates, inverse = np.unique(
        coordinates,
        axis=0,
        return_inverse=True,
    )
    target_device = torch.device(device)
    tokenizer = tokenizer.to(target_device).eval()
    coarse = np.empty(unique_coordinates.shape[0], dtype=np.int64)
    fine = np.empty_like(coarse)
    for start in range(0, unique_coordinates.shape[0], batch_size):
        chunk = unique_coordinates[start : start + batch_size]
        chunk_coarse, chunk_fine = tokenizer.encode_latlon(
            torch.from_numpy(chunk[:, 0]).to(target_device),
            torch.from_numpy(chunk[:, 1]).to(target_device),
        )
        coarse[start : start + chunk.shape[0]] = chunk_coarse.cpu().numpy()
        fine[start : start + chunk.shape[0]] = chunk_fine.cpu().numpy()
    return coarse[inverse], fine[inverse]


def project_fine_abundance(
    archive: dict[str, Any],
    tokenizer: KronosSpatialTokenizer,
    *,
    batch_size: int = 8192,
    device: str | torch.device = "cpu",
) -> tuple[np.ndarray, dict[str, Any]]:
    """Aggregate weekly BirdFlow cell mass into joint S1/S2 bins."""
    coarse, fine = encode_coordinates_to_s1_s2(
        tokenizer,
        archive["latitude"],
        archive["longitude"],
        batch_size=batch_size,
        device=device,
    )
    vocabulary_size = tokenizer.config.subtoken_vocabulary_size
    week_count = int(archive["abundance"].shape[1])
    joint = np.zeros(
        (1, week_count, vocabulary_size, vocabulary_size),
        dtype=np.float64,
    )
    pair_ids = coarse * vocabulary_size + fine
    for week_index in range(week_count):
        bins = np.bincount(
            pair_ids,
            weights=archive["abundance"][:, week_index],
            minlength=vocabulary_size * vocabulary_size,
        ).reshape(vocabulary_size, vocabulary_size)
        if not np.isclose(bins.sum(), 1.0, rtol=1e-8, atol=1e-8):
            raise RuntimeError(
                f"BirdFlow week {week_index + 1} lost abundance mass"
            )
        joint[0, week_index] = bins

    output = joint.astype(np.float32)
    weekly_mass = output.sum(axis=(-2, -1), dtype=np.float64)
    if not np.allclose(weekly_mass, 1.0, rtol=1e-6, atol=1e-6):
        raise RuntimeError("float32 fine-prior artifact failed weekly mass QA")
    support = output.sum(axis=-1) > 0.0
    qa = {
        "source_cells": int(coarse.size),
        "s1_codes_used": int(np.unique(coarse).size),
        "s2_codes_used": int(np.unique(fine).size),
        "joint_codes_used": int(np.unique(pair_ids).size),
        "supported_species_week_s1_rows": int(support.sum()),
        "total_species_week_s1_rows": int(support.size),
        "weekly_mass_range": [float(weekly_mass.min()), float(weekly_mass.max())],
    }
    return output, qa


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--birdflow-archive-path", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--provenance-path", default=None)
    parser.add_argument(
        "--species-code",
        default=None,
        help="Frozen predictor species code; defaults to the archive species label.",
    )
    parser.add_argument("--week-count", type=int, default=52)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    archive_path = Path(args.birdflow_archive_path).resolve()
    tokenizer_dir = Path(args.tokenizer_dir).resolve()
    output_path = Path(args.output_path).resolve()
    tokenizer = KronosSpatialTokenizer.from_pretrained(
        tokenizer_dir,
        map_location=device,
    )
    archive = _read_birdflow_archive(
        archive_path,
        week_count=args.week_count,
    )
    fine_abundance, qa = project_fine_abundance(
        archive,
        tokenizer,
        batch_size=args.batch_size,
        device=device,
    )
    artifact_species = (
        str(args.species_code) if args.species_code is not None else archive["species"]
    )
    if not artifact_species:
        raise ValueError("species code cannot be empty")

    metadata = {
        "schema_version": 1,
        "milestone": "M9-direct-S2",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "species": artifact_species,
        "source_species_label": archive["species"],
        "week_count": args.week_count,
        "s1_vocabulary_size": tokenizer.config.subtoken_vocabulary_size,
        "s2_vocabulary_size": tokenizer.config.subtoken_vocabulary_size,
        "mass_semantics": "joint target-week BirdFlow abundance over S1/S2",
        "conditionalization": "performed at load time within species/week/S1",
        "uniform_background_mixture": 0.05,
        "qa": qa,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(output_path.name + ".tmp.npz")
    np.savez_compressed(
        temporary_path,
        species=np.asarray([artifact_species], dtype=np.str_),
        fine_abundance=fine_abundance,
        fine_support_mask=fine_abundance.sum(axis=-1) > 0.0,
        metadata_json=np.asarray(
            [json.dumps(metadata, sort_keys=True, separators=(",", ":"))],
            dtype=np.str_,
        ),
    )
    temporary_path.replace(output_path)

    provenance_path = (
        Path(args.provenance_path).resolve()
        if args.provenance_path is not None
        else output_path.with_suffix(output_path.suffix + ".provenance.json")
    )
    provenance = {
        **metadata,
        "script": str(Path(__file__).resolve()),
        "inputs": [
            _path_record(archive_path),
            _path_record(tokenizer_dir / tokenizer.config_name),
            _path_record(tokenizer_dir / tokenizer.weights_name),
        ],
        "artifact": _path_record(output_path),
    }
    provenance_path.parent.mkdir(parents=True, exist_ok=True)
    provenance_path.write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved M9 direct-S2 prior to {output_path}")
    print(f"Saved projection provenance to {provenance_path}")


if __name__ == "__main__":
    main()
