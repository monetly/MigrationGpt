#!/usr/bin/env python3
"""Build an S1-projected BirdFlow prior from long abundance/flow tables."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    return {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _validate_mass_column(frame: pl.DataFrame, column: str, label: str) -> None:
    mass = pl.col(column).cast(pl.Float64, strict=False)
    invalid = frame.filter(mass.is_null() | ~mass.is_finite() | (mass < 0.0)).height
    if invalid:
        raise ValueError(f"{label} contains {invalid} invalid mass rows")


def _uniform_mixture(values: np.ndarray, mixture: float) -> np.ndarray:
    if not 0.0 <= mixture < 1.0:
        raise ValueError("uniform-background-mixture must be in [0, 1)")
    if mixture == 0.0:
        return values
    smoothed = (1.0 - mixture) * values + mixture / values.shape[-1]
    return smoothed / smoothed.sum(axis=-1, keepdims=True)


def _read(path: str | Path) -> pl.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pl.read_parquet(path)
    return pl.read_csv(path)


def _validate_index(value: int, upper: int, name: str) -> None:
    if not 0 <= value < upper:
        raise ValueError(f"{name}={value} is outside [0, {upper})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert BirdFlow mass already projected to Kronos S1 into an NPZ "
            "consumed by stages 2 and 3."
        )
    )
    parser.add_argument("--abundance-path", required=True)
    parser.add_argument("--transition-path", default=None)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--species-column", default="species")
    parser.add_argument("--week-column", default="week")
    parser.add_argument("--coarse-column", default="spatial_coarse_id")
    parser.add_argument("--source-column", default="source_coarse_id")
    parser.add_argument("--destination-column", default="destination_coarse_id")
    parser.add_argument("--mass-column", default="mass")
    parser.add_argument("--week-count", type=int, default=52)
    parser.add_argument("--vocabulary-size", type=int, default=256)
    parser.add_argument("--strict", action="store_true")
    parser.add_argument("--expected-species", default=None)
    parser.add_argument("--output-species", default=None)
    parser.add_argument("--expected-transition-fallback-rows", type=int, default=None)
    parser.add_argument("--uniform-background-mixture", type=float, default=0.0)
    parser.add_argument("--audit-path", type=Path, default=None)
    args = parser.parse_args()

    abundance_frame = _read(args.abundance_path)
    abundance_required = {
        args.species_column,
        args.week_column,
        args.coarse_column,
        args.mass_column,
    }
    missing = abundance_required.difference(abundance_frame.columns)
    if missing:
        raise ValueError(f"Abundance table is missing columns: {sorted(missing)}")
    if args.strict:
        _validate_mass_column(abundance_frame, args.mass_column, "Abundance table")

    transition_frame: pl.DataFrame | None = None
    if args.transition_path is not None:
        transition_frame = _read(args.transition_path)
        transition_required = {
            args.species_column,
            args.week_column,
            args.source_column,
            args.destination_column,
            args.mass_column,
        }
        missing = transition_required.difference(transition_frame.columns)
        if missing:
            raise ValueError(f"Transition table is missing columns: {sorted(missing)}")
        if args.strict:
            _validate_mass_column(
                transition_frame,
                args.mass_column,
                "Transition table",
            )

    species_values = set(
        str(value)
        for value in abundance_frame[args.species_column].drop_nulls().to_list()
    )
    if transition_frame is not None:
        species_values.update(
            str(value)
            for value in transition_frame[args.species_column].drop_nulls().to_list()
        )
    species = sorted(species_values)
    if not species:
        raise ValueError("No species were found")
    if args.expected_species is not None and species != [args.expected_species]:
        raise ValueError(
            f"Expected only species {args.expected_species!r}, found {species}"
        )
    output_species = species
    if args.output_species is not None:
        if len(species) != 1:
            raise ValueError("output-species requires exactly one source species")
        output_species = [args.output_species]
    species_to_index = {name: index for index, name in enumerate(species)}

    abundance = np.zeros(
        (len(species), args.week_count, args.vocabulary_size),
        dtype=np.float32,
    )
    abundance_rows = abundance_frame.group_by(
        [args.species_column, args.week_column, args.coarse_column]
    ).agg(pl.col(args.mass_column).cast(pl.Float64, strict=False).sum())
    for row in abundance_rows.iter_rows(named=True):
        species_id = species_to_index[str(row[args.species_column])]
        week = int(row[args.week_column]) - 1
        coarse_id = int(row[args.coarse_column])
        _validate_index(week, args.week_count, "week-1")
        _validate_index(coarse_id, args.vocabulary_size, "spatial_coarse_id")
        value = float(row[args.mass_column] or 0.0)
        if args.strict and (not math.isfinite(value) or value < 0.0):
            raise ValueError("Strict abundance preparation refuses invalid mass")
        abundance[species_id, week, coarse_id] += max(value, 0.0)
    abundance_totals = abundance.sum(axis=-1, keepdims=True)
    missing_marginals = np.argwhere(abundance_totals[..., 0] <= 0.0)
    if missing_marginals.size:
        examples = ", ".join(
            f"{species[int(s)]}:week{int(w) + 1}" for s, w in missing_marginals[:8]
        )
        raise ValueError(
            "Every species/week needs positive abundance mass; missing " + examples
        )
    abundance /= abundance_totals
    unsmoothed_abundance = abundance.copy()
    abundance = _uniform_mixture(
        abundance,
        args.uniform_background_mixture,
    ).astype(np.float32, copy=False)

    output: dict[str, np.ndarray] = {
        "species": np.asarray(output_species, dtype=np.str_),
        "abundance": abundance,
    }
    if transition_frame is not None:
        transitions = np.zeros(
            (
                len(species),
                args.week_count,
                args.vocabulary_size,
                args.vocabulary_size,
            ),
            dtype=np.float32,
        )
        transition_rows = transition_frame.group_by(
            [
                args.species_column,
                args.week_column,
                args.source_column,
                args.destination_column,
            ]
        ).agg(pl.col(args.mass_column).cast(pl.Float64, strict=False).sum())
        for row in transition_rows.iter_rows(named=True):
            species_id = species_to_index[str(row[args.species_column])]
            week = int(row[args.week_column]) - 1
            source = int(row[args.source_column])
            destination = int(row[args.destination_column])
            _validate_index(week, args.week_count, "week-1")
            _validate_index(source, args.vocabulary_size, "source_coarse_id")
            _validate_index(destination, args.vocabulary_size, "destination_coarse_id")
            value = float(row[args.mass_column] or 0.0)
            if args.strict and (not math.isfinite(value) or value < 0.0):
                raise ValueError("Strict transition preparation refuses invalid mass")
            transitions[species_id, week, source, destination] += max(value, 0.0)
        row_totals = transitions.sum(axis=-1, keepdims=True)
        transition_fallback_mask = row_totals[..., 0] <= 0.0
        for species_id in range(len(species)):
            for week in range(args.week_count):
                missing_sources = np.flatnonzero(
                    transition_fallback_mask[species_id, week]
                )
                transitions[species_id, week, missing_sources] = unsmoothed_abundance[
                    species_id,
                    (week + 1) % args.week_count,
                ]
        transitions /= transitions.sum(axis=-1, keepdims=True)
        transitions = _uniform_mixture(
            transitions,
            args.uniform_background_mixture,
        ).astype(np.float32, copy=False)
        fallback_count = int(transition_fallback_mask.sum())
        if (
            args.expected_transition_fallback_rows is not None
            and fallback_count != args.expected_transition_fallback_rows
        ):
            raise RuntimeError(
                "Transition fallback count changed: "
                f"{fallback_count} != {args.expected_transition_fallback_rows}"
            )
        if args.strict:
            output["transition_fallback_mask"] = transition_fallback_mask
            output["transition_fallback_count"] = np.asarray(
                fallback_count, dtype=np.int64
            )
        output["transitions"] = transitions
    else:
        transition_fallback_mask = None
        fallback_count = 0

    if args.strict:
        if not np.isfinite(abundance).all() or np.any(abundance <= 0.0):
            raise RuntimeError("Strict final abundance prior lacks full support")
        if transition_frame is not None and (
            not np.isfinite(transitions).all() or np.any(transitions <= 0.0)
        ):
            raise RuntimeError("Strict final transition prior lacks full support")
        output["uniform_background_mixture"] = np.asarray(
            args.uniform_background_mixture,
            dtype=np.float64,
        )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **output)
    if args.audit_path is not None:
        fallback_by_week = (
            []
            if transition_fallback_mask is None
            else [
                int(value)
                for value in transition_fallback_mask.sum(axis=(0, 2)).tolist()
            ]
        )
        audit = {
            "schema_version": 1,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "PASS_STRICT_BIRDFLOW_PRIOR_PREPARATION",
            "strict": args.strict,
            "source_species": species,
            "output_species": output_species,
            "week_count": args.week_count,
            "vocabulary_size": args.vocabulary_size,
            "uniform_background_mixture": args.uniform_background_mixture,
            "minimum_probability_floor": (
                args.uniform_background_mixture / args.vocabulary_size
            ),
            "transition_fallback": {
                "policy": (
                    "For a structurally absent source S1/week row only, use the "
                    "next-week abundance before applying the frozen uniform mixture."
                ),
                "silent": False,
                "rows": fallback_count,
                "rows_by_week": fallback_by_week,
                "mask_serialized_in_prior": args.strict
                and transition_fallback_mask is not None,
            },
            "hard_gates": {
                "strict_mode": args.strict,
                "single_expected_species": (
                    args.expected_species is None or species == [args.expected_species]
                ),
                "output_species_matches": (
                    args.output_species is None
                    or output_species == [args.output_species]
                ),
                "fallback_count_matches": (
                    args.expected_transition_fallback_rows is None
                    or fallback_count == args.expected_transition_fallback_rows
                ),
                "final_abundance_finite_positive": bool(
                    np.isfinite(abundance).all() and np.all(abundance > 0.0)
                ),
                "final_transition_finite_positive": bool(
                    transition_frame is None
                    or (np.isfinite(transitions).all() and np.all(transitions > 0.0))
                ),
                "external_test_labels_used": False,
            },
            "inputs": [
                _record(Path(args.abundance_path)),
                *(
                    []
                    if args.transition_path is None
                    else [_record(Path(args.transition_path))]
                ),
            ],
            "artifact": _record(output_path),
        }
        args.audit_path.parent.mkdir(parents=True, exist_ok=True)
        args.audit_path.write_text(
            json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
    transition_label = (
        "with transitions" if transition_frame is not None else "abundance only"
    )
    print(
        f"Saved {len(species)} species x {args.week_count} weeks x "
        f"{args.vocabulary_size} S1 codes ({transition_label}) to {output_path}"
    )


if __name__ == "__main__":
    main()
