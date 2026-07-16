#!/usr/bin/env python3
"""Build an S1-projected BirdFlow prior from long abundance/flow tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl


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
        abundance[species_id, week, coarse_id] += max(
            float(row[args.mass_column] or 0.0),
            0.0,
        )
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

    output: dict[str, np.ndarray] = {
        "species": np.asarray(species, dtype=np.str_),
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
            transitions[species_id, week, source, destination] += max(
                float(row[args.mass_column] or 0.0),
                0.0,
            )
        row_totals = transitions.sum(axis=-1, keepdims=True)
        for species_id in range(len(species)):
            for week in range(args.week_count):
                missing_sources = np.flatnonzero(
                    row_totals[species_id, week, :, 0] <= 0.0
                )
                transitions[species_id, week, missing_sources] = abundance[
                    species_id,
                    (week + 1) % args.week_count,
                ]
        transitions /= transitions.sum(axis=-1, keepdims=True)
        output["transitions"] = transitions

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output_path, **output)
    transition_label = (
        "with transitions" if transition_frame is not None else "abundance only"
    )
    print(
        f"Saved {len(species)} species x {args.week_count} weeks x "
        f"{args.vocabulary_size} S1 codes ({transition_label}) to {output_path}"
    )


if __name__ == "__main__":
    main()
