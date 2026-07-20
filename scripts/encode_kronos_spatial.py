#!/usr/bin/env python3
"""Encode trajectories to Kronos S1/S2 spatial subtokens."""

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

import polars as pl
import torch

from src.models.kronos_spatial import KronosSpatialTokenizer
from src.models.kronos_spatial_data import encode_spatial_dataframe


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


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Append learned 8-bit S1 and S2 spatial IDs to trajectory data."
    )
    parser.add_argument("--data-path", required=True)
    parser.add_argument("--tokenizer-dir", required=True)
    parser.add_argument("--output-path", required=True)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument(
        "--invalid-row-policy",
        choices=("error", "drop"),
        default="error",
        help=(
            "Either reject or explicitly drop rows missing bird, time, or coordinates."
        ),
    )
    parser.add_argument(
        "--birdflow-species-name",
        default=None,
        help=(
            "Optional registered BirdFlow species label to append as birdflow_species."
        ),
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--encoding-batch-size",
        type=int,
        default=256,
        help="Number of causal prefixes encoded per tokenizer forward pass.",
    )
    args = parser.parse_args()

    data_path = Path(args.data_path)
    if data_path.suffix.lower() == ".parquet":
        lazy_frame = pl.scan_parquet(data_path)
        if args.max_rows is not None:
            lazy_frame = lazy_frame.limit(args.max_rows)
        frame = lazy_frame.collect()
    else:
        frame = pl.read_csv(data_path, try_parse_dates=True)
        if args.max_rows is not None:
            frame = frame.head(args.max_rows)

    required_input_columns = (
        "individual-local-identifier",
        "timestamp",
        "location-lat",
        "location-long",
    )
    missing_columns = set(required_input_columns).difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Input is missing required columns: {sorted(missing_columns)}"
        )
    input_records = frame.height
    null_counts = {
        column: frame[column].null_count() for column in required_input_columns
    }
    invalid_mask = pl.any_horizontal(
        [pl.col(column).is_null() for column in required_input_columns]
    )
    invalid_records = frame.filter(invalid_mask).height
    if invalid_records:
        if args.invalid_row_policy == "error":
            raise ValueError(
                f"Input contains {invalid_records} rows missing bird, time, or "
                "coordinates; pass --invalid-row-policy drop to record and remove them"
            )
        frame = frame.filter(~invalid_mask)
    if args.birdflow_species_name is not None:
        frame = frame.with_columns(
            pl.lit(args.birdflow_species_name).alias("birdflow_species")
        )

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model = KronosSpatialTokenizer.from_pretrained(
        args.tokenizer_dir,
        map_location=device,
    )
    encoded = encode_spatial_dataframe(
        frame,
        model,
        device=device,
        batch_size=args.encoding_batch_size,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.suffix.lower() == ".csv":
        encoded.write_csv(output_path)
    else:
        encoded.write_parquet(output_path)

    coarse_used = encoded["spatial_coarse_id"].n_unique()
    fine_used = encoded["spatial_fine_id"].n_unique()
    timestamp_column = "datetime" if "datetime" in encoded.columns else "timestamp"
    timestamp_range = encoded.select(
        pl.col(timestamp_column).min().alias("minimum"),
        pl.col(timestamp_column).max().alias("maximum"),
    ).row(0, named=True)
    stats = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve()),
        "input_records": input_records,
        "dropped_invalid_records": invalid_records,
        "input_null_counts": null_counts,
        "records": encoded.height,
        "birds": encoded["individual-local-identifier"].n_unique(),
        "species": (
            sorted(
                str(value)
                for value in encoded["individual-taxon-canonical-name"]
                .drop_nulls()
                .unique()
                .to_list()
            )
            if "individual-taxon-canonical-name" in encoded.columns
            else []
        ),
        "birdflow_species": (
            sorted(
                str(value)
                for value in encoded["birdflow_species"].drop_nulls().unique().to_list()
            )
            if "birdflow_species" in encoded.columns
            else []
        ),
        "timestamp_range": {
            key: value.isoformat() if value is not None else None
            for key, value in timestamp_range.items()
        },
        "coarse_codes_used": coarse_used,
        "fine_codes_used": fine_used,
        "subtoken_vocabulary_size": model.config.subtoken_vocabulary_size,
        "encoding_mode": (
            "fitted_equal_area_hierarchical_grid"
            if model.config.hierarchical_grid_geography
            else (
                "token_local_geography"
                if model.config.token_local_geography
                else "causal_prefix_last_token"
            )
        ),
        "leakage_rule": (
            "S1 is the fitted coarse equal-area cell and S2 is its residual "
            "subcell. Both are pure functions of the current coordinate; fitted "
            "bounds exclude held-out birds."
            if model.config.hierarchical_grid_geography
            else (
                "Each spatial token is a pure function of the current unit-sphere "
                "coordinate; motion and trajectory history are excluded."
                if model.config.token_local_geography
                else (
                    "Each row is encoded as the final item of a prefix containing "
                    "no later observation. Prefixes are left-truncated at tokenizer "
                    "context."
                )
            )
        ),
        "arguments": vars(args),
        "input": _path_record(data_path),
        "tokenizer": [
            _path_record(Path(args.tokenizer_dir) / model.config_name),
            _path_record(Path(args.tokenizer_dir) / model.weights_name),
        ],
        "artifact": _path_record(output_path),
    }
    stats_path = output_path.with_suffix(output_path.suffix + ".stats.json")
    stats_path.write_text(
        json.dumps(stats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Encoded {encoded.height:,} rows to {output_path}; "
        f"S1 usage={coarse_used}, S2 usage={fine_used}"
    )


if __name__ == "__main__":
    main()
