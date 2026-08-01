#!/usr/bin/env python3
"""Prepare leakage-safe weekly Siberian Crane tokens for individual-level adaptation."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl

from scripts.run_grus_leucogeranus_transformer_prediction import (
    BIRD_COLUMN,
    LATITUDE_COLUMN,
    LONGITUDE_COLUMN,
    SPECIES,
    S1_COLUMN,
    S2_COLUMN,
    TIMESTAMP_COLUMN,
    _encode_tracking,
    _load_json,
    _parse_tracking,
    _regularize_weekly,
)
from src.models.kronos_spatial import KronosSpatialTokenizer


def prepare(protocol_path: Path, output_path: Path) -> dict[str, object]:
    protocol = _load_json(protocol_path)
    tracking_path = PROJECT_ROOT / protocol["inputs"]["tracking_csv"]
    tokenizer_path = PROJECT_ROOT / protocol["inputs"]["tokenizer_dir"]
    tokenizer = KronosSpatialTokenizer.from_pretrained(tokenizer_path).cpu().eval()

    weekly = _encode_tracking(
        _regularize_weekly(_parse_tracking(tracking_path)),
        tokenizer,
    )
    columns = [
        BIRD_COLUMN,
        "individual-taxon-canonical-name",
        LATITUDE_COLUMN,
        LONGITUDE_COLUMN,
        TIMESTAMP_COLUMN,
        "trajectory-segment-id",
        S1_COLUMN,
        S2_COLUMN,
    ]
    prepared = weekly.select(columns).sort([BIRD_COLUMN, TIMESTAMP_COLUMN])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prepared.write_csv(output_path)

    birds = sorted(str(value) for value in prepared[BIRD_COLUMN].unique().to_list())
    segments = sorted(
        str(value)
        for value in prepared["trajectory-segment-id"].unique().to_list()
    )
    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "species": SPECIES,
        "tracking_input": str(tracking_path),
        "tokenizer": str(tokenizer_path),
        "output": str(output_path),
        "rows": prepared.height,
        "birds": birds,
        "bird_count": len(birds),
        "segments": segments,
        "segment_count": len(segments),
        "weekly_nodes_by_bird": {
            str(row[BIRD_COLUMN]): int(row["nodes"])
            for row in prepared.group_by(BIRD_COLUMN)
            .agg(pl.len().alias("nodes"))
            .sort(BIRD_COLUMN)
            .to_dicts()
        },
    }
    summary_path = output_path.with_suffix(".summary.json")
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"Prepared weekly tokens: rows={prepared.height} "
        f"birds={len(birds)} segments={len(segments)} "
        f"output={output_path}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="configs/grus_individual_split_adaptation_protocol.json",
    )
    parser.add_argument(
        "--output",
        default="data/derived/grus_leucogeranus_weekly_tokens.csv",
    )
    args = parser.parse_args()
    prepare(PROJECT_ROOT / args.protocol, PROJECT_ROOT / args.output)


if __name__ == "__main__":
    main()
