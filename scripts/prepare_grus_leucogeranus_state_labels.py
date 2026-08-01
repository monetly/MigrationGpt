#!/usr/bin/env python3
"""Create leakage-safe weekly transition labels for two crane state definitions."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable


EARTH_RADIUS_KM = 6371.0088
GEO_MOVE_THRESHOLD_KM = 250.0


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radians = math.pi / 180.0
    lat1_r, lon1_r = lat1 * radians, lon1 * radians
    lat2_r, lon2_r = lat2 * radians, lon2 * radians
    hav = (
        math.sin((lat2_r - lat1_r) / 2.0) ** 2
        + math.cos(lat1_r)
        * math.cos(lat2_r)
        * math.sin((lon2_r - lon1_r) / 2.0) ** 2
    )
    return EARTH_RADIUS_KM * 2.0 * math.asin(math.sqrt(min(1.0, hav)))


def load_protocol(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        protocol = json.load(handle)
    split = protocol["split"]
    return {
        "training_birds": set(split["training_bird_ids"]),
        "validation_birds": set(split["validation_bird_ids"]),
        "source": str(path),
    }


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "individual-local-identifier",
        "location-lat",
        "location-long",
        "datetime",
        "trajectory-segment-id",
        "spatial_coarse_id",
        "spatial_fine_id",
    }
    missing = sorted(required.difference(rows[0] if rows else set()))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return rows


def build_transitions(rows: Iterable[dict[str, str]], protocol: dict) -> list[dict[str, object]]:
    grouped: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        key = (row["individual-local-identifier"], row["trajectory-segment-id"])
        grouped[key].append(row)

    transitions: list[dict[str, object]] = []
    for (bird_id, segment_id), segment_rows in sorted(grouped.items()):
        segment_rows.sort(key=lambda row: row["datetime"])
        if bird_id in protocol["training_birds"]:
            split = "training"
        elif bird_id in protocol["validation_birds"]:
            split = "validation"
        else:
            split = "unassigned"

        for current, target in zip(segment_rows, segment_rows[1:]):
            current_lat = float(current["location-lat"])
            current_lon = float(current["location-long"])
            target_lat = float(target["location-lat"])
            target_lon = float(target["location-long"])
            displacement_km = haversine_km(
                current_lat, current_lon, target_lat, target_lon
            )
            cross_s1 = int(
                current["spatial_coarse_id"] != target["spatial_coarse_id"]
            )
            geo_move_250 = int(displacement_km > GEO_MOVE_THRESHOLD_KM)
            transitions.append(
                {
                    "bird_id": bird_id,
                    "segment_id": segment_id,
                    "split": split,
                    "current_datetime": current["datetime"],
                    "target_datetime": target["datetime"],
                    "current_lat": current_lat,
                    "current_lon": current_lon,
                    "target_lat": target_lat,
                    "target_lon": target_lon,
                    "current_s1": int(current["spatial_coarse_id"]),
                    "target_s1": int(target["spatial_coarse_id"]),
                    "current_s2": int(current["spatial_fine_id"]),
                    "target_s2": int(target["spatial_fine_id"]),
                    "displacement_km": displacement_km,
                    "state_cross_s1": cross_s1,
                    "state_cross_s1_name": "move" if cross_s1 else "stay",
                    "state_geo250": geo_move_250,
                    "state_geo250_name": "move" if geo_move_250 else "stay",
                }
            )
    return transitions


def summarize(transitions: list[dict[str, object]], protocol: dict, source: Path) -> dict:
    def split_summary(split: str) -> dict:
        subset = [row for row in transitions if row["split"] == split]
        birds = sorted({str(row["bird_id"]) for row in subset})
        def counts(field: str) -> dict[str, int]:
            counter = Counter(str(row[field]) for row in subset)
            return {"stay": counter.get("0", 0), "move": counter.get("1", 0)}

        return {
            "transitions": len(subset),
            "birds": birds,
            "cross_s1": counts("state_cross_s1"),
            "geo250": counts("state_geo250"),
            "geo250_threshold_km": GEO_MOVE_THRESHOLD_KM,
        }

    keys = [
        (str(row["bird_id"]), str(row["segment_id"]), str(row["current_datetime"]))
        for row in transitions
    ]
    train = protocol["training_birds"]
    validation = protocol["validation_birds"]
    return {
        "schema_version": 1,
        "source_weekly_tokens": str(source),
        "state_definitions": {
            "cross_s1": "move when target spatial_coarse_id differs from current spatial_coarse_id",
            "geo250": "move when next weekly location is more than 250 km from current location",
        },
        "grain": "one adjacent weekly transition within one bird and one trajectory segment",
        "rows": len(transitions),
        "bird_count": len({row["bird_id"] for row in transitions}),
        "segment_count_with_transitions": len(
            {row["segment_id"] for row in transitions}
        ),
        "duplicate_transition_keys": len(keys) - len(set(keys)),
        "split_bird_overlap": sorted(train.intersection(validation)),
        "unassigned_birds": sorted(
            {str(row["bird_id"]) for row in transitions if row["split"] == "unassigned"}
        ),
        "all": split_summary("all") if any(row["split"] == "all" for row in transitions) else {
            "transitions": len(transitions),
            "birds": sorted({str(row["bird_id"]) for row in transitions}),
            "cross_s1": {
                "stay": sum(row["state_cross_s1"] == 0 for row in transitions),
                "move": sum(row["state_cross_s1"] == 1 for row in transitions),
            },
            "geo250": {
                "stay": sum(row["state_geo250"] == 0 for row in transitions),
                "move": sum(row["state_geo250"] == 1 for row in transitions),
            },
            "geo250_threshold_km": GEO_MOVE_THRESHOLD_KM,
        },
        "training": split_summary("training"),
        "validation": split_summary("validation"),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-summary", type=Path, required=True)
    args = parser.parse_args()

    protocol = load_protocol(args.protocol)
    rows = read_rows(args.input)
    transitions = build_transitions(rows, protocol)
    summary = summarize(transitions, protocol, args.input)
    write_csv(args.output_csv, transitions)
    args.output_summary.parent.mkdir(parents=True, exist_ok=True)
    args.output_summary.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
