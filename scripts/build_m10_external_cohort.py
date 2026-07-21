#!/usr/bin/env python3
"""Build the frozen independent NYSDEC Bald Eagle external cohort."""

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

from scripts.build_m8_bald_eagle_cohort import (
    add_consecutive_week_segments,
    segment_contract,
)
from scripts.build_m9d_multisource_data import filter_tracking_events
from scripts.download_m10_external import file_record, verify_bitstream
from scripts.prepare_weekly_tracking import select_weekly_observations
from scripts.run_m9b_cross_species_pretraining import _atomic_json, _record
from src.models.kronos_spatial import KronosSpatialTokenizer
from src.models.kronos_spatial_data import encode_spatial_dataframe

FROZEN_STATUS = "FROZEN_BEFORE_EXTERNAL_EVENT_DOWNLOAD"


def pseudonymize_bird_id(raw_bird_id: object, *, study_id: str) -> str:
    """Return the frozen study-scoped M10 bird pseudonym."""
    digest = hashlib.sha256(f"{study_id}::{str(raw_bird_id).strip()}".encode())
    return "m10-" + digest.hexdigest()[:16]


def eligible_birds(
    frame: pl.DataFrame,
    *,
    minimum_weekly: int,
    minimum_segment_points: int,
) -> list[str]:
    """Apply whole-bird eligibility before any model is scored."""
    bird_column = "individual-local-identifier"
    segment_column = (
        "trajectory-segment-id"
        if "trajectory-segment-id" in frame.columns
        else "__segment-index"
    )
    weekly = frame.group_by(bird_column).len().rename({"len": "weekly_points"})
    longest = (
        frame.group_by(bird_column, segment_column)
        .len()
        .group_by(bird_column)
        .agg(pl.col("len").max().alias("longest_segment_points"))
    )
    return sorted(
        str(value)
        for value in weekly.join(longest, on=bird_column, how="inner")
        .filter(
            (pl.col("weekly_points") >= minimum_weekly)
            & (pl.col("longest_segment_points") >= minimum_segment_points)
        )[bird_column]
        .to_list()
    )


def _event_overlap(external: pl.DataFrame, m8_path: Path) -> dict[str, int]:
    m8 = pl.read_csv(
        m8_path,
        columns=["event_id", "timestamp", "location_long", "location_lat"],
        try_parse_dates=True,
        infer_schema_length=10000,
    )
    external_ids = {str(value) for value in external["event-id"].to_list()}
    m8_ids = {str(value) for value in m8["event_id"].to_list()}
    external_points = set(
        external.select("timestamp", "location-long", "location-lat").iter_rows()
    )
    m8_points = set(m8.select("timestamp", "location_long", "location_lat").iter_rows())
    return {
        "exact_event_id_overlap": len(external_ids & m8_ids),
        "exact_timestamp_coordinate_overlap": len(external_points & m8_points),
    }


def _identifier_overlap(reference_path: Path, m8_individual_path: Path) -> int:
    reference = pl.read_csv(reference_path, infer_schema_length=10000)
    m8 = pl.read_csv(m8_individual_path, infer_schema_length=10000)
    target = set(
        str(value).strip()
        for value in reference.filter(
            pl.col("animal-taxon") == "Haliaeetus leucocephalus"
        )["animal-id"].to_list()
    )
    previous = {str(value).strip() for value in m8["local_identifier"].to_list()}
    return len(target & previous)


def _transitions(frame: pl.DataFrame) -> int:
    return sum(
        max(0, segment.height - 1)
        for segment in frame.partition_by("trajectory-segment-id")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="configs/m10_external_confirmation_protocol.json",
    )
    args = parser.parse_args()
    protocol_path = PROJECT_ROOT / args.protocol
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != FROZEN_STATUS:
        raise RuntimeError("M10 cohort build requires the frozen protocol")
    source = protocol["external_source"]
    bitstreams = source["bitstreams"]
    event_key = str(source.get("event_bitstream_key", "gps"))
    paths: dict[str, Path] = {}
    repository_records: list[dict[str, Any]] = []
    for key, expected in bitstreams.items():
        path = PROJECT_ROOT / expected["output_path"]
        paths[key] = path
        repository_records.append(verify_bitstream(path, expected))
    manifest_path = paths[event_key].parent / "download_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "PASS_OFFICIAL_REPOSITORY_CHECKSUMS":
        raise RuntimeError("M10 repository download manifest did not pass")

    schema = pl.scan_csv(paths[event_key], infer_schema_length=10000).collect_schema()
    required = set(protocol["cohort"]["required_columns"])
    missing = required.difference(schema.names())
    if missing:
        raise RuntimeError(f"M10 GPS bitstream lacks frozen columns: {sorted(missing)}")
    selected_columns = sorted(
        required
        | {
            name
            for name in (
                "algorithm-marked-outlier",
                "import-marked-outlier",
                "manually-marked-outlier",
                "tag-local-identifier",
                "study-name",
            )
            if name in schema.names()
        }
    )
    raw = pl.read_csv(
        paths[event_key],
        columns=selected_columns,
        infer_schema_length=10000,
        try_parse_dates=True,
    )
    duplicate_event_rows = raw.height - raw["event-id"].n_unique()
    if duplicate_event_rows:
        raise RuntimeError("M10 raw GPS bitstream contains duplicate event IDs")
    outlier_columns = [
        name
        for name in (
            "algorithm-marked-outlier",
            "import-marked-outlier",
            "manually-marked-outlier",
        )
        if name in raw.columns
    ]
    filter_input = raw
    if not outlier_columns:
        filter_input = raw.with_columns(
            pl.lit(None, dtype=pl.Boolean).alias("algorithm-marked-outlier")
        )
    accepted, quality = filter_tracking_events(
        filter_input,
        scientific_name=str(source["scientific_name"]),
    )
    overlap = _event_overlap(
        accepted,
        PROJECT_ROOT
        / protocol["independence_firewall"]["forbidden_m8_external_event_path"],
    )
    identifier_overlap = _identifier_overlap(
        paths["reference"],
        PROJECT_ROOT
        / "data/external/movebank/bald_eagle_430263960_full/individual.csv",
    )
    independence = {
        "study_id_differs": str(source["study_id"])
        != str(protocol["independence_firewall"]["forbidden_m8_study_id"]),
        "exact_raw_individual_overlap": identifier_overlap,
        **overlap,
    }
    firewall = protocol["independence_firewall"]
    if (
        independence["exact_raw_individual_overlap"]
        != int(firewall["required_exact_raw_individual_overlap"])
        or independence["exact_event_id_overlap"]
        != int(firewall["required_exact_event_id_overlap"])
        or independence["exact_timestamp_coordinate_overlap"]
        != int(firewall["required_exact_timestamp_coordinate_overlap"])
        or not independence["study_id_differs"]
    ):
        raise RuntimeError("M10 independence firewall failed")

    weekly = select_weekly_observations(accepted)
    tokenizer_config = json.loads(
        (
            PROJECT_ROOT / protocol["frozen_inputs"]["tokenizer_config"]["path"]
        ).read_text(encoding="utf-8")
    )
    in_domain = weekly.filter(
        pl.col("location-lat").is_between(
            float(tokenizer_config["grid_latitude_min"]),
            float(tokenizer_config["grid_latitude_max"]),
            closed="both",
        )
        & pl.col("location-long").is_between(
            float(tokenizer_config["grid_longitude_min"]),
            float(tokenizer_config["grid_longitude_max"]),
            closed="both",
        )
    )
    domain_drops = weekly.height - in_domain.height
    week_53_drops = in_domain.filter(pl.col("iso_week") == 53).height
    segmented = add_consecutive_week_segments(
        in_domain.filter(pl.col("iso_week") != 53)
    )
    contract = segment_contract(segmented)
    if contract["passed"] is not True:
        raise RuntimeError("M10 segment contract failed")
    cohort = protocol["cohort"]
    birds = eligible_birds(
        segmented,
        minimum_weekly=int(cohort["minimum_unique_weekly_observations_per_bird"]),
        minimum_segment_points=int(cohort["minimum_consecutive_points_in_one_segment"]),
    )
    if len(birds) < int(cohort["minimum_eligible_birds"]):
        audit = {
            "schema_version": 1,
            "milestone": str(protocol.get("milestone", "M10")),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "STOP_INSUFFICIENT_FROZEN_EXTERNAL_COHORT",
            "frozen_protocol": _record(protocol_path),
            "source": {
                "study_id": source["study_id"],
                "study_name": source["study_name"],
                "doi": source["repository_doi"],
                "license": source["license"],
                "repository_files": repository_records,
                "download_manifest": file_record(manifest_path),
            },
            "quality": {
                **quality,
                "duplicate_event_id_rows": duplicate_event_rows,
                "source_outlier_columns": outlier_columns,
                "empty_outlier_flag_set_vacuously_passed": not outlier_columns,
                "weekly_rows_before_domain": weekly.height,
                "tokenizer_out_of_domain_weekly_rows": domain_drops,
                "iso_week_53_rows_dropped": week_53_drops,
                "eligible_birds": len(birds),
                "required_minimum_eligible_birds": int(
                    cohort["minimum_eligible_birds"]
                ),
            },
            "independence": independence,
            "segment_contract": contract,
            "artifact": None,
            "model_scoring_started": False,
            "raw_identifiers_serialized": False,
            "decision": protocol["decision_policy"]["insufficient_cohort"],
        }
        _atomic_json(PROJECT_ROOT / cohort["audit_path"], audit)
        raise RuntimeError(
            "M10_INSUFFICIENT_COHORT: frozen minimum eligible birds not met"
        )
    included = segmented.filter(
        pl.col("individual-local-identifier").cast(pl.String).is_in(birds)
    )
    study_id = str(source["study_id"])
    included = included.with_columns(
        pl.col("individual-local-identifier")
        .map_elements(
            lambda value: pseudonymize_bird_id(value, study_id=study_id),
            return_dtype=pl.String,
        )
        .alias("individual-local-identifier")
    ).with_columns(
        pl.concat_str(
            pl.col("individual-local-identifier"),
            pl.lit("-seg"),
            pl.col("__segment-index").cast(pl.String).str.pad_start(3, "0"),
        ).alias("trajectory-segment-id"),
        pl.lit(str(source["species_code"])).alias("birdflow_species"),
    )
    included_contract = segment_contract(included)
    if included_contract["passed"] is not True:
        raise RuntimeError("M10 included-cohort segment contract failed")
    tokenizer = KronosSpatialTokenizer.from_pretrained(
        (PROJECT_ROOT / protocol["frozen_inputs"]["tokenizer_config"]["path"]).parent,
        map_location="cpu",
    )
    encoded = encode_spatial_dataframe(included, tokenizer, device="cpu")
    output = encoded.select(
        "event-id",
        "individual-local-identifier",
        "trajectory-segment-id",
        "timestamp",
        "location-long",
        "location-lat",
        "iso_year",
        "iso_week",
        "birdflow_species",
        "datetime",
        "spatial_coarse_id",
        "spatial_fine_id",
    ).sort("individual-local-identifier", "timestamp")
    output_path = PROJECT_ROOT / cohort["output_path"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output.write_parquet(output_path)
    lengths = output.group_by(
        "individual-local-identifier", "trajectory-segment-id"
    ).len()
    report = {
        "schema_version": 1,
        "milestone": str(protocol.get("milestone", "M10")),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_FROZEN_EXTERNAL_COHORT",
        "frozen_protocol": _record(protocol_path),
        "source": {
            "study_id": source["study_id"],
            "study_name": source["study_name"],
            "doi": source["repository_doi"],
            "license": source["license"],
            "repository_files": repository_records,
            "download_manifest": file_record(manifest_path),
        },
        "quality": {
            **quality,
            "duplicate_event_id_rows": duplicate_event_rows,
            "source_outlier_columns": outlier_columns,
            "empty_outlier_flag_set_vacuously_passed": not outlier_columns,
            "weekly_rows_before_domain": weekly.height,
            "tokenizer_out_of_domain_weekly_rows": domain_drops,
            "iso_week_53_rows_dropped": week_53_drops,
            "eligible_birds": len(birds),
            "output_rows": output.height,
            "output_segments": lengths.height,
            "scorable_transitions": _transitions(output),
            "minimum_rows_per_bird": int(
                output.group_by("individual-local-identifier").len()["len"].min()
            ),
            "maximum_rows_per_bird": int(
                output.group_by("individual-local-identifier").len()["len"].max()
            ),
        },
        "independence": independence,
        "segment_contract": included_contract,
        "artifact": _record(output_path),
        "raw_identifiers_serialized": False,
    }
    _atomic_json(PROJECT_ROOT / cohort["audit_path"], report)
    print(
        f"Built M10 external cohort: birds={len(birds)} rows={output.height} "
        f"transitions={report['quality']['scorable_transitions']}"
    )


if __name__ == "__main__":
    main()
