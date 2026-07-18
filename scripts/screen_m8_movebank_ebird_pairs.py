#!/usr/bin/env python3
"""Screen exact-species Movebank and eBird Status & Trends data pairs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MOVEBANK_ENDPOINT = "https://www.movebank.org/movebank/service/direct-read"
EBIRD_LIST_ENDPOINT = "https://st-download.ebird.org/v1/list-obj"
EVENT_ATTRIBUTES = (
    "event_id",
    "individual_local_identifier",
    "tag_local_identifier",
    "timestamp",
    "location_long",
    "location_lat",
    "visible",
    "individual_taxon_canonical_name",
    "sensor_type_id",
    "study_id",
)


class LicenseReviewRequired(RuntimeError):
    """Movebank returned human-readable license terms instead of CSV."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_delimited(path: Path, *, delimiter: str) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter=delimiter))


def _write_csv(
    path: Path,
    rows: Sequence[Mapping[str, Any]],
    *,
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _integer(value: str | int | None) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _float(value: str | float | None) -> float | None:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _names(value: str | None) -> set[str]:
    return {part.strip() for part in (value or "").split(",") if part.strip()}


def _is_true(value: str | None) -> bool:
    return (value or "").strip().lower() == "true"


def _request_bytes(
    url: str,
    *,
    timeout: float,
    retries: int,
) -> tuple[bytes, Mapping[str, str]]:
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "MigrationGPT-M8-screening/1.0"},
    )
    error: Exception | None = None
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read(), response.headers
        except urllib.error.HTTPError as caught:
            error = caught
            if caught.code < 500 or attempt == retries:
                break
        except (OSError, urllib.error.URLError) as caught:
            error = caught
            if attempt == retries:
                break
        time.sleep(min(2**attempt, 8))
    raise RuntimeError(f"Request failed after {retries + 1} attempts") from error


def _movebank_csv(
    parameters: Mapping[str, str],
    *,
    api_token: str,
    timeout: float,
    retries: int,
) -> list[dict[str, str]]:
    query = dict(parameters)
    query["api-token"] = api_token
    url = f"{MOVEBANK_ENDPOINT}?{urllib.parse.urlencode(query)}"
    body, headers = _request_bytes(url, timeout=timeout, retries=retries)
    prefix = body[:16384].decode("utf-8", errors="ignore").lower()
    if (
        str(headers.get("accept-license", "")).lower() == "true"
        or prefix.lstrip().startswith("<")
        or ("license terms:" in prefix and "<html" in prefix)
    ):
        raise LicenseReviewRequired(
            f"Movebank license review is required for {parameters}"
        )
    text = body.decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def _ebird_objects(
    species_code: str,
    *,
    version_year: int,
    access_key: str,
    timeout: float,
    retries: int,
) -> list[str]:
    query = urllib.parse.urlencode({"key": access_key})
    url = f"{EBIRD_LIST_ENDPOINT}/{version_year}/{species_code}?{query}"
    body, _ = _request_bytes(url, timeout=timeout, retries=retries)
    payload = json.loads(body)
    if not isinstance(payload, list) or not all(
        isinstance(item, str) for item in payload
    ):
        raise RuntimeError(f"Unexpected eBird object list for {species_code}")
    return payload


def _migration_quality(row: Mapping[str, str]) -> int | None:
    columns = (
        "breeding_quality",
        "nonbreeding_quality",
        "postbreeding_migration_quality",
        "prebreeding_migration_quality",
    )
    values = [_integer(row.get(column)) for column in columns if row.get(column)]
    return min(values) if values else None


def _within_region(study: Mapping[str, str], region: Mapping[str, Any]) -> bool:
    latitude = _float(study.get("main_location_lat"))
    longitude = _float(study.get("main_location_long"))
    if latitude is None or longitude is None:
        return False
    return (
        float(region["minimum_latitude"])
        <= latitude
        <= float(region["maximum_latitude"])
        and float(region["minimum_longitude"])
        <= longitude
        <= float(region["maximum_longitude"])
    )


def build_study_pairs(
    studies: Sequence[Mapping[str, str]],
    ebird_runs: Sequence[Mapping[str, str]],
    official_species: set[str],
    config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Return exact scientific-name pairs that pass metadata-level gates."""
    ebird_by_name = {row["scientific_name"]: row for row in ebird_runs}
    accepted_sensors = set(config["accepted_location_sensors"].values())
    thresholds = config["thresholds"]
    pairs: list[dict[str, Any]] = []
    for study in studies:
        if not (
            _is_true(study.get("i_can_see_data"))
            and _is_true(study.get("i_have_download_access"))
            and _within_region(study, config["region"])
        ):
            continue
        study_individuals = _integer(study.get("number_of_individuals"))
        study_locations = _integer(study.get("number_of_deployed_locations"))
        if (
            study_individuals < thresholds["minimum_study_individuals"]
            or study_locations < thresholds["minimum_study_locations"]
        ):
            continue
        sensors = _names(study.get("sensor_type_ids")) & accepted_sensors
        if not sensors:
            continue
        for scientific_name in sorted(
            _names(study.get("taxon_ids")) & ebird_by_name.keys()
        ):
            ebird = ebird_by_name[scientific_name]
            quality = _migration_quality(ebird)
            if (
                _is_true(ebird.get("is_resident"))
                or quality is None
                or quality < thresholds["minimum_ebird_migration_quality"]
            ):
                continue
            last_date = (study.get("timestamp_last_deployed_location") or "")[:10]
            post_release = (
                last_date >= config["birdflow_collection_release_cutoff"]
            )
            score = (
                40.0 * post_release
                + 20.0 * (scientific_name in official_species)
                + 10.0 * (quality == 3)
                + 8.0 * (study.get("license_type") in {"CC_0", "CC_BY"})
                + min(15.0, math.log10(max(study_locations, 1)) * 2.0)
                + min(10.0, math.log10(max(study_individuals, 1)) * 3.0)
            )
            pairs.append(
                {
                    "score": round(score, 3),
                    "study_id": study.get("id"),
                    "study_name": study.get("name"),
                    "species_code": ebird.get("species_code"),
                    "scientific_name": scientific_name,
                    "common_name": ebird.get("common_name"),
                    "official_birdflow_2026_species": (
                        scientific_name in official_species
                    ),
                    "ebird_minimum_season_quality": quality,
                    "location_sensors": "|".join(sorted(sensors)),
                    "study_individuals": study_individuals,
                    "study_locations": study_locations,
                    "first_location_timestamp": study.get(
                        "timestamp_first_deployed_location"
                    ),
                    "last_location_timestamp": study.get(
                        "timestamp_last_deployed_location"
                    ),
                    "has_post_release_locations": post_release,
                    "license_type": study.get("license_type"),
                }
            )
    return sorted(pairs, key=lambda row: float(row["score"]), reverse=True)


def _parse_timestamp(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError:
        return None


def audit_post_release_events(
    events: Sequence[Mapping[str, str]],
    *,
    scientific_name: str,
    cutoff: str,
    minimum_weeks: int,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Profile valid event rows and per-bird ISO-week coverage."""
    cutoff_timestamp = datetime.fromisoformat(cutoff)
    invalid_timestamp_rows = 0
    invalid_coordinate_rows = 0
    invisible_rows = 0
    before_cutoff_rows = 0
    duplicate_event_id_rows = 0
    seen_event_ids: set[str] = set()
    valid_by_bird: dict[str, list[datetime]] = defaultdict(list)
    valid_event_rows = 0

    for row in events:
        if row.get("individual_taxon_canonical_name") != scientific_name:
            continue
        timestamp = _parse_timestamp(row.get("timestamp"))
        if timestamp is None:
            invalid_timestamp_rows += 1
            continue
        comparable_timestamp = timestamp.replace(tzinfo=None)
        if comparable_timestamp < cutoff_timestamp:
            before_cutoff_rows += 1
            continue
        longitude = _float(row.get("location_long"))
        latitude = _float(row.get("location_lat"))
        if (
            longitude is None
            or latitude is None
            or not (-180.0 <= longitude <= 180.0)
            or not (-90.0 <= latitude <= 90.0)
        ):
            invalid_coordinate_rows += 1
            continue
        if (row.get("visible") or "true").lower() == "false":
            invisible_rows += 1
            continue
        event_id = row.get("event_id") or ""
        if event_id and event_id in seen_event_ids:
            duplicate_event_id_rows += 1
            continue
        if event_id:
            seen_event_ids.add(event_id)
        bird = row.get("individual_local_identifier") or ""
        if not bird:
            continue
        valid_by_bird[bird].append(comparable_timestamp)
        valid_event_rows += 1

    coverage: list[dict[str, Any]] = []
    for bird_index, bird in enumerate(sorted(valid_by_bird), start=1):
        timestamps = valid_by_bird[bird]
        weeks = {
            (value.isocalendar().year, value.isocalendar().week)
            for value in timestamps
        }
        coverage.append(
            {
                "bird_index": f"bird_{bird_index:03d}",
                "valid_events": len(timestamps),
                "iso_weeks": len(weeks),
                "first_timestamp": min(timestamps).isoformat(sep=" "),
                "last_timestamp": max(timestamps).isoformat(sep=" "),
                "meets_week_threshold": len(weeks) >= minimum_weeks,
            }
        )

    return (
        {
            "target_taxon_rows": sum(
                row.get("individual_taxon_canonical_name") == scientific_name
                for row in events
            ),
            "valid_event_rows": valid_event_rows,
            "birds_with_valid_events": len(coverage),
            "birds_meeting_week_threshold": sum(
                bool(row["meets_week_threshold"]) for row in coverage
            ),
            "invalid_timestamp_rows": invalid_timestamp_rows,
            "invalid_coordinate_rows": invalid_coordinate_rows,
            "invisible_rows": invisible_rows,
            "before_cutoff_rows": before_cutoff_rows,
            "duplicate_event_id_rows": duplicate_event_id_rows,
        },
        coverage,
    )


def _individual_summary(
    individuals: Sequence[Mapping[str, str]],
    *,
    scientific_name: str,
    cutoff: str,
) -> dict[str, Any]:
    matching = [
        row
        for row in individuals
        if row.get("taxon_canonical_name") == scientific_name
    ]
    with_events = [row for row in matching if _integer(row.get("number_of_events"))]
    active = [
        row
        for row in with_events
        if (row.get("timestamp_end") or "")[:10] >= cutoff
    ]
    return {
        "species_individuals": len(matching),
        "species_individuals_with_events": len(with_events),
        "reported_lifetime_events": sum(
            _integer(row.get("number_of_events")) for row in with_events
        ),
        "individuals_active_on_or_after_cutoff": len(active),
        "species_first_timestamp": min(
            (row.get("timestamp_start") or "" for row in with_events),
            default="",
        ),
        "species_last_timestamp": max(
            (row.get("timestamp_end") or "" for row in with_events),
            default="",
        ),
    }


def _required_ebird_objects(version_year: int, species_code: str) -> list[str]:
    root = f"{version_year}/{species_code}"
    return [
        f"{root}/config.json",
        f"{root}/weekly/{species_code}_abundance_median_27km_{version_year}.tif",
        f"{root}/weekly/{species_code}_abundance_lower_27km_{version_year}.tif",
        f"{root}/weekly/{species_code}_abundance_upper_27km_{version_year}.tif",
    ]


def _source_record(path: Path) -> dict[str, Any]:
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-path",
        default="configs/m8_movebank_ebird_screening.json",
    )
    parser.add_argument(
        "--ebird-runs-path",
        default="data/external/m8_screening/metadata/ebirdst_2023_runs.tsv",
    )
    parser.add_argument(
        "--birdflow-species-path",
        default="data/external/m8_screening/metadata/birdflow_2026_species.tsv",
    )
    parser.add_argument(
        "--birdflow-validation-path",
        default=(
            "data/external/m8_screening/metadata/"
            "validation_final_summary_filtered.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        default="data/external/m8_screening/results",
    )
    parser.add_argument(
        "--report-path",
        default="docs/research/M8_MOVEBANK_EBIRD_SCREENING.json",
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    movebank_token = os.environ.get("MOVEBANK_API_TOKEN")
    ebird_key = os.environ.get("EBIRDST_KEY") or os.environ.get("EBIRD_API_KEY")
    if not movebank_token:
        raise RuntimeError("MOVEBANK_API_TOKEN is required")
    if not ebird_key:
        raise RuntimeError("EBIRDST_KEY or EBIRD_API_KEY is required")

    config_path = Path(args.config_path)
    ebird_runs_path = Path(args.ebird_runs_path)
    birdflow_species_path = Path(args.birdflow_species_path)
    birdflow_validation_path = Path(args.birdflow_validation_path)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    ebird_runs = _read_delimited(ebird_runs_path, delimiter="\t")
    birdflow_species = _read_delimited(birdflow_species_path, delimiter="\t")
    birdflow_validation = _read_delimited(
        birdflow_validation_path,
        delimiter=",",
    )
    official_species = {row["scientific_name"] for row in birdflow_species}
    loo_by_species = {
        row["sp"]: row
        for row in birdflow_validation
        if row.get("method") == "LOO_ST098_and_LL"
    }

    studies = _movebank_csv(
        {"entity_type": "study"},
        api_token=movebank_token,
        timeout=args.timeout,
        retries=args.retries,
    )
    pairs = build_study_pairs(
        studies,
        ebird_runs,
        official_species,
        config,
    )
    pair_fields = (
        "score",
        "study_id",
        "study_name",
        "species_code",
        "scientific_name",
        "common_name",
        "official_birdflow_2026_species",
        "ebird_minimum_season_quality",
        "location_sensors",
        "study_individuals",
        "study_locations",
        "first_location_timestamp",
        "last_location_timestamp",
        "has_post_release_locations",
        "license_type",
    )
    pair_path = output_dir / "movebank_ebird_pairs.csv"
    _write_csv(pair_path, pairs, fieldnames=pair_fields)

    study_by_id = {row.get("id"): row for row in studies}
    accepted_sensors: dict[str, str] = config["accepted_location_sensors"]
    cutoff = config["birdflow_collection_release_cutoff"]
    timestamp_start = cutoff.replace("-", "") + "000000000"
    minimum_weeks = config["thresholds"][
        "minimum_post_release_iso_weeks_per_bird"
    ]
    minimum_birds = config["thresholds"][
        "minimum_post_release_eligible_birds"
    ]
    detail_rows: list[dict[str, Any]] = []
    coverage_rows: list[dict[str, Any]] = []
    ebird_cache: dict[str, list[str]] = {}

    for candidate in config["candidates"]:
        study_id = str(candidate["study_id"])
        scientific_name = candidate["scientific_name"]
        species_code = candidate["species_code"]
        study = study_by_id.get(study_id)
        detail: dict[str, Any] = {
            **candidate,
            "study_name": study.get("name") if study else None,
            "license_type": study.get("license_type") if study else None,
            "official_birdflow_2026_species": (
                scientific_name in official_species
            ),
            "screening_status": "STUDY_NOT_FOUND",
        }
        if study is None:
            detail_rows.append(detail)
            continue

        required_objects = _required_ebird_objects(
            config["ebirdst_version_year"], species_code
        )
        if species_code not in ebird_cache:
            ebird_cache[species_code] = _ebird_objects(
                species_code,
                version_year=config["ebirdst_version_year"],
                access_key=ebird_key,
                timeout=args.timeout,
                retries=args.retries,
            )
        objects = set(ebird_cache[species_code])
        missing_objects = [item for item in required_objects if item not in objects]
        loo_row = loo_by_species.get(species_code)
        detail.update(
            {
                "ebird_object_count": len(objects),
                "ebird_required_objects_present": not missing_objects,
                "ebird_missing_objects": "|".join(missing_objects),
                "location_sensors": study.get("sensor_type_ids"),
                "study_locations": _integer(
                    study.get("number_of_deployed_locations")
                ),
                "birdflow_loo_row_present": loo_row is not None,
                "birdflow_loo_model": (
                    loo_row.get("model") if loo_row is not None else None
                ),
                "birdflow_loo_model_param": (
                    loo_row.get("model_param") if loo_row is not None else None
                ),
                "birdflow_training_n_intervals": (
                    _integer(loo_row.get("training_n_intervals"))
                    if loo_row is not None
                    else None
                ),
                "birdflow_train_n_tracking": (
                    _integer(loo_row.get("train_n_tracking"))
                    if loo_row is not None
                    else None
                ),
                "birdflow_test_n_tracking": (
                    _integer(loo_row.get("test_n_tracking"))
                    if loo_row is not None
                    else None
                ),
                "birdflow_train_n_banding": (
                    _integer(loo_row.get("train_n_banding"))
                    if loo_row is not None
                    else None
                ),
                "birdflow_test_n_banding": (
                    _integer(loo_row.get("test_n_banding"))
                    if loo_row is not None
                    else None
                ),
            }
        )

        try:
            individuals = _movebank_csv(
                {"entity_type": "individual", "study_id": study_id},
                api_token=movebank_token,
                timeout=args.timeout,
                retries=args.retries,
            )
        except LicenseReviewRequired:
            detail["screening_status"] = "BLOCKED_LICENSE_REVIEW"
            detail_rows.append(detail)
            continue
        detail.update(
            _individual_summary(
                individuals,
                scientific_name=scientific_name,
                cutoff=cutoff,
            )
        )

        sensor_names = _names(study.get("sensor_type_ids"))
        sensor_ids = [
            sensor_id
            for sensor_id, sensor_name in accepted_sensors.items()
            if sensor_name in sensor_names
        ]
        events: list[dict[str, str]] = []
        license_blocked = False
        for sensor_id in sensor_ids:
            try:
                events.extend(
                    _movebank_csv(
                        {
                            "entity_type": "event",
                            "study_id": study_id,
                            "sensor_type_id": sensor_id,
                            "timestamp_start": timestamp_start,
                            "attributes": ",".join(EVENT_ATTRIBUTES),
                        },
                        api_token=movebank_token,
                        timeout=args.timeout,
                        retries=args.retries,
                    )
                )
            except LicenseReviewRequired:
                license_blocked = True
                break
        if license_blocked:
            detail["screening_status"] = "BLOCKED_LICENSE_REVIEW"
            detail_rows.append(detail)
            continue

        audit, coverage = audit_post_release_events(
            events,
            scientific_name=scientific_name,
            cutoff=cutoff,
            minimum_weeks=minimum_weeks,
        )
        detail.update(audit)
        if not detail["birdflow_loo_row_present"]:
            detail["screening_status"] = "BLOCKED_BIRDFLOW_LOO_ROW_MISSING"
        elif not detail["ebird_required_objects_present"]:
            detail["screening_status"] = "BLOCKED_EBIRD_OBJECTS_MISSING"
        elif audit["birds_meeting_week_threshold"] >= minimum_birds:
            detail["screening_status"] = "PASS_POST_RELEASE_PAIR"
        elif "training" in str(candidate["role"]):
            detail["screening_status"] = "READY_HISTORICAL_TRAINING_SOURCE"
        else:
            detail["screening_status"] = (
                "PILOT_INSUFFICIENT_POST_RELEASE_COVERAGE"
            )
        detail_rows.append(detail)
        coverage_rows.extend(
            {"study_id": study_id, "species_code": species_code, **row}
            for row in coverage
        )

    detail_fields = (
        "study_id",
        "study_name",
        "species_code",
        "scientific_name",
        "common_name",
        "role",
        "screening_status",
        "official_birdflow_2026_species",
        "license_type",
        "location_sensors",
        "study_locations",
        "species_individuals",
        "species_individuals_with_events",
        "reported_lifetime_events",
        "individuals_active_on_or_after_cutoff",
        "species_first_timestamp",
        "species_last_timestamp",
        "target_taxon_rows",
        "valid_event_rows",
        "birds_with_valid_events",
        "birds_meeting_week_threshold",
        "invalid_timestamp_rows",
        "invalid_coordinate_rows",
        "invisible_rows",
        "before_cutoff_rows",
        "duplicate_event_id_rows",
        "ebird_object_count",
        "ebird_required_objects_present",
        "ebird_missing_objects",
        "birdflow_loo_row_present",
        "birdflow_loo_model",
        "birdflow_loo_model_param",
        "birdflow_training_n_intervals",
        "birdflow_train_n_tracking",
        "birdflow_test_n_tracking",
        "birdflow_train_n_banding",
        "birdflow_test_n_banding",
    )
    details_path = output_dir / "candidate_details.csv"
    coverage_path = output_dir / "candidate_bird_coverage.csv"
    _write_csv(details_path, detail_rows, fieldnames=detail_fields)
    _write_csv(
        coverage_path,
        coverage_rows,
        fieldnames=(
            "study_id",
            "species_code",
            "bird_index",
            "valid_events",
            "iso_weeks",
            "first_timestamp",
            "last_timestamp",
            "meets_week_threshold",
        ),
    )

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "SCREENED",
        "movebank_endpoint": MOVEBANK_ENDPOINT,
        "ebird_list_endpoint": EBIRD_LIST_ENDPOINT,
        "authentication_serialized": False,
        "config": config,
        "source_inputs": {
            "config": _source_record(config_path),
            "ebird_runs": _source_record(ebird_runs_path),
            "birdflow_species": _source_record(birdflow_species_path),
            "birdflow_validation": _source_record(birdflow_validation_path),
        },
        "counts": {
            "movebank_study_records": len(studies),
            "ebird_status_species": len(ebird_runs),
            "birdflow_collection_species": len(official_species),
            "birdflow_validation_species": len(loo_by_species),
            "metadata_pairs_passing_gates": len(pairs),
            "configured_candidate_studies": len(detail_rows),
            "post_release_pair_passes": sum(
                row.get("screening_status") == "PASS_POST_RELEASE_PAIR"
                for row in detail_rows
            ),
        },
        "candidate_results": detail_rows,
        "outputs": {
            "pairs": _source_record(pair_path),
            "candidate_details": _source_record(details_path),
            "candidate_bird_coverage": _source_record(coverage_path),
        },
        "assumptions": [
            "Movebank timestamps are interpreted as UTC.",
            "Only exact scientific-name joins are accepted.",
            "GPS, GNSS, and Argos are accepted location sensors.",
            "No Movebank license is accepted automatically.",
            (
                "LOO_ST098_and_LL parameters are selected after excluding the "
                "focal species; archived focal rows are evaluation evidence."
            ),
            "Post-release events start on the frozen BirdFlow collection release date.",
            (
                "Study-level counts are not treated as species-level counts "
                "in mixed studies."
            ),
        ],
    }
    manifest_path = output_dir / "screening_manifest.json"
    serialized_manifest = json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    manifest_path.write_text(serialized_manifest, encoding="utf-8")
    report_path = Path(args.report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(serialized_manifest, encoding="utf-8")
    print(json.dumps(manifest["counts"], ensure_ascii=False, indent=2))
    for row in detail_rows:
        print(
            f"{row['study_id']} {row['species_code']}: "
            f"{row['screening_status']}"
        )


if __name__ == "__main__":
    main()
