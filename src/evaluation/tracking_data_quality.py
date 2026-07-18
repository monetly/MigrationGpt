"""Quality and independence gates for candidate tracking test cohorts."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import polars as pl

RELEASE_CUTOFF = date(2023, 7, 20)
MINIMUM_ELIGIBLE_BIRDS = 6
MINIMUM_WEEKS_PER_BIRD = 10

CANONICAL_COLUMNS = (
    "event-id",
    "individual-local-identifier",
    "tag-local-identifier",
    "timestamp",
    "location-long",
    "location-lat",
    "visible",
    "individual-taxon-canonical-name",
    "sensor-type-id",
    "study-id",
)
REQUIRED_OBSERVATION_COLUMNS = (
    "individual-local-identifier",
    "timestamp",
    "location-long",
    "location-lat",
)

_COLUMN_ALIASES = {
    "ID": "individual-local-identifier",
    "event_id": "event-id",
    "individual_local_identifier": "individual-local-identifier",
    "tag_local_identifier": "tag-local-identifier",
    "time": "timestamp",
    "lon": "location-long",
    "lat": "location-lat",
    "location_long": "location-long",
    "location_lat": "location-lat",
    "individual_taxon_canonical_name": "individual-taxon-canonical-name",
    "sensor_type_id": "sensor-type-id",
    "study_id": "study-id",
}


@dataclass(frozen=True)
class TrackingAuditResult:
    """Machine-readable report plus normalized and eligible event tables."""

    report: dict[str, Any]
    normalized_events: pl.DataFrame
    candidate_events: pl.DataFrame
    weekly_coverage: pl.DataFrame


def read_tracking_table(path: str) -> pl.DataFrame:
    """Read a CSV or Parquet tracking table without assuming timestamp validity."""
    if path.lower().endswith(".parquet"):
        return pl.read_parquet(path)
    return pl.read_csv(path, infer_schema_length=10000, try_parse_dates=False)


def _empty_string_to_null(column: str) -> pl.Expr:
    value = pl.col(column).cast(pl.String, strict=False).str.strip_chars()
    return pl.when(value == "").then(None).otherwise(value).alias(column)


def normalize_tracking_events(frame: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    """Normalize Movebank and Dryad columns to the project tracking schema."""
    rename: dict[str, str] = {}
    for source, target in _COLUMN_ALIASES.items():
        if source in frame.columns and target not in frame.columns:
            rename[source] = target
    working = frame.rename(rename).with_row_index("__source-row")
    missing = [
        column for column in REQUIRED_OBSERVATION_COLUMNS if column not in working
    ]
    for column in CANONICAL_COLUMNS:
        if column not in working:
            dtype = pl.Boolean if column == "visible" else pl.String
            working = working.with_columns(pl.lit(None, dtype=dtype).alias(column))

    identifier_columns = (
        "event-id",
        "individual-local-identifier",
        "tag-local-identifier",
        "individual-taxon-canonical-name",
        "sensor-type-id",
        "study-id",
    )
    working = working.with_columns(
        *[_empty_string_to_null(column) for column in identifier_columns],
        pl.col("location-long").cast(pl.Float64, strict=False).alias("location-long"),
        pl.col("location-lat").cast(pl.Float64, strict=False).alias("location-lat"),
        pl.col("timestamp")
        .cast(pl.String, strict=False)
        .str.strip_chars()
        .str.replace(r"(?:Z| UTC)$", "")
        .str.to_datetime(strict=False)
        .alias("timestamp"),
        pl.when(
            pl.col("visible")
            .cast(pl.String, strict=False)
            .str.to_lowercase()
            .is_in(["true", "1", "yes"])
        )
        .then(True)
        .when(
            pl.col("visible")
            .cast(pl.String, strict=False)
            .str.to_lowercase()
            .is_in(["false", "0", "no"])
        )
        .then(False)
        .otherwise(None)
        .alias("visible"),
    )
    return working, missing


def _count_true(frame: pl.DataFrame, expression: pl.Expr) -> int:
    return int(frame.select(expression.cast(pl.Int64).sum()).item() or 0)


def _extra_duplicate_count(frame: pl.DataFrame, columns: list[str]) -> int:
    usable = frame.drop_nulls(columns)
    if usable.is_empty():
        return 0
    groups = usable.group_by(columns).len().filter(pl.col("len") > 1)
    if groups.is_empty():
        return 0
    return int(groups.select((pl.col("len") - 1).sum()).item() or 0)


def _sample_intersection(left: set[str], right: set[str]) -> dict[str, Any]:
    values = sorted(left.intersection(right))
    return {"count": len(values), "sample": values[:10]}


def _identifier_set(frame: pl.DataFrame, column: str) -> set[str]:
    return {
        str(value) for value in frame.get_column(column).drop_nulls().unique().to_list()
    }


def _identifier_availability(frame: pl.DataFrame) -> dict[str, int]:
    return {
        column: frame.get_column(column).drop_nulls().n_unique()
        for column in (
            "individual-local-identifier",
            "tag-local-identifier",
            "event-id",
        )
    }


def _valid_expression() -> pl.Expr:
    return (
        pl.col("individual-local-identifier").is_not_null()
        & pl.col("timestamp").is_not_null()
        & pl.col("location-long").is_between(-180.0, 180.0, closed="both")
        & pl.col("location-lat").is_between(-90.0, 90.0, closed="both")
        & pl.col("visible").fill_null(True)
    )


def _deduplicate_valid_events(frame: pl.DataFrame) -> pl.DataFrame:
    valid = frame.filter(_valid_expression())
    with_id = valid.filter(pl.col("event-id").is_not_null()).unique(
        subset=["event-id"], keep="first", maintain_order=True
    )
    without_id = valid.filter(pl.col("event-id").is_null())
    combined = pl.concat([with_id, without_id], how="vertical").sort("__source-row")
    return combined.unique(
        subset=[
            "individual-local-identifier",
            "timestamp",
            "location-long",
            "location-lat",
        ],
        keep="first",
        maintain_order=True,
    )


def _time_summary(frame: pl.DataFrame) -> dict[str, Any]:
    timestamps = frame.get_column("timestamp").drop_nulls()
    if timestamps.is_empty():
        return {"minimum": None, "maximum": None, "rows_by_year": {}}
    dated = frame.drop_nulls("timestamp").with_columns(
        pl.col("timestamp").dt.year().alias("__year")
    )
    yearly = dated.group_by("__year").len().sort("__year")
    return {
        "minimum": timestamps.min().isoformat(),
        "maximum": timestamps.max().isoformat(),
        "rows_by_year": {str(year): int(count) for year, count in yearly.iter_rows()},
    }


def _spatiotemporal_overlap(
    candidate: pl.DataFrame, reference: pl.DataFrame
) -> dict[str, Any]:
    keys = ["timestamp", "location-long", "location-lat"]
    left = candidate.select(keys).drop_nulls().unique()
    right = reference.select(keys).drop_nulls().unique()
    if left.is_empty() or right.is_empty():
        return {"count": 0, "sample": []}
    overlap = left.join(right, on=keys, how="inner").sort(keys)
    sample = [
        {
            "timestamp": timestamp.isoformat(),
            "location_long": longitude,
            "location_lat": latitude,
        }
        for timestamp, longitude, latitude in overlap.head(10).iter_rows()
    ]
    return {"count": overlap.height, "sample": sample}


def audit_tracking_events(
    events: pl.DataFrame,
    reference_events: pl.DataFrame,
    *,
    release_cutoff: date = RELEASE_CUTOFF,
    release_cutoff_inclusive: bool = False,
    minimum_birds: int = MINIMUM_ELIGIBLE_BIRDS,
    minimum_weeks_per_bird: int = MINIMUM_WEEKS_PER_BIRD,
) -> TrackingAuditResult:
    """Audit a candidate cohort for validity, coverage, and reference overlap."""
    if minimum_birds < 1 or minimum_weeks_per_bird < 1:
        raise ValueError("coverage thresholds must be positive")

    normalized, missing = normalize_tracking_events(events)
    reference, reference_missing = normalize_tracking_events(reference_events)
    valid = _deduplicate_valid_events(normalized)
    valid_reference = _deduplicate_valid_events(reference)

    release_expression = pl.col("timestamp").dt.date() > pl.lit(release_cutoff)
    if release_cutoff_inclusive:
        release_expression = pl.col("timestamp").dt.date() >= pl.lit(release_cutoff)
    post_release = valid.filter(release_expression)
    weekly_coverage = (
        post_release.with_columns(
            pl.col("timestamp").dt.iso_year().alias("iso_year"),
            pl.col("timestamp").dt.week().alias("iso_week"),
        )
        .select("individual-local-identifier", "iso_year", "iso_week")
        .unique()
        .group_by("individual-local-identifier")
        .len()
        .rename({"len": "weeks"})
        .sort(["weeks", "individual-local-identifier"], descending=[True, False])
    )
    eligible_bird_table = weekly_coverage.filter(
        pl.col("weeks") >= minimum_weeks_per_bird
    ).select("individual-local-identifier")
    eligible_birds = eligible_bird_table.get_column("individual-local-identifier")
    candidate = post_release.join(
        eligible_bird_table,
        on="individual-local-identifier",
        how="semi",
    ).drop("__source-row")

    overlaps = {
        "individual_identifiers": _sample_intersection(
            _identifier_set(normalized, "individual-local-identifier"),
            _identifier_set(reference, "individual-local-identifier"),
        ),
        "tag_identifiers": _sample_intersection(
            _identifier_set(normalized, "tag-local-identifier"),
            _identifier_set(reference, "tag-local-identifier"),
        ),
        "event_identifiers": _sample_intersection(
            _identifier_set(normalized, "event-id"),
            _identifier_set(reference, "event-id"),
        ),
        "exact_timestamp_coordinates": _spatiotemporal_overlap(valid, valid_reference),
    }
    overlap_count = sum(value["count"] for value in overlaps.values())

    if missing:
        eligibility = "MISSING_REQUIRED_COLUMNS"
    elif normalized.is_empty():
        eligibility = "NO_EVENTS"
    elif valid.is_empty():
        eligibility = "NO_VALID_EVENTS"
    elif overlap_count:
        eligibility = "REJECT_REFERENCE_OVERLAP"
    elif post_release.is_empty():
        eligibility = "NEEDS_PROVENANCE_CONFIRMATION_PRE_RELEASE_ONLY"
    elif len(eligible_birds) < minimum_birds:
        eligibility = "INSUFFICIENT_POST_RELEASE_COVERAGE"
    else:
        eligibility = "ELIGIBLE_POST_RELEASE_CANDIDATE"

    quality = {
        "input_rows": normalized.height,
        "valid_rows_before_deduplication": _count_true(normalized, _valid_expression()),
        "valid_unique_rows": valid.height,
        "missing_bird_identifier_rows": _count_true(
            normalized, pl.col("individual-local-identifier").is_null()
        ),
        "invalid_timestamp_rows": _count_true(
            normalized, pl.col("timestamp").is_null()
        ),
        "invalid_longitude_rows": _count_true(
            normalized,
            pl.col("location-long").is_null()
            | ~pl.col("location-long").is_between(-180.0, 180.0, closed="both"),
        ),
        "invalid_latitude_rows": _count_true(
            normalized,
            pl.col("location-lat").is_null()
            | ~pl.col("location-lat").is_between(-90.0, 90.0, closed="both"),
        ),
        "not_visible_rows": _count_true(
            normalized, pl.col("visible").eq(False).fill_null(False)
        ),
        "duplicate_event_id_extra_rows": _extra_duplicate_count(
            normalized, ["event-id"]
        ),
        "duplicate_bird_timestamp_coordinate_extra_rows": (
            _extra_duplicate_count(
                normalized,
                [
                    "individual-local-identifier",
                    "timestamp",
                    "location-long",
                    "location-lat",
                ],
            )
        ),
    }
    report: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now().astimezone().isoformat(),
        "eligibility": eligibility,
        "independent_test_gate_passed": (
            eligibility == "ELIGIBLE_POST_RELEASE_CANDIDATE"
        ),
        "paper_eligible": False,
        "paper_eligibility_note": (
            "Passing this audit establishes only the independent-test gate; "
            "the predictor must also use a BirdFlow prior selected without "
            "American Woodcock tracking data."
        ),
        "release_cutoff": release_cutoff.isoformat(),
        "release_cutoff_inclusive": release_cutoff_inclusive,
        "thresholds": {
            "minimum_post_release_birds": minimum_birds,
            "minimum_unique_iso_weeks_per_bird": minimum_weeks_per_bird,
        },
        "missing_required_columns": missing,
        "reference_missing_required_columns": reference_missing,
        "quality": quality,
        "time": _time_summary(valid),
        "birds": {
            "valid_unique": valid["individual-local-identifier"].n_unique(),
            "post_release_unique": post_release[
                "individual-local-identifier"
            ].n_unique(),
            "meeting_week_threshold": len(eligible_birds),
            "eligible_identifiers": sorted(eligible_birds.to_list()),
        },
        "post_release": {
            "valid_unique_rows": post_release.height,
            "candidate_rows": candidate.height,
        },
        "reference_overlap": overlaps,
        "overlap_identifier_availability": {
            "candidate_unique_non_null": _identifier_availability(normalized),
            "reference_unique_non_null": _identifier_availability(reference),
        },
        "weekly_coverage": weekly_coverage.to_dicts(),
    }
    return TrackingAuditResult(
        report=report,
        normalized_events=normalized.drop("__source-row"),
        candidate_events=candidate,
        weekly_coverage=weekly_coverage,
    )
