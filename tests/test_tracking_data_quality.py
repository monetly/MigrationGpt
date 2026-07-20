from __future__ import annotations

import http.client
import io
import json
import urllib.error
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from scripts.download_movebank_study import (
    DEFAULT_STUDY_ID,
    Credential,
    LicenseRequired,
    _combine_event_chunks,
    _download_entity,
    _entities,
    _event_windows,
    _is_license_response,
    _study_access_block_status,
    _study_access_record,
    build_manifest,
)
from src.evaluation.tracking_data_quality import (
    audit_tracking_events,
    normalize_tracking_events,
)


def _events(
    *,
    birds: int = 8,
    weeks: int = 12,
    start: datetime = datetime(2024, 1, 4, 12),
) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {
                "event_id": f"new-{bird}-{week}",
                "individual_local_identifier": f"new-bird-{bird}",
                "tag_local_identifier": f"new-tag-{bird}",
                "timestamp": start + timedelta(weeks=week),
                "location_long": -80.0 + bird / 10 + week / 1000,
                "location_lat": 40.0 + bird / 10 + week / 1000,
                "visible": True,
            }
            for bird in range(birds)
            for week in range(weeks)
        ]
    )


def _reference() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "event-id": ["old-event"],
            "individual-local-identifier": ["old-bird"],
            "tag-local-identifier": ["old-tag"],
            "timestamp": [datetime(2015, 1, 1)],
            "location-long": [-90.0],
            "location-lat": [45.0],
            "visible": [True],
        }
    )


def test_post_release_cohort_with_coverage_is_eligible() -> None:
    result = audit_tracking_events(_events(), _reference())
    assert result.report["eligibility"] == "ELIGIBLE_POST_RELEASE_CANDIDATE"
    assert result.report["independent_test_gate_passed"] is True
    assert result.report["paper_eligible"] is False
    assert result.report["birds"]["meeting_week_threshold"] == 8
    assert result.candidate_events.height == 8 * 12


def test_dryad_columns_normalize_and_remain_auditable() -> None:
    dryad = _events().select(
        pl.col("individual_local_identifier").alias("ID"),
        pl.col("timestamp").alias("time"),
        pl.col("location_long").alias("lon"),
        pl.col("location_lat").alias("lat"),
    )
    normalized, missing = normalize_tracking_events(dryad)
    assert missing == []
    assert normalized["individual-local-identifier"].n_unique() == 8

    result = audit_tracking_events(dryad, _reference())
    assert result.report["eligibility"] == "ELIGIBLE_POST_RELEASE_CANDIDATE"
    availability = result.report["overlap_identifier_availability"]
    assert availability["candidate_unique_non_null"] == {
        "individual-local-identifier": 8,
        "tag-local-identifier": 0,
        "event-id": 0,
    }


def test_pre_release_cohort_needs_provenance_confirmation() -> None:
    result = audit_tracking_events(
        _events(start=datetime(2022, 1, 6, 12)), _reference()
    )
    assert (
        result.report["eligibility"] == "NEEDS_PROVENANCE_CONFIRMATION_PRE_RELEASE_ONLY"
    )
    assert result.candidate_events.is_empty()


def test_any_reference_identifier_overlap_rejects_cohort() -> None:
    events = _events().with_columns(
        pl.when(pl.col("event_id") == "new-0-0")
        .then(pl.lit("old-event"))
        .otherwise(pl.col("event_id"))
        .alias("event_id")
    )
    result = audit_tracking_events(events, _reference())
    assert result.report["eligibility"] == "REJECT_REFERENCE_OVERLAP"
    assert result.report["reference_overlap"]["event_identifiers"]["count"] == 1


def test_invalid_and_duplicate_rows_remain_visible_in_evidence() -> None:
    valid = _events(birds=1, weeks=2).with_columns(pl.col("timestamp").cast(pl.String))
    duplicate = valid.row(0, named=True)
    invalid = {
        **valid.row(1, named=True),
        "event_id": "invalid",
        "timestamp": "not-a-time",
        "location_lat": 120.0,
    }
    frame = pl.concat(
        [valid, pl.DataFrame([duplicate, invalid])], how="diagonal_relaxed"
    )
    result = audit_tracking_events(frame, _reference())
    quality = result.report["quality"]
    assert quality["duplicate_event_id_extra_rows"] == 1
    assert quality["duplicate_bird_timestamp_coordinate_extra_rows"] == 1
    assert quality["invalid_timestamp_rows"] == 1
    assert quality["invalid_latitude_rows"] == 1


class _FakeResponse:
    def __init__(self, payload: bytes, headers: dict[str, str]) -> None:
        self._stream = io.BytesIO(payload)
        self.headers = headers

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)


class _InterruptedResponse(_FakeResponse):
    def __init__(self, payload: bytes, headers: dict[str, str]) -> None:
        super().__init__(payload, headers)
        self._reads = 0

    def read(self, size: int = -1) -> bytes:
        self._reads += 1
        if self._reads > 1:
            raise http.client.IncompleteRead(b"")
        return super().read(size)


def test_downloader_saves_license_and_stops(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"<html><body>License Terms: review me</body></html>"
    response = _FakeResponse(payload, {"accept-license": "true"})
    monkeypatch.setattr("urllib.request.urlopen", lambda request, timeout: response)
    destination = tmp_path / "events.csv"
    with pytest.raises(LicenseRequired) as caught:
        _download_entity(
            {"entity_type": "event", "study_id": "1"},
            destination,
            Credential(api_token="never-serialize-this-token"),
            license_md5=None,
            timeout=1,
            retries=0,
            force=False,
        )
    assert caught.value.path.read_bytes() == payload
    assert len(caught.value.md5) == 32
    assert not destination.exists()
    assert _is_license_response({}, payload)


def test_downloader_retries_incomplete_chunked_response(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"id,name\n1,test\n"
    responses = iter(
        (
            _InterruptedResponse(payload, {}),
            _FakeResponse(payload, {}),
        )
    )
    calls = 0

    def urlopen(request: object, timeout: float) -> _FakeResponse:
        nonlocal calls
        calls += 1
        return next(responses)

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    destination = tmp_path / "events.csv"
    status = _download_entity(
        {"entity_type": "event", "study_id": "1"},
        destination,
        Credential(api_token="never-serialize-this-token"),
        license_md5=None,
        timeout=1,
        retries=1,
        force=False,
    )

    assert status == "downloaded"
    assert calls == 2
    assert destination.read_bytes() == payload
    assert list(tmp_path.iterdir()) == [destination]


def test_downloader_honors_retry_after_for_rate_limit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    payload = b"id,name\n1,test\n"
    responses: list[object] = [
        urllib.error.HTTPError(
            "https://example.test",
            429,
            "rate limited",
            {"Retry-After": "7"},
            None,
        ),
        _FakeResponse(payload, {}),
    ]
    delays: list[float] = []

    def urlopen(request: object, timeout: float) -> _FakeResponse:
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        assert isinstance(response, _FakeResponse)
        return response

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    monkeypatch.setattr("time.sleep", delays.append)
    destination = tmp_path / "events.csv"

    assert (
        _download_entity(
            {"entity_type": "event", "study_id": "1"},
            destination,
            Credential(api_token="never-serialize-this-token"),
            license_md5=None,
            timeout=1,
            retries=1,
            force=False,
        )
        == "downloaded"
    )
    assert delays == [7.0]
    assert destination.read_bytes() == payload


def test_event_windows_are_contiguous_without_boundary_overlap() -> None:
    windows = _event_windows(
        datetime(2024, 1, 1).date(),
        datetime(2024, 1, 4).date(),
        chunk_days=2,
    )
    assert windows == [
        ("20240101000000000", "20240102235959999"),
        ("20240103000000000", "20240103235959999"),
    ]


def test_event_chunk_combination_rejects_duplicate_event_ids(tmp_path: Path) -> None:
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    destination = tmp_path / "events.csv"
    first.write_text("event_id,timestamp\n1,2024-01-01\n", encoding="utf-8")
    second.write_text("event_id,timestamp\n2,2024-01-02\n", encoding="utf-8")

    _combine_event_chunks([first, second], destination)
    assert destination.read_text(encoding="utf-8") == (
        "event_id,timestamp\n1,2024-01-01\n2,2024-01-02\n"
    )

    second.write_text("event_id,timestamp\n1,2024-01-02\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="Duplicate Movebank event_id"):
        _combine_event_chunks([first, second], destination)


def test_download_manifest_never_serializes_credentials(tmp_path: Path) -> None:
    (tmp_path / "study.csv").write_text("id,name\n1,test\n", encoding="utf-8")
    manifest = build_manifest(
        tmp_path,
        study_id="1",
        sensor_type_id="653",
        status="DOWNLOADED",
        license_md5=None,
        entity_statuses={"study": "downloaded"},
    )
    serialized = json.dumps(manifest)
    assert "never-serialize-this-token" not in serialized
    assert "username" not in serialized
    assert "password" not in serialized
    assert manifest["authentication_serialized"] is False


def test_movebank_post_release_event_scope_is_explicit(tmp_path: Path) -> None:
    entities = dict(
        _entities(
            "430263960",
            "653",
            event_timestamp_start="20260415000000000",
        )
    )
    assert entities["events"]["timestamp_start"] == "20260415000000000"

    manifest = build_manifest(
        tmp_path,
        study_id="430263960",
        sensor_type_id="653",
        status="DOWNLOADED",
        license_md5=None,
        entity_statuses={},
        release_cutoff="2026-04-15",
        event_timestamp_start="20260415000000000",
    )
    assert manifest["birdflow_release_cutoff"] == "2026-04-15"
    assert manifest["event_scope"] == {
        "post_release_only": True,
        "timestamp_start": "20260415000000000",
    }


def test_release_cutoff_can_be_inclusive() -> None:
    event_on_cutoff = _events(birds=6, weeks=10, start=datetime(2023, 7, 20))
    strict = audit_tracking_events(
        event_on_cutoff,
        _reference(),
        release_cutoff=datetime(2023, 7, 20).date(),
    )
    inclusive = audit_tracking_events(
        event_on_cutoff,
        _reference(),
        release_cutoff=datetime(2023, 7, 20).date(),
        release_cutoff_inclusive=True,
    )
    assert (
        strict.report["post_release"]["valid_unique_rows"]
        < (inclusive.report["post_release"]["valid_unique_rows"])
    )
    assert inclusive.report["release_cutoff_inclusive"] is True


def test_movebank_study_id_regression() -> None:
    assert DEFAULT_STUDY_ID == "351564596"


def test_study_access_preflight_rejects_metadata_only_access(
    tmp_path: Path,
) -> None:
    path = tmp_path / "study.csv"
    path.write_text(
        "i_can_see_data,there_are_data_which_i_cannot_see,"
        "i_have_download_access,license_type,number_of_individuals\n"
        "false,true,false,CUSTOM,770\n",
        encoding="utf-8",
    )
    access = _study_access_record(path)
    assert access["record_found"] is True
    assert access["i_can_see_data"] is False
    assert access["i_have_download_access"] is False
    assert access["number_of_individuals"] == "770"
    assert _study_access_block_status(access) == "BLOCKED_STUDY_ACCESS"


def test_study_access_preflight_rejects_header_only_lookup(
    tmp_path: Path,
) -> None:
    path = tmp_path / "study.csv"
    path.write_text("id,name\n", encoding="utf-8")
    access = _study_access_record(path)
    assert access == {"record_found": False}
    assert _study_access_block_status(access) == "STUDY_NOT_FOUND_OR_NOT_VISIBLE"


def test_study_access_preflight_preserves_license_review_path() -> None:
    access = {
        "record_found": True,
        "i_can_see_data": True,
        "i_have_download_access": False,
        "suspend_license_terms": False,
    }
    assert _study_access_block_status(access) is None
