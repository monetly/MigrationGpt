#!/usr/bin/env python3
"""Download a Movebank study with an explicit human license-review stop."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import http.client
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from datetime import time as datetime_time
from pathlib import Path
from typing import Any

API_ENDPOINT = "https://www.movebank.org/movebank/service/direct-read"
DEFAULT_STUDY_ID = "351564596"
DEFAULT_SENSOR_TYPE_ID = "653"
DEFAULT_OUTPUT_DIR = "data/external/movebank/ewmrc_american_woodcock"
RELEASE_CUTOFF = "2023-07-20"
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


@dataclass(frozen=True)
class Credential:
    """In-memory authentication material; never serialized."""

    api_token: str | None = None
    username: str | None = None
    password: str | None = None


@dataclass(frozen=True)
class LicenseRequired(Exception):
    """Raised after license text is saved for explicit human review."""

    path: Path
    md5: str


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _md5(path: Path) -> str:
    digest = hashlib.md5(usedforsecurity=False)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _credential_from_environment() -> Credential:
    token = os.environ.get("MOVEBANK_API_TOKEN")
    username = os.environ.get("MOVEBANK_USERNAME")
    password = os.environ.get("MOVEBANK_PASSWORD")
    if token:
        return Credential(api_token=token)
    if username and password:
        return Credential(username=username, password=password)
    raise RuntimeError(
        "Movebank credentials are missing. Set MOVEBANK_API_TOKEN, or both "
        "MOVEBANK_USERNAME and MOVEBANK_PASSWORD."
    )


def _request(
    parameters: Mapping[str, str],
    credential: Credential,
    *,
    license_md5: str | None,
) -> urllib.request.Request:
    query = dict(parameters)
    if license_md5:
        query["license-md5"] = license_md5
    headers = {"User-Agent": "MigrationGPT-research/1.0"}
    if credential.api_token:
        query["api-token"] = credential.api_token
    elif credential.username is not None and credential.password is not None:
        raw = f"{credential.username}:{credential.password}".encode()
        headers["Authorization"] = "Basic " + base64.b64encode(raw).decode()
    url = f"{API_ENDPOINT}?{urllib.parse.urlencode(query)}"
    return urllib.request.Request(url, headers=headers)


def _is_license_response(headers: Mapping[str, str], prefix: bytes) -> bool:
    accept_license = str(headers.get("accept-license", "")).lower() == "true"
    text = prefix.decode("utf-8", errors="ignore").lower()
    return accept_license or ("license terms:" in text and "<html" in text)


def _valid_csv(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    try:
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            header = next(csv.reader(handle), [])
    except (OSError, UnicodeDecodeError, csv.Error):
        return False
    return len(header) > 0 and not header[0].lstrip().startswith("<")


def _movebank_boolean(value: str | None) -> bool | None:
    if value is None:
        return None
    normalized = value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    return None


def _study_access_record(path: Path) -> dict[str, Any]:
    """Return non-sensitive access facts from a downloaded study record."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        row = next(csv.DictReader(handle), None)
    if row is None:
        return {"record_found": False}
    return {
        "record_found": True,
        "i_can_see_data": _movebank_boolean(row.get("i_can_see_data")),
        "there_are_data_which_i_cannot_see": _movebank_boolean(
            row.get("there_are_data_which_i_cannot_see")
        ),
        "i_have_download_access": _movebank_boolean(row.get("i_have_download_access")),
        "study_permission": row.get("study_permission") or None,
        "license_type": row.get("license_type") or None,
        "suspend_license_terms": _movebank_boolean(row.get("suspend_license_terms")),
        "number_of_individuals": row.get("number_of_individuals") or None,
        "number_of_deployments": row.get("number_of_deployments") or None,
        "number_of_deployed_locations": (
            row.get("number_of_deployed_locations") or None
        ),
        "timestamp_last_deployed_location": (
            row.get("timestamp_last_deployed_location") or None
        ),
    }


def _study_access_block_status(access: Mapping[str, Any]) -> str | None:
    if not access.get("record_found"):
        return "STUDY_NOT_FOUND_OR_NOT_VISIBLE"
    if access.get("i_can_see_data") is False:
        return "BLOCKED_STUDY_ACCESS"
    return None


def _download_entity(
    parameters: Mapping[str, str],
    destination: Path,
    credential: Credential,
    *,
    license_md5: str | None,
    timeout: float,
    retries: int,
    force: bool,
) -> str:
    if not force and _valid_csv(destination):
        return "skipped"
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = _request(parameters, credential, license_md5=license_md5)
    error: Exception | None = None
    for attempt in range(retries + 1):
        temporary_path: Path | None = None
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                with tempfile.NamedTemporaryFile(
                    dir=destination.parent, delete=False
                ) as temporary:
                    temporary_path = Path(temporary.name)
                    prefix = response.read(16384)
                    temporary.write(prefix)
                    while block := response.read(1024 * 1024):
                        temporary.write(block)
                if _is_license_response(response.headers, prefix):
                    terms_path = destination.parent / "license_terms.html"
                    temporary_path.replace(terms_path)
                    raise LicenseRequired(terms_path, _md5(terms_path))
            if not _valid_csv(temporary_path):
                raise RuntimeError(
                    f"Movebank returned a non-CSV response for "
                    f"{parameters['entity_type']}"
                )
            temporary_path.replace(destination)
            return "downloaded"
        except LicenseRequired:
            raise
        except urllib.error.HTTPError as caught:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            if caught.code in (401, 403):
                raise RuntimeError(
                    "Movebank rejected authentication or study access. Confirm "
                    "the credential and that the account can download this study."
                ) from caught
            error = caught
            if caught.code == 429 and attempt < retries:
                retry_after = caught.headers.get("Retry-After")
                try:
                    delay = float(retry_after) if retry_after is not None else 0.0
                except ValueError:
                    delay = 0.0
                time.sleep(max(1.0, min(delay or 2**attempt, 60.0)))
                continue
            if caught.code < 500 or attempt == retries:
                break
        except (
            OSError,
            RuntimeError,
            http.client.IncompleteRead,
            urllib.error.URLError,
        ) as caught:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            error = caught
            if attempt == retries:
                break
        time.sleep(min(2**attempt, 8))
    entity_type = parameters["entity_type"]
    raise RuntimeError(
        f"Movebank {entity_type} download failed after {retries + 1} attempts"
    ) from error


def _movebank_timestamp(value: datetime) -> str:
    """Format a UTC-naive datetime for Movebank millisecond query parameters."""
    return value.strftime("%Y%m%d%H%M%S") + f"{value.microsecond // 1000:03d}"


def _event_windows(
    start: date, end_exclusive: date, *, chunk_days: int
) -> list[tuple[str, str]]:
    """Return non-overlapping inclusive Movebank timestamp windows."""
    if chunk_days <= 0:
        raise ValueError("event chunk days must be positive")
    if end_exclusive <= start:
        raise ValueError("event end must be after event start")
    cursor = datetime.combine(start, datetime_time.min)
    stop = datetime.combine(end_exclusive, datetime_time.min)
    windows: list[tuple[str, str]] = []
    while cursor < stop:
        next_cursor = min(cursor + timedelta(days=chunk_days), stop)
        inclusive_end = next_cursor - timedelta(milliseconds=1)
        windows.append(
            (_movebank_timestamp(cursor), _movebank_timestamp(inclusive_end))
        )
        cursor = next_cursor
    return windows


def _combine_event_chunks(chunk_paths: list[Path], destination: Path) -> None:
    """Combine chronological chunks while rejecting header or event-ID overlap."""
    if not chunk_paths:
        raise ValueError("No event chunks were supplied")
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            writer = csv.writer(temporary, lineterminator="\n")
            expected_header: list[str] | None = None
            event_id_index: int | None = None
            seen_event_ids: set[str] = set()
            for chunk_path in chunk_paths:
                with chunk_path.open(
                    "r", encoding="utf-8-sig", newline=""
                ) as handle:
                    reader = csv.reader(handle)
                    header = next(reader, [])
                    if expected_header is None:
                        expected_header = header
                        if "event_id" not in header:
                            raise RuntimeError(
                                f"Movebank chunk {chunk_path} lacks event_id"
                            )
                        event_id_index = header.index("event_id")
                        writer.writerow(header)
                    elif header != expected_header:
                        raise RuntimeError(
                            f"Movebank chunk header differs: {chunk_path}"
                        )
                    assert event_id_index is not None
                    for row in reader:
                        if len(row) != len(header):
                            raise RuntimeError(
                                f"Malformed Movebank event row in {chunk_path}"
                            )
                        event_id = row[event_id_index]
                        if event_id in seen_event_ids:
                            raise RuntimeError(
                                f"Duplicate Movebank event_id across chunks: "
                                f"{event_id}"
                            )
                        seen_event_ids.add(event_id)
                        writer.writerow(row)
        if temporary_path is None or not _valid_csv(temporary_path):
            raise RuntimeError("Combined Movebank event CSV is invalid")
        temporary_path.replace(destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _download_event_chunks(
    parameters: Mapping[str, str],
    destination: Path,
    credential: Credential,
    *,
    windows: list[tuple[str, str]],
    license_md5: str | None,
    timeout: float,
    retries: int,
    chunk_delay: float,
    force: bool,
) -> tuple[str, list[Path]]:
    """Download resumable event windows and combine them into one CSV."""
    if not force and _valid_csv(destination):
        return "skipped", []
    chunk_dir = destination.parent / "event_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    chunk_paths: list[Path] = []
    for index, (timestamp_start, timestamp_end) in enumerate(windows):
        chunk_path = chunk_dir / f"events_{index:04d}.csv"
        chunk_parameters = {
            **parameters,
            "timestamp_start": timestamp_start,
            "timestamp_end": timestamp_end,
        }
        status = _download_entity(
            chunk_parameters,
            chunk_path,
            credential,
            license_md5=license_md5,
            timeout=timeout,
            retries=retries,
            force=force,
        )
        chunk_paths.append(chunk_path)
        if status == "downloaded" and index + 1 < len(windows) and chunk_delay:
            time.sleep(chunk_delay)
    _combine_event_chunks(chunk_paths, destination)
    return "downloaded_chunked", chunk_paths


def _csv_record(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader, [])
        rows = sum(1 for _ in reader)
    return {
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
        "rows": rows,
        "columns": header,
    }


def build_manifest(
    output_dir: Path,
    *,
    study_id: str,
    sensor_type_id: str,
    status: str,
    license_md5: str | None,
    entity_statuses: Mapping[str, str],
    study_access: Mapping[str, Any] | None = None,
    release_cutoff: str = RELEASE_CUTOFF,
    event_timestamp_start: str | None = None,
    event_timestamp_end_exclusive: str | None = None,
    event_chunk_days: int | None = None,
    event_chunk_delay: float | None = None,
    event_chunk_paths: list[Path] | None = None,
    post_release_only: bool | None = None,
) -> dict[str, Any]:
    """Build provenance without accepting or exposing authentication material."""
    files = {
        path.stem: _csv_record(path)
        for path in sorted(output_dir.glob("*.csv"))
        if _valid_csv(path)
    }
    terms_path = output_dir / "license_terms.html"
    license_record = None
    if terms_path.exists():
        license_record = {
            "path": str(terms_path.resolve()),
            "bytes": terms_path.stat().st_size,
            "sha256": _sha256(terms_path),
            "md5": _md5(terms_path),
            "review_required": license_md5 is None,
        }
    event_scope: dict[str, Any] = {
        "post_release_only": (
            event_timestamp_start is not None
            if post_release_only is None
            else post_release_only
        ),
        "timestamp_start": event_timestamp_start,
    }
    if event_timestamp_end_exclusive is not None:
        event_scope["timestamp_end_exclusive"] = event_timestamp_end_exclusive
    if event_chunk_days is not None:
        event_scope["chunk_days"] = event_chunk_days
    if event_chunk_delay is not None:
        event_scope["chunk_delay_seconds"] = event_chunk_delay
    chunk_records = None
    if event_chunk_paths is not None:
        chunk_records = [_csv_record(path) for path in event_chunk_paths]
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "endpoint": API_ENDPOINT,
        "study_id": study_id,
        "sensor_type_id": sensor_type_id,
        "birdflow_release_cutoff": release_cutoff,
        "event_scope": event_scope,
        "event_chunks": chunk_records,
        "license_md5_supplied": license_md5,
        "license_terms": license_record,
        "study_access": dict(study_access) if study_access is not None else None,
        "entity_statuses": dict(entity_statuses),
        "files": files,
        "authentication_serialized": False,
    }


def _entities(
    study_id: str,
    sensor_type_id: str,
    *,
    event_timestamp_start: str | None = None,
) -> list[tuple[str, dict[str, str]]]:
    event_parameters = {
        "entity_type": "event",
        "study_id": study_id,
        "sensor_type_id": sensor_type_id,
        "attributes": ",".join(EVENT_ATTRIBUTES),
    }
    if event_timestamp_start is not None:
        event_parameters["timestamp_start"] = event_timestamp_start
    return [
        ("study", {"entity_type": "study", "study_id": study_id}),
        ("individual", {"entity_type": "individual", "study_id": study_id}),
        ("deployment", {"entity_type": "deployment", "study_id": study_id}),
        ("tag", {"entity_type": "tag", "study_id": study_id}),
        ("sensor", {"entity_type": "sensor", "tag_study_id": study_id}),
        (
            "study_attribute",
            {
                "entity_type": "study_attribute",
                "study_id": study_id,
                "sensor_type_id": sensor_type_id,
            },
        ),
        (
            "events",
            event_parameters,
        ),
    ]


def _validate_license_md5(value: str) -> str:
    if not re.fullmatch(r"[0-9a-fA-F]{32}", value):
        raise argparse.ArgumentTypeError("license MD5 must contain 32 hex digits")
    return value.lower()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study-id", default=DEFAULT_STUDY_ID)
    parser.add_argument("--sensor-type-id", default=DEFAULT_SENSOR_TYPE_ID)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--license-md5", type=_validate_license_md5)
    parser.add_argument(
        "--release-cutoff",
        type=date.fromisoformat,
        default=date.fromisoformat(RELEASE_CUTOFF),
    )
    parser.add_argument(
        "--post-release-only",
        action="store_true",
        help="Request only events on or after --release-cutoff.",
    )
    parser.add_argument(
        "--event-start",
        type=date.fromisoformat,
        help="First event date for resumable chunked download (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--event-end-exclusive",
        type=date.fromisoformat,
        help="Exclusive final event date for chunked download (YYYY-MM-DD).",
    )
    parser.add_argument(
        "--event-chunk-days",
        type=int,
        help="Chunk size in days; requires --event-start and --event-end-exclusive.",
    )
    parser.add_argument(
        "--event-chunk-delay",
        type=float,
        default=2.0,
        help="Seconds to wait between completed event chunks (default: 2).",
    )
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    chunk_arguments = (
        args.event_start,
        args.event_end_exclusive,
        args.event_chunk_days,
    )
    chunked = any(value is not None for value in chunk_arguments)
    if chunked and not all(value is not None for value in chunk_arguments):
        parser.error(
            "--event-start, --event-end-exclusive, and --event-chunk-days "
            "must be supplied together"
        )
    if chunked and args.post_release_only:
        parser.error("chunked event dates cannot be combined with --post-release-only")
    if args.event_chunk_delay < 0:
        parser.error("--event-chunk-delay cannot be negative")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    credential = _credential_from_environment()
    release_cutoff = args.release_cutoff.isoformat()
    event_timestamp_start = None
    event_timestamp_end_exclusive = None
    event_windows: list[tuple[str, str]] | None = None
    if args.post_release_only:
        event_timestamp_start = args.release_cutoff.strftime("%Y%m%d") + ("000000000")
    elif chunked:
        assert args.event_start is not None
        assert args.event_end_exclusive is not None
        assert args.event_chunk_days is not None
        event_timestamp_start = _movebank_timestamp(
            datetime.combine(args.event_start, datetime_time.min)
        )
        event_timestamp_end_exclusive = _movebank_timestamp(
            datetime.combine(args.event_end_exclusive, datetime_time.min)
        )
        try:
            event_windows = _event_windows(
                args.event_start,
                args.event_end_exclusive,
                chunk_days=args.event_chunk_days,
            )
        except ValueError as caught:
            parser.error(str(caught))
    statuses: dict[str, str] = {}
    blocked: LicenseRequired | None = None
    study_access: dict[str, Any] | None = None
    access_block_status: str | None = None
    event_chunk_paths: list[Path] | None = None
    for name, parameters in _entities(
        args.study_id,
        args.sensor_type_id,
        event_timestamp_start=event_timestamp_start,
    ):
        try:
            if name == "events" and event_windows is not None:
                statuses[name], event_chunk_paths = _download_event_chunks(
                    parameters,
                    output_dir / "events.csv",
                    credential,
                    windows=event_windows,
                    license_md5=args.license_md5,
                    timeout=args.timeout,
                    retries=args.retries,
                    chunk_delay=args.event_chunk_delay,
                    force=args.force,
                )
            else:
                statuses[name] = _download_entity(
                    parameters,
                    output_dir / f"{name}.csv",
                    credential,
                    license_md5=args.license_md5,
                    timeout=args.timeout,
                    retries=args.retries,
                    force=args.force,
                )
        except LicenseRequired as caught:
            statuses[name] = "blocked_license_review"
            blocked = caught
            break

        if name == "study":
            study_access = _study_access_record(output_dir / "study.csv")
            access_block_status = _study_access_block_status(study_access)
            if access_block_status is not None:
                statuses[name] = access_block_status.lower()
                break

    if blocked:
        status = "BLOCKED_LICENSE_REVIEW"
    elif access_block_status is not None:
        status = access_block_status
    else:
        status = "DOWNLOADED"
    manifest = build_manifest(
        output_dir,
        study_id=args.study_id,
        sensor_type_id=args.sensor_type_id,
        status=status,
        license_md5=args.license_md5,
        entity_statuses=statuses,
        study_access=study_access,
        release_cutoff=release_cutoff,
        event_timestamp_start=event_timestamp_start,
        event_timestamp_end_exclusive=event_timestamp_end_exclusive,
        event_chunk_days=args.event_chunk_days,
        event_chunk_delay=args.event_chunk_delay if chunked else None,
        event_chunk_paths=event_chunk_paths,
        post_release_only=args.post_release_only,
    )
    manifest_path = output_dir / "download_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if blocked:
        print(f"License terms saved to {blocked.path}")
        print(f"Review the terms, then rerun with --license-md5 {blocked.md5}")
        raise SystemExit(2)
    if access_block_status == "BLOCKED_STUDY_ACCESS":
        print(
            "Movebank study metadata is visible, but this account does not have "
            "study data download access."
        )
        print("Request study access in Movebank before rerunning the downloader.")
        raise SystemExit(3)
    if access_block_status == "STUDY_NOT_FOUND_OR_NOT_VISIBLE":
        print(
            "Movebank returned no study record. Confirm the study ID and account "
            "visibility before rerunning the downloader."
        )
        raise SystemExit(4)
    print(f"Downloaded Movebank study {args.study_id} to {output_dir}")


if __name__ == "__main__":
    main()
