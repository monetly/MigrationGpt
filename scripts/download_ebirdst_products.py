#!/usr/bin/env python3
"""Download the frozen eBird Status products required by BirdFlow."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

LIST_ENDPOINT = "https://st-download.ebird.org/v1/list-obj"
FETCH_ENDPOINT = "https://st-download.ebird.org/v1/fetch"
DEFAULT_OUTPUT_ROOT = "data/external/ebirdst"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _access_key_from_environment() -> str:
    key = os.environ.get("EBIRDST_KEY") or os.environ.get("EBIRD_API_KEY")
    if not key:
        raise RuntimeError("EBIRDST_KEY or EBIRD_API_KEY is required")
    return key


def required_status_objects(version_year: int, species_code: str) -> list[str]:
    """Return the exact Status files required for BirdFlow and uncertainty QA."""
    root = f"{version_year}/{species_code}"
    return [
        f"{root}/config.json",
        f"{root}/weekly/{species_code}_abundance_median_27km_{version_year}.tif",
        f"{root}/weekly/{species_code}_abundance_lower_27km_{version_year}.tif",
        f"{root}/weekly/{species_code}_abundance_upper_27km_{version_year}.tif",
    ]


def _request_url(
    endpoint: str,
    parameters: Mapping[str, str],
) -> urllib.request.Request:
    url = f"{endpoint}?{urllib.parse.urlencode(parameters)}"
    return urllib.request.Request(
        url,
        headers={"User-Agent": "MigrationGPT-eBirdST-freeze/1.0"},
    )


def _list_objects(
    version_year: int,
    species_code: str,
    access_key: str,
    *,
    timeout: float,
    retries: int,
) -> list[str]:
    endpoint = f"{LIST_ENDPOINT}/{version_year}/{species_code}"
    request = _request_url(endpoint, {"key": access_key})
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = json.loads(response.read())
            if not isinstance(payload, list) or not all(
                isinstance(item, str) for item in payload
            ):
                raise RuntimeError("eBird returned an invalid object list")
            return payload
        except urllib.error.HTTPError as caught:
            if caught.code in (401, 403):
                break
            if caught.code < 500 or attempt == retries:
                break
        except (OSError, RuntimeError, urllib.error.URLError):
            if attempt == retries:
                break
        time.sleep(min(2**attempt, 8))
    raise RuntimeError(
        f"eBird object listing failed for {version_year}/{species_code} "
        f"after {retries + 1} attempts"
    ) from None


def _valid_download(path: Path, object_path: str) -> bool:
    if not path.is_file() or path.stat().st_size == 0:
        return False
    if object_path.endswith(".json"):
        try:
            return isinstance(json.loads(path.read_text(encoding="utf-8")), dict)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False
    if object_path.endswith((".tif", ".tiff")):
        try:
            with path.open("rb") as handle:
                prefix = handle.read(4)
        except OSError:
            return False
        return prefix in {b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+"}
    return True


def _download_object(
    object_path: str,
    destination: Path,
    access_key: str,
    *,
    timeout: float,
    retries: int,
    force: bool,
) -> str:
    if not force and _valid_download(destination, object_path):
        return "skipped"
    destination.parent.mkdir(parents=True, exist_ok=True)
    request = _request_url(
        FETCH_ENDPOINT,
        {"objKey": object_path, "key": access_key},
    )
    for attempt in range(retries + 1):
        temporary_path: Path | None = None
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                with tempfile.NamedTemporaryFile(
                    dir=destination.parent,
                    delete=False,
                ) as temporary:
                    temporary_path = Path(temporary.name)
                    while block := response.read(1024 * 1024):
                        temporary.write(block)
            if not _valid_download(temporary_path, object_path):
                raise RuntimeError("eBird returned an invalid product file")
            temporary_path.replace(destination)
            return "downloaded"
        except urllib.error.HTTPError as caught:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            if caught.code in (401, 403):
                break
            if caught.code < 500 or attempt == retries:
                break
        except (OSError, RuntimeError, urllib.error.URLError):
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
            if attempt == retries:
                break
        time.sleep(min(2**attempt, 8))
    raise RuntimeError(
        f"eBird download failed for {object_path} after {retries + 1} attempts"
    ) from None


def _file_record(path: Path, object_path: str) -> dict[str, Any]:
    return {
        "object_path": object_path,
        "path": str(path.resolve()),
        "bytes": path.stat().st_size,
        "sha256": _sha256(path),
    }


def build_manifest(
    *,
    output_root: Path,
    version_year: int,
    species_code: str,
    listed_object_count: int,
    requested_objects: Sequence[str],
    statuses: Mapping[str, str],
    status: str,
) -> dict[str, Any]:
    files = []
    for object_path in requested_objects:
        path = output_root / object_path
        if _valid_download(path, object_path):
            files.append(_file_record(path, object_path))
    return {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": status,
        "version_year": version_year,
        "species_code": species_code,
        "list_endpoint": LIST_ENDPOINT,
        "fetch_endpoint": FETCH_ENDPOINT,
        "listed_object_count": listed_object_count,
        "requested_objects": list(requested_objects),
        "object_statuses": dict(statuses),
        "files": files,
        "authentication_serialized": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--species-code", required=True)
    parser.add_argument("--version-year", type=int, default=2023)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    output_root = Path(args.output_root)
    access_key = _access_key_from_environment()
    requested_objects = required_status_objects(
        args.version_year,
        args.species_code,
    )
    available_objects = _list_objects(
        args.version_year,
        args.species_code,
        access_key,
        timeout=args.timeout,
        retries=args.retries,
    )
    missing = sorted(set(requested_objects) - set(available_objects))
    statuses: dict[str, str] = {}
    failure: RuntimeError | None = None
    if missing:
        statuses.update({object_path: "missing" for object_path in missing})
        status = "MISSING_REQUIRED_OBJECTS"
    else:
        for object_path in requested_objects:
            try:
                statuses[object_path] = _download_object(
                    object_path,
                    output_root / object_path,
                    access_key,
                    timeout=args.timeout,
                    retries=args.retries,
                    force=args.force,
                )
            except RuntimeError as caught:
                statuses[object_path] = "failed"
                failure = caught
                break
        status = "DOWNLOADED" if failure is None else "DOWNLOAD_FAILED"

    manifest = build_manifest(
        output_root=output_root,
        version_year=args.version_year,
        species_code=args.species_code,
        listed_object_count=len(available_objects),
        requested_objects=requested_objects,
        statuses=statuses,
        status=status,
    )
    manifest_path = (
        output_root
        / str(args.version_year)
        / args.species_code
        / "download_manifest.json"
    )
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if missing:
        raise SystemExit("Required eBird objects are missing: " + ", ".join(missing))
    if failure is not None:
        raise failure
    print(
        f"Downloaded {len(requested_objects)} eBird products to {manifest_path.parent}"
    )


if __name__ == "__main__":
    main()
