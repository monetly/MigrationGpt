#!/usr/bin/env python3
"""Download the exact frozen M10 Movebank Repository bitstreams."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONTENT_URL = (
    "https://www.datarepository.movebank.org/server/api/core/bitstreams/{uuid}/content"
)
FROZEN_STATUS = "FROZEN_BEFORE_EXTERNAL_EVENT_DOWNLOAD"


def _digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict[str, Any]:
    """Return stable public provenance for a downloaded bitstream."""
    resolved = path.resolve()
    try:
        display_path = str(resolved.relative_to(PROJECT_ROOT))
    except ValueError:
        display_path = str(resolved)
    return {
        "path": display_path,
        "bytes": path.stat().st_size,
        "md5": _digest(path, "md5"),
        "sha256": _digest(path, "sha256"),
    }


def verify_bitstream(path: Path, expected: dict[str, Any]) -> dict[str, Any]:
    """Require the official byte count and MD5 before accepting a bitstream."""
    record = file_record(path)
    if record["bytes"] != int(expected["bytes"]):
        raise RuntimeError(f"M10 bitstream size mismatch: {path}")
    if record["md5"] != str(expected["md5"]):
        raise RuntimeError(f"M10 bitstream MD5 mismatch: {path}")
    return record


def _download(url: str, destination: Path, *, timeout: float) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            with tempfile.NamedTemporaryFile(
                dir=destination.parent,
                delete=False,
            ) as temporary:
                temporary_path = Path(temporary.name)
                while block := response.read(1024 * 1024):
                    temporary.write(block)
        temporary_path.replace(destination)
        temporary_path = None
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="configs/m10_external_confirmation_protocol.json",
    )
    parser.add_argument(
        "--freeze-receipt",
        default="docs/research/M10_EXTERNAL_PROTOCOL_FREEZE.json",
    )
    parser.add_argument("--timeout", type=float, default=300.0)
    args = parser.parse_args()
    protocol_path = PROJECT_ROOT / args.protocol
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if protocol.get("status") != FROZEN_STATUS:
        raise RuntimeError("M10 download requires the frozen protocol")
    receipt = json.loads(
        (PROJECT_ROOT / args.freeze_receipt).read_text(encoding="utf-8")
    )
    frozen = receipt["frozen_protocol"]
    actual_protocol = {
        "path": str(protocol_path.relative_to(PROJECT_ROOT)),
        "bytes": protocol_path.stat().st_size,
        "sha256": _digest(protocol_path, "sha256"),
    }
    if frozen != actual_protocol:
        raise RuntimeError("M10 protocol changed after its pre-download receipt")
    records = []
    for key, expected in protocol["external_source"]["bitstreams"].items():
        destination = PROJECT_ROOT / expected["output_path"]
        if destination.exists():
            status = "verified_existing"
        else:
            url = CONTENT_URL.format(uuid=expected["uuid"])
            _download(url, destination, timeout=args.timeout)
            status = "downloaded"
        record = verify_bitstream(destination, expected)
        records.append({"key": key, "status": status, **record})
    source = protocol["external_source"]
    event_key = str(source.get("event_bitstream_key", "gps"))
    output_dir = (
        PROJECT_ROOT / Path(source["bitstreams"][event_key]["output_path"]).parent
    )
    manifest_path = output_dir / "download_manifest.json"
    payload = {
        "schema_version": 1,
        "milestone": str(protocol.get("milestone", "M10")),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": "PASS_OFFICIAL_REPOSITORY_CHECKSUMS",
        "endpoint_template": CONTENT_URL,
        "authentication_used": False,
        "frozen_protocol": actual_protocol,
        "files": records,
    }
    manifest_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Verified {len(records)} M10 repository bitstreams")


if __name__ == "__main__":
    main()
