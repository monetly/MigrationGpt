from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from scripts.download_ebirdst_products import (
    _download_object,
    build_manifest,
    required_status_objects,
)


class _FakeResponse:
    def __init__(self, payload: bytes) -> None:
        self._stream = io.BytesIO(payload)

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def read(self, size: int = -1) -> bytes:
        return self._stream.read(size)


def test_required_status_products_are_exact_and_bounded() -> None:
    assert required_status_objects(2023, "baleag") == [
        "2023/baleag/config.json",
        "2023/baleag/weekly/baleag_abundance_median_27km_2023.tif",
        "2023/baleag/weekly/baleag_abundance_lower_27km_2023.tif",
        "2023/baleag/weekly/baleag_abundance_upper_27km_2023.tif",
    ]


@pytest.mark.parametrize(
    ("object_path", "payload"),
    [
        ("2023/baleag/config.json", b'{"species_code":"baleag"}'),
        (
            "2023/baleag/weekly/baleag_abundance_median_27km_2023.tif",
            b"II*\x00valid-tiff-fixture",
        ),
    ],
)
def test_download_is_atomic_and_skips_valid_files(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    object_path: str,
    payload: bytes,
) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda request, timeout: _FakeResponse(payload),
    )
    destination = tmp_path / object_path
    assert (
        _download_object(
            object_path,
            destination,
            "never-serialize-this-key",
            timeout=1,
            retries=0,
            force=False,
        )
        == "downloaded"
    )
    assert destination.read_bytes() == payload
    assert (
        _download_object(
            object_path,
            destination,
            "never-serialize-this-key",
            timeout=1,
            retries=0,
            force=False,
        )
        == "skipped"
    )


def test_manifest_never_serializes_access_key(tmp_path: Path) -> None:
    object_path = "2023/baleag/config.json"
    destination = tmp_path / object_path
    destination.parent.mkdir(parents=True)
    destination.write_text('{"species_code":"baleag"}', encoding="utf-8")
    manifest = build_manifest(
        output_root=tmp_path,
        version_year=2023,
        species_code="baleag",
        listed_object_count=183,
        requested_objects=[object_path],
        statuses={object_path: "downloaded"},
        status="DOWNLOADED",
    )
    serialized = json.dumps(manifest)
    assert "never-serialize-this-key" not in serialized
    assert "?key=" not in serialized
    assert manifest["authentication_serialized"] is False
