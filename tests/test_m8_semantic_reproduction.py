from __future__ import annotations

from pathlib import Path

import pytest

from scripts import reproduce_m8_birdflow_preprocess as reproduce


def _manifest(value: str) -> dict:
    return {
        "objects": [
            {"path": "/", "kind": "group", "attributes": []},
            {
                "path": "/distribution",
                "kind": "dataset",
                "shape": [2, 3],
                "dtype": "float32",
                "value_sha256": value,
                "attributes": [],
            },
        ]
    }


def test_semantic_manifest_comparison_fails_on_any_object_drift() -> None:
    assert reproduce._manifest_differences(_manifest("same"), _manifest("same")) == []
    differences = reproduce._manifest_differences(
        _manifest("frozen"), _manifest("candidate")
    )
    assert len(differences) == 1
    assert differences[0]["path"] == "/distribution"


def test_only_the_frozen_preprocess_date_value_is_allowed_to_differ() -> None:
    frozen = {
        "objects": [
            {
                "path": reproduce.VOLATILE_METADATA_PATH,
                "kind": "dataset",
                "shape": [1],
                "dtype": "|S10",
                "attributes": [],
                "volatile_value": "2026-07-19",
                "value_sha256": "old",
            }
        ]
    }
    candidate = {
        "objects": [
            {
                **frozen["objects"][0],
                "volatile_value": "2026-07-21",
                "value_sha256": "new",
            }
        ]
    }
    assert reproduce._manifest_differences(frozen, candidate) == []
    audit = reproduce._volatile_metadata_audit(frozen, candidate)
    assert audit["passed"] is True

    candidate["objects"][0]["dtype"] = "|S11"
    assert reproduce._manifest_differences(frozen, candidate)


def test_ebird_api_key_is_mapped_without_serializing_its_value() -> None:
    environment, source = reproduce._credential_environment(
        {"EBIRD_API_KEY": "secret-value"}
    )
    assert source == "EBIRD_API_KEY_MAPPED_TO_EBIRDST_KEY"
    assert environment["EBIRDST_KEY"] == "secret-value"
    assert environment["EBIRDST_DATA_DIR"].endswith("data/external/ebirdst")


def test_missing_ebird_credentials_fail_closed() -> None:
    with pytest.raises(RuntimeError, match="EBIRDST_KEY or EBIRD_API_KEY"):
        reproduce._credential_environment({})


def test_candidate_directory_cannot_alias_frozen_parent(tmp_path: Path) -> None:
    frozen = tmp_path / reproduce.EXPECTED_HDF_NAME
    frozen.write_bytes(b"frozen")
    with pytest.raises(RuntimeError, match="independent"):
        reproduce._validate_candidate_paths(tmp_path, frozen)

    candidate = reproduce._validate_candidate_paths(tmp_path / "candidate", frozen)
    assert candidate.parent != frozen.parent
