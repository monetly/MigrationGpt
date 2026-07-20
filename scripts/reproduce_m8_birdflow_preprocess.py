#!/usr/bin/env python3
"""Independently reproduce and semantically compare the frozen M8 HDF5 input.

The candidate is always written outside the frozen artifact directory. eBird
credentials are passed only through the child-process environment and are never
serialized in the audit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = Path("configs/m8_bald_eagle_birdflow_rebuild.json")
DEFAULT_CANDIDATE_DIR = Path(
    "data/external/birdflow/reproduce_baleag_2023_150km_candidate"
)
DEFAULT_OUTPUT_PATH = Path(
    "docs/research/M8_BALD_EAGLE_SEMANTIC_PREPROCESS_AUDIT.json"
)
EXPECTED_HDF_NAME = "baleag_2023_150km.hdf5"
VOLATILE_METADATA_PATH = "/metadata/birdflow_preprocess_date"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _repo_path(path: str | Path) -> Path:
    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def _display_path(path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(resolved)


def _record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    return {
        "path": _display_path(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": _sha256(resolved),
    }


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"Expected a JSON object in {path}")
    return payload


def _verify_record(record: dict[str, Any]) -> Path:
    path = _repo_path(str(record["path"]))
    expected = {
        "path": _display_path(path),
        "bytes": int(record["bytes"]),
        "sha256": str(record["sha256"]),
    }
    if _record(path) != expected:
        raise RuntimeError(f"Frozen preprocessing input changed: {path}")
    return path


def _canonical_scalar(value: Any) -> Any:
    """Convert HDF scalar values to a JSON-stable representation."""
    if isinstance(value, bytes):
        return {"bytes_hex": value.hex()}
    if hasattr(value, "item"):
        try:
            return _canonical_scalar(value.item())
        except ValueError:
            pass
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, complex):
        return {"real": value.real, "imag": value.imag}
    return str(value)


def _value_digest(value: Any) -> str:
    """Hash an HDF value independently of container/chunk metadata."""
    import numpy as np

    array = np.asarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(json.dumps(list(array.shape)).encode("utf-8"))
    if array.dtype.hasobject or array.dtype.kind in {"O", "S", "U"}:
        canonical = [_canonical_scalar(item) for item in array.reshape(-1).tolist()]
        digest.update(
            json.dumps(
                canonical,
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        )
    else:
        digest.update(np.ascontiguousarray(array).tobytes(order="C"))
    return digest.hexdigest()


def _attribute_manifest(attributes: Any) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for name in sorted(attributes.keys()):
        value = attributes[name]
        try:
            shape = list(value.shape)
            dtype = str(value.dtype)
        except AttributeError:
            shape = []
            dtype = type(value).__name__
        result.append(
            {
                "name": str(name),
                "shape": shape,
                "dtype": dtype,
                "value_sha256": _value_digest(value),
            }
        )
    return result


def _semantic_manifest(path: Path) -> dict[str, Any]:
    try:
        import h5py
    except ImportError as error:
        raise RuntimeError(
            "h5py is required; run this reproducer in the pinned "
            "birdflow-rebuild environment"
        ) from error

    objects: list[dict[str, Any]] = []
    with h5py.File(path, "r") as handle:
        objects.append(
            {
                "path": "/",
                "kind": "group",
                "attributes": _attribute_manifest(handle.attrs),
            }
        )

        def visit(name: str, item: Any) -> None:
            common = {
                "path": f"/{name}",
                "attributes": _attribute_manifest(item.attrs),
            }
            if isinstance(item, h5py.Dataset):
                value = item[()]
                record = {
                    **common,
                    "kind": "dataset",
                    "shape": list(item.shape),
                    "dtype": str(item.dtype),
                    "value_sha256": _value_digest(value),
                }
                if common["path"] == VOLATILE_METADATA_PATH:
                    flattened = value.reshape(-1).tolist()
                    volatile = flattened[0]
                    if isinstance(volatile, bytes):
                        volatile = volatile.decode("ascii", errors="strict")
                    record["volatile_value"] = str(volatile)
                objects.append(record)
            else:
                objects.append({**common, "kind": "group"})

        handle.visititems(visit)
    objects.sort(key=lambda item: (str(item["path"]), str(item["kind"])))
    canonical = json.dumps(
        objects,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return {
        "object_count": len(objects),
        "dataset_count": sum(item["kind"] == "dataset" for item in objects),
        "group_count": sum(item["kind"] == "group" for item in objects),
        "semantic_sha256": hashlib.sha256(canonical).hexdigest(),
        "objects": objects,
    }


def _manifest_differences(
    frozen: dict[str, Any], candidate: dict[str, Any]
) -> list[dict[str, Any]]:
    frozen_objects = {
        (str(item["path"]), str(item["kind"])): item for item in frozen["objects"]
    }
    candidate_objects = {
        (str(item["path"]), str(item["kind"])): item
        for item in candidate["objects"]
    }
    differences: list[dict[str, Any]] = []
    for key in sorted(set(frozen_objects).union(candidate_objects)):
        left = frozen_objects.get(key)
        right = candidate_objects.get(key)
        if key == (VOLATILE_METADATA_PATH, "dataset"):
            left_stable = {
                name: value
                for name, value in (left or {}).items()
                if name not in {"value_sha256", "volatile_value"}
            }
            right_stable = {
                name: value
                for name, value in (right or {}).items()
                if name not in {"value_sha256", "volatile_value"}
            }
            if left is not None and right is not None and left_stable == right_stable:
                continue
        if left != right:
            differences.append(
                {
                    "path": key[0],
                    "kind": key[1],
                    "frozen": left,
                    "candidate": right,
                }
            )
    return differences


def _volatile_metadata_audit(
    frozen: dict[str, Any], candidate: dict[str, Any]
) -> dict[str, Any]:
    from datetime import date

    def find(manifest: dict[str, Any]) -> dict[str, Any]:
        matches = [
            item
            for item in manifest["objects"]
            if item["path"] == VOLATILE_METADATA_PATH
            and item["kind"] == "dataset"
        ]
        if len(matches) != 1:
            raise RuntimeError("Expected one BirdFlow preprocess-date dataset")
        return matches[0]

    left = find(frozen)
    right = find(candidate)
    left_date = date.fromisoformat(str(left["volatile_value"]))
    right_date = date.fromisoformat(str(right["volatile_value"]))
    passed = (
        left["shape"] == right["shape"] == [1]
        and left["dtype"] == right["dtype"] == "|S10"
        and left["attributes"] == right["attributes"]
        and right_date >= left_date
    )
    return {
        "path": VOLATILE_METADATA_PATH,
        "policy": (
            "The run-date value may differ; path, kind, shape, dtype, attributes, "
            "ISO-8601 date validity, and nondecreasing chronology must match."
        ),
        "frozen_value": left_date.isoformat(),
        "candidate_value": right_date.isoformat(),
        "frozen_value_sha256": left["value_sha256"],
        "candidate_value_sha256": right["value_sha256"],
        "passed": passed,
    }


def _credential_environment(
    source: dict[str, str] | None = None,
) -> tuple[dict[str, str], str]:
    environment = dict(os.environ if source is None else source)
    if environment.get("EBIRDST_KEY"):
        credential_source = "EBIRDST_KEY"
    elif environment.get("EBIRD_API_KEY"):
        environment["EBIRDST_KEY"] = environment["EBIRD_API_KEY"]
        credential_source = "EBIRD_API_KEY_MAPPED_TO_EBIRDST_KEY"
    else:
        raise RuntimeError("Set EBIRDST_KEY or EBIRD_API_KEY before reproduction")
    environment.setdefault(
        "EBIRDST_DATA_DIR", str(_repo_path("data/external/ebirdst"))
    )
    return environment, credential_source


def _validate_candidate_paths(candidate_dir: Path, frozen_hdf: Path) -> Path:
    candidate_dir = candidate_dir.resolve()
    frozen_hdf = frozen_hdf.resolve()
    if candidate_dir == frozen_hdf.parent:
        raise RuntimeError("Candidate directory must be independent of frozen HDF")
    candidate_hdf = candidate_dir / EXPECTED_HDF_NAME
    if candidate_hdf.resolve() == frozen_hdf:
        raise RuntimeError("Candidate HDF must not alias the frozen HDF")
    return candidate_hdf


def _run_reproduction(
    *,
    config: dict[str, Any],
    candidate_dir: Path,
    frozen_hdf: Path,
    rscript: str,
) -> tuple[Path, str]:
    candidate_hdf = _validate_candidate_paths(candidate_dir, frozen_hdf)
    if candidate_hdf.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing semantic candidate: {candidate_hdf}"
        )
    candidate_dir.mkdir(parents=True, exist_ok=True)
    environment, credential_source = _credential_environment()
    proj = config["preprocessing"]["proj_runtime"]["required_environment_variables"]
    for name in ("PROJ_DATA", "PROJ_LIB"):
        configured = str(proj[name])
        if not Path(configured).is_dir():
            raise FileNotFoundError(f"Configured {name} directory is missing")
        environment[name] = configured
    script = _verify_record(config["preprocessing"]["script"])
    clip = _verify_record(
        config["preprocessing"]["pipeline_assets"]["americas_clip"]
    )
    crs = _verify_record(
        config["preprocessing"]["pipeline_assets"]["americas_crs"]
    )
    subprocess.run(
        [rscript, str(script), str(candidate_dir), str(clip), str(crs)],
        cwd=PROJECT_ROOT,
        env=environment,
        check=True,
    )
    if not candidate_hdf.is_file():
        raise RuntimeError("BirdFlowR did not produce the candidate HDF5")
    return candidate_hdf, credential_source


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--candidate-dir", type=Path, default=DEFAULT_CANDIDATE_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--rscript", default="Rscript")
    parser.add_argument(
        "--compare-only",
        action="store_true",
        help="Compare an already-produced candidate without invoking BirdFlowR.",
    )
    args = parser.parse_args()

    config_path = _repo_path(args.config)
    config = _read_json(config_path)
    if config.get("status") != "FROZEN_PRETRAINING_TRACKING_FREE_REBUILD":
        raise RuntimeError("M8 BirdFlow rebuild configuration is not frozen")
    if config["validation"].get("semantic_preprocess_rerun_must_match") is not True:
        raise RuntimeError("Semantic preprocessing reproduction is not a hard gate")
    allowed = config["validation"].get(
        "semantic_preprocess_allowed_nondeterministic_datasets"
    )
    if allowed != [VOLATILE_METADATA_PATH]:
        raise RuntimeError("Frozen volatile-metadata policy changed")
    for record in config["source_inputs"]:
        _verify_record(record)
    frozen_hdf = _verify_record(config["preprocessed_artifact"])
    candidate_dir = _repo_path(args.candidate_dir)
    candidate_hdf = _validate_candidate_paths(candidate_dir, frozen_hdf)
    credential_source = "NOT_ACCESSED_COMPARE_ONLY"
    if not args.compare_only:
        candidate_hdf, credential_source = _run_reproduction(
            config=config,
            candidate_dir=candidate_dir,
            frozen_hdf=frozen_hdf,
            rscript=args.rscript,
        )
    elif not candidate_hdf.is_file():
        raise FileNotFoundError(candidate_hdf)

    frozen_manifest = _semantic_manifest(frozen_hdf)
    candidate_manifest = _semantic_manifest(candidate_hdf)
    differences = _manifest_differences(frozen_manifest, candidate_manifest)
    volatile_metadata = _volatile_metadata_audit(
        frozen_manifest, candidate_manifest
    )
    semantic_match = not differences and volatile_metadata["passed"] is True
    frozen_record = _record(frozen_hdf)
    expected_frozen_record = {
        "path": _display_path(frozen_hdf),
        "bytes": int(config["preprocessed_artifact"]["bytes"]),
        "sha256": str(config["preprocessed_artifact"]["sha256"]),
    }
    payload = {
        "schema_version": 1,
        "milestone": "M8",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "status": (
            "PASS_SEMANTIC_BIRDFLOW_PREPROCESS_REPRODUCTION"
            if semantic_match
            else "FAIL_SEMANTIC_BIRDFLOW_PREPROCESS_REPRODUCTION"
        ),
        "paper_eligible": False,
        "credential_source": credential_source,
        "credentials_serialized": False,
        "comparison": {
            "byte_identical": _sha256(frozen_hdf) == _sha256(candidate_hdf),
            "semantic_match": semantic_match,
            "difference_count": len(differences),
            "differences": differences,
            "volatile_metadata_exception": volatile_metadata,
            "frozen_manifest": frozen_manifest,
            "candidate_manifest": candidate_manifest,
        },
        "inputs": {
            "config": _record(config_path),
            "preprocess_script": _record(
                _repo_path(config["preprocessing"]["script"]["path"])
            ),
            "frozen_hdf": frozen_record,
            "candidate_hdf": _record(candidate_hdf),
        },
        "hard_gates": {
            "candidate_directory_independent": candidate_hdf.parent
            != frozen_hdf.parent,
            "frozen_hdf_unchanged": frozen_record == expected_frozen_record,
            "complete_object_inventory_matches": semantic_match,
            "all_nonvolatile_dataset_values_and_all_shapes_dtypes_attributes_match": (
                not differences
            ),
            "volatile_preprocess_date_policy_passed": volatile_metadata["passed"],
            "dataset_shapes_dtypes_values_and_attributes_match": semantic_match,
            "credentials_serialized": False,
        },
    }
    output = _repo_path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if not semantic_match:
        raise RuntimeError(
            f"M8 semantic preprocessing differs in {len(differences)} HDF objects"
        )
    print(f"M8 semantic preprocessing reproduction passed; wrote {output}")


if __name__ == "__main__":
    main()
