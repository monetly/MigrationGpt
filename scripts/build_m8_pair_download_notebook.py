#!/usr/bin/env python3
"""Build the reproducible M8 Bald Eagle pair data-quality notebook."""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import nbformat as nbf


def _markdown(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def _code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def build_notebook(report_path: Path) -> nbf.NotebookNode:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    tracking = report["tracking"]
    event_support = report["rasters"]["candidate_event_support"]
    weekly = report["candidate_weekly_artifact"]
    cells = [
        _markdown(
            f"""
            # M8 Bald Eagle Movebank × eBird frozen-pair quality audit

            ## tl;dr

            Status: **{report["status"]}**. The frozen target-species event file
            contains **{tracking["quality"]["valid_unique_rows"]:,}** valid unique
            Bald Eagle locations. **{tracking["birds"]["meeting_week_threshold"]}**
            birds meet the ten-week gate, yielding **{event_support["rows"]:,}**
            candidate events and **{weekly["rows"]}** observed weekly targets.
            Raster support is **{event_support["support_rate"]:.1%}** for candidate
            events and **{report["weekly_target_raster_support"]["support_rate"]:.1%}**
            for weekly targets. The Movebank response contained
            **{report["tracking_scope"]["downloaded_event_rows_all_taxa"]:,}** rows;
            **{report["tracking_scope"]["non_target_event_rows_excluded"]:,}**
            non-target rows were excluded by exact scientific name.
            """
        ),
        _markdown(
            """
            ## Context & Methods

            This notebook verifies the bounded, aggregate evidence written by
            `scripts/audit_m8_pair_data.py`. It checks the frozen file hashes,
            download manifests, event-quality reconciliation, 52-band raster grids,
            uncertainty ordering, and week-specific spatial support. Raw individual,
            tag, and event identifiers remain only in ignored local data files.

            ### Key Assumptions

            - Movebank timestamps are interpreted as UTC and the release cutoff is
              inclusive at 2026-04-15.
            - ISO week `w` is checked against eBird weekly raster band `w`.
            - Non-NA lower, median, and upper values define basic raster support;
              the later 150 km BirdFlow trim mask remains a separate gate.
            - Passing this notebook permits BirdFlow preprocessing, not paper claims.
            """
        ),
        _code(
            """
            # ruff: noqa: E402 - support execution from the notebook directory.

            import hashlib
            import json
            from pathlib import Path

            import polars as pl

            PROJECT_ROOT = Path.cwd().resolve()
            if not (PROJECT_ROOT / "src").exists():
                PROJECT_ROOT = PROJECT_ROOT.parent

            REPORT_PATH = (
                PROJECT_ROOT
                / "docs/research/M8_BALD_EAGLE_PAIR_AUDIT.json"
            )
            report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
            """
        ),
        _markdown("## Data"),
        _code(
            """
            source_rows = []
            for source_name in (
                "movebank_download_manifest",
                "ebird_download_manifest",
                "m8_screening_manifest",
            ):
                record = report["inputs"][source_name]
                source_rows.append(
                    {
                        "source": source_name,
                        "bytes": record["bytes"],
                        "sha256_prefix": record["sha256"][:12],
                    }
                )
            for family in ("movebank_files", "ebird_files"):
                for file_name, record in report["inputs"][family].items():
                    source_rows.append(
                        {
                            "source": f"{family}/{file_name}",
                            "bytes": record["bytes"],
                            "sha256_prefix": record["sha256"][:12],
                        }
                    )
            pl.DataFrame(source_rows).sort("source")
            """
        ),
        _markdown("## Results"),
        _code(
            """
            pl.DataFrame(
                {
                    "check": list(report["quality_checks"]),
                    "passed": list(report["quality_checks"].values()),
                }
            )
            """
        ),
        _code(
            """
            pl.DataFrame(
                [
                    {
                        **report["screening_reconciliation"],
                        **report["tracking_scope"],
                        "valid_unique_events": report["tracking"]["quality"][
                            "valid_unique_rows"
                        ],
                        "eligible_birds": report["tracking"]["birds"][
                            "meeting_week_threshold"
                        ],
                        "weekly_targets": report["candidate_weekly_artifact"][
                            "rows"
                        ],
                    }
                ]
            )
            """
        ),
        _code(
            """
            pl.DataFrame(
                [
                    {"product": name, **profile}
                    for name, profile in report["rasters"]["profiles"].items()
                ]
            ).select(
                "product",
                "bands",
                "width",
                "height",
                "crs",
                "dtype",
                "nodata",
            )
            """
        ),
        _code(
            """
            pl.DataFrame(
                report["weekly_target_raster_support"]["weekly_counts"]
            ).with_columns(
                (
                    pl.col("supported_rows") / pl.col("rows")
                ).alias("support_rate")
            )
            """
        ),
        _code(
            """
            def sha256(path):
                digest = hashlib.sha256()
                with Path(path).open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                return digest.hexdigest()


            hash_records = []
            records = {
                "candidate_weekly_artifact": report[
                    "candidate_weekly_artifact"
                ],
                **{
                    name: report["inputs"][name]
                    for name in (
                        "movebank_download_manifest",
                        "ebird_download_manifest",
                        "m8_screening_manifest",
                    )
                },
                **{
                    f"movebank/{name}": record
                    for name, record in report["inputs"][
                        "movebank_files"
                    ].items()
                },
                **{
                    f"ebird/{name}": record
                    for name, record in report["inputs"]["ebird_files"].items()
                },
            }
            for name, record in records.items():
                path = Path(record["path"])
                hash_records.append(
                    {
                        "source": name,
                        "exists": path.exists(),
                        "bytes_match": path.stat().st_size == record["bytes"],
                        "sha256_match": sha256(path) == record["sha256"],
                    }
                )
            hash_checks = pl.DataFrame(hash_records).sort("source")
            assert hash_checks["exists"].all()
            assert hash_checks["bytes_match"].all()
            assert hash_checks["sha256_match"].all()
            hash_checks
            """
        ),
        _markdown(
            f"""
            ## Takeaways

            - The downloaded event snapshot exactly reconciles with the prior screen:
              **{report["screening_reconciliation"]["downloaded_valid_unique_rows"]:,}**
              valid target-species events and
              **{report["screening_reconciliation"]["downloaded_eligible_birds"]}**
              eligible birds.
            - All **{weekly["rows"]}** real weekly targets have lower/median/upper
              eBird raster support; no interpolation was used.
            - All frozen file sizes and SHA-256 values match this report.
            - The next permitted step is the 150 km, 52-week tracking-free BirdFlow
              rebuild followed by trim-mask and tokenizer projection QA.
            """
        ),
    ]
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {
        "name": "python",
        "version": "3.13",
    }
    return notebook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report-path",
        default="docs/research/M8_BALD_EAGLE_PAIR_AUDIT.json",
    )
    parser.add_argument(
        "--output-path",
        default="notebooks/m8_bald_eagle_pair_quality.ipynb",
    )
    args = parser.parse_args()
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build_notebook(Path(args.report_path)), output_path)
    print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
