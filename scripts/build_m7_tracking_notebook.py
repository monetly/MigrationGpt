#!/usr/bin/env python3
"""Build the reproducible M7 independent-tracking quality notebook."""

from __future__ import annotations

import argparse
import textwrap
from pathlib import Path

import nbformat as nbf


def _markdown(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_markdown_cell(textwrap.dedent(text).strip())


def _code(text: str) -> nbf.NotebookNode:
    return nbf.v4.new_code_cell(textwrap.dedent(text).strip())


def build_notebook() -> nbf.NotebookNode:
    """Return a notebook that succeeds both before and after data acquisition."""
    cells = [
        _markdown(
            """
            # M7 independent tracking quality gate

            ## tl;dr

            This notebook decides whether a candidate American Woodcock cohort can
            serve as a post-release, non-overlapping test set. Passing this notebook
            does **not** make the experiment paper-eligible by itself: the BirdFlow
            prior must separately use parameters selected without American Woodcock
            tracking data.
            """
        ),
        _markdown(
            """
            ## Context & Methods

            The candidate is the public CC0 Dryad flight-altitude cohort
            (`10.5061/dryad.2fqz6130t`). It is checked against the exact tracking
            cohort used to tune the historical American Woodcock BirdFlow model. We
            normalize Dryad and Movebank fields, reject invalid or invisible
            coordinates, expose duplicates, and check bird, tag, event, and exact
            timestamp-coordinate overlap.

            **Key assumptions**

            - BirdFlow's release cutoff is 2023-07-20; only later calendar dates enter
              the automatic independent-test candidate.
            - At least 6 birds must each contribute at least 10 distinct ISO weeks.
            - Weekly selection keeps a real observation nearest Thursday 12:00; it
              never interpolates a location.
            - Pre-release data are not called independent without explicit provenance
              showing that they were unavailable to BirdFlow tuning.
            - The Dryad file is a published flight-altitude analysis subset, not a
              complete unbiased telemetry stream. Only observed ID/time/coordinates
              are used; derived movement-state fields are not prediction labels.
            """
        ),
        _code(
            """
            # ruff: noqa: E402 - support execution from the notebook directory.

            import hashlib
            import json
            import sys
            from pathlib import Path

            import polars as pl

            PROJECT_ROOT = Path.cwd().resolve()
            if not (PROJECT_ROOT / "src").exists():
                PROJECT_ROOT = PROJECT_ROOT.parent
            sys.path.insert(0, str(PROJECT_ROOT))

            from src.evaluation.tracking_data_quality import (
                audit_tracking_events,
                normalize_tracking_events,
                read_tracking_table,
            )

            RAW_EVENTS = PROJECT_ROOT / (
                "data/external/dryad/amwo_flight_altitudes/"
                "amwo_flight_altitudes.csv"
            )
            SOURCE_README = RAW_EVENTS.parent / "README_source.md"
            SOURCE_DOI = "10.5061/dryad.2fqz6130t"
            REFERENCE_EVENTS = PROJECT_ROOT / (
                "data/external/birdflow/tracking/american_woodcock/"
                "USGS_Woodcock_Migration-argos.csv"
            )
            FROZEN_AUDIT = PROJECT_ROOT / (
                "docs/research/M7_DRYAD_TRACKING_AUDIT.json"
            )
            """
        ),
        _markdown("## Data"),
        _code(
            """
            candidate_rows = (
                read_tracking_table(str(RAW_EVENTS)).height
                if RAW_EVENTS.exists()
                else 0
            )
            has_candidate_events = candidate_rows > 0 and SOURCE_README.exists()
            acquisition_status = (
                "READY_FOR_QC"
                if has_candidate_events
                else "MISSING_PUBLIC_DRYAD_FILES"
            )
            availability = pl.DataFrame(
                {
                    "item": [
                        "candidate_events",
                        "source_readme",
                        "tuning_reference",
                        "frozen_audit",
                    ],
                    "exists": [
                        RAW_EVENTS.exists(),
                        SOURCE_README.exists(),
                        REFERENCE_EVENTS.exists(),
                        FROZEN_AUDIT.exists(),
                    ],
                    "rows": [candidate_rows, None, None, None],
                    "path": [
                        str(RAW_EVENTS),
                        str(SOURCE_README),
                        str(REFERENCE_EVENTS),
                        str(FROZEN_AUDIT),
                    ],
                }
            )
            print(f"Acquisition status: {acquisition_status}")
            if not has_candidate_events:
                print(f"Download the CSV and README from https://doi.org/{SOURCE_DOI}")
            availability
            """
        ),
        _code(
            """
            def profile(name: str, path: Path) -> pl.DataFrame:
                frame = read_tracking_table(str(path))
                normalized, missing = normalize_tracking_events(frame)
                timestamps = normalized["timestamp"].drop_nulls()
                return pl.DataFrame(
                    {
                        "cohort": [name],
                        "rows": [normalized.height],
                        "birds": [
                            normalized["individual-local-identifier"].n_unique()
                        ],
                        "minimum_timestamp": [
                            timestamps.min() if len(timestamps) else None
                        ],
                        "maximum_timestamp": [
                            timestamps.max() if len(timestamps) else None
                        ],
                        "missing_required_columns": [", ".join(missing)],
                    }
                )

            profiles = []
            if RAW_EVENTS.exists():
                profiles.append(profile("dryad_candidate", RAW_EVENTS))
            if REFERENCE_EVENTS.exists():
                profiles.append(profile("birdflow_tuning_reference", REFERENCE_EVENTS))
            pl.concat(profiles, how="vertical") if profiles else pl.DataFrame()
            """
        ),
        _markdown("## Results"),
        _code(
            """
            if has_candidate_events and REFERENCE_EVENTS.exists():
                audit = audit_tracking_events(
                    read_tracking_table(str(RAW_EVENTS)),
                    read_tracking_table(str(REFERENCE_EVENTS)),
                )
                print(f"Eligibility: {audit.report['eligibility']}")
                week_threshold = audit.report["thresholds"][
                    "minimum_unique_iso_weeks_per_bird"
                ]
                result_summary = pl.DataFrame(
                    {
                        "eligibility": [audit.report["eligibility"]],
                        "valid_unique_rows": [
                            audit.report["quality"]["valid_unique_rows"]
                        ],
                        "post_release_rows": [
                            audit.report["post_release"]["valid_unique_rows"]
                        ],
                        "eligible_birds": [
                            audit.report["birds"]["meeting_week_threshold"]
                        ],
                        "eligible_candidate_rows": [
                            audit.report["post_release"]["candidate_rows"]
                        ],
                        "eligible_weekly_rows": [
                            int(
                                audit.weekly_coverage.filter(
                                    pl.col("weeks") >= week_threshold
                                )["weeks"].sum()
                            )
                        ],
                        "overlap_signals": [
                            sum(
                                value["count"]
                                for value in audit.report[
                                    "reference_overlap"
                                ].values()
                            )
                        ],
                    }
                )
                weekly_coverage = audit.weekly_coverage
                identifier_counts = audit.report[
                    "overlap_identifier_availability"
                ]["candidate_unique_non_null"]
                identifier_availability = pl.DataFrame(
                    {
                        "identifier": list(identifier_counts),
                        "candidate_unique_non_null": list(
                            identifier_counts.values()
                        ),
                    }
                )
            else:
                result_summary = pl.DataFrame(
                    {
                        "eligibility": [acquisition_status],
                        "valid_unique_rows": [None],
                        "post_release_rows": [None],
                        "eligible_birds": [None],
                        "eligible_candidate_rows": [None],
                        "eligible_weekly_rows": [None],
                        "overlap_signals": [None],
                    }
                )
                weekly_coverage = pl.DataFrame(
                    {
                        "individual-local-identifier": [],
                        "weeks": [],
                    },
                    schema={
                        "individual-local-identifier": pl.String,
                        "weeks": pl.UInt32,
                    },
                )
                identifier_availability = pl.DataFrame(
                    {
                        "identifier": [],
                        "candidate_unique_non_null": [],
                    },
                    schema={
                        "identifier": pl.String,
                        "candidate_unique_non_null": pl.UInt32,
                    },
                )
            result_summary
            """
        ),
        _code(
            """
            identifier_availability
            """
        ),
        _code(
            """
            weekly_coverage.head(20)
            """
        ),
        _code(
            """
            def sha256(path: Path) -> str:
                digest = hashlib.sha256()
                with path.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                return digest.hexdigest()

            if FROZEN_AUDIT.exists() and has_candidate_events:
                frozen = json.loads(FROZEN_AUDIT.read_text(encoding="utf-8"))
                frozen_check = pl.DataFrame(
                    {
                        "eligibility_matches": [
                            frozen["eligibility"] == audit.report["eligibility"]
                        ],
                        "candidate_sha256_matches": [
                            frozen["inputs"]["candidate_events"]["sha256"]
                            == sha256(RAW_EVENTS)
                        ],
                        "readme_sha256_matches": [
                            frozen["inputs"]["source_readme"]["sha256"]
                            == sha256(SOURCE_README)
                        ],
                    }
                )
            else:
                frozen_check = pl.DataFrame(
                    {"status": ["FROZEN_AUDIT_OR_SOURCE_FILES_MISSING"]}
                )
            frozen_check
            """
        ),
        _markdown(
            """
            ## Takeaways

            - `ELIGIBLE_POST_RELEASE_CANDIDATE` passes only the independent-test
              cohort gate.
            - Any reference overlap is a hard rejection, not a warning.
            - The source has bird IDs but no event or tag IDs; chronology and exact
              timestamp-coordinate checks carry the independence evidence for those
              unavailable identifiers.
            - A pre-release-only cohort remains a provenance candidate, not a formal
              independent test.
            - Conclusions must be scoped to this flight-altitude study subset; it is
              not evidence about a complete continuous telemetry stream.
            - The paper experiment starts only after this gate and the tracking-free
              BirdFlow LOO-prior gate both pass.
            """
        ),
    ]
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {"name": "python", "version": "3.10"}
    return notebook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-path",
        default="notebooks/m7_independent_tracking_quality.ipynb",
    )
    args = parser.parse_args()
    output = Path(args.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build_notebook(), output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
