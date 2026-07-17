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

            The candidate is checked against the exact tracking cohort used to tune
            the historical American Woodcock BirdFlow model. We normalize Movebank
            fields, reject invalid or invisible coordinates, expose duplicates, and
            check bird, tag, event, and exact timestamp-coordinate overlap.

            **Key assumptions**

            - BirdFlow's release cutoff is 2023-07-20; only later calendar dates enter
              the automatic independent-test candidate.
            - At least 6 birds must each contribute at least 10 distinct ISO weeks.
            - Weekly selection keeps a real observation nearest Thursday 12:00; it
              never interpolates a location.
            - Pre-release data are not called independent without explicit provenance
              showing that they were unavailable to BirdFlow tuning.
            """
        ),
        _code(
            """
            # ruff: noqa: E402 - support execution from the notebook directory.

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
                "data/external/movebank/ewmrc_american_woodcock/events.csv"
            )
            DOWNLOAD_MANIFEST = RAW_EVENTS.parent / "download_manifest.json"
            REFERENCE_EVENTS = PROJECT_ROOT / (
                "data/external/birdflow/tracking/american_woodcock/"
                "USGS_Woodcock_Migration-argos.csv"
            )
            DOWNLOAD_COMMAND = " ".join(
                [
                    "python scripts/download_movebank_study.py",
                    "--study-id 351564596",
                ]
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
            manifest = (
                json.loads(DOWNLOAD_MANIFEST.read_text(encoding="utf-8"))
                if DOWNLOAD_MANIFEST.exists()
                else {}
            )
            has_candidate_events = candidate_rows > 0
            acquisition_status = (
                "READY_FOR_QC"
                if has_candidate_events
                else manifest.get("status", "BLOCKED_DOWNLOAD")
            )
            availability = pl.DataFrame(
                {
                    "item": ["candidate_events", "tuning_reference"],
                    "exists": [RAW_EVENTS.exists(), REFERENCE_EVENTS.exists()],
                    "rows": [candidate_rows, None],
                    "path": [str(RAW_EVENTS), str(REFERENCE_EVENTS)],
                }
            )
            print(f"Acquisition status: {acquisition_status}")
            if not has_candidate_events:
                print(
                    "Candidate events are unavailable. Check study access, then run:"
                )
                print(DOWNLOAD_COMMAND)
                print(
                    "If license terms are saved, review them and rerun with the "
                    "printed --license-md5 value."
                )
            availability
            """
        ),
        _code(
            """
            def profile(path: Path) -> pl.DataFrame:
                frame = read_tracking_table(str(path))
                normalized, missing = normalize_tracking_events(frame)
                timestamps = normalized["timestamp"].drop_nulls()
                return pl.DataFrame(
                    {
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

            reference_profile = (
                profile(REFERENCE_EVENTS)
                if REFERENCE_EVENTS.exists()
                else pl.DataFrame({"status": ["MISSING_REFERENCE"]})
            )
            reference_profile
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
            else:
                result_summary = pl.DataFrame(
                    {
                        "eligibility": [acquisition_status],
                        "valid_unique_rows": [None],
                        "post_release_rows": [None],
                        "eligible_birds": [None],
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
            result_summary
            """
        ),
        _code(
            """
            weekly_coverage.head(20)
            """
        ),
        _markdown(
            """
            ## Takeaways

            - `ELIGIBLE_POST_RELEASE_CANDIDATE` passes only the independent-test
              cohort gate.
            - Any reference overlap is a hard rejection, not a warning.
            - A pre-release-only cohort remains a provenance candidate, not a formal
              independent test.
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
