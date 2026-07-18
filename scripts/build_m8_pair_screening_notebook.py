#!/usr/bin/env python3
"""Build the reproducible M8 Movebank x eBird screening notebook."""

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


def build_notebook(manifest_path: Path) -> nbf.NotebookNode:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    counts = manifest["counts"]
    passed = [
        row
        for row in manifest["candidate_results"]
        if row.get("screening_status") == "PASS_POST_RELEASE_PAIR"
    ]
    passed_names = ", ".join(
        sorted({row["common_name"] for row in passed})
    ) or "none"
    no_tracking_names = ", ".join(
        sorted(
            {
                row["common_name"]
                for row in passed
                if row.get("birdflow_train_n_tracking") == 0
                and row.get("birdflow_test_n_tracking") == 0
            }
        )
    ) or "none"
    cells = [
        _markdown(
            f"""
            # M8 Movebank × eBird matched-data quality gate

            ## tl;dr

            The exact-name screen found **{counts['metadata_pairs_passing_gates']}**
            metadata-level Movebank × eBird pairs after access, sensor, regional,
            sample-size, and eBird quality filters. Of the
            **{counts['configured_candidate_studies']}** frozen detailed studies,
            **{counts['post_release_pair_passes']}** pass the untouched post-release
            coverage gate. Passing species: **{passed_names}**.
            Among them, **{no_tracking_names}** has no focal-species tracking
            intervals in the archived BirdFlow validation row.
            """
        ),
        _markdown(
            """
            ## Context & Methods

            The intended unit is an individual, timestamped location event that can
            become a geographic token target. Movebank studies are joined to eBird
            Status & Trends 2023 by exact scientific name. Only GPS, GNSS, or Argos
            location sensors are accepted. The detailed gate then checks that the
            eBird weekly median/lower/upper 27 km rasters exist and that Movebank has
            at least six birds with ten distinct ISO weeks after the frozen BirdFlow
            collection release date.

            ### Key Assumptions

            - Movebank timestamps are UTC.
            - The Americas bounding box is only a metadata prefilter; raw coordinates
              still require a later raster-support audit.
            - A post-release cohort establishes temporal non-availability to the
              frozen prior, not ecological representativeness by itself.
            - No license was accepted automatically, and credentials are not stored.
            """
        ),
        _code(
            """
            # ruff: noqa: E402 - support execution from the notebook directory.

            import json
            from pathlib import Path

            import polars as pl

            PROJECT_ROOT = Path.cwd().resolve()
            if not (PROJECT_ROOT / "src").exists():
                PROJECT_ROOT = PROJECT_ROOT.parent

            RESULTS = PROJECT_ROOT / "data/external/m8_screening/results"
            MANIFEST = RESULTS / "screening_manifest.json"
            PAIRS = RESULTS / "movebank_ebird_pairs.csv"
            DETAILS = RESULTS / "candidate_details.csv"
            COVERAGE = RESULTS / "candidate_bird_coverage.csv"

            manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
            pairs = pl.read_csv(PAIRS, infer_schema_length=10000)
            details = pl.read_csv(DETAILS, infer_schema_length=10000)
            coverage = pl.read_csv(COVERAGE, infer_schema_length=10000)
            """
        ),
        _markdown("## Data"),
        _code(
            """
            pl.DataFrame(
                {
                    "metric": list(manifest["counts"]),
                    "value": list(manifest["counts"].values()),
                }
            )
            """
        ),
        _code(
            """
            pairs.select(
                "study_id",
                "common_name",
                "study_name",
                "official_birdflow_2026_species",
                "location_sensors",
                "study_individuals",
                "study_locations",
                "has_post_release_locations",
                "license_type",
                "score",
            ).head(20)
            """
        ),
        _markdown("## Results"),
        _code(
            """
            details.select(
                "study_id",
                "common_name",
                "role",
                "screening_status",
                "license_type",
                "species_individuals_with_events",
                "reported_lifetime_events",
                "individuals_active_on_or_after_cutoff",
                "valid_event_rows",
                "birds_meeting_week_threshold",
                "ebird_required_objects_present",
                "birdflow_loo_model_param",
                "birdflow_train_n_tracking",
                "birdflow_test_n_tracking",
            ).sort("common_name", "role")
            """
        ),
        _code(
            """
            coverage.group_by("study_id", "species_code").agg(
                pl.len().alias("birds_with_post_release_events"),
                pl.col("meets_week_threshold").sum().alias("eligible_birds"),
                pl.col("iso_weeks").median().alias("median_iso_weeks"),
                pl.col("iso_weeks").max().alias("maximum_iso_weeks"),
                pl.col("valid_events").sum().alias("valid_events"),
            ).sort("eligible_birds", descending=True)
            """
        ),
        _code(
            """
            quality_checks = pl.DataFrame(
                {
                    "check": [
                        "credentials_not_serialized",
                        "all_detailed_ebird_objects_present",
                        "all_detailed_birdflow_loo_rows_present",
                        "no_invalid_post_release_timestamps",
                        "no_before_cutoff_rows",
                    ],
                    "passed": [
                        manifest["authentication_serialized"] is False,
                        details["ebird_required_objects_present"].all(),
                        details["birdflow_loo_row_present"].all(),
                        details["invalid_timestamp_rows"].fill_null(0).sum() == 0,
                        details["before_cutoff_rows"].fill_null(0).sum() == 0,
                    ],
                }
            )
            quality_checks
            """
        ),
        _markdown(
            """
            ## Takeaways

            - A pair passes only when both source systems are accessible and at least
              six Movebank birds provide ten post-release weeks.
            - Historical companion studies can train or replicate a predictor, but
              do not become untouched tests merely because they are separate files.
            - Mixed-species Movebank totals are never used as target-species counts;
              the detailed screen re-aggregates the individual table by canonical
              taxon.
            - The next gate must download only the frozen passing cohorts, verify
              raster support and identifier overlap, and then freeze train/test IDs
              before any token score is computed.
            """
        ),
    ]
    notebook = nbf.v4.new_notebook(cells=cells)
    notebook.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    notebook.metadata["language_info"] = {"name": "python", "version": "3.12"}
    return notebook


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-path",
        default="data/external/m8_screening/results/screening_manifest.json",
    )
    parser.add_argument(
        "--output-path",
        default="notebooks/m8_movebank_ebird_screening.ipynb",
    )
    args = parser.parse_args()
    output = Path(args.output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(build_notebook(Path(args.manifest_path)), output)
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
