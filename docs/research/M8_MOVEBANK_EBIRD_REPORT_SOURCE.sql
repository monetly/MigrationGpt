-- Portable report snapshot queries for M8 Movebank × eBird screening.
-- Evidence source: docs/research/M8_MOVEBANK_EBIRD_SCREENING.json
-- Executed review: notebooks/m8_movebank_ebird_screening.ipynb
-- BirdFlow source: data/external/m8_screening/metadata/
--                  validation_final_summary_filtered.csv
--
-- These VALUES queries reproduce the bounded rows embedded in
-- M8_MOVEBANK_EBIRD_REPORT_ARTIFACT.json. They do not replace the frozen
-- screening manifest or its source hashes.

SELECT
    100 AS metadata_pairs,
    3 AS passing_pairs,
    22 AS eligible_birds,
    183 AS ebird_objects_per_species;

WITH candidate_details (
    priority,
    species,
    study_id,
    role,
    lifetime_events,
    valid_post_release_events,
    eligible_birds,
    license,
    status
) AS (
    VALUES
        (1, 'Bald Eagle', '430263960', 'confirmatory', 122683, 1813, 7, 'CC BY-NC', 'PASS_POST_RELEASE_PAIR'),
        (2, 'Long-billed Curlew', '42451582', 'confirmatory', 431242, 5638, 9, 'CC BY-NC', 'PASS_POST_RELEASE_PAIR'),
        (3, 'Turkey Vulture', '481458', 'confirmatory', 1560479, 6578, 6, 'CC BY', 'PASS_POST_RELEASE_PAIR'),
        (4, 'Broad-winged Hawk', '28691134', 'pipeline pilot', 75882, 2009, 1, 'CC BY', 'PILOT_INSUFFICIENT_POST_RELEASE_COVERAGE'),
        (5, 'Long-billed Curlew', '1418296656', 'historical training/replication', 425412, 258, 1, 'CC BY-NC', 'READY_HISTORICAL_TRAINING_SOURCE'),
        (6, 'Turkey Vulture', '1393954358', 'historical training/replication', 29011623, 34816, 1, 'CC BY-NC', 'READY_HISTORICAL_TRAINING_SOURCE')
)
SELECT *
FROM candidate_details
ORDER BY priority;

WITH birdflow_independence (
    priority,
    species,
    train_tracking_intervals,
    test_tracking_intervals,
    interpretation
) AS (
    VALUES
        (1, 'Bald Eagle', 0, 0, 'banding-only focal validation'),
        (2, 'Long-billed Curlew', 6777, 2905, 'bird/tag overlap audit required'),
        (3, 'Turkey Vulture', 6738, 2900, 'bird/tag overlap audit required'),
        (4, 'Broad-winged Hawk', 3844, 1650, 'insufficient coverage and overlap audit required')
)
SELECT *
FROM birdflow_independence
ORDER BY priority;

-- Evidence source: docs/research/M8_BALD_EAGLE_PAIR_AUDIT.json
SELECT
    2212 AS downloaded_event_rows_all_taxa,
    1813 AS target_species_event_rows,
    399 AS non_target_event_rows_excluded,
    1801 AS candidate_event_rows,
    7 AS eligible_birds,
    86 AS weekly_targets,
    1.0 AS raster_support_rate,
    52 AS raster_bands,
    0 AS uncertainty_ordering_violations;

WITH bald_eagle_quality_checks (
    sort_order,
    quality_check,
    status,
    evidence
) AS (
    VALUES
        (1, 'Movebank raw freeze', 'PASS', '7 CSV files; 2,212 post-release rows across all taxa'),
        (2, 'Exact taxon reconciliation', 'PASS', '1,813 Bald Eagle rows; screen count matched exactly'),
        (3, 'Tracking eligibility', 'PASS', '7 birds with at least 10 ISO weeks; 1,801 candidate events'),
        (4, 'Weekly target freeze', 'PASS', '86 real observations across 7 birds; no interpolation'),
        (5, 'Raster structure', 'PASS', '3 products; 52 bands; EPSG:8857; identical 27 km grids'),
        (6, 'Uncertainty ordering', 'PASS', '2,109,104 finite cells; 0 lower/median/upper violations'),
        (7, 'Candidate event support', 'PASS', '1,801 of 1,801 candidate events supported'),
        (8, 'Weekly target support', 'PASS', '86 of 86 weekly targets supported'),
        (9, 'Credential serialization', 'PASS', 'Movebank and eBird credentials absent from manifests'),
        (10, 'Scientific status', 'READY_FOR_BIRDFLOW_REBUILD', 'Prior, tokenizer, and paired model evaluation remain')
)
SELECT *
FROM bald_eagle_quality_checks
ORDER BY sort_order;
