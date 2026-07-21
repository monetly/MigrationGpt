# Manuscript evidence traceability

This map links the paper's quantitative and boundary claims to the frozen repository evidence. It is an author/reviewer audit aid, not a substitute for the manuscript or supplementary material.

| Manuscript claim | Frozen evidence | Fields or sections used |
|---|---|---|
| Four target training birds; six development calibration birds | `docs/research/M8_BALD_EAGLE_COHORT_AUDIT.json` | `split.training_birds`, `split.calibration_birds`, `split.nested_training_subsets.4`, `split.training_budget_profiles.4` |
| Target development: 2,662 weekly rows and 26 birds | `docs/research/M8_BALD_EAGLE_COHORT_AUDIT.json` | `weekly_profile.development` |
| Equal-area hierarchical grid and 65,536 cells | `docs/research/M8_BALD_EAGLE_GEOGRAPHIC_TOKENIZER_CONTRACT.json` | `grid` |
| BirdFlow: 896 cells and 52 weeks | `docs/research/M8_BALD_EAGLE_BIRDFLOW_REBUILD.json` | `qa.active_cells`, `qa.unique_weeks` |
| Source admissions and license boundaries | `docs/research/M9B_CROSS_SPECIES_PRETRAINING_AUDIT.json`; `docs/research/M9D_SOURCE_ADMISSION_AUDIT.json` | source profiles, DOI records, `license_evidence` |
| All-three arm: 5,225 rows, 112 birds, 207/48 train/validation windows | `docs/research/M9D_BALANCED_SOURCE_AUDIT.json` | `arms[arm=all_three].profile` |
| Genuine source order vs shuffle: S2 NLL +0.05718, 6/6, CI and p-value | `docs/research/M9C_MECHANISM_ABLATION.json` | `contrasts.genuine_vs_shuffled.summary.s2_nll` |
| Shuffle preserved within-segment S2 marginals and changed 53.0% of rows | `docs/research/M9C_SHUFFLED_SOURCE_AUDIT.json` | `audit` |
| Shared-only and fine-only mechanism effects | `docs/research/M9C_MECHANISM_ABLATION.json` | `contrasts.shared_only_vs_random_birdflow`; `contrasts.fine_only_vs_random_birdflow` |
| No supported BirdFlow-by-transfer S2 interaction | `docs/research/M9C_MECHANISM_ABLATION.json` | `birdflow_interaction.summary.s2_nll` |
| All-three development effect: S2 NLL +0.41163 and selection | `docs/research/M9D_MULTISOURCE_DEVELOPMENT.json` | `arm_contrasts_vs_m8.all_three`, `selected_prospective_arm` |
| Size-matched diversity control: S2 NLL -0.06438 | `docs/research/M9D_MULTISOURCE_DEVELOPMENT.json` | `diversity_control.summary.s2_nll` |
| GPS feasibility stop at 7 eligible birds, before scoring | `docs/research/M10_EXTERNAL_COHORT_AUDIT.json` | `status`, `quality`, `model_scoring_started` |
| Argos cohort: 53 birds, 4,794 weekly rows, 4,471 transitions | `docs/research/M10B_EXTERNAL_COHORT_AUDIT.json` | `quality` |
| No exact overlap with the M8 study | `docs/research/M10B_EXTERNAL_COHORT_AUDIT.json` | `independence` |
| External S2 NLL +0.28145, 36/53, CI and exact sign-test p-value | `docs/research/M10B_EXTERNAL_CONFIRMATION.json` | `summary.s2_nll` |
| External S1, joint, top-1, and ECE effects | `docs/research/M10B_EXTERNAL_CONFIRMATION.json` | `summary.s1_nll`, `summary.joint_nll`, `summary.s2_top1`, `summary.s2_ece` |
| Blinded internal statistical amendment | `docs/research/M10B_BLINDED_STATISTICAL_AMENDMENT.json` | complete artifact, especially `result_disclosure_state` and `single_permitted_change` |

The compact source of truth for the final claim boundary is `docs/research/M9_M10_PUBLICATION_EVIDENCE.json`; the human-readable synthesis is `docs/research/M9_M10_PUBLICATION_READOUT.md`.
