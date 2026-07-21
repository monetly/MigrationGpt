# MigrationGPT

**Evidence-traced bird migration trajectory prediction with telemetry, eBird/BirdFlow priors, and selective cross-species transfer.**

MigrationGPT is a research codebase for low-data, next-location prediction of migratory birds. The current publication track converts telemetry locations into a deterministic hierarchical spatial vocabulary, trains a causal Transformer over coarse and fine spatial tokens, injects tracking-free seasonal information derived from eBird Status and Trends through BirdFlow, and selectively transfers representations learned from other species.

This repository contains the modeling code, frozen experiment protocols, machine-readable evidence reports, and an *Ecological Informatics* manuscript draft. It is research software, not an operational wildlife-forecasting service.

![MigrationGPT system overview](docs/diagrams/previews/03_overall_architecture.png)

## Current evidence

The strongest supportable claim is intentionally narrow:

> In a frozen four-training-bird Bald Eagle setting, the selected cross-species pretraining recipe improved conditional fine-scale next-location log loss over the M8 tracking-free BirdFlow baseline, and the locked candidate reproduced that improvement in one independent archived NYSDEC Argos cohort.

Positive values below are comparator NLL minus candidate NLL, so positive values favor the candidate.

| Evidence layer | Frozen question | Main S2 NLL result | Status |
|---|---|---:|---|
| M9c mechanism ablation | Does genuine source sequence order outperform a within-segment shuffled control with the same S2 marginals? | `+0.05718`; 6/6 birds; 95% bootstrap CI `[0.02168, 0.10132]`; one-sided exact sign-flip `p=0.015625` | Passed |
| M9d source expansion | Does the selected three-source recipe outperform the M8 comparator on development birds? | `+0.41163`; 6/6 birds; CI `[0.27651, 0.56208]`; `p=0.015625` | Passed; `all_three` locked |
| M10b external confirmation | Does the locked candidate outperform M8 in the independent NYSDEC Argos cohort? | `+0.28145`; 36/53 birds; CI `[0.14620, 0.43433]`; exact one-sided sign-test `p=0.00633` | All frozen confirmation gates passed |

The external cohort contained 53 birds, 4,794 weekly observations, and 4,471 non-duplicated next-week transitions. Exact raw individual-ID, event-ID, and timestamp-coordinate overlap with the M8 Bald Eagle study was zero.

These results do **not** establish that species diversity itself caused the improvement: the equal-size diversity control was negative (`-0.06438`, CI `[-0.15521, 0.01775]`). They also do not establish future-time validation, multi-study or global generalization, improved geographic error, or improved calibration. External S2 expected calibration error increased by `0.04628` even though NLL and top-1 accuracy improved.

For the full audit trail, see the [publication readout](docs/research/M9_M10_PUBLICATION_READOUT.md), [compact evidence record](docs/research/M9_M10_PUBLICATION_EVIDENCE.json), and [manuscript evidence map](paper/ecological_informatics/EVIDENCE_TRACEABILITY.md).

## How eBird improves the predictor

eBird data are not treated as individual telemetry tracks. MigrationGPT uses eBird Status and Trends products through BirdFlow as population-level seasonal information:

1. Weekly eBird abundance and movement products are projected onto the same coarse spatial vocabulary used by the telemetry model.
2. Current-week abundance, target-week abundance, transition entropy, and stay probability become continuous context features.
3. The projected next-cell distribution enters the coarse-token logits as a soft prior; it is never a hard geographic mask.
4. Optional population- and flow-consistency losses compare aggregated multi-bird predictions with BirdFlow abundance and transition distributions.
5. Cross-species telemetry pretraining transfers the shared Transformer and fine-location pathway while preserving the target model's BirdFlow-specific coarse pathway.

This separation is important: BirdFlow supplies tracking-free population structure, while individual telemetry supplies the autoregressive sequence target.

## Method at a glance

### Deterministic hierarchical geography

The current paper track uses a training-only fitted, approximately equal-area grid based on `sin(latitude)` and longitude. Each location is encoded as:

- `S1`: one of 256 coarse cells;
- `S2`: one of 256 residual cells conditional on `S1`;
- `(S1, S2)`: one of 65,536 uniquely decodable geographic cells.

Coordinates outside the frozen training domain are rejected or explicitly reported rather than silently clipped. The older learned binary-spherical-quantization tokenizer remains in the codebase for checkpoint compatibility and historical experiments.

### Hierarchical causal prediction

The trajectory model factorizes the next location as

```text
P(S1_next, S2_next | history)
= P(S1_next | history, BirdFlow)
  × P(S2_next | S1_next, history)
```

The implementation provides three training stages:

1. telemetry-only hierarchical next-token prediction;
2. BirdFlow continuous context plus a learned soft S1 prior;
3. population-abundance and transition-flow consistency losses across birds.

The current low-data transfer experiments pretrain selected shared/fine parameters on source species, copy only the frozen parameter groups, and then fine-tune inside an unchanged target-species shell.

### Evaluation and evidence controls

Experiments use bird-level splits, leave-one-bird-out temperature fitting where specified, multiple technical seeds, equal-bird inference, bootstrap confidence intervals, and exact small-sample tests. Protocol JSON files freeze inputs, hashes, endpoints, thresholds, data firewalls, and stopping rules before the corresponding scoring step.

## Repository map

```text
MigrationGpt/
├── src/
│   ├── models/                  # spatial tokenizer, predictor, BirdFlow prior, rollout
│   ├── evaluation/              # trajectory, occupancy, calibration, and ecological metrics
│   └── pre_process/             # telemetry cleaning and resampling
├── scripts/                     # data, training, evaluation, audit, and milestone entry points
├── configs/                     # frozen M6–M10 protocols and experiment contracts
├── tests/                       # model, data-firewall, evaluator, and evidence tests
├── docs/
│   ├── diagrams/                # editable architecture diagrams and exports
│   └── research/                # registries, protocols, manifests, and result reports
└── paper/ecological_informatics # Elsevier template, manuscript source, PDF, and evidence map
```

Useful entry points:

- [Project guide](docs/PROJECT_GUIDE.md)
- [Hierarchical spatial encoding](docs/KRONOS_SPATIAL_ENCODING.md)
- [Trajectory prediction pipeline](docs/TRAJECTORY_PREDICTION.md)
- [Ecological evaluation](docs/ECOLOGICAL_EVALUATION.md)
- [Dataset registry](docs/research/DATASET_REGISTRY.md)
- [Milestone provenance policy](docs/research/MILESTONE_PROVENANCE_POLICY.md)
- [Manuscript package](paper/ecological_informatics/README.md)

## Installation

The recorded development runtime is Python 3.10. The pinned requirements reflect the GPU research environment; `flash-attn` and `bitsandbytes` require a compatible PyTorch/CUDA setup. CPU is sufficient for many unit tests and report-generation steps, but full training is intended for a CUDA machine.

```bash
git clone https://github.com/monetly/MigrationGpt.git
cd MigrationGpt

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install pytest
```

On Windows, use WSL or replace the activation command with the appropriate PowerShell command.

## Verify the code

Run the test suite from the repository root:

```bash
python -m pytest -q
```

Focused checks are useful while developing:

```bash
python -m pytest -q tests/test_kronos_spatial.py
python -m pytest -q tests/test_trajectory_predictor.py
python -m pytest -q tests/test_m9_m10_publication_evidence.py
```

## Reproduce the locked evidence

Large checkpoints, raw telemetry, derived Parquet files, and eBird products are deliberately excluded from Git. After restoring the locally licensed artifacts at the exact paths and hashes recorded by the protocols, the two development analyses can be regenerated without retraining:

```bash
python scripts/run_m9c_mechanism_ablation.py --analysis-only --device cpu
python scripts/run_m9d_multisource_pretraining.py --analysis-only --device cpu
```

The locked M10b external score is reproduced with:

```bash
python scripts/run_m10_external_confirmation.py \
  --protocol configs/m10b_argos_external_confirmation_protocol.json \
  --score \
  --statistical-amendment docs/research/M10B_BLINDED_STATISTICAL_AMENDMENT.json \
  --report-path docs/research/M10B_EXTERNAL_CONFIRMATION.json
```

These commands verify every frozen input record before analysis. A hash mismatch is a hard failure. Full retraining is substantially more expensive; use the M9c and M9d protocol files as the authoritative source for seeds, model sizes, transfer prefixes, protected parameters, and data-firewall rules.

## Data and licensing

The Git repository distributes code, configuration, aggregate evidence, and the manuscript—not restricted eBird raster products or large model/data artifacts. Obtain each source from its official provider and follow its citation and reuse terms.

Key external sources include:

- [eBird Status and Trends Data Version 2023](https://doi.org/10.2173/WZTW8903) and its product terms;
- [BirdFlow](https://doi.org/10.1111/2041-210X.14052);
- [NYSDEC Raptor Tracking data](https://doi.org/10.5441/001/1.s65q50j0);
- additional Movebank and Dryad telemetry sources listed in the [dataset registry](docs/research/DATASET_REGISTRY.md).

Do not commit eBird access keys, provider-restricted products, or unpublished identifiers. Before manuscript submission, the required eBird disclaimer and source-specific acknowledgements must be copied from the current official terms by the authors.

## Manuscript

The current English draft uses Elsevier's official `elsarticle` Harvard template:

```bash
cd paper/ecological_informatics
latexmk -pdf -interaction=nonstopmode -halt-on-error migrationgpt_manuscript.tex
```

The draft contains placeholders for author details, funding, CRediT roles, archival DOI, and final data-use language. It should not be submitted until the author checklist in the [manuscript README](paper/ecological_informatics/README.md) is complete and the frozen analyses have been replayed or independently audited in a clean environment.

## Legacy path

The original Qwen + H3 language-model workflow is still available through `scripts/train.py`, `scripts/inference.py`, and the preprocessing utilities. It is retained for historical reproduction and exploratory perplexity analysis. The M9–M10 publication evidence described above comes from the hierarchical trajectory-prediction pipeline, not from the legacy Qwen perplexity workflow.
