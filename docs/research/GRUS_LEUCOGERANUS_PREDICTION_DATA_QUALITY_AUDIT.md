# Grus leucogeranus prediction artifact data-quality audit

> Follow-up: the separate experiment documented in
> `docs/research/GRUS_TRANSFORMER_PREDICTION_READOUT.md` now performs genuine
> frozen-Transformer inference with an occurrence-only prior. The findings
> below continue to apply to the original BirdFlow-only artifact set.

## Intended use and decision

The four supplied artifacts were considered for use as an additional
cross-species prediction result in the Ecological Informatics manuscript:

- `data/inference/grus_leucogeranus_prediction/grus_leucogeranus_trajectory_predictions.csv`
- `data/inference/grus_leucogeranus_prediction/grus_leucogeranus_prediction_summary.json`
- `data/inference/grus_leucogeranus_prediction/Grus_leucogeranus_birdflow_prior.npz`
- `scripts/run_grus_leucogeranus_prediction.py`

They are **admissible only as artifact-level pipeline-portability evidence**.
The CSV and JSON are internally complete and demonstrate that the weekly
prior/rollout interfaces can be instantiated for a fourth species. They are not
admissible as held-out accuracy evidence or as a test of the MigrationGPT
transfer effect because the experiment has critical evaluation leakage, does
not run the transfer model, reports a distance metric that is inconsistent with
its recorded point prediction, and is substantially worse than persistence.

## Dataset and grain

The prediction CSV contains 170 rows from seven tracked Siberian Cranes. Its
intended grain is one selected location per individual and ISO week, including
the initial location used to seed each rollout. There are no nulls, exact row
duplicates, or duplicate `(individual_id, week_index)` keys. Latitude,
longitude, and non-negative distance domains are valid.

The summary JSON reports seven birds, 170 rows, pooled mean error
584.8931 km, and pooled median error 583.0196 km. Those row counts and pooled
statistics exactly reproduce from the CSV's `error_km` column.

## Findings

### 1. Evaluation tracking data are included in prior construction

**Severity: Critical. Confidence: high.**

`Grus leucogeranus_combined.csv` contains 22,150 rows. An exact join on
individual identifier, timestamp, latitude, and longitude shows that all
19,473 rows of `Grus leucogeranus_sc.csv` are present in the combined table.
Consequently, 87.91% of the observations used to fit the reported tokenizer
domain and weekly prior come from the same seven individuals later treated as
evaluation birds.

This violates the independence required for an external or held-out
prediction claim. It also means the reported result cannot be described as a
tracking-free BirdFlow evaluation.

**Required remediation:** construct and freeze the prior and tokenizer domain
without any event, individual, timestamp-coordinate pair, or derived location
from the seven evaluation birds. Record exact identifier and
timestamp-coordinate overlap audits before evaluation.

### 2. The transition tensor is not a history-conditioned movement flow

**Severity: High. Confidence: high.**

For week `w`, the script constructs:

```text
outer(abundance[w], abundance[w + 1])
```

and then normalizes every source-S1 row. Algebraically, every normalized row is
the same next-week marginal abundance distribution. The resulting
`P(S1_next | S1_current, week)` is independent of `S1_current`; it is not an
estimated individual or population transition flow.

The rollout therefore samples weekly population locations rather than learning
movement conditioned on the current location. It also does not load or execute
the MigrationGPT Transformer or any cross-species-pretrained checkpoint.

**Required remediation:** either use a genuine tracking-free BirdFlow
transport matrix projected into the frozen S1 vocabulary, or describe the
artifact as a weekly abundance baseline. A new-species result intended to
support this manuscript must evaluate the frozen transfer model or a clearly
defined transfer component.

### 3. Recorded coordinates and reported errors describe different estimands

**Severity: High. Confidence: high.**

`pred_latitude` and `pred_longitude` are arithmetic means of 50 sampled
coordinates. `error_km` is the mean of the 50 sample-wise great-circle
distances. It is not the great-circle distance from the recorded mean
coordinate to the target.

Recomputing error from the recorded point gives pooled mean 426.81 km and
median 428.36 km, versus 584.89 km and 583.02 km in `error_km`. The row-wise
discrepancy has mean 158.08 km and maximum absolute value 564.61 km.

**Required remediation:** choose one estimand and name it explicitly:

- point prediction: use a spherical mean or medoid and report its distance; or
- predictive distribution: retain samples and report expected distance,
  coverage, calibration, and a proper scoring rule.

Do not attach an expected sample loss to a different point coordinate.

### 4. The initial conditions are counted as prediction steps

**Severity: Medium. Confidence: high.**

Seven `week_index = 1` rows are initial observations used to seed the rollout,
not out-of-sample predictions. They nevertheless enter the 170-row prediction
count and aggregate errors. The decoded initial location is a representative
cell coordinate rather than the observed starting coordinate, so even these
seed rows have non-zero error.

**Required remediation:** evaluate only transitions after the initial
condition and report 163 forecast steps, with bird-level aggregation as the
inferential unit.

### 5. The claimed S1-centre S2 code and the executed code disagree

**Severity: High. Confidence: high.**

The script comment states that the centre fine cell is `S2 = 136`, but the
rollout creates `fine_tensor = 8`. In the repository's row-major `16 x 16`
fine grid, `(8, 8)` corresponds to 136. This changes every decoded coordinate.

**Required remediation:** use the tokenizer's explicit cell-centre operation or
the verified centre ID 136, and add an encode-decode round-trip test.

### 6. The result fails the relevant simple baseline

**Severity: Critical for a success claim. Confidence: high.**

After excluding the seven initial rows, the reported rollout has pooled mean
error 600.79 km and median error 588.98 km. One-step geographic persistence on
the same 163 transitions has mean error 149.96 km and median error 4.42 km.
The equal-bird mean of per-bird median errors is 602.67 km for the rollout and
4.91 km for persistence.

The supplied output therefore cannot support a claim of successful weekly
trajectory prediction.

### 7. A leakage-free occurrence-only rebuild would change the supported domain

**Severity: High. Confidence: high.**

Removing all evaluation-tracking rows leaves 2,677 occurrence records from 135
identifiers. Their bounding box reaches 50.2431 degrees north and 124.9961
degrees east, whereas the tracked birds reach 69.3167 degrees north and
145.7966 degrees east. Five of the 170 selected weekly locations lie outside
the occurrence-only bounding box, and the northern migration phase lacks
direct occurrence support in this input.

This does not make a leakage-free experiment impossible, but the spatial domain
and out-of-support policy must be fixed independently before scoring.

## Publication consequence

The artifacts can be included in the manuscript as a fourth-species
pipeline-portability case study. The supported endpoint is successful
instantiation and internal consistency of the species-conditioned weekly
preprocessing, prior serialization, rollout, CSV, JSON, NPZ, and replay-script
interfaces. The manuscript must keep this evidence layer separate from the
locked Bald Eagle conditional-S2 effect and must not count it as held-out
accuracy validation or use the reported distance summaries as evidence of
predictive improvement.

A publishable Siberian Crane experiment would require:

1. a tracking-free prior and tokenizer domain frozen before telemetry scoring;
2. zero individual, event, and timestamp-coordinate overlap;
3. a true BirdFlow transition or an accurately named abundance baseline;
4. execution of the frozen model component whose transfer claim is being
   tested;
5. prediction-only rows and bird-level evaluation;
6. coordinate-consistent metrics, uncertainty metrics, and persistence and
   BirdFlow-only comparators; and
7. a prespecified pass/fail rule before reading the seven-bird result.
