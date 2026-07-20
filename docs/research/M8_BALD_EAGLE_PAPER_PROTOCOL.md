# M8 Bald Eagle performance-unseen external validation protocol

This protocol freezes the M8 design before the first Bald Eagle model score is
generated. It turns the current pair audit into a paper-usable prospective
external validation, while keeping the scientific claim narrower than the data.

## Claim and cohort

The primary question is whether the tracking-free BirdFlow prior improves
token-level geographic prediction relative to the same observation-only model.
The primary test population is the seven post-release birds that already passed
the frozen validity, ten-ISO-week, and raster-support gates.

This is a mixed tracked cohort: matched deployment metadata record four birds as
manipulation_type=none and three as reintroduction.
Therefore the primary estimand is explicitly cohort-specific. It cannot be
reported as an effect for general wild Bald Eagles or for the annual cycle.
The four metadata-recorded non-manipulated birds form a pre-specified descriptive
sensitivity subset; they are not a substitute primary population selected after
results are known.

The test observations were previously accessed only for species-pair selection,
mechanical quality filtering, minimum-week eligibility, and raster-support
checking. No Bald Eagle control/treatment score has been generated. The correct
description is therefore “performance-unseen prospective external validation,”
not “completely untouched data.”

## Physical data firewall

All target-species individuals present in the frozen post-release Movebank
download are excluded from development as whole birds. This includes the eighth
active bird that did not meet the ten-week test threshold. Reusing an earlier
location from any of these birds is forbidden. Tag reuse also triggers
exclusion.

Development events must be strictly earlier than
2026-04-15T00:00:00Z. The interval from April 15 through April 16 is
quarantined because the exact publication time is unavailable. External test
events begin at 2026-04-16T00:00:00Z; the current weekly artifact already has
no earlier target.

Eligible development birds need at least ten unique ISO weeks. Calibration uses
max(4, ceil(20%)) eligible birds ranked by a frozen identifier-only SHA-256
rule; the remainder train. The experiment stops before training unless at least
12 training and 4 calibration birds remain. Development and test are written to
separate parquets. Training and calibration commands are never given the test
path, rather than relying on runtime ID filtering.

Each week contributes the real observation nearest Thursday 12:00. No
interpolation, state label, or derived movement classification is allowed.
ISO week 53 is dropped and reported in development and is a hard failure in the
external test; it may never be silently wrapped to BirdFlow week 1.
Every non-consecutive ISO-week adjacency starts a new trajectory segment.
Training windows may never cross a segment boundary.

## Tracking-free BirdFlow and geographic tokens

BirdFlow is rebuilt from the frozen eBird Status and Trends 2023 Bald Eagle
products at 150 km for 52 weeks. The LOO parameter row has zero Bald Eagle
tracking train and test intervals. The fixed weights are observation 1.0,
entropy 0.001443, distance 0.008658, distance power 0.2, learning rate
0.1, 600 steps, and seed 17.

Before method freeze, preprocessing must be rerun in an independent candidate
directory without overwriting the frozen HDF5. The rerun accepts `EBIRDST_KEY`
or maps `EBIRD_API_KEY` to it only inside the child environment. Every HDF5
group, dataset, attribute, shape, dtype, and canonical value digest must match;
the sole exception is `/metadata/birdflow_preprocess_date`, whose `|S10` run
date must remain a valid nondecreasing ISO date with identical path, shape,
dtype, and attributes. Credentials may never be written to an audit, log, or
repository file.

The tokenizer domain is fit only from the portable BirdFlow support in the
frozen equal-area CRS, with 5% padding. It is a 256×256 joint grid represented by
256 S1 and 256 S2 tokens. Every joint token must pass exact
encode→decode→encode roundtrip; tracking and BirdFlow paths must agree; an
out-of-domain coordinate stops the experiment. Decoding may introduce only
within-cell quantization error and may never exceed the cell’s geometric
center-to-corner bound.

The M7b repair is transferred without Bald Eagle tuning: abundance/transition
weight 0.5, uniform background mixture 0.05, fixed log-prior scale
0.04858735157374206, and maximum relative logit range 0.5. NaN, infinite,
negative, all-zero rows, and silent transition fallbacks are hard failures. The
11,046 structurally absent source-S1/week rows are handled explicitly: save a
fallback mask, substitute the next-week unsmoothed abundance row, then apply the
5% uniform mixture exactly once.

## Paired predictor experiment

Architecture and optimization are inherited verbatim from the frozen M7b
configuration: four 256-dimensional transformer layers, eight heads, 1024
feed-forward width, dropout 0.1, 20 epochs, batch size 32, Adam-style learning
rate 0.0003, weight decay 0.01, and seeds 42–46. For every seed, common
control/treatment parameters start exactly equal. The checkpoint metric is
calibration predictive loss (S1 plus S2 cross-entropy); a strict improvement is
required, so exact ties retain the earliest epoch. Temperature calibration uses
the six development calibration birds only and fits one global S1 and one global
S2 temperature per budget/seed/arm by token-level cross-entropy, with bounds
[0.05, 20] and the frozen LBFGS procedure.

Tracking scarcity is manipulated with nested identifier-only subsets of 4, 8,
12, and all 20 training birds using subset seed 20260720. The 4-bird condition
is the primary scarcity budget; larger budgets and their trend are secondary.
After splitting at missing weeks, the frozen 4/8/12/20-bird budgets contain
14/32/53/86 valid predictor windows respectively, and every nominal training
bird contributes at least one window. Any drift from these counts is a hard
pre-training failure.

All 40 checkpoints (four budgets × five seeds × two arms) are frozen before any
external score is opened. Each external bird receives one deterministic continuous gap
at 1, 2, 4, and 8 steps using mask seed 20260719. The right anchor never enters
the scoring prefix. Earlier hidden tokens are teacher-forced only as required by
the causal factorization. Partial seed or bird results cannot be reviewed.

The executable freeze is a three-commit chain. Commit A contains all method
sources, frozen protocols, audits, and tests. Its child B changes only the
method-freeze manifest and seals A. After all 40 development-only checkpoints
are calibrated, B's child C changes only the training-freeze manifest and seals
the complete checkpoint matrix. The external test parquet may be opened only
after C is committed and the worktree is clean.

## Inference and reporting

The primary estimand, evaluated at the frozen 4-training-bird budget, is the
equal-bird-weighted mean S1 NLL difference, observation-only minus BirdFlow.
Seed and the 15 frozen hidden tokens are first averaged within bird. The report
includes all seven paired bird effects, a 10,000-replicate bird-cluster
equal-tailed percentile bootstrap interval, and exact enumeration of all 128
sign flips. The sign-flip statistic is the arithmetic mean of the seven bird
effects. The one-sided p-value counts permuted means greater than or equal to the
observed mean and divides by 128; the two-sided version applies the same inclusive
rule to absolute means. Exhaustive enumeration uses no plus-one correction. The
exact one-sided sign-flip test is primary; the bootstrap is the effect interval.
The bootstrap uses seed 20260718, resamples seven birds with replacement 10,000
times, recomputes the full equal-bird estimand, and reports the 2.5th and 97.5th
percentiles.
This four-bird overall S1 NLL endpoint is the sole confirmatory endpoint. Top-1,
Brier, ECE-15, horizon effects, larger training budgets, and manipulation strata
are secondary or descriptive.

The pre-specified positive decision requires positive mean NLL improvement and
one-sided exact sign-flip p ≤ 0.05, plus equal-bird paired-bootstrap
non-inferiority bounds of 0.02 for Top-1, Brier, and ECE. ECE is recomputed
inside every resampled replicate. A zero or negative result is still a
paper-usable result of this locked validation and
must be reported without changing smoothing, scale, padding, gaps, or outcome
rules.

Power is a limitation, not a reason to hide the result. A rough cross-species
planning calculation from M7b suggests seven birds have 80% power only for an
effect around 0.164 NLL, far larger than the M7b point estimate of 0.0465. M8 can
therefore contribute rigorous cohort-specific external evidence, but cannot by
itself establish a small general Bald Eagle effect.

The machine-readable source of truth is
configs/m8_bald_eagle_paper_protocol.json.

Deterministic hashes in the derived data are pseudonyms, not anonymization.
Exact timestamps and coordinates remain gitignored; public release is limited
to aggregate results and code unless redistribution follows Movebank CC_BY_NC
terms and source governance.
