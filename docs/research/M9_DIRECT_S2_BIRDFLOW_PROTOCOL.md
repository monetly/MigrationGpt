# M9 direct-S2 BirdFlow development protocol

## Decision carried forward from M8

M8 established a cohort-specific improvement in coarse S1 token NLL at the
four-training-bird budget, while S2 did not improve. The result is now prior
knowledge: the seven M8 external birds and all of their token outcomes are
forbidden for M9 model selection, calibration, stopping, or debugging.

M9 first tests the narrowest mechanism suggested by that result. It keeps the
M8 tracking-free BirdFlow checkpoint, S1 prior, Transformer weights, tokenizer,
training subsets, seeds, and optimization unchanged, and adds only a
target-week conditional BirdFlow prior to the S2 logits. This phase is named
`M9-direct-S2`; reliability gating and Stage 3 group losses remain later,
separate experiments.

This document is a development protocol, not an external-validation freeze.
No new external cohort may be scored until the implementation, development
selection, artifact hashes, analysis code, and success rules have been frozen
in a new method/training commit chain.

## Fine-prior construction

Every cell center in the portable tracking-free BirdFlow archive is encoded by
the already frozen deterministic 256 x 256 Kronos geographic tokenizer. For
species `g`, target week `w`, coarse token `c`, and fine token `f`, define

```text
q2(f | c, w, g) =
    sum BirdFlow abundance mass of cells encoded as (c, f)
    ------------------------------------------------------
    sum BirdFlow abundance mass of cells encoded with c
```

The construction uses target-week abundance only. It does not use a Movebank
coordinate, external label, manipulation field, or post-M8 error. It preserves
the existing M8 S1 abundance/transition mixture without modification.

Each supported `(species, week, S1)` row must be finite, nonnegative, and sum
to one within `1e-6`. After conditional normalization, apply the inherited M8
uniform background mixture exactly once:

```text
q2_smoothed = 0.95 * q2 + 0.05 / 256
```

This prevents an eBird zero cell from becoming an irreversible zero-probability
individual prediction. A structurally unsupported S1 row is represented by the
exact uniform S2 distribution; because its log-probability is constant across
S2, it has zero effect on the softmax. Silent clipping, nearest-row lookup, and
using another week as a fallback are forbidden. The projection must conserve
weekly abundance mass and record source/tokenizer/artifact SHA-256 hashes.

## Direct S2 intervention

The frozen M8 S2 logits are changed only as follows:

```text
z2'(f) = z2(f) + beta * log q2_smoothed(f | next_S1, target_week, species)
```

Teacher-forced token scoring selects the row with the target S1 because the
existing factorization already evaluates `P(S2 | target S1, history)`.
Autoregressive rollout must instead select the row after sampling the next S1;
it may never inspect the target S1. `beta=0` must reproduce the M8 logits
exactly. S1 logits and probabilities must be bitwise identical between the two
arms before calibration.

The intervention is inference/calibration only for M9-direct-S2. Transformer
weights are not updated. This avoids confounding the test with retraining and
allows every baseline/direct-prior pair to share the exact checkpoint weights.

## Development-only calibration

The same six M8 development calibration birds are the only labels used. For
each budget and seed, the baseline arm retains its frozen M8 S1/S2 temperatures.
The direct-S2 arm fits one nonnegative `beta` by minimizing
equal-bird-weighted S2 cross-entropy over the six calibration birds. Both S1 and
S2 temperatures remain unchanged, so beta is the only arm difference.

The deterministic bound is `beta in [0, 0.25]`. Optimization uses a bounded
logistic parameterization with float64 LBFGS, strong-Wolfe line search,
learning rate 0.25, and at most 100 iterations. The two closed-boundary
candidates are evaluated explicitly. Exact objective ties within `1e-12`
select the smaller beta.

As a stability diagnostic, refit beta six times while leaving out one
calibration bird. These leave-one-bird-out fits are reported, not used to
select a favorable subset.

## Experiment matrix and decision rule

The paired matrix is four tracking budgets (4, 8, 12, 20), five seeds
(42-46), and two arms:

- `m8_s1_birdflow`: unchanged calibrated M8 tracking-free BirdFlow checkpoint.
- `m9_direct_s2_birdflow`: the identical checkpoint plus the conditional S2
  prior and development-fitted S2 calibration parameters.

The machine-readable matrix and all gates are in
`configs/m9_direct_s2_birdflow_protocol.json`. The matrix contains 40 derived
checkpoint evaluations. The four-bird budget is the primary development
screen; all other budgets are reported and cannot replace it after results are
known.

The method advances to a new external freeze only when all of the following
hold on development calibration data. Metrics and paired bird effects are
first averaged across the five seeds within budget. For each leave-one-out
bird, the stability value is the median fitted beta across the five seeds:

1. Equal-bird mean S2 NLL improvement is positive at the four-bird budget.
2. At least four of six calibration birds have positive paired S2 NLL effects.
3. The mean joint S1+S2 NLL improvement is positive.
4. S1 logits are bitwise identical and S1 metrics are numerically identical.
5. S2 Top-1 does not decline by more than 0.01 and ECE-15 does not worsen by
   more than 0.02.
6. At least four of six leave-one-bird-out fits choose `beta > 0`.

Failure is informative. If the method does not pass, beta is set to zero and
the next isolated experiment is increased tracking-data/pretraining, not
post-result editing of this prior.

## Reporting and future external validation

Report S1 NLL, S2 NLL, joint NLL, Top-1, Brier, ECE-15, target probability,
and decoded geodesic error, always averaging tokens/seeds within bird before
the equal-bird estimand. Report all budgets and all six leave-one-bird-out
fits. Do not describe the six calibration birds as an external test.

If the development gate passes, freeze the projection, derived checkpoint
matrix, evaluator, and analysis before acquiring or opening a genuinely new
external cohort. The already observed M8 external birds may appear only as
historical context and cannot be reused for the M9 success decision.
