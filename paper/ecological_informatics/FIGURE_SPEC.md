# MigrationGPT M9–M10 paper figure specification

## 0. Publication-ready layout revision

This section supersedes any conflicting layout language later in the document.
Visible figure labels use scientific descriptions rather than internal run names
(`M8`, `M9c`, `M9d`, `M10b`, and `all_three`). Those identifiers remain only in
provenance and source-field documentation.

- **Figure 1:** a full-width development/evaluation panel uses two background
  regions: `Model development — external cohort inaccessible` and
  `Locked external evaluation — no adaptation or reselection`. Arrow labels
  state which information is transferred (`initialize S2 encoder`,
  `initialize S1 prior`, `fine-tune on 4 target birds`, and
  `select once on 6 development birds`). The only cross-firewall flow is
  `Frozen model applied once`. Panel B is titled `Predictor initialization and
  joint fine-tuning`; Panel C is an `Analysis and validation sequence`, not an
  evidence hierarchy.
- **Figure 2:** a Lambert azimuthal equal-area continental overview sits above
  six cohort maps. The overview uses categorical colors; occupancy uses a
  separate light-gray-to-dark-purple sequential scale. Natural Earth 1:110m
  country exteriors, country labels, north arrows, and projected-distance scale
  bars provide geographic reference. Target training, development, and
  external validation share one extent. Colorbar ticks report raw occupancy
  while color intensity uses a square-root normalization.
- **Figure 3:** the main figure has three panels only. Panel A displays two
  development-cohort estimands without connecting lines. Panel B uses a
  deterministic beeswarm for 53 external birds plus the equal-bird mean and
  95% interval. Panel C shows S1 guardrail and S2 primary NLL effects; Joint NLL
  is omitted because it is derived from S1 and S2. Available-transition and
  auxiliary-metric diagnostics move to Figure S3.
- **Figure 4:** the main figure separates (A) development-cohort component
  probes, (B) data-quantity and source-composition controls, and (C) bird-level
  equal-size composition effects. Filled circles denote pre-specified
  comparisons, open circles denote sensitivity analyses, and triangles denote
  exploratory analyses. The full eight-arm source comparison moves to Figure
  S4. All axes use the exact label `Mean bird-level ΔS2 NLL`.

### Revised captions

> **Figure 1. Selective-transfer study design.** Source pretraining initialized
> the S2 encoder and shared temporal components, while BirdFlow initialized the
> target S1 prior. The model was jointly fine-tuned on four target birds and
> selected once using six development birds. The external cohort was
> inaccessible during model development. After lock, the frozen model was
> applied once, without adaptation or reselection, to an independent Argos
> cohort of 53 birds and 4,794 weekly locations, yielding 4,471 valid prediction
> instances. Technical seeds were averaged within bird; birds were the
> inferential units.

> **Figure 2. Spatial coverage of source, development, and external cohorts.**
> Weekly locations were aggregated on the fitted 256 × 256 hierarchical
> equal-area grid and displayed in a North America-centred Lambert azimuthal
> equal-area projection. Natural Earth 1:110m country outlines provide
> geographic context. For bird \(i\) and cell \(c\),
> \(o_{ic}=n_{ic}/\sum_c n_{ic}\), and the displayed value is
> \(\bar{o}_c=N^{-1}\sum_i o_{ic}\); consequently, every bird contributes equal
> total mass and a cell unvisited by a bird contributes zero. Panels E–G share
> one spatial extent for direct cohort comparison. Colorbar ticks report
> untransformed \(\bar{o}_c\), while colors use \(\sqrt{\bar{o}_c}\)
> normalization. Cohorts are bird-disjoint; the map documents geographic
> domain shift but does not isolate geographic, environmental, observation, or
> trajectory-quality effects.

> **Figure 3. Bird-level transfer effects in development and locked external
> validation.** Effects are defined as
> \(\Delta\mathrm{NLL}=\mathrm{NLL}_{comparator}-\mathrm{NLL}_{transfer}\), so
> positive values favor transfer. (A) Two distinct development-cohort
> contrasts are displayed without connecting lines; each includes all six birds
> and an equal-bird mean with a 95% percentile bird-bootstrap interval. (B) S2
> effects for 53 independent Argos birds and the corresponding equal-bird mean
> interval. (C) External S1 guardrail and S2 primary NLL effects. Effects were
> first averaged over five technical seeds within bird; inference then treated
> birds as independent and used exact paired sign tests. No transition-level
> bootstrap or transition-count weighting was used.

> **Figure 4. Development-cohort transfer-component and source controls.**
> (A) Component probes in six development birds. Filled circles identify the
> pre-specified comparison, open circles identify sensitivity analyses, and the
> triangle identifies the exploratory interaction. (B) Full three-source,
> size-matched three-source, and equal-size composition contrasts separate the
> total transfer result from data-quantity and source-composition questions.
> (C) The six bird-level equal-size composition effects and their equal-bird
> mean. Intervals are 95% percentile bird-bootstrap intervals. The
> size-matched contrast is small and crosses zero, while the equal-size
> composition effects are heterogeneous and inconclusive; these development-only
> comparisons were not multiplicity-adjusted and do not establish a causal
> source-diversity mechanism.

> **Figure S3. External-effect diagnostics.** (A) External S2 effects versus
> available valid transitions per bird, shown as one open orange circle per
> bird. (B) Top-1 accuracy gain and ECE reduction in percentage points. Both
> axes are oriented so right is better. The archived artifact stores ECE as
> candidate minus comparator; the plotted ECE reduction is its negative. The
> observed negative value therefore denotes higher, not lower, ECE for the
> transfer model.

> **Figure S4. Development source-composition arms.** Eight source-pretraining
> arms are shown relative to the same target-only comparator. Source training
> window counts are annotations, not inferential weights. Intervals resample
> six development birds and the non-selected arms are sensitivity analyses.

Status: draft for author review  
Target manuscript: `migrationgpt_manuscript.tex`  
Target journal format: *Ecological Informatics*, two-column final layout  
Scope: figure design and data contracts only; this document does not authorize new
model fitting, external-data access, or new inferential claims.

## 1. Figure set and evidence boundary

The recommended main-text package contains four figures:

1. **Figure 1 — Study design and selective-transfer workflow**
2. **Figure 2 — Spatial coverage of source, target, and external cohorts**
3. **Figure 3 — Bird-level evidence for transfer**
4. **Figure 4 — Mechanism and source-composition analyses**

Recommended supplementary figures:

1. **Figure S1 — Seasonal Bald Eagle BirdFlow prior**
2. **Figure S2 — Seed-by-bird effect stability**
3. **Figure S3 — External-effect diagnostics**
4. **Figure S4 — Development source-composition arms**
5. **Figure S5 — Forecast trajectory ensembles** (deferred; requires new rollout
   outputs and ecological trajectory evaluation)

The main figures must support the manuscript's current narrow claim: selective
cross-species pretraining improved conditional fine-scale Bald Eagle next-location
prediction in the frozen four-target-bird setting and retained an S2 NLL advantage
in one independent archived Argos cohort.

The figures must not imply that the current evidence establishes:

- a causal effect of source-species diversity after controlling data volume;
- improved probability calibration;
- lower geographic distance error;
- better stopover, route, timing, or long-horizon trajectory behavior;
- prospective-in-calendar-time or broad ecological generalization.

## 2. Global statistical and visual conventions

### 2.1 Statistical unit and aggregation

- The inferential unit is the **bird**, not the transition and not the technical
  seed.
- For paired model effects, compute the metric difference within each
  seed-by-bird pair, then average the five seeds within bird.
- Summary means are equal-bird means.
- Display the frozen equal-bird percentile bootstrap 95% intervals.
- Development plots contain six bird-level observations. They must show every
  point; a box alone is insufficient.
- The external plot contains 53 bird-level observations. Transition counts may be
  retained for diagnostics but must not become statistical weights in the main
  effect.

### 2.2 Effect directions

Use the following plotted definitions:

| Metric | Plotted effect | Positive means |
|---|---|---|
| S1 NLL | comparator − candidate | candidate is better |
| S2 NLL | comparator − candidate | candidate is better |
| Joint NLL | comparator − candidate | candidate is better |
| S2 Top-1 | candidate − comparator | candidate is better |
| S2 ECE improvement | comparator − candidate | candidate is better |

The frozen M10b artifact stores S2 ECE as `candidate − comparator`, where positive
means worse calibration. Any plotted "ECE improvement" must therefore negate the
stored value and state this transformation in the caption and figure-data
provenance.

All signed-effect panels require a visible zero reference line.

### 2.3 Palette

Use an explicit color map; do not accept plotting-library defaults.

| Role | Color | Additional distinction |
|---|---|---|
| Transfer candidate / favorable effect | `#2F6B9A` | filled circle |
| M8 comparator / reference | `#7A7A7A` | open circle or dashed line |
| Unsupported, adverse, or cautionary result | `#D47443` | triangle or hatched/open fill |
| Neutral uncertainty and guides | `#B8BDC3` | thin line |
| Primary text | `#252A2E` | — |
| Secondary text/grid | `#687078` / `#D9DDE1` | — |

Spatial occupancy maps use a light-gray-to-dark-purple sequential scale that is
visually distinct from cohort colors. Signed heatmaps use a blue–orange
diverging scale centered exactly at zero. Do not use red–green semantics. Every
distinction that matters must also be carried by marker shape, open/filled marks,
labels, facets, or line style.

### 2.4 Typography and export

- Design at the final two-column width: approximately 180–190 mm.
- Minimum final text size: 7.5 pt; panel letters: 10–11 pt bold.
- Use the same sans-serif family across all figures.
- Keep white backgrounds and quiet gray grid lines.
- Export charts and workflow diagrams as PDF and SVG.
- Also export a 300 dpi PNG for manuscript preview; spatial raster panels may use
  450–600 dpi when needed.
- Do not place a narrative title inside the figure if the journal layout supplies
  it through the caption. Short neutral panel headers are allowed.
- Proposed implementation target:
  `scripts/visualize/generate_m9_m10_paper_figures.py`.
- Proposed output directory:
  `paper/ecological_informatics/figures/`.

Fixed output stems:

| Figure | Output stem |
|---|---|
| Figure 1 | `fig01_study_workflow` |
| Figure 2 | `fig02_cohort_spatial_coverage` |
| Figure 3 | `fig03_bird_level_evidence` |
| Figure 4 | `fig04_mechanism_and_sources` |
| Figure S1 | `figs01_birdflow_seasonality` |
| Figure S2 | `figs02_seed_bird_stability` |
| Figure S3 | `figs03_external_diagnostics` |
| Figure S4 | `figs04_source_composition_arms` |
| Figure S5 | `figs05_forecast_ensembles` |

## 3. Figure 1 — Study design and selective-transfer workflow

### Purpose

Explain the data firewall, the selectively transferred model components, and the
three-layer evidence sequence without requiring the reader to reconstruct the
method from prose.

### Surface and dimensions

- Static vector diagram.
- Full two-column width, approximately 190 mm × 105–115 mm.
- Three panels arranged left-to-right or as a 2+1 grid.

### Panel A — Data streams and firewalls

**Analytical question:** Which data sources influence pretraining, target
fine-tuning, development selection, and independent confirmation?

**Elements:**

1. Three source trajectory datasets:
   - American Woodcock;
   - Turkey Vulture;
   - Long-billed Curlew.
2. Bald Eagle target development:
   - 4 primary training birds, 337 weekly rows, 14 predictor windows;
   - 6 calibration/development birds used for checkpointing, calibration,
     ablation, and candidate selection.
3. Tracking-free population prior:
   - eBird Status and Trends 2023;
   - Bald Eagle BirdFlow;
   - 52 weeks and 896 active cells.
4. Independent confirmation:
   - NYSDEC Raptor Tracking;
   - Argos Doppler Shift;
   - 53 birds, 4,794 weekly observations, 4,471 transitions.

**Visual encoding:**

- Separate source, target-development, and external-test lanes.
- Use thick vertical firewall lines between development and external
  confirmation.
- Lock icons may mark method freeze, candidate selection, and external scoring,
  but icons must be simple vector symbols rather than decorative artwork.
- No arrow may run from the external cohort back into training, calibration, or
  candidate selection.

### Panel B — Hierarchical predictor and selective transfer

**Analytical question:** What information is transferred, and what remains
target-specific?

**Required sequence:**

`weekly coordinates → equal-area hierarchical tokenizer → S1 coarse token + S2
within-cell token → causal Transformer → p(S1) × p(S2 | S1)`

**Population-prior branch:**

`eBird weekly abundance → BirdFlow → projected target-week S1 prior`

The BirdFlow branch must enter both candidate and comparator identically.

**Transferred modules, candidate only:**

- S2 embedding;
- positional embedding;
- Transformer layers;
- input/output and S2-conditioning normalization;
- S2 head.

**Target-retained initialization:**

- S1 embedding and S1 head;
- next-S1 conditioning embedding;
- BirdFlow projection;
- BirdFlow logit-scale parameter.

Use blue fills for transferred modules, neutral gray for target-retained modules,
and an open outline for modules fine-tuned on the same four target birds.

### Panel C — Analysis and validation sequence

**Required steps:**

1. M9c development-only mechanism ablation:
   genuine source order versus within-segment S2 shuffle.
2. M9d development-only source comparison:
   single-source, leave-one-out, all-three, and size-matched arms.
3. Candidate lock:
   `all_three`.
4. M10b independent archived Argos confirmation:
   candidate versus frozen same-seed M8 comparator.
5. Bird-level inference:
   average five seeds within bird → equal-bird mean → bootstrap interval and
   exact sign test.

Development steps must be labeled “development” or “exploratory”; only M10b may
be labeled “independent external confirmation.”

### Proposed caption

> **Figure 1. Study design and selective cross-species transfer workflow.**
> Independently sourced trajectories were used to pretrain fine-scale and shared
> temporal components, whereas target-specific coarse geography and the same
> tracking-free Bald Eagle BirdFlow prior were retained in both candidate and
> comparator. Development-only mechanism and source-composition analyses preceded
> candidate locking. The selected model was then evaluated without refitting in
> an independent archived NYSDEC Argos cohort. Technical-seed effects were
> averaged within bird, and birds were the inferential units.

### Source evidence

- `paper/ecological_informatics/migrationgpt_manuscript.tex`
- `docs/research/M8_BALD_EAGLE_COHORT_AUDIT.json`
- `docs/research/M8_BALD_EAGLE_BIRDFLOW_REBUILD.json`
- `docs/research/M9D_BALANCED_SOURCE_AUDIT.json`
- `docs/research/M10B_EXTERNAL_COHORT_AUDIT.json`
- `docs/research/M9_M10_PUBLICATION_EVIDENCE.json`

## 4. Figure 2 — Spatial coverage of source, target, and external cohorts

### Purpose

Show the spatial support and domain shift among source species, the four-bird
target-training subset, the six development birds, and the independent Argos
cohort. This is a descriptive data figure, not a forecast-performance figure.

### Surface and dimensions

- Six equal-area map facets in a 2 × 3 grid.
- Full two-column width, approximately 190 mm × 120–130 mm.
- Shared geographic extent and shared sequential color scale.
- No online tile basemap. Use a quiet coastline/boundary layer that is safe for
  print and reproducible offline.

### Facets

| Panel | Cohort | Expected birds | Input selection |
|---|---|---:|---|
| A | American Woodcock source | 47 | `source_species_key == "amewoo"` |
| B | Turkey Vulture source | 36 | `source_species_key == "turvul"` |
| C | Long-billed Curlew source | 29 | `source_species_key == "lobcur"` |
| D | Bald Eagle primary target training | 4 | exact four-bird subset frozen in the M8 cohort audit |
| E | Bald Eagle development/calibration | 6 | `cohort_role == "calibration"` |
| F | NYSDEC Bald Eagle Argos confirmation | 53 | all eligible external birds |

### Data sources and fields

**Source species**

`data/derived/m9d_balanced_sources/all_three.parquet`

Required fields:

- `individual-local-identifier`
- `timestamp`
- `location-long`
- `location-lat`
- `iso_week`
- `source_species_key`
- `pretraining_role`
- `spatial_coarse_id`
- `spatial_fine_id`

**Target development**

`data/derived/m8_bald_eagle_development_tokens.parquet`

Required fields:

- `individual-local-identifier`
- `timestamp`
- `location-long`
- `location-lat`
- `iso_week`
- `cohort_role`
- `spatial_coarse_id`
- `spatial_fine_id`

The exact primary four-bird subset must be read from:
`docs/research/M8_BALD_EAGLE_COHORT_AUDIT.json`.

**External Argos**

`data/derived/m10b_nysdec_bald_eagle_argos_external_tokens.parquet`

Required fields:

- `individual-local-identifier`
- `timestamp`
- `location-long`
- `location-lat`
- `iso_week`
- `spatial_coarse_id`
- `spatial_fine_id`

### Aggregation contract

1. Use the already frozen weekly observations; do not return to raw high-frequency
   events.
2. Use the target tokenizer's native joint S1×S2 grid. The 16×16 S1 grid and
   conditional 16×16 S2 grid resolve to a fixed 256×256 equal-area geographic
   grid.
3. For each bird \(i\), compute its joint-cell occupancy distribution:
   \(p_{ic}=n_{ic}/n_i\).
4. For each facet, compute equal-bird occupancy:
   \(\bar p_c=N^{-1}\sum_i p_{ic}\).
5. Plot the joint-cell polygon with fill based on
   `sqrt(equal_bird_occupancy)`.
6. Use the same square-root transformation and one shared color domain from zero
   to the maximum transformed occupancy across all six facets.
7. Do not smooth across cells with a latitude/longitude Gaussian KDE.
8. Optionally overlay a very small number of low-alpha segment lines for spatial
   continuity, but the heatmap must remain the primary mark.

The plotted figure-data table must contain only aggregated cells:

| Field | Definition |
|---|---|
| `facet` | one of the six fixed cohorts |
| `spatial_coarse_id` | frozen target-tokenizer S1 cell |
| `spatial_fine_id` | conditional S2 cell within S1 |
| `equal_bird_occupancy` | mean per-bird occupancy |
| `n_birds_present` | birds contributing at least one observation to the cell |
| `cohort_birds` | denominator birds in the facet |
| `weekly_rows` | total weekly rows represented |

Do not export bird identifiers, exact coordinates, or timestamps with the figure
package.

### Supported takeaway

The source, target, and independent external cohorts occupy different spatial
supports under the same target geographic tokenizer. The figure is descriptive
context for transfer and domain shift; it does not demonstrate predictive
accuracy.

### Proposed caption

> **Figure 2. Equal-bird spatial occupancy of source, target, and independent
> external cohorts.** Each map aggregates frozen weekly observations to the same
> Bald Eagle hierarchical equal-area grid. Occupancy was normalized within bird before
> averaging so that heavily observed individuals did not dominate a cohort.
> Source pretraining, four-bird target training, six-bird development, and
> 53-bird Argos confirmation data are shown on a common spatial scale. These maps
> describe cohort support and are not forecast probability or error maps.

### QA and governance

- Confirm the source facets contain 47, 36, and 29 unique birds and jointly
  reproduce 112 source birds.
- Confirm the target-training facet uses exactly the frozen four-bird subset.
- Confirm the development facet contains exactly six birds.
- Confirm the external facet contains exactly 53 birds and 4,794 weekly rows.
- Ensure no raw identifiers, exact points, or restricted eBird raster values are
  distributed with the figure.

## 5. Figure 3 — Bird-level evidence for transfer

> **Revision note:** Section 0 defines the shipped three-panel main figure and
> Figure S3. The detailed values below remain the frozen evidence inventory;
> former panel assignments, connecting-line language, and the 2 × 2 suggestion
> are superseded.

### Purpose

Present the three evidence layers at their actual inferential grain and make both
the supported effect and external heterogeneity visible.

### Surface and dimensions

- Full two-column width, approximately 190 mm × 115–125 mm.
- Suggested 2 × 2 layout.

### Panel A — Development primary contrasts

**Chart family:** distribution and uncertainty.  
**Variant:** jittered bird points + narrow box plot + mean diamond and 95%
bootstrap interval.

Display:

1. M9c genuine order versus within-segment shuffle:
   - mean S2 NLL improvement `0.05718`;
   - 6/6 birds positive;
   - 95% interval `[0.02168, 0.10132]`.
2. M9d all-three versus M8:
   - mean S2 NLL improvement `0.41163`;
   - 6/6 birds positive;
   - 95% interval `[0.27651, 0.56208]`.

Every bird-level point must be visible. Use deterministic jitter. Do not hide
outliers. Put the zero line behind the marks.

### Panel B — Independent external S2 effect

**Chart family:** distribution and uncertainty.  
**Variant:** horizontal raincloud or violin + box + all 53 bird points + mean and
95% interval.

Display:

- mean `0.28145`;
- 36/53 positive;
- 95% interval `[0.14620, 0.43433]`;
- exact one-sided binomial sign-test `p = 0.00633`.

Because the main estimand is equal-bird weighted, point size must not encode
transition count in this panel.

### Panel C — External bird effects in rank order

**Chart family:** comparison and signed effect.  
**Variant:** sorted horizontal lollipop plot.

- One row per external bird, sorted by S2 NLL effect.
- Use pseudonymous display labels such as `Bird 01`–`Bird 53` assigned after
  sorting; do not show stored hashes.
- Positive and negative values must be distinguishable by both fill and marker
  shape.
- Include a zero line and a small annotation: `36/53 positive`.
- Do not label individual transition counts in the main panel.

### Panel D — External secondary outcomes

Use two aligned sub-axes because the units differ.

**D1, NLL outcomes**

- S1 NLL improvement: `1.74439`
  (`95% CI [1.55699, 1.93557]`);
- S2 NLL improvement: `0.28145`
  (`95% CI [0.14620, 0.43433]`);
- Joint NLL improvement: `2.02585`
  (`95% CI [1.76151, 2.30716]`).

**D2, probability outcomes**

- S2 Top-1 improvement: `0.01750`
  (`95% CI [0.00985, 0.02670]`);
- S2 ECE improvement: `-0.04628`
  (`95% CI [-0.05704, -0.03593]`), obtained by negating the stored
  candidate-minus-comparator ECE change.

Use dots and intervals, not bars. Explicitly label the ECE result as worse
calibration.

### Data sources and fields

**M9c**

`results/m9c_mechanism_ablation/mechanism_analysis.json`

- `contrasts.genuine_vs_shuffled.per_bird_seed_averaged`
- `contrasts.genuine_vs_shuffled.summary.s2_nll`

**M9d**

`results/m9d_multisource_pretraining/development_analysis.json`

- `arm_contrasts_vs_m8.all_three.per_bird_seed_averaged`
- `arm_contrasts_vs_m8.all_three.summary.s2_nll`

**M10b**

`docs/research/M10B_EXTERNAL_CONFIRMATION.json`

- `per_bird_seed_averaged_effects`
- `summary`

### Figure-data contract

`fig03_bird_effects.csv`:

| Field | Definition |
|---|---|
| `layer` | `development_component_probe`, `development_transfer_contrast`, or `external_validation` |
| `contrast` | fixed human-readable contrast |
| `scope` | `development` or `external_confirmation` |
| `bird_display_id` | non-reversible within-figure label |
| `metric` | plotted metric |
| `effect` | value under the global favorable-positive convention |
| `transitions` | retained for diagnostics; nullable for development |
| `source_path` | repository-relative evidence file |

`fig03_summary.csv`:

| Field | Definition |
|---|---|
| `layer` | evidence layer |
| `contrast` | contrast |
| `metric` | metric |
| `mean` | equal-bird mean |
| `ci_low`, `ci_high` | frozen 95% bootstrap interval |
| `positive_birds`, `total_birds` | bird sign counts |
| `test_method`, `p_one_sided` | frozen test metadata |

### Proposed caption

> **Figure 3. Bird-level effects across development and independent external
> confirmation.** Positive values favor selective transfer. Development effects
> show all six birds after averaging five technical seeds within bird. External
> effects show all 53 eligible Argos birds and the equal-bird mean with a frozen
> percentile bootstrap interval. The candidate improved external S1, S2, and
> joint NLL and S2 Top-1 accuracy, whereas ECE worsened; ECE is plotted as
> comparator minus candidate so that positive values consistently indicate
> improvement.

## 6. Figure 4 — Mechanism and source-composition analyses

> **Revision note:** Section 0 defines the shipped main figure and Figure S4.
> The arm table below remains a numerical inventory, but the eight-arm forest is
> supplementary. The main figure uses the component/quantity/composition
> separation and analysis-class glyphs specified in Section 0.

### Purpose

Show what the development experiments do and do not identify: temporal order and
shared representations contributed information, the full three-source arm was
selected, but the equal-size control did not support an independent diversity
effect.

### Surface and dimensions

- Full two-column width, approximately 190 mm × 110–120 mm.
- Suggested three-panel layout: A on the left, B spanning the right upper area,
  C below B.

### Panel A — Mechanism contrasts

**Chart family:** uncertainty and benchmark.  
**Variant:** horizontal dot-and-interval forest plot with a zero line.

Display four pre-specified S2 NLL contrasts:

| Contrast | Mean | 95% interval | Positive birds |
|---|---:|---:|---:|
| Genuine vs shuffled | 0.05718 | [0.02168, 0.10132] | 6/6 |
| Shared-only vs random + BirdFlow | 0.12777 | [0.04161, 0.22878] | 5/6 |
| Fine-only vs random + BirdFlow | 0.04356 | [-0.00080, 0.09778] | 4/6 |
| BirdFlow × transfer interaction | 0.00644 | [-0.02869, 0.04033] | 4/6 |

Do not use significance stars. Label the interaction as exploratory and
unsupported.

### Panel B — Multi-source arms versus M8

**Chart family:** uncertainty and categorical comparison.  
**Variant:** horizontal dot-and-interval plot with a right-side design column.

Display all eight arms:

| Arm | Training windows | Mean S2 NLL improvement | 95% interval |
|---|---:|---:|---:|
| Single American Woodcock | 69 | 0.14742 | [0.05286, 0.27592] |
| Single Turkey Vulture | 69 | 0.13561 | [0.01393, 0.27916] |
| Single Long-billed Curlew | 69 | 0.08906 | [0.02669, 0.16776] |
| Leave out American Woodcock | 138 | 0.22360 | [0.12368, 0.32417] |
| Leave out Turkey Vulture | 138 | 0.30847 | [0.15235, 0.48290] |
| Leave out Long-billed Curlew | 138 | 0.28168 | [0.11961, 0.42873] |
| All three | 207 | 0.41163 | [0.27651, 0.56208] |
| All three, size matched | 69 | 0.05965 | [-0.01227, 0.12791] |

Group arms by single-source, leave-one-out, and three-source design using spacing
and direct labels rather than a large legend. Highlight `all_three` as the frozen
selected arm. Mark `all_three_size_matched` with an open caution-colored symbol.
Show training-window counts as text, not bubble area.

No regression or trend line may be fitted across the eight arms.

### Panel C — Equal-size diversity contrast

**Chart family:** distribution and uncertainty.  
**Variant:** six bird points + narrow box + mean and 95% interval.

Display the frozen contrast:

`all_three_size_matched − equal-weight mean(single-source arms)`

under the favorable-positive NLL convention:

- mean `-0.06438`;
- 2/6 birds positive;
- 95% interval `[-0.15521, 0.01775]`.

The panel header must use neutral wording such as “Equal-size source-composition
contrast.” The caption must state that this contrast does not support a
diversity-specific causal claim.

### Data sources

- `results/m9c_mechanism_ablation/mechanism_analysis.json`
- `docs/research/M9C_MECHANISM_ABLATION.json`
- `results/m9d_multisource_pretraining/development_analysis.json`
- `docs/research/M9D_BALANCED_SOURCE_AUDIT.json`

### Figure-data contract

`fig04_contrast_summary.csv`:

| Field | Definition |
|---|---|
| `section` | `component_probe`, `source_arm`, or `quantity_composition_control` |
| `label` | fixed display label |
| `analysis_class` | `pre-specified`, `sensitivity`, or `exploratory` |
| `mean`, `ci_low`, `ci_high` | frozen bird-level estimates |
| `positive_birds`, `total_birds` | sign counts |
| `training_windows` | arm design count; nullable |
| `source_birds` | arm source-bird count; nullable |
| `selected_arm` | boolean |
| `development_only` | always true for Figure 4 |

### Proposed caption

> **Figure 4. Development-only mechanism and source-composition analyses.**
> Genuine source order and shared-temporal transfer produced positive S2 NLL
> contrasts, whereas the BirdFlow-by-transfer interaction was not supported.
> The full three-source arm was the frozen development winner, but it also
> contained three times as many training windows as each single-source arm. The
> equal-size three-source contrast was negative with an interval crossing zero,
> so these analyses do not identify source-species diversity itself as the cause
> of the selected model's gain.

## 7. Supplementary figures

### Figure S1 — Seasonal Bald Eagle BirdFlow prior

**Readiness:** available from current frozen inputs.

Use:
`data/derived/m8_bald_eagle_birdflow_abundance_s1.parquet`

Required fields:

- `species`
- `week`
- `spatial_coarse_id`
- `mass`

Show four pre-declared mid-quarter ISO weeks: 7, 20, 33, and 46. Use one common
mass scale. Label the maps “population prior,” not “predicted individual
trajectory.” Do not combine the BirdFlow mass scale with Figure 2's equal-bird
tracking occupancy scale.

### Figure S2 — Seed-by-bird effect stability

**Readiness:** available from current frozen result JSON files.

Use the `paired_seed_bird` or `paired_seed_bird_effects` arrays:

- M9c: 5 seeds × 6 development birds;
- M9d selected arm: 5 seeds × 6 development birds;
- M10b: 5 seeds × 53 external birds.

Use signed heatmaps centered at zero. Keep seed order 42–46. Order birds by their
seed-averaged effect. Do not cluster rows or columns, because clustering would
obscure the frozen design ordering.

### Figure S3 — External-effect diagnostics

**Readiness:** partly available.

Recommended panels:

1. S2 NLL effect versus number of scored transitions per bird;
2. distribution of transition counts;
3. sensitivity summary with equal-bird versus transition-weighted descriptive
   means, clearly labeling the latter as non-primary;
4. optional bird-level ECE change versus S2 NLL effect.

The scatter contains 53 observations. Retain transitions as a reliability field,
label influential points only with non-reversible display IDs, and do not add a
causal or regression interpretation.

### Figure S4 — Forecast trajectory ensembles

**Readiness:** deferred; current M9–M10 locked artifacts do not establish this
claim.

This figure may be produced only after candidate and comparator receive:

- identical forecast targets and observed prefixes;
- identical numbers of trajectory samples;
- pre-declared horizons and sampling seeds;
- ecological evaluation through
  `scripts/evaluate_ecological_trajectories.py`.

Minimum quantitative companions:

- ADE and FDE;
- centroid error;
- spherical energy score;
- 50% and 95% empirical coverage;
- results by forecast horizon;
- path-length, displacement, straightness, speed, and stopover diagnostics where
  scientifically justified.

Recommended visual form:

- columns: truth/context, M8 comparator ensemble, transfer-candidate ensemble;
- rows: pre-declared representative birds or horizon bands;
- show trajectory density or S1 occupancy, observed path, ensemble center, and
  coverage contour;
- representative cases must be selected by a frozen rule independent of the
  candidate-comparator result, not by visual appeal.

Until these requirements are satisfied, trajectory heatmaps in the main paper
must remain descriptive cohort-coverage maps.

## 8. Implementation sequence

1. Build small, versioned figure-data tables from the frozen JSON and Parquet
   inputs.
2. Record input path, SHA-256, extraction rule, sign transformation, row count,
   and output hash for every figure-data table.
3. Render Figure 3 first and verify all effect directions against the manuscript.
4. Render Figure 4 and reconcile every arm label, window count, and interval.
5. Render Figure 2 from aggregated S1 occupancy and audit privacy before export.
6. Draw Figure 1 as a vector diagram after the quantitative terminology is
   frozen.
7. Render supplementary figures.
8. Inspect PDF, SVG, PNG, grayscale, and final LaTeX placement.

## 9. Final QA checklist

- [ ] The current Bald Eagle M9–M10 narrative is used; legacy exploratory
      species and spatial-representation figures are excluded.
- [ ] Every edited plotting function has received GitNexus impact analysis before
      implementation.
- [ ] `detect_changes()` is run before any plotting-code commit.
- [ ] All main effects use bird-level, seed-averaged observations.
- [ ] Development panels show every one of six birds.
- [ ] External panels show or account for all 53 birds.
- [ ] Positive/negative effect directions agree with Section 2.2.
- [ ] ECE sign reversal is documented wherever used.
- [ ] Zero lines, intervals, denominators, and cohort labels are visible.
- [ ] No significance stars replace effect sizes and intervals.
- [ ] Spatial heatmaps use equal-bird occupancy and the target hierarchical
      equal-area grid.
- [ ] BirdFlow mass is not shown on the same scale as tracking occupancy.
- [ ] No exact external location, timestamp, event ID, or stored bird hash appears
      in distributable figure data.
- [ ] Restricted eBird products are not redistributed.
- [ ] PDF/SVG text remains legible at final journal size.
- [ ] Color distinctions remain interpretable in grayscale.
- [ ] Figure captions state the evidence scope and do not expand the manuscript
      claim.
