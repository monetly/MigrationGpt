# Ecological Informatics manuscript draft

This directory contains an English manuscript drafted for *Ecological Informatics* using Elsevier's official `elsarticle` Harvard template.

## Template provenance

- Publisher instructions: <https://www.elsevier.com/en-gb/researcher/author/policies-and-guidelines/latex-instructions>
- Journal guide for authors: <https://www.sciencedirect.com/journal/ecological-informatics/publish/guide-for-authors>
- Current package source: <https://ctan.org/pkg/elsarticle>
- Package: `elsarticle` 3.5, dated 2026-01-09, copyright Elsevier Ltd.
- Downloaded archive SHA-256: `f25a3e1b006e0f86abb091a02f3afa7c6d60491665c7aa89f70cc5609e14d9dc`
- License: LaTeX Project Public License 1.3 or later, as stated in `README` and `elsarticle.dtx`.

The unmodified upstream files are `README`, `changelog.txt`, `manifest.txt`, `elsarticle-template-harv.tex`, `elsarticle.dtx`, `elsarticle.ins`, and `elsarticle-harv.bst`. `elsarticle.cls` was generated from the upstream `.dtx` and `.ins` files with TeX Live. The project manuscript is `migrationgpt_manuscript.tex`.

## Build

```bash
cd paper/ecological_informatics
latexmk -pdf -interaction=nonstopmode -halt-on-error migrationgpt_manuscript.tex
```

The compiled manuscript is `migrationgpt_manuscript.pdf`. Elsevier's Editorial Manager requires all LaTeX submission files at one folder level; this directory already follows that constraint.

## Format QA

- The PDF compiles with `latexmk`, `pdflatex`, and BibTeX without unresolved citations or cross-references.
- The abstract contains 211 words in seven sentences, below the journal's 250-word limit.
- Seven English keywords are supplied, within the journal's 1--7 range.
- Five separate highlights are supplied in both the manuscript and `highlights.txt`, and each is at most 85 characters.
- The manuscript source contains approximately 5,500 words before the generated bibliography, below the journal's general 7,000-word target.
- Four publication-ready main figures and two supplementary figures are embedded from the versioned `figures/` directory.
- Sections and subsections are numbered automatically; editable tables and an author--year bibliography are used.

## Evidence scope

The strongest supportable claim is intentionally narrow: in the frozen four-target-bird Bald Eagle setting, selective cross-species trajectory pretraining improved conditional S2 next-location NLL over the target-specific tracking-free BirdFlow comparator, and the locked candidate improved prediction in one independent archived NYSDEC Argos cohort.

The Discussion explicitly records that the current evidence does **not** establish:

- a causal benefit of source-species diversity after controlling sample count;
- a positive BirdFlow-by-transfer interaction;
- prospective-in-calendar-time or multi-study generalization;
- improved probability calibration;
- lower geographic trajectory error or broader ecological utility.

## Required author actions before submission

1. Insert final author names, affiliations, corresponding-author details, funding, competing interests, and CRediT roles.
2. Have every author verify the manuscript, references, numbers, interpretations, and authorship order.
3. Replace the drafting-note AI statement with the final Elsevier-compliant declaration after human review.
4. Contact dataset creators where recommended, especially the CC BY-NC Long-billed Curlew source, and confirm acknowledgement language.
5. Confirm the animal-ethics and permit language applicable to each reused telemetry dataset; the analysis introduced no new animal capture or handling.
6. Create a versioned software/results archive and replace the placeholder archival statement with its DOI.
7. Independently replay or audit the frozen analysis in a clean environment before submission.
8. Confirm whether the journal wants a graphical abstract; none was AI-generated because Elsevier's current policy prohibits generative-AI artwork for submitted manuscripts.
