# Siberian Crane zero-shot Transformer prediction readout

## Decision

The Siberian Crane histories were successfully passed through the five frozen
M9d all-three transfer Transformer checkpoints. This supersedes the earlier
BirdFlow-only prototype as the repository's actual Transformer inference
experiment for `Grus leucogeranus`.

The result demonstrates real model execution and a target-blind
candidate-conditioned decoding path. It does not yet support a claim that
zero-shot Transformer decoding improves Siberian Crane point prediction.

## Frozen design

- Models: M9d all-three transfer checkpoints, seeds 42--46, after the locked
  Bald Eagle target fine-tuning stage.
- Siberian Crane weight updates: none.
- Spatial vocabulary: the frozen hierarchical Bald Eagle tokenizer, whose
  geographic domain contains all 170 selected Siberian Crane weekly nodes.
- Prior: 2,608 non-tracking occurrence rows only; 2,606 were in the tokenizer
  domain, with zero evaluation-bird identifier overlap. No transition tensor
  was synthesized.
- Candidate set: current S1, top-three target-week occurrence-prior S1 codes,
  and a 0.5x continuation of the latest observed displacement.
- Ranking: the previously selected M12 BirdFlow, motion, and conditional-S2
  score. No future target coordinate or code entered candidate generation or
  ranking.
- Evaluation: 159 valid transitions from 170 weekly nodes, seven birds, and 11
  consecutive-week segments. Segment-initial nodes were not counted as
  predictions.

The complete protocol is
`configs/grus_transformer_prediction_protocol.json`.

## Results

| Decoder | S1 top-1 | Joint top-1 | Mean error (km) | Median error (km) |
|---|---:|---:|---:|---:|
| Candidate-routed transfer Transformer | 0.7421 | 0.1069 | 466.85 | 389.90 |
| Occurrence-prior S1 + Transformer S2 | 0.3774 | 0.1132 | 1,070.29 | 1,207.09 |
| Free neural S1 + Transformer S2 | 0.0000 | 0.0000 | 7,545.53 | 7,554.89 |
| Geographic persistence | 0.8491 | 0.6792 | 153.84 | 20.12 |
| Oracle S1 + Transformer S2 | 1.0000 | 0.1195 | 373.92 | 389.57 |

The target-blind candidate set covered the observed next S1 on 91.82% of
transitions. Conditional on oracle S1, the Transformer obtained S2 NLL 4.9102
and S2 top-1 accuracy 11.95%. The corresponding uniform 256-class NLL is
5.5452, so the frozen model produced non-uniform conditional signal, but the
signal did not translate into a competitive point decoder.

## Interpretation

The experiment answers the immediate implementation question: the earlier
Siberian Crane output did not use a Transformer, whereas this experiment does.
Every prediction encodes the observed Siberian Crane history with the frozen
causal Transformer and evaluates candidate-specific
`P(S2_next | S1_candidate, history)`.

The coarse candidate interface transferred better than the absolute neural S1
head: candidate routing reached 74.21% S1 top-1, compared with 0% for free
neural S1. The remaining limitation is primarily the within-S1 decoder and the
strong stopover structure of these tracks. Geographic persistence remained the
best point predictor, and even oracle S1 did not make the zero-shot S2 head
competitive.

The scientifically appropriate next experiment is target-scarce adaptation:
fine-tune paired transferred and randomly initialized models on a fixed subset
of Siberian Crane birds, then evaluate both on held-out birds. The current
seven-bird output should remain exploratory and must not be presented as
independent accuracy confirmation.

## Reproducibility

Run:

```bash
conda run -n torch python scripts/run_grus_leucogeranus_transformer_prediction.py --device auto
```

Outputs:

- `data/inference/grus_leucogeranus_transformer_prediction/grus_leucogeranus_transformer_predictions.csv`
- `data/inference/grus_leucogeranus_transformer_prediction/grus_leucogeranus_transformer_prediction_summary.json`
- `data/inference/grus_leucogeranus_transformer_prediction/Grus_leucogeranus_occurrence_only_prior.npz`

Two complete CPU runs produced byte-identical CSV, JSON, and NPZ artifacts.
