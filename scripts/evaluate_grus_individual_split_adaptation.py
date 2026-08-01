#!/usr/bin/env python3
"""Evaluate an adapted Siberian Crane checkpoint on held-out birds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import polars as pl
import torch

from scripts.run_grus_leucogeranus_transformer_prediction import (
    _device,
    _load_json,
    _metric_summary,
    _score_transitions,
)
from src.models.birdflow import BirdFlowPrior
from src.models.kronos_spatial import KronosSpatialTokenizer
from src.models.trajectory_predictor import HierarchicalTrajectoryPredictor


def evaluate(protocol_path: Path, checkpoint_path: Path) -> dict[str, object]:
    protocol = _load_json(protocol_path)
    weekly_path = PROJECT_ROOT / protocol["inputs"]["weekly_tokens_csv"]
    prior_path = PROJECT_ROOT / protocol["inputs"]["occurrence_prior_npz"]
    tokenizer_path = PROJECT_ROOT / protocol["inputs"]["tokenizer_dir"]
    validation_birds = set(protocol["split"]["validation_bird_ids"])

    weekly = pl.read_csv(weekly_path, try_parse_dates=True).with_columns(
        pl.col("datetime").dt.iso_year().alias("__iso_year"),
        pl.col("datetime").dt.week().alias("__iso_week"),
    )
    weekly = weekly.filter(
        pl.col("individual-local-identifier").is_in(validation_birds)
    )
    prior = BirdFlowPrior.from_npz(
        prior_path,
        strict=True,
        transition_weight=float(protocol["training"]["birdflow_transition_weight"]),
    )
    tokenizer = KronosSpatialTokenizer.from_pretrained(tokenizer_path).cpu().eval()
    model = HierarchicalTrajectoryPredictor.from_pretrained(
        checkpoint_path,
        map_location="cpu",
    ).eval()
    device = _device(str(protocol["training"]["device"]))
    model = model.to(device)

    rows = _score_transitions(
        weekly,
        models=[(int(protocol["base_checkpoint"]["seed"]), model)],
        prior=prior,
        tokenizer=tokenizer,
        protocol=protocol,
        device=device,
    )
    if not rows:
        raise RuntimeError("held-out evaluation produced no transitions")
    predictions = pl.DataFrame(rows)
    report = {
        "experiment": protocol["experiment"],
        "checkpoint": str(checkpoint_path),
        "validation_birds": sorted(validation_birds),
        "validation_transitions": predictions.height,
        "candidate": _metric_summary(predictions, "candidate"),
        "persistence": _metric_summary(predictions, "persistence"),
        "neural": _metric_summary(predictions, "neural"),
        "oracle_s1": _metric_summary(predictions, "oracle_s1"),
    }
    output_path = checkpoint_path.parent.parent / "heldout_validation_metrics.json"
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol",
        default="configs/grus_individual_split_adaptation_protocol.json",
    )
    parser.add_argument(
        "--checkpoint",
        default="results/grus_leucogeranus_individual_split/seed_42/stage_2/best",
    )
    args = parser.parse_args()
    evaluate(PROJECT_ROOT / args.protocol, PROJECT_ROOT / args.checkpoint)


if __name__ == "__main__":
    main()
