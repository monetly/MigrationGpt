#!/usr/bin/env python3
"""Train leakage-safe low-capacity state gates for Siberian Crane transitions."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn


EARTH_RADIUS_KM = 6371.0088
FEATURE_NAMES = (
    "current_lat_norm",
    "current_lon_norm",
    "season_sin",
    "season_cos",
    "history_distance_log1p_km",
    "history_speed_log1p_kmh",
    "history_bearing_sin",
    "history_bearing_cos",
    "history_available",
    "segment_age_weeks_log1p",
)
TARGETS = ("state_cross_s1", "state_geo250")


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radians = math.pi / 180.0
    lat1_r, lon1_r = lat1 * radians, lon1 * radians
    lat2_r, lon2_r = lat2 * radians, lon2 * radians
    hav = (
        math.sin((lat2_r - lat1_r) / 2.0) ** 2
        + math.cos(lat1_r)
        * math.cos(lat2_r)
        * math.sin((lon2_r - lon1_r) / 2.0) ** 2
    )
    return EARTH_RADIUS_KM * 2.0 * math.asin(math.sqrt(min(1.0, hav)))


def bearing_radians(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radians = math.pi / 180.0
    lat1_r, lat2_r = lat1 * radians, lat2 * radians
    delta_lon = (lon2 - lon1) * radians
    y = math.sin(delta_lon) * math.cos(lat2_r)
    x = math.cos(lat1_r) * math.sin(lat2_r) - math.sin(lat1_r) * math.cos(
        lat2_r
    ) * math.cos(delta_lon)
    return math.atan2(y, x)


def parse_datetime(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    required = {
        "bird_id",
        "segment_id",
        "split",
        "current_datetime",
        "current_lat",
        "current_lon",
        *TARGETS,
    }
    missing = sorted(required.difference(rows[0] if rows else set()))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return rows


def build_examples(rows: list[dict[str, str]]) -> tuple[np.ndarray, dict[str, Any]]:
    grouped: defaultdict[tuple[str, str], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[(row["bird_id"], row["segment_id"])].append(row)

    examples: list[dict[str, Any]] = []
    for (bird_id, segment_id), segment_rows in sorted(grouped.items()):
        segment_rows.sort(key=lambda row: row["current_datetime"])
        segment_start = parse_datetime(segment_rows[0]["current_datetime"])
        previous: dict[str, Any] | None = None
        for row in segment_rows:
            current_time = parse_datetime(row["current_datetime"])
            current_lat = float(row["current_lat"])
            current_lon = float(row["current_lon"])
            if previous is None:
                history_distance = 0.0
                history_speed = 0.0
                bearing_sin = 0.0
                bearing_cos = 0.0
                history_available = 0.0
            else:
                history_distance = haversine_km(
                    previous["lat"],
                    previous["lon"],
                    current_lat,
                    current_lon,
                )
                elapsed_hours = max(
                    (current_time - previous["time"]).total_seconds() / 3600.0,
                    1e-6,
                )
                history_speed = history_distance / elapsed_hours
                bearing = bearing_radians(
                    previous["lat"], previous["lon"], current_lat, current_lon
                )
                bearing_sin = math.sin(bearing)
                bearing_cos = math.cos(bearing)
                history_available = 1.0

            day_of_year = current_time.timetuple().tm_yday
            season_angle = 2.0 * math.pi * (day_of_year - 1) / 365.25
            segment_age_weeks = max(
                (current_time - segment_start).total_seconds() / (7.0 * 86400.0),
                0.0,
            )
            features = [
                current_lat / 90.0,
                current_lon / 180.0,
                math.sin(season_angle),
                math.cos(season_angle),
                math.log1p(history_distance),
                math.log1p(history_speed),
                bearing_sin,
                bearing_cos,
                history_available,
                math.log1p(segment_age_weeks),
            ]
            examples.append(
                {
                    "bird_id": bird_id,
                    "segment_id": segment_id,
                    "split": row["split"],
                    "current_datetime": row["current_datetime"],
                    "features": features,
                    **{target: int(row[target]) for target in TARGETS},
                }
            )
            previous = {"lat": current_lat, "lon": current_lon, "time": current_time}

    examples.sort(key=lambda row: (row["bird_id"], row["segment_id"], row["current_datetime"]))
    matrix = np.asarray([row["features"] for row in examples], dtype=np.float32)
    return matrix, {"examples": examples, "feature_names": list(FEATURE_NAMES)}


def fit_standardizer(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-6] = 1.0
    return mean.astype(np.float32), scale.astype(np.float32)


def metrics(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> dict[str, Any]:
    predicted = (probabilities >= threshold).astype(np.int64)
    true = y_true.astype(np.int64)
    tp = int(((predicted == 1) & (true == 1)).sum())
    tn = int(((predicted == 0) & (true == 0)).sum())
    fp = int(((predicted == 1) & (true == 0)).sum())
    fn = int(((predicted == 0) & (true == 1)).sum())
    positive_recall = tp / max(tp + fn, 1)
    negative_recall = tn / max(tn + fp, 1)
    precision = tp / max(tp + fp, 1)
    f1 = 2.0 * precision * positive_recall / max(precision + positive_recall, 1e-12)
    clipped = np.clip(probabilities, 1e-7, 1.0 - 1e-7)
    log_loss = float(
        -np.mean(true * np.log(clipped) + (1 - true) * np.log(1.0 - clipped))
    )
    return {
        "rows": int(len(true)),
        "positive": int(true.sum()),
        "negative": int((true == 0).sum()),
        "threshold": threshold,
        "accuracy": float((predicted == true).mean()),
        "balanced_accuracy": float((positive_recall + negative_recall) / 2.0),
        "precision_move": float(precision),
        "recall_move": float(positive_recall),
        "f1_move": float(f1),
        "predicted_move_rate": float(predicted.mean()),
        "log_loss": log_loss,
        "brier": float(np.mean((probabilities - true) ** 2)),
        "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def select_training_threshold(
    y_true: np.ndarray, probabilities: np.ndarray
) -> tuple[float, dict[str, Any]]:
    """Select a coarse threshold on training data only, favoring balanced accuracy."""
    candidates = np.round(np.arange(0.05, 0.96, 0.05), 2)
    scored = [
        (metrics(y_true, probabilities, float(threshold)), float(threshold))
        for threshold in candidates
    ]
    best_metrics, best_threshold = max(
        scored,
        key=lambda item: (item[0]["balanced_accuracy"], item[0]["f1_move"], -abs(item[1] - 0.5)),
    )
    return best_threshold, best_metrics


def train_one_target(
    features: np.ndarray,
    examples: list[dict[str, Any]],
    target: str,
    *,
    output_dir: Path,
    seed: int,
    epochs: int,
    learning_rate: float,
    weight_decay: float,
    threshold: float | None,
) -> dict[str, Any]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    train_indices = np.asarray(
        [index for index, row in enumerate(examples) if row["split"] == "training"],
        dtype=np.int64,
    )
    validation_indices = np.asarray(
        [index for index, row in enumerate(examples) if row["split"] == "validation"],
        dtype=np.int64,
    )
    if not len(train_indices) or not len(validation_indices):
        raise ValueError("Both training and validation examples are required")

    train_features = features[train_indices]
    validation_features = features[validation_indices]
    mean, scale = fit_standardizer(train_features)
    train_scaled = (train_features - mean) / scale
    validation_scaled = (validation_features - mean) / scale
    train_targets = np.asarray([examples[i][target] for i in train_indices], dtype=np.float32)
    validation_targets = np.asarray(
        [examples[i][target] for i in validation_indices], dtype=np.float32
    )
    positive_count = float(train_targets.sum())
    negative_count = float(len(train_targets) - positive_count)
    if positive_count <= 0:
        raise ValueError(f"Training target {target} has no positive examples")

    model = nn.Linear(train_scaled.shape[1], 1)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    loss_function = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor([negative_count / positive_count], dtype=torch.float32)
    )
    train_tensor = torch.from_numpy(train_scaled)
    train_target_tensor = torch.from_numpy(train_targets[:, None])
    best_loss = float("inf")
    best_state: dict[str, Tensor] | None = None
    loss_history: list[float] = []
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        logits = model(train_tensor)
        loss = loss_function(logits, train_target_tensor)
        loss.backward()
        optimizer.step()
        value = float(loss.item())
        loss_history.append(value)
        if value < best_loss:
            best_loss = value
            best_state = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    model.load_state_dict(best_state)

    with torch.no_grad():
        train_probabilities = torch.sigmoid(model(train_tensor)).squeeze(1).numpy()
        validation_probabilities = (
            torch.sigmoid(model(torch.from_numpy(validation_scaled))).squeeze(1).numpy()
        )
    threshold_selection = "fixed"
    if threshold is None:
        threshold, selected_training_metrics = select_training_threshold(
            train_targets, train_probabilities
        )
        threshold_selection = "training_balanced_accuracy"
    else:
        selected_training_metrics = metrics(
            train_targets, train_probabilities, threshold
        )

    target_dir = output_dir / target
    target_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "target": target,
        "model_type": "linear_logit",
        "feature_names": list(FEATURE_NAMES),
        "feature_mean": mean,
        "feature_scale": scale,
        "weight": model.weight.detach().cpu(),
        "bias": model.bias.detach().cpu(),
        "threshold": threshold,
        "seed": seed,
    }
    torch.save(checkpoint, target_dir / "state_gate.pt")

    probability_rows: list[dict[str, Any]] = []
    all_probabilities = np.full(len(examples), np.nan, dtype=np.float64)
    all_probabilities[train_indices] = train_probabilities
    all_probabilities[validation_indices] = validation_probabilities
    for index, row in enumerate(examples):
        probability_rows.append(
            {
                "bird_id": row["bird_id"],
                "segment_id": row["segment_id"],
                "split": row["split"],
                "current_datetime": row["current_datetime"],
                "target": int(row[target]),
                "move_probability": float(all_probabilities[index]),
                "predicted_state": int(all_probabilities[index] >= threshold),
            }
        )
    with (target_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(probability_rows[0]))
        writer.writeheader()
        writer.writerows(probability_rows)

    report = {
        "target": target,
        "model_type": "linear_logit",
        "feature_names": list(FEATURE_NAMES),
        "training": {
            "rows": int(len(train_indices)),
            "positive": int(positive_count),
            "negative": int(negative_count),
            "positive_weight": negative_count / positive_count,
            "epochs": epochs,
            "best_training_loss": best_loss,
            "final_training_loss": loss_history[-1],
            "seed": seed,
            "threshold_selection": threshold_selection,
            "selected_training_metrics": selected_training_metrics,
        },
        "baseline": {
            "training": metrics(train_targets, np.zeros_like(train_targets), 0.5),
            "validation": metrics(validation_targets, np.zeros_like(validation_targets), 0.5),
        },
        "gate": {
            "training": metrics(train_targets, train_probabilities, threshold),
            "validation": metrics(validation_targets, validation_probabilities, threshold),
        },
        "per_bird_validation": {},
    }
    validation_examples = [examples[index] for index in validation_indices]
    for bird_id in sorted({row["bird_id"] for row in validation_examples}):
        bird_mask = np.asarray(
            [row["bird_id"] == bird_id for row in validation_examples], dtype=bool
        )
        report["per_bird_validation"][bird_id] = metrics(
            validation_targets[bird_mask], validation_probabilities[bird_mask], threshold
        )
    (target_dir / "training_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--learning-rate", type=float, default=0.03)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Fixed threshold; omit to select on training balanced accuracy.",
    )
    args = parser.parse_args()

    rows = read_rows(args.input)
    features, payload = build_examples(rows)
    reports = {}
    for target in TARGETS:
        reports[target] = train_one_target(
            features,
            payload["examples"],
            target,
            output_dir=args.output_dir,
            seed=args.seed,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            weight_decay=args.weight_decay,
            threshold=args.threshold,
        )
    summary = {
        "experiment": "grus_leucogeranus_state_gate",
        "input": str(args.input.resolve()),
        "rows": len(rows),
        "feature_names": list(FEATURE_NAMES),
        "targets": reports,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "state_gate_training_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
