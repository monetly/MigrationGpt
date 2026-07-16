from __future__ import annotations

import unittest
from datetime import datetime, timedelta

import numpy as np
import polars as pl

from src.evaluation.trajectory_metrics import (
    EvaluationConfig,
    assert_fair_prediction_targets,
    evaluate_trajectory_samples,
    great_circle_distance_km,
    path_ecology_metrics,
)


def _observations() -> pl.DataFrame:
    start = datetime(2020, 1, 1)
    return pl.DataFrame(
        {
            "bird_id": ["bird-a"] * 3,
            "timestamp": [start + timedelta(days=value) for value in (1, 2, 3)],
            "latitude": [0.0, 0.0, 0.0],
            "longitude": [0.0, 1.0, 2.0],
            "spatial_coarse_id": [10, 11, 12],
        }
    )


def _perfect_predictions() -> pl.DataFrame:
    truth = _observations()
    rows: list[dict[str, object]] = []
    for sample_id in (0, 1):
        for step, row in enumerate(truth.iter_rows(named=True), start=1):
            rows.append(
                {
                    "bird_id": row["bird_id"],
                    "sample_id": sample_id,
                    "step": step,
                    "timestamp": row["timestamp"],
                    "latitude": row["latitude"],
                    "longitude": row["longitude"],
                    "spatial_coarse_id": row["spatial_coarse_id"],
                    "is_observed": False,
                }
            )
    return pl.DataFrame(rows)


class GreatCircleTests(unittest.TestCase):
    def test_known_equatorial_and_dateline_distances(self) -> None:
        one_degree = float(great_circle_distance_km(0.0, 0.0, 0.0, 1.0))
        dateline = float(great_circle_distance_km(0.0, 179.0, 0.0, -179.0))
        self.assertAlmostEqual(one_degree, 111.195, places=3)
        self.assertAlmostEqual(dateline, 2.0 * one_degree, places=3)

    def test_path_metrics_detect_stopover_run(self) -> None:
        start = datetime(2020, 1, 1)
        result = path_ecology_metrics(
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [start + timedelta(days=step) for step in range(4)],
            stopover_speed_km_per_day=20.0,
            min_stopover_steps=2,
        )
        self.assertAlmostEqual(result["path_length_km"], 111.195, places=3)
        self.assertEqual(result["stopover_count"], 1.0)
        self.assertAlmostEqual(result["stopover_time_fraction"], 2.0 / 3.0)


class EnsembleEvaluationTests(unittest.TestCase):
    def test_perfect_ensemble_has_zero_spatial_and_ecology_error(self) -> None:
        result = evaluate_trajectory_samples(
            _perfect_predictions(),
            _observations(),
        )
        summary = {
            row["metric"]: row["value"] for row in result.summary.iter_rows(named=True)
        }
        self.assertEqual(summary["sample_ade_km"], 0.0)
        self.assertEqual(summary["sample_fde_km"], 0.0)
        self.assertEqual(summary["energy_score_km"], 0.0)
        self.assertEqual(summary["occupancy_tv"], 0.0)
        self.assertEqual(summary["coarse_mode_accuracy"], 1.0)
        self.assertEqual(result.by_species["species"].to_list(), ["unknown"])
        self.assertIn("ci_lower_95", result.summary.columns)
        self.assertTrue(np.allclose(result.ecology["absolute_error"].to_numpy(), 0.0))

    def test_symmetric_ensemble_energy_score_matches_definition(self) -> None:
        timestamp = datetime(2020, 1, 2)
        truth = pl.DataFrame(
            {
                "bird_id": ["bird-a"],
                "timestamp": [timestamp],
                "latitude": [0.0],
                "longitude": [0.0],
            }
        )
        predictions = pl.DataFrame(
            {
                "bird_id": ["bird-a", "bird-a"],
                "sample_id": [0, 1],
                "step": [1, 1],
                "timestamp": [timestamp, timestamp],
                "latitude": [0.0, 0.0],
                "longitude": [-1.0, 1.0],
            }
        )
        result = evaluate_trajectory_samples(
            predictions,
            truth,
            config=EvaluationConfig(coverage_levels=(0.5, 0.95)),
        )
        energy = result.summary.filter(pl.col("metric") == "energy_score_km")[
            "value"
        ].item()
        one_degree = float(great_circle_distance_km(0.0, 0.0, 0.0, 1.0))
        self.assertAlmostEqual(energy, one_degree / 2.0, places=6)
        self.assertEqual(
            result.calibration["empirical_coverage"].to_list(),
            [1.0, 1.0],
        )

    def test_missing_truth_and_duplicate_predictions_are_rejected(self) -> None:
        predictions = _perfect_predictions()
        with self.assertRaisesRegex(ValueError, "missing"):
            evaluate_trajectory_samples(predictions, _observations().head(2))
        duplicate = pl.concat((predictions, predictions.head(1)))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            evaluate_trajectory_samples(duplicate, _observations())

    def test_fairness_requires_identical_target_sets(self) -> None:
        predictions = _perfect_predictions()
        keys = assert_fair_prediction_targets(
            {"stage_1": predictions, "stage_2": predictions.clone()}
        )
        self.assertEqual(len(keys), 3)
        with self.assertRaisesRegex(ValueError, "target set differs"):
            assert_fair_prediction_targets(
                {"stage_1": predictions, "stage_2": predictions.head(2)}
            )


if __name__ == "__main__":
    unittest.main()
