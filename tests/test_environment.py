from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import polars as pl
import torch

from src.models.environment import WeeklyEnvironmentalClimatology


class EnvironmentTests(unittest.TestCase):
    def test_dense_climatology_load_and_lookup(self) -> None:
        rows = []
        for week in range(1, 53):
            for coarse in range(4):
                rows.append(
                    {
                        "iso_week": week,
                        "spatial_coarse_id": coarse,
                        "temperature": week + coarse / 10.0,
                        "wind_east": coarse - 2.0,
                    }
                )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "environment.parquet"
            pl.DataFrame(rows).write_parquet(path)
            climate = WeeklyEnvironmentalClimatology.from_parquet(
                path,
                feature_names=("temperature", "wind_east"),
                vocabulary_size=4,
            )
        result = climate.lookup(
            torch.tensor([0, 3, 2]),
            torch.tensor([1, 52, 53]),
        )
        self.assertEqual(result.shape, (3, 2))
        self.assertAlmostEqual(float(result[0, 0]), 1.0)
        self.assertAlmostEqual(float(result[1, 0]), 52.3, places=4)
        self.assertAlmostEqual(float(result[2, 0]), 52.2, places=4)

    def test_rejects_incomplete_climatology(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "environment.parquet"
            pl.DataFrame(
                {
                    "iso_week": [1],
                    "spatial_coarse_id": [0],
                    "temperature": [10.0],
                }
            ).write_parquet(path)
            with self.assertRaisesRegex(ValueError, "needs"):
                WeeklyEnvironmentalClimatology.from_parquet(
                    path,
                    feature_names=("temperature",),
                    vocabulary_size=4,
                )


if __name__ == "__main__":
    unittest.main()
