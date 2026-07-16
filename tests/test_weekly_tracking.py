from __future__ import annotations

import importlib.util
import unittest
from datetime import datetime
from pathlib import Path

import polars as pl

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "prepare_weekly_tracking.py"
SPEC = importlib.util.spec_from_file_location("prepare_weekly_tracking", SCRIPT)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("could not load weekly tracking script")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
select_weekly_observations = MODULE.select_weekly_observations


class WeeklyTrackingTests(unittest.TestCase):
    def test_selects_nearest_real_observation_without_interpolation(self) -> None:
        frame = pl.DataFrame(
            {
                "individual-local-identifier": ["a", "a", "a", "b"],
                "timestamp": [
                    datetime(2024, 1, 1, 0),
                    datetime(2024, 1, 4, 11),
                    datetime(2024, 1, 10, 0),
                    datetime(2024, 1, 2, 0),
                ],
                "location-lat": [1.0, 2.0, 3.0, 4.0],
                "location-long": [10.0, 20.0, 30.0, 40.0],
            }
        )
        result = select_weekly_observations(frame)
        bird_a = result.filter(pl.col("individual-local-identifier") == "a")
        self.assertEqual(bird_a.height, 2)
        self.assertEqual(bird_a["location-lat"].to_list(), [2.0, 3.0])
        self.assertEqual(bird_a["iso_week"].to_list(), [1, 2])
        self.assertEqual(result.height, 3)

    def test_ties_choose_earlier_observation(self) -> None:
        frame = pl.DataFrame(
            {
                "individual-local-identifier": ["a", "a"],
                "timestamp": [
                    datetime(2024, 1, 4, 10),
                    datetime(2024, 1, 4, 14),
                ],
                "location-lat": [1.0, 2.0],
                "location-long": [10.0, 20.0],
            }
        )
        result = select_weekly_observations(frame)
        self.assertEqual(result["location-lat"].to_list(), [1.0])


if __name__ == "__main__":
    unittest.main()
