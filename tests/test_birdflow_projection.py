from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
import torch

from scripts.project_birdflow_to_s1 import (
    encode_coordinates_to_s1,
    project_abundance_frame,
    project_abundance_raster_manifest,
    project_birdflow_archive,
    project_transition_frame,
    validate_week_coverage,
)
from src.models.kronos_spatial import (
    KronosSpatialTokenizer,
    KronosSpatialTokenizerConfig,
)


def _tokenizer() -> KronosSpatialTokenizer:
    torch.manual_seed(17)
    model = KronosSpatialTokenizer(
        KronosSpatialTokenizerConfig(
            model_dim=16,
            latent_bits=4,
            num_layers=1,
            num_heads=4,
            feedforward_dim=32,
            dropout=0.0,
            max_sequence_length=8,
            fourier_bands=2,
        )
    )
    model.eval()
    return model


def _abundance_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "species": ["Species alpha"] * 4,
            "week": [1, 1, 2, 2],
            "latitude": [45.0, 46.0, 47.0, 48.0],
            "longitude": [-90.0, -89.0, -88.0, -87.0],
            "mass": [1.0, 2.5, 3.0, 4.5],
        }
    )


class BirdFlowProjectionTests(unittest.TestCase):
    def test_portable_archive_projection_conserves_all_weekly_mass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            archive_path = Path(directory) / "birdflow.npz"
            np.savez_compressed(
                archive_path,
                species=np.asarray(["Species alpha"]),
                latitude=np.asarray([45.0, 46.0]),
                longitude=np.asarray([-90.0, -89.0]),
                dynamic_mask=np.asarray([[True, False], [True, True]]),
                abundance=np.asarray([[0.25, 0.0], [0.75, 1.0]]),
                transition_01=np.asarray([[0.2], [0.8]]),
                transition_02=np.asarray([[0.4, 0.6]]),
                metadata_json=np.asarray(
                    [json.dumps({"week_count": 2, "format": "test"})]
                ),
            )
            abundance, transitions, qa = project_birdflow_archive(
                archive_path,
                _tokenizer(),
                week_count=2,
                batch_size=1,
            )

        abundance_totals = abundance.group_by("week").agg(pl.col("mass").sum())
        transition_totals = transitions.group_by("week").agg(pl.col("mass").sum())
        self.assertEqual(abundance["week"].unique().sort().to_list(), [1, 2])
        self.assertEqual(transitions["week"].unique().sort().to_list(), [1, 2])
        np.testing.assert_allclose(abundance_totals["mass"].to_numpy(), 1.0)
        np.testing.assert_allclose(transition_totals["mass"].to_numpy(), 1.0)
        self.assertEqual(qa["source_cells"], 2)

    def test_coordinate_encoding_is_order_invariant(self) -> None:
        model = _tokenizer()
        latitude = np.asarray([45.0, 46.0, 45.0])
        longitude = np.asarray([-90.0, -89.0, -90.0])
        direct = encode_coordinates_to_s1(model, latitude, longitude, batch_size=2)
        reversed_ids = encode_coordinates_to_s1(
            model,
            latitude[::-1],
            longitude[::-1],
            batch_size=1,
        )[::-1]
        np.testing.assert_array_equal(direct, reversed_ids)
        self.assertEqual(direct[0], direct[2])

    def test_abundance_projection_conserves_each_week_mass(self) -> None:
        projected = project_abundance_frame(
            _abundance_frame(),
            _tokenizer(),
            week_count=2,
            batch_size=2,
        )
        totals = {
            int(row["week"]): float(row["mass"])
            for row in projected.group_by("week")
            .agg(pl.col("mass").sum())
            .iter_rows(named=True)
        }
        self.assertEqual(
            set(projected.columns),
            {
                "species",
                "week",
                "spatial_coarse_id",
                "mass",
            },
        )
        self.assertAlmostEqual(totals[1], 3.5)
        self.assertAlmostEqual(totals[2], 7.5)
        self.assertTrue(
            projected["spatial_coarse_id"].is_between(0, 3, closed="both").all()
        )

    def test_transition_projection_conserves_mass(self) -> None:
        frame = pl.DataFrame(
            {
                "species": ["Species alpha"] * 3,
                "week": [1, 1, 1],
                "source_latitude": [45.0, 45.0, 46.0],
                "source_longitude": [-90.0, -90.0, -89.0],
                "destination_latitude": [46.0, 47.0, 47.0],
                "destination_longitude": [-89.0, -88.0, -88.0],
                "mass": [0.2, 0.3, 0.5],
            }
        )
        projected = project_transition_frame(
            frame,
            _tokenizer(),
            week_count=1,
            batch_size=2,
        )
        self.assertAlmostEqual(float(projected["mass"].sum()), 1.0)
        self.assertTrue(
            projected["source_coarse_id"].is_between(0, 3, closed="both").all()
        )
        self.assertTrue(
            projected["destination_coarse_id"].is_between(0, 3, closed="both").all()
        )

    def test_missing_week_is_rejected_unless_explicitly_allowed(self) -> None:
        frame = pl.DataFrame(
            {"species": ["Species alpha", "Species alpha"], "week": [1, 3]}
        )
        with self.assertRaisesRegex(ValueError, "missing weeks"):
            validate_week_coverage(frame, week_count=3)
        validate_week_coverage(
            frame,
            week_count=3,
            allow_missing_weeks=True,
        )

    def test_invalid_mass_and_coordinates_are_rejected(self) -> None:
        negative = _abundance_frame().with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(-1.0)
            .otherwise(pl.col("mass"))
            .alias("mass")
        )
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            project_abundance_frame(negative, _tokenizer(), week_count=2)

        invalid_latitude = _abundance_frame().with_columns(
            pl.when(pl.int_range(pl.len()) == 0)
            .then(91.0)
            .otherwise(pl.col("latitude"))
            .alias("latitude")
        )
        with self.assertRaisesRegex(ValueError, "latitude"):
            project_abundance_frame(invalid_latitude, _tokenizer(), week_count=2)

    @unittest.skipUnless(
        importlib.util.find_spec("rasterio") is not None,
        "rasterio is not installed",
    )
    def test_geotiff_manifest_ignores_nodata_and_conserves_mass(self) -> None:
        import rasterio
        from rasterio.transform import from_origin

        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            raster_path = directory_path / "week_01.tif"
            with rasterio.open(
                raster_path,
                "w",
                driver="GTiff",
                height=2,
                width=2,
                count=1,
                dtype="float32",
                crs="EPSG:4326",
                transform=from_origin(-100.0, 50.0, 1.0, 1.0),
                nodata=-9999.0,
            ) as dataset:
                dataset.write(
                    np.asarray([[1.0, -9999.0], [2.0, 3.0]], dtype=np.float32),
                    1,
                )
            manifest = pl.DataFrame(
                {
                    "species": ["Species alpha"],
                    "week": [1],
                    "path": [raster_path.name],
                    "band": [1],
                }
            )
            projected = project_abundance_raster_manifest(
                manifest,
                _tokenizer(),
                manifest_directory=directory_path,
                week_count=1,
                batch_size=2,
            )
            self.assertAlmostEqual(float(projected["mass"].sum()), 6.0)


if __name__ == "__main__":
    unittest.main()
