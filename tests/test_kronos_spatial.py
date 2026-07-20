from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import torch

from src.models.kronos_spatial import (
    EARTH_RADIUS_KM,
    KronosSpatialTokenizer,
    KronosSpatialTokenizerConfig,
    binary_to_subtoken_ids,
    build_spatial_features,
    latlon_to_unit_sphere,
    subtoken_ids_to_binary,
)
from src.models.kronos_spatial_data import (
    SpatialTokenizerDataset,
    encode_spatial_dataframe,
    fit_standardizer_from_dataset,
    split_window_indices_by_bird,
)


def _trajectory_frame(points: int = 12) -> pl.DataFrame:
    start = datetime(2024, 3, 1)
    return pl.DataFrame(
        {
            "individual-local-identifier": ["bird-a"] * points,
            "location-lat": [30.0 + index * 0.05 for index in range(points)],
            "location-long": [110.0 + index * 0.08 for index in range(points)],
            "datetime": [start + timedelta(hours=2 * index) for index in range(points)],
        }
    )


class SpatialFeatureTests(unittest.TestCase):
    def test_unit_sphere_and_dateline_transition(self) -> None:
        latitude = torch.tensor([0.0, 0.0])
        longitude = torch.tensor([179.0, -179.0])
        sphere = latlon_to_unit_sphere(latitude, longitude)
        self.assertTrue(torch.allclose(sphere.norm(dim=-1), torch.ones(2)))

        features = build_spatial_features(
            latitude,
            longitude,
            torch.tensor([0.0, 2.0]),
        )
        distance_km = torch.expm1(features[1, 5]).item()
        self.assertGreater(distance_km, 200.0)
        self.assertLess(distance_km, 230.0)
        self.assertTrue(torch.isfinite(features).all())

    def test_binary_subtoken_round_trip(self) -> None:
        coarse = torch.tensor([[0, 1, 127, 255]])
        fine = torch.tensor([[255, 128, 2, 0]])
        codes = subtoken_ids_to_binary(coarse, fine, latent_bits=16)
        recovered_coarse, recovered_fine = binary_to_subtoken_ids(codes)
        self.assertTrue(torch.equal(recovered_coarse, coarse))
        self.assertTrue(torch.equal(recovered_fine, fine))


class KronosTokenizerTests(unittest.TestCase):
    def _model(self, sequence_length: int = 8) -> KronosSpatialTokenizer:
        return KronosSpatialTokenizer(
            KronosSpatialTokenizerConfig(
                model_dim=32,
                latent_bits=16,
                num_layers=1,
                num_heads=4,
                feedforward_dim=64,
                dropout=0.0,
                max_sequence_length=sequence_length,
                fourier_bands=2,
            )
        )

    def _grid_model(self) -> KronosSpatialTokenizer:
        return KronosSpatialTokenizer(
            KronosSpatialTokenizerConfig(
                latent_bits=16,
                token_local_geography=True,
                hierarchical_grid_geography=True,
                grid_latitude_min=20.0,
                grid_latitude_max=60.0,
                grid_longitude_min=-120.0,
                grid_longitude_max=-60.0,
            )
        )

    def test_forward_backward_and_save_load(self) -> None:
        features = build_spatial_features(
            torch.tensor([[30.0, 30.1, 30.2, 30.4]]),
            torch.tensor([[110.0, 110.2, 110.5, 110.9]]),
            torch.tensor([[0.0, 2.0, 2.0, 4.0]]),
        )
        model = self._model(sequence_length=4)
        model.standardizer.fit(features)
        output = model(features)
        self.assertTrue(torch.isfinite(output.loss))
        self.assertEqual(output.coarse_ids.shape, (1, 4))
        self.assertEqual(output.fine_ids.shape, (1, 4))
        self.assertTrue(torch.all(output.coarse_ids < 256))
        self.assertTrue(torch.all(output.fine_ids < 256))
        output.loss.backward()
        self.assertIsNotNone(model.quantizer.projection.weight.grad)

        model.eval()
        expected = model.encode(features)
        with tempfile.TemporaryDirectory() as temp_dir:
            model.save_pretrained(temp_dir)
            restored = KronosSpatialTokenizer.from_pretrained(temp_dir)
            actual = restored.encode(features)
            self.assertTrue(torch.equal(expected[0], actual[0]))
            self.assertTrue(torch.equal(expected[1], actual[1]))
            self.assertTrue((Path(temp_dir) / model.config_name).exists())

    def test_dataframe_encoding_and_language_tokens(self) -> None:
        frame = _trajectory_frame()
        dataset = SpatialTokenizerDataset(
            frame,
            sequence_length=8,
            stride=4,
            min_sequence_length=4,
        )
        model = self._model()
        fit_standardizer_from_dataset(model, dataset)
        encoded = encode_spatial_dataframe(frame, model)
        self.assertIn("spatial_coarse_id", encoded.columns)
        self.assertIn("spatial_fine_id", encoded.columns)
        self.assertEqual(encoded.height, frame.height)

        self.assertTrue(encoded["spatial_coarse_id"].is_between(0, 255).all())
        self.assertTrue(encoded["spatial_fine_id"].is_between(0, 255).all())

    def test_dataframe_encoding_is_invariant_to_future_observations(self) -> None:
        frame = _trajectory_frame()
        dataset = SpatialTokenizerDataset(
            frame,
            sequence_length=8,
            stride=4,
            min_sequence_length=4,
        )
        model = self._model()
        fit_standardizer_from_dataset(model, dataset)

        prefix = encode_spatial_dataframe(frame.head(7), model, batch_size=3)
        complete = encode_spatial_dataframe(frame, model, batch_size=4).head(7)

        self.assertEqual(
            prefix["spatial_coarse_id"].to_list(),
            complete["spatial_coarse_id"].to_list(),
        )
        self.assertEqual(
            prefix["spatial_fine_id"].to_list(),
            complete["spatial_fine_id"].to_list(),
        )

    def test_causal_tokenizer_direct_encoding_is_future_invariant(self) -> None:
        model = KronosSpatialTokenizer(
            KronosSpatialTokenizerConfig(
                model_dim=32,
                latent_bits=16,
                num_layers=1,
                num_heads=4,
                feedforward_dim=64,
                dropout=0.0,
                max_sequence_length=8,
                fourier_bands=2,
                causal_attention=True,
                geographic_loss_weight=2.0,
            )
        )
        features = build_spatial_features(
            torch.tensor([[30.0, 30.1, 30.2, 30.4]]),
            torch.tensor([[110.0, 110.2, 110.5, 110.9]]),
            torch.tensor([[0.0, 2.0, 2.0, 4.0]]),
        )
        model.standardizer.fit(features)
        complete = model.encode(features)
        prefix = model.encode(features[:, :3])
        self.assertTrue(torch.equal(complete[0][:, :3], prefix[0]))
        self.assertTrue(torch.equal(complete[1][:, :3], prefix[1]))
        output = model(features)
        self.assertTrue(torch.isfinite(output.geographic_loss))

    def test_token_local_geography_is_history_and_motion_invariant(self) -> None:
        model = KronosSpatialTokenizer(
            KronosSpatialTokenizerConfig(
                model_dim=32,
                latent_bits=16,
                num_layers=2,
                num_heads=4,
                feedforward_dim=64,
                dropout=0.0,
                max_sequence_length=8,
                fourier_bands=2,
                geographic_loss_weight=100.0,
                token_local_geography=True,
                bit_balance_loss_weight=0.1,
                code_decorrelation_loss_weight=0.1,
                spatial_code_loss_weight=0.1,
                fine_improvement_loss_weight=10.0,
                fine_improvement_margin=1e-5,
            )
        )
        first = build_spatial_features(
            torch.tensor([[20.0, 25.0, 30.0]]),
            torch.tensor([[100.0, 105.0, 110.0]]),
            torch.tensor([[0.0, 24.0, 24.0]]),
        )
        second = build_spatial_features(
            torch.tensor([[45.0, 40.0, 30.0]]),
            torch.tensor([[125.0, 120.0, 110.0]]),
            torch.tensor([[0.0, 168.0, 336.0]]),
        )
        model.standardizer.fit(torch.cat((first, second), dim=1))
        first_ids = model.encode(first)
        second_ids = model.encode(second)
        self.assertTrue(torch.equal(first_ids[0][:, -1], second_ids[0][:, -1]))
        self.assertTrue(torch.equal(first_ids[1][:, -1], second_ids[1][:, -1]))

        first_decode = model.decode_ids(*first_ids)[:, -1]
        second_decode = model.decode_ids(*second_ids)[:, -1]
        self.assertTrue(torch.allclose(first_decode, second_decode))
        output = model(torch.cat((first, second), dim=0))
        for loss in (
            output.loss,
            output.bit_balance_loss,
            output.code_decorrelation_loss,
            output.spatial_code_loss,
            output.fine_improvement_loss,
        ):
            self.assertTrue(torch.isfinite(loss))

    def test_token_local_dataframe_encoding_ignores_other_rows(self) -> None:
        frame = _trajectory_frame()
        dataset = SpatialTokenizerDataset(
            frame,
            sequence_length=8,
            stride=4,
            min_sequence_length=4,
        )
        model = KronosSpatialTokenizer(
            KronosSpatialTokenizerConfig(
                model_dim=32,
                latent_bits=16,
                num_layers=1,
                num_heads=4,
                feedforward_dim=64,
                dropout=0.0,
                max_sequence_length=8,
                fourier_bands=2,
                token_local_geography=True,
                geographic_loss_weight=1.0,
            )
        )
        fit_standardizer_from_dataset(model, dataset)
        complete = encode_spatial_dataframe(frame, model, batch_size=3)
        isolated = encode_spatial_dataframe(frame.slice(5, 1), model, batch_size=1)
        self.assertEqual(
            complete["spatial_coarse_id"][5],
            isolated["spatial_coarse_id"][0],
        )
        self.assertEqual(
            complete["spatial_fine_id"][5],
            isolated["spatial_fine_id"][0],
        )

    def test_hierarchical_grid_is_stable_local_and_fine_refines_coarse(self) -> None:
        model = self._grid_model()
        first = build_spatial_features(
            torch.tensor([[25.0, 30.0, 35.0]]),
            torch.tensor([[-110.0, -100.0, -90.0]]),
            torch.tensor([[0.0, 12.0, 24.0]]),
        )
        second = build_spatial_features(
            torch.tensor([[50.0, 45.0, 35.0]]),
            torch.tensor([[-70.0, -80.0, -90.0]]),
            torch.tensor([[0.0, 168.0, 336.0]]),
        )
        first_ids = model.encode(first)
        second_ids = model.encode(second)
        self.assertTrue(torch.equal(first_ids[0][:, -1], second_ids[0][:, -1]))
        self.assertTrue(torch.equal(first_ids[1][:, -1], second_ids[1][:, -1]))
        self.assertTrue(
            torch.allclose(
                model.decode_ids(*first_ids)[:, -1],
                model.decode_ids(*second_ids)[:, -1],
            )
        )

        nearby = build_spatial_features(
            torch.tensor([[30.0, 30.0]]),
            torch.tensor([[-100.0, -99.7]]),
        )
        nearby_coarse, nearby_fine = model.encode(nearby)
        self.assertEqual(nearby_coarse[0, 0], nearby_coarse[0, 1])
        self.assertNotEqual(nearby_fine[0, 0], nearby_fine[0, 1])

        output = model(first)
        self.assertLess(output.fine_loss, output.coarse_loss)
        self.assertTrue(torch.isfinite(output.loss))
        with tempfile.TemporaryDirectory() as temp_dir:
            model.save_pretrained(temp_dir)
            restored = KronosSpatialTokenizer.from_pretrained(temp_dir)
            restored_ids = restored.encode(first)
        self.assertTrue(torch.equal(first_ids[0], restored_ids[0]))
        self.assertTrue(torch.equal(first_ids[1], restored_ids[1]))

    def test_hierarchical_grid_dataframe_encoding_ignores_other_rows(self) -> None:
        model = self._grid_model()
        frame = _trajectory_frame().with_columns(pl.col("location-long") - 210.0)
        complete = encode_spatial_dataframe(frame, model, batch_size=3)
        isolated = encode_spatial_dataframe(frame.slice(5, 1), model, batch_size=1)
        self.assertEqual(
            complete["spatial_coarse_id"][5],
            isolated["spatial_coarse_id"][0],
        )
        self.assertEqual(
            complete["spatial_fine_id"][5],
            isolated["spatial_fine_id"][0],
        )

    def test_hierarchical_grid_latlon_round_trip_stays_in_same_cell(self) -> None:
        model = self._grid_model()
        latitude = torch.tensor([[20.0, 31.25, 45.5, 60.0]])
        longitude = torch.tensor([[-120.0, -101.75, -79.25, -60.0]])

        coarse_ids, fine_ids = model.encode_latlon(latitude, longitude)
        decoded_latitude, decoded_longitude = model.decode_latlon(coarse_ids, fine_ids)
        recovered = model.encode_latlon(decoded_latitude, decoded_longitude)
        self.assertTrue(torch.equal(recovered[0], coarse_ids))
        self.assertTrue(torch.equal(recovered[1], fine_ids))

        lat_lo, lat_hi, lon_lo, lon_hi = model.geographic_cell_bounds(
            coarse_ids, fine_ids
        )
        for values in (latitude, decoded_latitude):
            self.assertTrue(torch.all(values >= lat_lo - 1e-5))
            self.assertTrue(torch.all(values <= lat_hi + 1e-5))
        for values in (longitude, decoded_longitude):
            self.assertTrue(torch.all(values >= lon_lo - 1e-5))
            self.assertTrue(torch.all(values <= lon_hi + 1e-5))

        source_sphere = latlon_to_unit_sphere(latitude.double(), longitude.double())
        decoded_sphere = latlon_to_unit_sphere(
            decoded_latitude.double(), decoded_longitude.double()
        )
        error_km = (
            torch.acos((source_sphere * decoded_sphere).sum(dim=-1).clamp(-1.0, 1.0))
            * EARTH_RADIUS_KM
        )
        center_error_bound_km = model.geographic_cell_center_error_bound_km(
            coarse_ids, fine_ids
        )
        self.assertTrue(torch.all(error_km <= center_error_bound_km + 1e-5))

    def test_hierarchical_grid_refuses_out_of_domain_coordinates(self) -> None:
        model = self._grid_model()
        with self.assertRaisesRegex(ValueError, "refuses to clip"):
            model.encode_latlon(torch.tensor([19.9]), torch.tensor([-100.0]))
        with self.assertRaisesRegex(ValueError, "refuses to clip"):
            model.encode_latlon(torch.tensor([30.0]), torch.tensor([-59.9]))
        with self.assertRaisesRegex(ValueError, "refuses to clip"):
            model.encode_latlon(
                torch.tensor([19.99999], dtype=torch.float64),
                torch.tensor([-100.0], dtype=torch.float64),
            )

        features = torch.zeros(1, 1, model.config.input_dim)
        features[..., :3] = latlon_to_unit_sphere(
            torch.tensor([[19.99999]]), torch.tensor([[-100.0]])
        )
        with self.assertRaisesRegex(ValueError, "refuses to clip"):
            model.encode(features)

    def test_hierarchical_grid_global_boundaries_and_dtypes_are_exact(self) -> None:
        model = self._grid_model()
        expected: tuple[torch.Tensor, torch.Tensor] | None = None
        for dtype in (torch.float32, torch.float64):
            coarse, fine = model.encode_latlon(
                torch.tensor([20.0, 60.0, 31.25], dtype=dtype),
                torch.tensor([-120.0, -60.0, -101.75], dtype=dtype),
            )
            self.assertEqual((int(coarse[0]), int(fine[0])), (0, 0))
            self.assertEqual((int(coarse[1]), int(fine[1])), (255, 255))
            if expected is None:
                expected = (coarse, fine)
            else:
                self.assertTrue(torch.equal(coarse, expected[0]))
                self.assertTrue(torch.equal(fine, expected[1]))

        if torch.cuda.is_available():
            cuda_ids = model.cuda().encode_latlon(
                torch.tensor([20.0, 60.0, 31.25], device="cuda"),
                torch.tensor([-120.0, -60.0, -101.75], device="cuda"),
            )
            assert expected is not None
            self.assertTrue(torch.equal(cuda_ids[0].cpu(), expected[0]))
            self.assertTrue(torch.equal(cuda_ids[1].cpu(), expected[1]))

    def test_hierarchical_grid_internal_boundary_is_lower_inclusive(self) -> None:
        model = self._grid_model()
        boundary = torch.tensor(-90.0, dtype=torch.float64)
        below = torch.nextafter(boundary, torch.tensor(float("-inf")))
        above = torch.nextafter(boundary, torch.tensor(float("inf")))
        coarse, fine = model.encode_latlon(
            torch.tensor([30.0, 30.0, 30.0], dtype=torch.float64),
            torch.stack((below, boundary, above)),
        )

        self.assertNotEqual(
            (int(coarse[0]), int(fine[0])), (int(coarse[1]), int(fine[1]))
        )
        self.assertEqual((int(coarse[1]), int(fine[1])), (int(coarse[2]), int(fine[2])))

    def test_hierarchical_grid_ignores_invalid_padded_coordinates(self) -> None:
        model = self._grid_model()
        features = torch.zeros(1, 2, model.config.input_dim)
        features[0, 0, :3] = latlon_to_unit_sphere(
            torch.tensor(30.0), torch.tensor(-100.0)
        )
        coarse_ids, fine_ids = model.encode(
            features,
            padding_mask=torch.tensor([[False, True]]),
        )
        self.assertTrue(coarse_ids[0, 0] >= 0)
        self.assertTrue(fine_ids[0, 0] >= 0)

    def test_bird_level_split_has_no_window_leakage(self) -> None:
        frames = [
            _trajectory_frame().with_columns(
                pl.lit(f"bird-{index}").alias("individual-local-identifier")
            )
            for index in range(4)
        ]
        dataset = SpatialTokenizerDataset(
            pl.concat(frames),
            sequence_length=8,
            stride=4,
            min_sequence_length=4,
        )
        training, validation, validation_birds = split_window_indices_by_bird(
            dataset,
            validation_fraction=0.25,
            seed=42,
        )
        window_birds = dataset.window_bird_ids
        training_birds = {window_birds[index] for index in training}
        held_out_birds = {window_birds[index] for index in validation}
        self.assertFalse(training_birds.intersection(held_out_birds))
        self.assertEqual(held_out_birds, set(validation_birds))
        self.assertEqual(
            (training, validation, validation_birds),
            split_window_indices_by_bird(
                dataset,
                validation_fraction=0.25,
                seed=42,
            ),
        )


if __name__ == "__main__":
    unittest.main()
