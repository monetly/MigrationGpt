from __future__ import annotations

import math
import unittest
from datetime import datetime, timedelta
from types import SimpleNamespace

import torch
from torch import Tensor, nn

from src.models.birdflow import BirdFlowPrior
from src.models.environment import WeeklyEnvironmentalClimatology
from src.models.kronos_spatial import (
    KronosSpatialTokenizer,
    KronosSpatialTokenizerConfig,
)
from src.models.trajectory_predictor import (
    HierarchicalTrajectoryPredictor,
    TrajectoryPredictorConfig,
)
from src.models.trajectory_rollout import (
    TrajectoryRolloutConfig,
    rollout_trajectories,
    unit_sphere_to_latlon,
)


class RecordingPredictor(nn.Module):
    def __init__(self, *, context_dim: int = 0, birdflow: bool = False) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            coarse_vocabulary_size=4,
            fine_vocabulary_size=4,
            max_sequence_length=3,
            context_dim=context_dim,
            use_birdflow_context=birdflow,
            birdflow_context_dim=4 if birdflow else 0,
        )
        self.context_calls: list[Tensor | None] = []
        self.birdflow_calls: list[Tensor | None] = []
        self.prior_calls: list[Tensor | None] = []

    @torch.no_grad()
    def sample_next(
        self,
        coarse_ids: Tensor,
        fine_ids: Tensor,
        *,
        context: Tensor | None = None,
        birdflow_context: Tensor | None = None,
        birdflow_coarse_prior: Tensor | None = None,
        **_: object,
    ) -> tuple[Tensor, Tensor]:
        self.context_calls.append(None if context is None else context.detach().cpu())
        self.birdflow_calls.append(
            None if birdflow_context is None else birdflow_context.detach().cpu()
        )
        self.prior_calls.append(
            None
            if birdflow_coarse_prior is None
            else birdflow_coarse_prior.detach().cpu()
        )
        return (coarse_ids[:, -1] + 1) % 4, (fine_ids[:, -1] + 2) % 4


class RecordingTokenizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            subtoken_vocabulary_size=4,
            max_sequence_length=2,
        )
        self.decode_lengths: list[int] = []

    @torch.no_grad()
    def decode_ids(
        self,
        coarse_ids: Tensor,
        fine_ids: Tensor,
        padding_mask: Tensor | None = None,
    ) -> Tensor:
        del padding_mask
        self.decode_lengths.append(coarse_ids.shape[1])
        longitude = coarse_ids.float() * (math.pi / 2.0)
        latitude = (fine_ids.float() - 1.5) * 0.2
        output = torch.zeros(
            *coarse_ids.shape,
            11,
            dtype=torch.float32,
            device=coarse_ids.device,
        )
        output[..., 0] = torch.cos(latitude) * torch.cos(longitude)
        output[..., 1] = torch.cos(latitude) * torch.sin(longitude)
        output[..., 2] = torch.sin(latitude)
        return output


def _timestamps(length: int) -> list[datetime]:
    start = datetime(2024, 1, 1)
    return [start + timedelta(days=7 * index) for index in range(length)]


def _real_models() -> tuple[HierarchicalTrajectoryPredictor, KronosSpatialTokenizer]:
    torch.manual_seed(31)
    predictor = HierarchicalTrajectoryPredictor(
        TrajectoryPredictorConfig(
            coarse_vocabulary_size=8,
            fine_vocabulary_size=8,
            model_dim=16,
            num_layers=1,
            num_heads=4,
            feedforward_dim=32,
            dropout=0.0,
            max_sequence_length=4,
        )
    )
    tokenizer = KronosSpatialTokenizer(
        KronosSpatialTokenizerConfig(
            model_dim=16,
            latent_bits=6,
            num_layers=1,
            num_heads=4,
            feedforward_dim=32,
            dropout=0.0,
            max_sequence_length=4,
            fourier_bands=2,
        )
    )
    return predictor, tokenizer


class TrajectoryRolloutTests(unittest.TestCase):
    def test_environment_context_follows_generated_s1_and_next_week(self) -> None:
        values = torch.empty(52, 4, 1)
        for week in range(1, 53):
            for coarse in range(4):
                values[week - 1, coarse, 0] = week * 10 + coarse
        environment = WeeklyEnvironmentalClimatology(values, ["weather"])
        predictor = RecordingPredictor(context_dim=1)
        rollout_trajectories(
            predictor,
            RecordingTokenizer(),
            torch.tensor([0, 1]),
            torch.tensor([0, 1]),
            _timestamps(2),
            normalized_history_context=torch.tensor([[1.0], [2.0]]),
            environment_climatology=environment,
            context_mean=torch.tensor([0.0]),
            context_scale=torch.tensor([1.0]),
            config=TrajectoryRolloutConfig(steps=3, num_samples=1, seed=5),
        )
        calls = [
            call[0, :, 0].tolist()
            for call in predictor.context_calls
            if call is not None
        ]
        self.assertEqual(calls, [[1.0, 2.0], [1.0, 2.0, 42.0], [2.0, 42.0, 53.0]])

    def test_future_context_is_revealed_only_after_each_sampled_step(self) -> None:
        predictor = RecordingPredictor(context_dim=1)
        tokenizer = RecordingTokenizer()
        result = rollout_trajectories(
            predictor,
            tokenizer,
            torch.tensor([0, 1]),
            torch.tensor([0, 1]),
            _timestamps(2),
            normalized_history_context=torch.tensor([[1.0], [2.0]]),
            normalized_future_context=torch.tensor([[10.0], [20.0], [30.0]]),
            config=TrajectoryRolloutConfig(steps=3, num_samples=1, seed=5),
        )
        self.assertEqual(
            [
                call[0, :, 0].tolist()
                for call in predictor.context_calls
                if call is not None
            ],
            [[1.0, 2.0], [1.0, 2.0, 10.0], [2.0, 10.0, 20.0]],
        )
        self.assertEqual(tokenizer.decode_lengths, [2, 2, 2])
        self.assertEqual(result.timestamps, tuple(_timestamps(5)[2:]))
        self.assertTrue(
            all(
                current > previous
                for previous, current in zip(
                    result.timestamps,
                    result.timestamps[1:],
                    strict=False,
                )
            )
        )

    def test_independent_sample_seeds_are_exactly_reproducible(self) -> None:
        predictor, tokenizer = _real_models()
        predictor.train()
        tokenizer.train()
        config = TrajectoryRolloutConfig(
            steps=4,
            num_samples=3,
            temperature=0.9,
            top_k=4,
            seed=77,
            batch_size=2,
        )
        first = rollout_trajectories(
            predictor,
            tokenizer,
            torch.tensor([0, 1]),
            torch.tensor([2, 3]),
            _timestamps(2),
            config=config,
        )
        second = rollout_trajectories(
            predictor,
            tokenizer,
            torch.tensor([0, 1]),
            torch.tensor([2, 3]),
            _timestamps(2),
            config=config,
        )
        self.assertTrue(torch.equal(first.coarse_ids, second.coarse_ids))
        self.assertTrue(torch.equal(first.fine_ids, second.fine_ids))
        self.assertTrue(torch.equal(first.latitude, second.latitude))
        self.assertEqual(first.sample_seeds, (77, 78, 79))

        sequential_batches = rollout_trajectories(
            predictor,
            tokenizer,
            torch.tensor([0, 1]),
            torch.tensor([2, 3]),
            _timestamps(2),
            config=TrajectoryRolloutConfig(
                steps=4,
                num_samples=3,
                temperature=0.9,
                top_k=4,
                seed=77,
                batch_size=1,
            ),
        )
        self.assertTrue(torch.equal(first.coarse_ids, sequential_batches.coarse_ids))
        self.assertTrue(torch.equal(first.fine_ids, sequential_batches.fine_ids))

        seed_78 = rollout_trajectories(
            predictor,
            tokenizer,
            torch.tensor([0, 1]),
            torch.tensor([2, 3]),
            _timestamps(2),
            config=TrajectoryRolloutConfig(
                steps=4,
                num_samples=1,
                temperature=0.9,
                top_k=4,
                seed=78,
            ),
        )
        self.assertTrue(torch.equal(first.coarse_ids[1], seed_78.coarse_ids[0]))
        self.assertTrue(torch.equal(first.fine_ids[1], seed_78.fine_ids[0]))
        self.assertTrue(predictor.training)
        self.assertTrue(tokenizer.training)
        self.assertTrue(first.latitude.isfinite().all())
        self.assertTrue(first.longitude.isfinite().all())
        self.assertTrue(first.latitude.abs().le(90.0).all())
        self.assertTrue(first.longitude.abs().le(180.0).all())

    def test_explicit_irregular_forecast_timestamps_are_preserved(self) -> None:
        predictor = RecordingPredictor()
        tokenizer = RecordingTokenizer()
        history = _timestamps(2)
        forecast = [
            history[-1] + timedelta(days=2),
            history[-1] + timedelta(days=11),
            history[-1] + timedelta(days=25, hours=3),
        ]
        result = rollout_trajectories(
            predictor,
            tokenizer,
            torch.tensor([0, 1]),
            torch.tensor([0, 1]),
            history,
            forecast_timestamps=forecast,
            config=TrajectoryRolloutConfig(steps=3, num_samples=1, seed=5),
        )
        self.assertEqual(result.timestamps, tuple(forecast))
        with self.assertRaisesRegex(ValueError, "after history"):
            rollout_trajectories(
                predictor,
                tokenizer,
                torch.tensor([0, 1]),
                torch.tensor([0, 1]),
                history,
                forecast_timestamps=[history[-1]],
                config=TrajectoryRolloutConfig(steps=1, num_samples=1),
            )

    def test_birdflow_context_updates_with_generated_history(self) -> None:
        abundance = torch.full((1, 52, 4), 0.25)
        transitions = torch.zeros(1, 52, 4, 4)
        for source in range(4):
            transitions[:, :, source, (source + 1) % 4] = 1.0
        prior = BirdFlowPrior(["Species alpha"], abundance, transitions)
        predictor = RecordingPredictor(birdflow=True)
        tokenizer = RecordingTokenizer()
        result = rollout_trajectories(
            predictor,
            tokenizer,
            torch.tensor([0, 1]),
            torch.tensor([0, 1]),
            _timestamps(2),
            species="Species alpha",
            birdflow_prior=prior,
            config=TrajectoryRolloutConfig(steps=3, num_samples=1, seed=9),
        )
        self.assertEqual(result.coarse_ids.tolist(), [[2, 3, 0]])
        self.assertEqual(
            [call.shape[1] for call in predictor.birdflow_calls if call is not None],
            [2, 3, 3],
        )
        self.assertTrue(all(call is not None for call in predictor.prior_calls))
        self.assertAlmostEqual(
            float(predictor.prior_calls[0][0, -1].sum()),
            1.0,
        )

    def test_invalid_history_context_and_birdflow_are_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            rollout_trajectories(
                RecordingPredictor(),
                RecordingTokenizer(),
                torch.tensor([0, 1]),
                torch.tensor([0, 1]),
                [datetime(2024, 1, 2), datetime(2024, 1, 1)],
                config=TrajectoryRolloutConfig(steps=1, num_samples=1),
            )
        with self.assertRaisesRegex(ValueError, "future context"):
            rollout_trajectories(
                RecordingPredictor(context_dim=1),
                RecordingTokenizer(),
                torch.tensor([0]),
                torch.tensor([0]),
                _timestamps(1),
                normalized_history_context=torch.tensor([[1.0]]),
                config=TrajectoryRolloutConfig(steps=1, num_samples=1),
            )
        with self.assertRaisesRegex(ValueError, "requires birdflow_prior"):
            rollout_trajectories(
                RecordingPredictor(birdflow=True),
                RecordingTokenizer(),
                torch.tensor([0]),
                torch.tensor([0]),
                _timestamps(1),
                species="Species alpha",
                config=TrajectoryRolloutConfig(steps=1, num_samples=1),
            )

    def test_unit_sphere_conversion_normalizes_decoder_output(self) -> None:
        latitude, longitude = unit_sphere_to_latlon(
            torch.tensor([[2.0, 0.0, 0.0], [0.0, 0.0, 3.0]])
        )
        torch.testing.assert_close(latitude, torch.tensor([0.0, 90.0]))
        torch.testing.assert_close(longitude, torch.tensor([0.0, 0.0]))
        with self.assertRaisesRegex(ValueError, "zero-length"):
            unit_sphere_to_latlon(torch.zeros(3))
        with self.assertRaisesRegex(ValueError, "batch_size"):
            TrajectoryRolloutConfig(batch_size=0)


if __name__ == "__main__":
    unittest.main()
