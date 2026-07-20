from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta

import polars as pl
import torch

from src.models.birdflow import BirdFlowPrior
from src.models.trajectory_prediction_data import (
    PopulationGroupBatchSampler,
    TrajectoryPredictionDataset,
    grouped_trajectory_split,
)
from src.models.trajectory_predictor import (
    HierarchicalTrajectoryPredictor,
    TrajectoryPredictorConfig,
    grouped_transition_flow_kl,
)


def _encoded_frame() -> pl.DataFrame:
    start = datetime(2024, 1, 1)
    rows: list[dict[str, object]] = []
    for bird_index, bird_id in enumerate(("bird-a", "bird-b", "bird-c")):
        for step in range(8):
            rows.append(
                {
                    "individual-local-identifier": bird_id,
                    "individual-taxon-canonical-name": "Species alpha",
                    "location-lat": 30.0 + bird_index + 0.1 * step,
                    "location-long": 110.0 + bird_index + 0.1 * step,
                    "datetime": start + timedelta(weeks=step),
                    "spatial_coarse_id": (step + bird_index) % 8,
                    "spatial_fine_id": (2 * step + bird_index) % 8,
                    "temperature": 10.0 + step,
                }
            )
    return pl.DataFrame(rows)


def _prior() -> BirdFlowPrior:
    abundance = torch.full((1, 52, 8), 1.0 / 8.0)
    transitions = torch.full((1, 52, 8, 8), 0.02)
    for source in range(8):
        transitions[:, :, source, (source + 1) % 8] = 0.86
    return BirdFlowPrior(["Species alpha"], abundance, transitions)


class BirdFlowPriorStrictTests(unittest.TestCase):
    def test_strict_prior_rejects_invalid_or_zero_probability_rows(self) -> None:
        abundance = torch.full((1, 52, 8), 1.0 / 8.0)
        invalid = abundance.clone()
        invalid[0, 0, 0] = torch.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            BirdFlowPrior(["Species alpha"], invalid, strict=True)

        invalid = abundance.clone()
        invalid[0, 0, 0] = -1.0
        with self.assertRaisesRegex(ValueError, "negative"):
            BirdFlowPrior(["Species alpha"], invalid, strict=True)

        invalid = abundance.clone()
        invalid[0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "all-zero"):
            BirdFlowPrior(["Species alpha"], invalid, strict=True)

        transitions = torch.full((1, 52, 8, 8), 1.0 / 8.0)
        transitions[0, 0, 0] = 0.0
        with self.assertRaisesRegex(ValueError, "all-zero"):
            BirdFlowPrior(["Species alpha"], abundance, transitions, strict=True)

    def test_strict_prior_rejects_week_wrapping_but_accepts_52_to_1(self) -> None:
        abundance = torch.full((1, 52, 8), 1.0 / 8.0)
        transitions = torch.full((1, 52, 8, 8), 1.0 / 8.0)
        prior = BirdFlowPrior(["Species alpha"], abundance, transitions, strict=True)
        with self.assertRaisesRegex(ValueError, r"within \[1, 52\]"):
            prior.sequence_context(
                "Species alpha",
                torch.tensor([0]),
                torch.tensor([1]),
                torch.tensor([0]),
            )
        with self.assertRaisesRegex(ValueError, r"within \[1, 52\]"):
            prior.sequence_context(
                "Species alpha",
                torch.tensor([52]),
                torch.tensor([53]),
                torch.tensor([0]),
            )

        context = prior.sequence_context(
            "Species alpha",
            torch.tensor([52]),
            torch.tensor([1]),
            torch.tensor([0]),
        )
        self.assertTrue(bool(context.flow_mask[0]))

    def test_transition_weight_is_explicit_and_validated(self) -> None:
        abundance = torch.full((1, 52, 8), 1.0 / 8.0)
        transitions = torch.full((1, 52, 8, 8), 1.0 / 8.0)
        with self.assertRaisesRegex(ValueError, "transition_weight"):
            BirdFlowPrior(
                ["Species alpha"],
                abundance,
                transitions,
                strict=True,
                transition_weight=1.1,
            )

        prior = BirdFlowPrior(
            ["Species alpha"],
            abundance,
            transitions,
            strict=True,
            transition_weight=0.5,
        )
        self.assertEqual(prior.transition_weight, 0.5)


class TrajectoryPredictionTests(unittest.TestCase):
    def _model(self, *, birdflow: bool) -> HierarchicalTrajectoryPredictor:
        return HierarchicalTrajectoryPredictor(
            TrajectoryPredictorConfig(
                coarse_vocabulary_size=8,
                fine_vocabulary_size=8,
                model_dim=32,
                num_layers=1,
                num_heads=4,
                feedforward_dim=64,
                dropout=0.0,
                max_sequence_length=4,
                context_dim=1,
                birdflow_context_dim=4 if birdflow else 0,
                use_birdflow_context=birdflow,
            )
        )

    def test_stage_one_forward_save_load_and_sample(self) -> None:
        model = self._model(birdflow=False)
        coarse = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
        fine = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]])
        targets = (coarse + 1) % 8
        output = model(
            coarse,
            fine,
            context=torch.zeros(2, 4, 1),
            coarse_targets=targets,
            fine_targets=(fine + 2) % 8,
        )
        self.assertIsNotNone(output.loss)
        self.assertTrue(torch.isfinite(output.loss))
        output.loss.backward()
        self.assertIsNotNone(model.coarse_head.weight.grad)

        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            restored = HierarchicalTrajectoryPredictor.from_pretrained(directory)
            sampled = restored.sample_next(
                coarse,
                fine,
                context=torch.zeros(2, 4, 1),
                top_k=2,
            )
            self.assertEqual(sampled[0].shape, (2,))
            self.assertEqual(sampled[1].shape, (2,))

    def test_dataset_birdflow_context_and_group_sampler(self) -> None:
        dataset = TrajectoryPredictionDataset(
            _encoded_frame().filter(
                pl.col("individual-local-identifier").is_in(["bird-a", "bird-b"])
            ),
            sequence_length=4,
            stride=4,
            min_sequence_length=2,
            context_columns=["temperature"],
            birdflow_prior=_prior(),
        )
        item = dataset[0]
        self.assertEqual(item["coarse_ids"].shape, (4,))
        self.assertEqual(item["birdflow_context"].shape, (4, 4))
        self.assertEqual(item["birdflow_coarse_prior"].shape, (4, 8))
        self.assertEqual(item["population_target_distribution"].shape, (4, 8))
        self.assertEqual(item["flow_group_ids"].shape, (4,))
        self.assertEqual(item["flow_source_ids"].shape, (4,))
        self.assertTrue(item["flow_mask"][:2].all())

        sampler = PopulationGroupBatchSampler(
            dataset,
            batch_size=2,
            shuffle=False,
        )
        first_batch = next(iter(sampler))
        bird_indices = {
            dataset.window_trajectory_indices[index] for index in first_batch
        }
        self.assertEqual(len(bird_indices), 2)

    def test_sequence_groups_prevent_cross_gap_windows_and_keep_bird_identity(
        self,
    ) -> None:
        frame = (
            _encoded_frame()
            .filter(pl.col("individual-local-identifier") == "bird-a")
            .with_columns(
                pl.Series(
                    "trajectory-segment-id",
                    ["bird-a-seg0"] * 4 + ["bird-a-seg1"] * 4,
                    dtype=pl.String,
                )
            )
        )
        unsegmented = TrajectoryPredictionDataset(
            frame,
            sequence_length=64,
            stride=32,
            min_sequence_length=4,
        )
        segmented = TrajectoryPredictionDataset(
            frame,
            sequence_length=64,
            stride=32,
            min_sequence_length=4,
            sequence_group_column="trajectory-segment-id",
        )

        self.assertEqual(len(unsegmented), 1)
        self.assertEqual(len(segmented), 0)

        usable = frame.with_columns(
            pl.Series(
                "trajectory-segment-id",
                ["bird-a-seg0"] * 3 + ["bird-a-seg1"] * 5,
                dtype=pl.String,
            )
        )
        segmented = TrajectoryPredictionDataset(
            usable,
            sequence_length=64,
            stride=32,
            min_sequence_length=4,
            sequence_group_column="trajectory-segment-id",
        )
        self.assertEqual(len(segmented), 1)
        self.assertEqual(segmented[0]["bird_id"], "bird-a")
        self.assertEqual(set(segmented.window_trajectory_indices), {0})

    def test_sequence_group_cannot_mix_birds(self) -> None:
        frame = _encoded_frame().with_columns(
            pl.lit("shared-segment").alias("trajectory-segment-id")
        )
        with self.assertRaisesRegex(ValueError, "exactly one bird"):
            TrajectoryPredictionDataset(
                frame,
                sequence_length=4,
                stride=4,
                min_sequence_length=2,
                sequence_group_column="trajectory-segment-id",
            )

    def test_stage_three_population_and_flow_losses(self) -> None:
        model = self._model(birdflow=True)
        coarse = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]])
        fine = torch.tensor([[0, 2, 4, 6], [1, 3, 5, 7]])
        prior = torch.full((2, 4, 8), 0.02)
        prior[:, :, 1] = 0.86
        population = torch.full((2, 4, 8), 1.0 / 8.0)
        output = model(
            coarse,
            fine,
            context=torch.zeros(2, 4, 1),
            birdflow_context=torch.zeros(2, 4, 4),
            birdflow_coarse_prior=prior,
            coarse_targets=(coarse + 1) % 8,
            fine_targets=(fine + 2) % 8,
            population_target_distribution=population,
            population_group_ids=torch.zeros(2, 4, dtype=torch.long),
            population_individual_ids=torch.tensor([[0] * 4, [1] * 4]),
            population_mask=torch.ones(2, 4, dtype=torch.bool),
            flow_target_distribution=prior,
            flow_group_ids=torch.zeros(2, 4, dtype=torch.long),
            flow_individual_ids=torch.tensor([[0] * 4, [1] * 4]),
            flow_source_ids=coarse,
            flow_mask=torch.ones(2, 4, dtype=torch.bool),
            population_loss_weight=0.25,
            flow_loss_weight=0.25,
        )
        self.assertEqual(output.population_groups, 1)
        self.assertEqual(output.flow_groups, 1)
        self.assertGreater(float(output.population_loss), 0.0)
        self.assertGreater(float(output.flow_loss), 0.0)
        output.loss.backward()
        self.assertIsNotNone(model.transformer.layers[0].linear1.weight.grad)

    def test_grouped_flow_requires_distinct_birds(self) -> None:
        logits = torch.zeros(2, 2, 8, requires_grad=True)
        sources = torch.tensor([[0, 1], [0, 1]])
        target = torch.full((2, 2, 8), 0.02)
        target[:, :, 2] = 0.86
        groups = torch.zeros(2, 2, dtype=torch.long)
        valid = torch.ones(2, 2, dtype=torch.bool)
        one_bird = torch.zeros(2, 2, dtype=torch.long)
        loss, count = grouped_transition_flow_kl(
            logits,
            sources,
            target,
            groups,
            valid,
            individual_ids=one_bird,
            min_group_size=2,
        )
        self.assertEqual(count, 0)
        self.assertEqual(float(loss), 0.0)

        two_birds = torch.tensor([[0, 0], [1, 1]])
        loss, count = grouped_transition_flow_kl(
            logits,
            sources,
            target,
            groups,
            valid,
            individual_ids=two_birds,
            min_group_size=2,
        )
        self.assertEqual(count, 1)
        self.assertGreater(float(loss), 0.0)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_separate_calibration_temperatures_control_sampling_logits(self) -> None:
        model = HierarchicalTrajectoryPredictor(
            TrajectoryPredictorConfig(
                coarse_vocabulary_size=8,
                fine_vocabulary_size=8,
                model_dim=32,
                num_layers=1,
                num_heads=4,
                feedforward_dim=64,
                dropout=0.0,
                max_sequence_length=4,
                coarse_temperature=2.0,
                fine_temperature=0.5,
            )
        )
        logits = torch.tensor([[0.0, 2.0]])
        self.assertTrue(
            torch.equal(model.calibrated_coarse_logits(logits), logits / 2.0)
        )
        self.assertTrue(torch.equal(model.calibrated_fine_logits(logits), logits / 0.5))

    def test_gated_environment_context_starts_as_small_learnable_residual(self) -> None:
        model = HierarchicalTrajectoryPredictor(
            TrajectoryPredictorConfig(
                coarse_vocabulary_size=8,
                fine_vocabulary_size=8,
                model_dim=32,
                num_layers=1,
                num_heads=4,
                feedforward_dim=64,
                dropout=0.0,
                max_sequence_length=4,
                context_dim=2,
                use_gated_context=True,
            )
        )
        self.assertIsNotNone(model.context_logit_scale_raw)
        scale = torch.nn.functional.softplus(model.context_logit_scale_raw)
        self.assertLess(float(scale), 0.1)
        coarse = torch.tensor([[0, 1, 2, 3]])
        fine = torch.tensor([[0, 2, 4, 6]])
        output = model(
            coarse,
            fine,
            context=torch.ones(1, 4, 2),
            coarse_targets=(coarse + 1) % 8,
            fine_targets=(fine + 2) % 8,
        )
        output.loss.backward()
        self.assertIsNotNone(model.context_logit_scale_raw.grad)

    def test_split_has_no_bird_leakage(self) -> None:
        train, validation = grouped_trajectory_split(
            _encoded_frame(),
            validation_fraction=0.34,
            seed=7,
            split_unit="bird",
        )
        train_birds = set(train["individual-local-identifier"].to_list())
        validation_birds = set(validation["individual-local-identifier"].to_list())
        self.assertFalse(train_birds.intersection(validation_birds))


if __name__ == "__main__":
    unittest.main()
