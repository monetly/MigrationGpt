"""Trajectory modelling helpers and the Kronos spatial tokenizer."""

from .birdflow import BirdFlowPrior  # noqa: F401
from .encoding import (  # noqa: F401
    HybridEncodingConfig,
    MigrationSequenceDataset,
    SequenceWindowConfig,
    TelemetryFeatureEngineer,
)
from .kronos_spatial import (  # noqa: F401
    KronosSpatialTokenizer,
    KronosSpatialTokenizerConfig,
    binary_to_subtoken_ids,
    build_spatial_features,
    latlon_to_unit_sphere,
    subtoken_ids_to_binary,
)
from .kronos_spatial_data import (  # noqa: F401
    SpatialTokenizerDataset,
    TrajectoryColumns,
    encode_spatial_dataframe,
    fit_standardizer_from_dataset,
)
from .tokenizer_utils import (  # noqa: F401
    collect_h3_vocabulary,
    create_h3_only_tokenizer,
    ensure_tokenizer_has_h3_tokens,
    load_h3_vocabulary,
    replace_qwen_vocabulary,
    save_h3_vocabulary,
)
from .training import (  # noqa: F401
    compute_perplexity_by_bird,
)
from .trajectory_prediction_data import (  # noqa: F401
    PopulationGroupBatchSampler,
    PredictionColumns,
    TrajectoryPredictionDataset,
    grouped_trajectory_split,
)
from .trajectory_predictor import (  # noqa: F401
    HierarchicalTrajectoryPredictor,
    TrajectoryPredictorConfig,
    TrajectoryPredictorOutput,
    grouped_population_kl,
)
from .trajectory_rollout import (  # noqa: F401
    TrajectoryRolloutConfig,
    TrajectoryRolloutResult,
    rollout_trajectories,
    unit_sphere_to_latlon,
)

__all__ = [
    # V1 (legacy)
    "HybridEncodingConfig",
    "MigrationSequenceDataset",
    "SequenceWindowConfig",
    "TelemetryFeatureEngineer",
    "collect_h3_vocabulary",
    "ensure_tokenizer_has_h3_tokens",
    "load_h3_vocabulary",
    "save_h3_vocabulary",
    "replace_qwen_vocabulary",
    "create_h3_only_tokenizer",
    "compute_perplexity_by_bird",
    # Kronos spatial tokenizer
    "KronosSpatialTokenizer",
    "KronosSpatialTokenizerConfig",
    "SpatialTokenizerDataset",
    "TrajectoryColumns",
    "latlon_to_unit_sphere",
    "build_spatial_features",
    "binary_to_subtoken_ids",
    "subtoken_ids_to_binary",
    "fit_standardizer_from_dataset",
    "encode_spatial_dataframe",
    # Hierarchical trajectory predictor and BirdFlow integration
    "BirdFlowPrior",
    "PopulationGroupBatchSampler",
    "PredictionColumns",
    "TrajectoryPredictionDataset",
    "grouped_trajectory_split",
    "HierarchicalTrajectoryPredictor",
    "TrajectoryPredictorConfig",
    "TrajectoryPredictorOutput",
    "grouped_population_kl",
    "TrajectoryRolloutConfig",
    "TrajectoryRolloutResult",
    "rollout_trajectories",
    "unit_sphere_to_latlon",
]
