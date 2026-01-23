"""Hybrid Qwen training helpers."""

from .encoding import (  # noqa: F401
    HybridEncodingConfig,
    MigrationSequenceDataset,
    SequenceWindowConfig,
    TelemetryFeatureEngineer,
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

# V2 modules
from .encoding_v2 import (  # noqa: F401
    DiscreteEncodingConfig,
    SequenceWindowConfigV2,
    TelemetryFeatureEngineerV2,
    MigrationSequenceDatasetV2,
    TrajectorySegment,
    detect_gaps_and_segment,
    collect_v2_vocabulary,
    encode_row_to_tokens,
    get_doy_token,
    get_hod_token,
    get_dt_token,
    get_gap_token,
    get_displacement_token,
)
from .tokenizer_v2 import (  # noqa: F401
    build_v2_vocabulary_list,
    create_v2_tokenizer,
    save_v2_vocabulary,
    load_v2_vocabulary,
    apply_h3_backoff,
    check_oov_tokens,
    compute_oov_rate,
    get_vocabulary_stats,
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
    # V2 encoding
    "DiscreteEncodingConfig",
    "SequenceWindowConfigV2",
    "TelemetryFeatureEngineerV2",
    "MigrationSequenceDatasetV2",
    "TrajectorySegment",
    "detect_gaps_and_segment",
    "collect_v2_vocabulary",
    "encode_row_to_tokens",
    "get_doy_token",
    "get_hod_token",
    "get_dt_token",
    "get_gap_token",
    "get_displacement_token",
    # V2 tokenizer
    "build_v2_vocabulary_list",
    "create_v2_tokenizer",
    "save_v2_vocabulary",
    "load_v2_vocabulary",
    "apply_h3_backoff",
    "check_oov_tokens",
    "compute_oov_rate",
    "get_vocabulary_stats",
]

