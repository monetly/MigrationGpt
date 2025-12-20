"""High level helpers to prepare Qwen training data and configs via LLaMA-Factory."""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
import polars as pl
import torch
from transformers import AutoModelForCausalLM, PreTrainedModel

from ..pre_process.pipeline_polars import run_pipeline
from .encoding import (
    HybridEncodingConfig,
    MigrationSequenceDataset,
    SequenceWindowConfig,
    TelemetryFeatureEngineer,
    export_llamafactory_dataset,
)
from .tokenizer_utils import (
    collect_h3_vocabulary,
    ensure_tokenizer_has_h3_tokens,
    save_h3_vocabulary,
)


@dataclass
class TrainingArtifacts:
    dataset_path: Path
    dataset_info_path: Path
    tokenizer_dir: Path
    vocab_path: Path
    features_path: Path
    num_windows: int
    num_birds: int
    dataset_name: str


@dataclass
class LLaMAFactoryTrainConfig:
    """Minimal JSON config consumed by ``llamafactory-cli train``."""

    model_name_or_path: str
    dataset_dir: str
    dataset: str
    output_dir: str
    tokenizer_dir: str
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    learning_rate: float = 2e-5
    num_train_epochs: float = 3.0
    max_seq_length: int = 512
    warmup_ratio: float = 0.03
    logging_steps: int = 10
    save_steps: int = 200
    lr_scheduler_type: str = "cosine"
    fp16: bool = True
    bf16: bool = False
    optim: str = "adamw_torch"
    evaluation_strategy: str = "no"

    def to_dict(self) -> dict:
        return asdict(self)


def _collect_csv_paths(csv_path: str | Path) -> List[Path]:
    path = Path(csv_path).expanduser()
    if path.is_file():
        return [path]
    if path.is_dir():
        csv_files = sorted(p for p in path.rglob("*.csv") if p.is_file())
        if not csv_files:
            raise ValueError(f"No CSV files found under directory: {path}")
        return csv_files
    raise FileNotFoundError(f"CSV path not found: {path}")


def load_resampled_dataframe(csv_path: str | Path, interval_hours: int = 2) -> pl.DataFrame:
    """Load a single CSV or an entire directory of CSVs and run the resampling pipeline."""

    frames: List[pl.DataFrame] = []
    for path in _collect_csv_paths(csv_path):
        df = run_pipeline(str(path), interval_hours=interval_hours)
        if df.is_empty():
            continue
        frames.append(
            df.with_columns(pl.lit(path.name).alias("source_file"))
        )

    if not frames:
        raise ValueError("No records remained after preprocessing. Check your CSV inputs.")

    if len(frames) == 1:
        return frames[0]

    return pl.concat(frames, how="vertical").sort(
        ["individual-local-identifier", "datetime"]
    )


def prepare_training_artifacts(
    csv_path: str | Path,
    model_name_or_path: str,
    *,
    output_dir: str | Path,
    interval_hours: int = 2,
    encoding_config: HybridEncodingConfig | None = None,
    window_config: SequenceWindowConfig | None = None,
    sequence_length: int = 512,
    dataset_name: str = "migration_pt",
) -> TrainingArtifacts:
    """Full pipeline from CSV → engineered features → dataset/tokenizer."""

    output_dir = Path(output_dir)
    dataset_dir = output_dir / "dataset"
    tokenizer_dir = output_dir / "tokenizer"
    vocab_path = output_dir / "vocabulary" / "h3_tokens.json"
    features_dir = output_dir / "features"
    features_dir.mkdir(parents=True, exist_ok=True)

    df = load_resampled_dataframe(csv_path, interval_hours=interval_hours)
    engineer = TelemetryFeatureEngineer(encoding_config)
    feature_df = engineer.transform(df)

    features_path = features_dir / "engineered.parquet"
    feature_df.write_parquet(features_path)

    vocab_tokens = collect_h3_vocabulary(feature_df)
    save_h3_vocabulary(vocab_tokens, vocab_path)

    tokenizer, added_tokens = ensure_tokenizer_has_h3_tokens(
        model_name_or_path,
        vocab_tokens,
        save_dir=tokenizer_dir,
    )
    if added_tokens == 0:
        tokenizer.save_pretrained(tokenizer_dir)

    dataset = MigrationSequenceDataset(
        feature_df,
        tokenizer,
        sequence_length=sequence_length,
        window_config=window_config,
    )
    data_path, dataset_info_path = export_llamafactory_dataset(
        dataset,
        dataset_dir=dataset_dir,
        dataset_name=dataset_name,
    )

    return TrainingArtifacts(
        dataset_path=data_path,
        dataset_info_path=dataset_info_path,
        tokenizer_dir=tokenizer_dir,
        vocab_path=vocab_path,
        features_path=features_path,
        num_windows=len(dataset),
        num_birds=feature_df["individual-local-identifier"].n_unique(),
        dataset_name=dataset_name,
    )


def compute_qwen3_perplexity_by_bird(
    resampled_df: pl.DataFrame,
    *,
    model_name_or_path: str | Path = "Qwen/Qwen3-0.6B",
    encoding_config: HybridEncodingConfig | None = None,
    window_config: SequenceWindowConfig | None = None,
    sequence_length: int = 512,
    batch_size: int = 1,
    device: str | torch.device | None = None,
    trust_remote_code: bool = True,
) -> pl.DataFrame:
    """Compute per-bird perplexity using Qwen3 with injected H3 vocabulary."""

    engineer = TelemetryFeatureEngineer(encoding_config)
    feature_df = engineer.transform(resampled_df)

    vocab_tokens = collect_h3_vocabulary(feature_df)
    tokenizer, _ = ensure_tokenizer_has_h3_tokens(
        model_name_or_path,
        vocab_tokens,
        save_dir=None,
        trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    print("loading")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_name_or_path),
        trust_remote_code=trust_remote_code,
    )
    print("yes")
    if model.get_input_embeddings().num_embeddings != len(tokenizer):
        model.resize_token_embeddings(len(tokenizer))

    dataset = MigrationSequenceDataset(
        feature_df,
        tokenizer,
        sequence_length=sequence_length,
        window_config=window_config,
    )
    return compute_perplexity_by_bird(
        model,
        dataset,
        batch_size=batch_size,
        device=device,
    )


def write_llamafactory_config(config: LLaMAFactoryTrainConfig, path: str | Path) -> Path:
    """Serialize a config dict to disk for ``llamafactory-cli``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def suggested_train_command(config_path: str | Path) -> str:
    cfg_path = Path(config_path)
    return f"cd LLaMA-Factory && llamafactory-cli train {cfg_path}"


def compute_perplexity_by_bird(
    model: PreTrainedModel,
    dataset: MigrationSequenceDataset,
    *,
    batch_size: int = 1,
    device: str | torch.device | None = None,
) -> pl.DataFrame:
    """Evaluate a trained model and return per-bird perplexities."""

    model.eval()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device)

    pad_id = dataset.tokenizer.pad_token_id
    stats: Dict[str, Dict[str, float]] = {}

    for start in range(0, len(dataset), batch_size):
        idxs = list(range(start, min(len(dataset), start + batch_size)))
        samples = [dataset[i] for i in idxs]
        input_ids = torch.stack([sample["input_ids"] for sample in samples]).to(device)
        attention_mask = torch.stack([sample["attention_mask"] for sample in samples]).to(device)
        labels = torch.stack([sample["labels"] for sample in samples]).to(device)

        with torch.no_grad():
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
            logits = outputs.logits

        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        shift_mask = attention_mask[:, 1:].contiguous()

        shift_labels = shift_labels.masked_fill(shift_mask == 0, -100)
        if pad_id is not None:
            shift_labels = shift_labels.masked_fill(shift_labels == pad_id, -100)

        loss = torch.nn.functional.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=-100,
            reduction="none",
        ).view(shift_labels.size())

        valid_mask = (shift_labels != -100).float()
        token_loss_sum = (loss * valid_mask).sum(dim=1)
        token_counts = valid_mask.sum(dim=1)

        for sample_idx, data_idx in enumerate(idxs):
            meta = dataset.window_metadata(data_idx)
            bird_stats = stats.setdefault(
                meta.bird_id,
                {"nll_sum": 0.0, "token_count": 0.0, "sample_count": 0},
            )
            bird_stats["nll_sum"] += token_loss_sum[sample_idx].item()
            bird_stats["token_count"] += token_counts[sample_idx].item()
            bird_stats["sample_count"] += 1

    rows = []
    for bird_id, bird_stats in stats.items():
        token_count = max(bird_stats["token_count"], 1e-9)
        avg_nll = bird_stats["nll_sum"] / token_count
        rows.append(
            {
                "bird_id": bird_id,
                "avg_nll": avg_nll,
                "perplexity": math.exp(avg_nll),
                "samples": bird_stats["sample_count"],
            }
        )

    return pl.DataFrame(rows)


def cluster_perplexities(
    perplexity_df: pl.DataFrame,
    *,
    k: int = 2,
    max_iter: int = 100,
) -> pl.DataFrame:
    """Simple numpy-based k-means split for the perplexity statistics."""

    if perplexity_df.is_empty() or k < 1:
        return perplexity_df

    values = np.array(perplexity_df["perplexity"], dtype=np.float64)
    centroids = np.linspace(values.min(), values.max(), k)
    assignments = np.zeros(values.shape[0], dtype=int)

    for _ in range(max_iter):
        distances = np.abs(values[:, None] - centroids[None, :])
        new_assignments = distances.argmin(axis=1)
        new_centroids = np.array(
            [
                values[new_assignments == idx].mean()
                if np.any(new_assignments == idx)
                else centroids[idx]
                for idx in range(k)
            ]
        )
        if np.allclose(new_centroids, centroids) and np.array_equal(new_assignments, assignments):
            break
        centroids = new_centroids
        assignments = new_assignments
    else:
        # ensure assignments reflects final centroids even if loop never breaks
        distances = np.abs(values[:, None] - centroids[None, :])
        assignments = distances.argmin(axis=1)

    cluster_labels = ["memory_strong", "memory_weak"]
    if k > 2:
        cluster_labels = [f"cluster_{i}" for i in range(k)]

    label_map = {
        idx: (cluster_labels[idx] if idx < len(cluster_labels) else f"cluster_{idx}")
        for idx in range(k)
    }

    return perplexity_df.with_columns(
        pl.Series("cluster", [label_map[idx] for idx in assignments])
    )


def load_finetuned_model(model_dir: str | Path) -> PreTrainedModel:
    """Convenience loader for a finished LLaMAFactory checkpoint."""
    return AutoModelForCausalLM.from_pretrained(
        model_dir,
        trust_remote_code=True,
    )


__all__ = [
    "TrainingArtifacts",
    "LLaMAFactoryTrainConfig",
    "load_resampled_dataframe",
    "prepare_training_artifacts",
    "compute_qwen3_perplexity_by_bird",
    "write_llamafactory_config",
    "suggested_train_command",
    "compute_perplexity_by_bird",
    "cluster_perplexities",
    "load_finetuned_model",
]
