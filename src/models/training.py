"""High level helpers to prepare Qwen training data and configs via LLaMA-Factory."""

from __future__ import annotations

import math

import polars as pl
import torch
from transformers import PreTrainedModel

from .encoding import (
    MigrationSequenceDataset,
)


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
    stats: dict[str, dict[str, float]] = {}

    for start in range(0, len(dataset), batch_size):
        idxs = list(range(start, min(len(dataset), start + batch_size)))
        samples = [dataset[i] for i in idxs]
        input_ids = torch.stack([sample["input_ids"] for sample in samples]).to(device)
        attention_mask = torch.stack(
            [sample["attention_mask"] for sample in samples]
        ).to(device)
        labels = torch.stack([sample["labels"] for sample in samples]).to(device)

        with torch.no_grad():
            outputs = model(
                input_ids=input_ids, attention_mask=attention_mask, labels=labels
            )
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


__all__ = [
    "compute_perplexity_by_bird",
]
