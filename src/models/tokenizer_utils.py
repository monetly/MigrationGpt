"""Tokenizer helpers for hybrid Qwen finetuning."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Sequence

import polars as pl
from transformers import AutoTokenizer, PreTrainedTokenizerBase

H3_TOKEN_PREFIX = "<H3:"
H3_TOKEN_SUFFIX = ">"


def collect_h3_vocabulary(df: pl.DataFrame) -> list[str]:
    """Return sorted vocabulary strings like ``<H3:8a2a...>``."""
    if "h3_index" not in df.columns or df.is_empty():
        return []
    values = (
        pl.Series("h3_index", df["h3_index"])
        .drop_nulls()
        .unique()
        .to_list()
    )
    tokens = {f"{H3_TOKEN_PREFIX}{value}{H3_TOKEN_SUFFIX}" for value in values}
    return sorted(tokens)


def save_h3_vocabulary(tokens: Sequence[str], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(set(tokens)), ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def load_h3_vocabulary(path: str | Path) -> list[str]:
    path = Path(path)
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_tokenizer_has_h3_tokens(
    model_name_or_path: str | Path,
    tokens: Sequence[str],
    *,
    save_dir: str | Path | None = None,
    trust_remote_code: bool = True,
) -> tuple[PreTrainedTokenizerBase, int]:
    """Load the base tokenizer, extend it with H3 tokens, and save if requested."""

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_name_or_path),
        trust_remote_code=trust_remote_code,
    )

    unique_tokens = [token for token in tokens if token not in tokenizer.get_vocab()]
    added = tokenizer.add_tokens(unique_tokens)

    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(save_dir)

    return tokenizer, added


__all__ = [
    "collect_h3_vocabulary",
    "save_h3_vocabulary",
    "load_h3_vocabulary",
    "ensure_tokenizer_has_h3_tokens",
]
