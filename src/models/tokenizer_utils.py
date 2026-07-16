"""Tokenizer helpers for hybrid Qwen finetuning."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import polars as pl
from transformers import AutoTokenizer, PreTrainedTokenizerBase

H3_TOKEN_PREFIX = "<H3:"
H3_TOKEN_SUFFIX = ">"


def collect_h3_vocabulary(df: pl.DataFrame) -> list[str]:
    """Return sorted vocabulary strings like ``<H3:8a2a...>``."""
    if "h3_index" not in df.columns or df.is_empty():
        return []
    values = pl.Series("h3_index", df["h3_index"]).drop_nulls().unique().to_list()
    tokens = {f"{H3_TOKEN_PREFIX}{value}{H3_TOKEN_SUFFIX}" for value in values}
    return sorted(tokens)


def save_h3_vocabulary(tokens: Sequence[str], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(sorted(set(tokens)), ensure_ascii=False, indent=2), encoding="utf-8"
    )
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
    "replace_qwen_vocabulary",
    "create_h3_only_tokenizer",
]


def replace_qwen_vocabulary(
    model_name_or_path: str | Path,
    h3_tokens: Sequence[str],
    save_dir: str | Path,
    *,
    keep_special_tokens: bool = True,
    additional_special_tokens: Sequence[str] | None = None,
    trust_remote_code: bool = True,
) -> tuple[PreTrainedTokenizerBase, int]:
    """Completely replace Qwen tokenizer vocabulary with H3 tokens.

    This creates a new tokenizer where the vocabulary consists only of:
    - H3 location tokens (e.g., <H3:86...>)
    - Special tokens from the original tokenizer (if keep_special_tokens=True)
    - Additional special tokens for the migration modeling task

    Args:
        model_name_or_path: Path to the base Qwen model
        h3_tokens: List of H3 token strings to include in vocabulary
        save_dir: Directory to save the new tokenizer
        keep_special_tokens: Whether to keep the original special tokens
        additional_special_tokens: Extra special tokens to add
        trust_remote_code: Whether to trust remote code for loading tokenizer

    Returns:
        tuple: (new_tokenizer, vocabulary_size)
    """
    # Load original tokenizer to get special tokens
    original_tokenizer = AutoTokenizer.from_pretrained(
        str(model_name_or_path),
        trust_remote_code=trust_remote_code,
    )

    # Collect special tokens to preserve
    special_tokens = []
    if keep_special_tokens:
        if original_tokenizer.pad_token:
            special_tokens.append(original_tokenizer.pad_token)
        if original_tokenizer.eos_token:
            special_tokens.append(original_tokenizer.eos_token)
        if original_tokenizer.bos_token:
            special_tokens.append(original_tokenizer.bos_token)
        if original_tokenizer.unk_token:
            special_tokens.append(original_tokenizer.unk_token)

    # Add custom special tokens for migration modeling
    migration_special_tokens = [
        "<GEO",  # Geo coordinate prefix
        "<DIST",  # Distance prefix
        "<TIME",  # Time encoding prefix
        ">",  # Common suffix
        " ",  # Whitespace
    ]

    if additional_special_tokens:
        migration_special_tokens.extend(additional_special_tokens)

    # Build the new vocabulary
    all_tokens = list(set(special_tokens + migration_special_tokens + list(h3_tokens)))

    # Create new tokenizer with only these tokens
    # We need to add these as new tokens to the existing tokenizer
    # and then save it
    tokenizer, added = ensure_tokenizer_has_h3_tokens(
        model_name_or_path,
        all_tokens,
        save_dir=save_dir,
        trust_remote_code=trust_remote_code,
    )

    return tokenizer, len(all_tokens)


def create_h3_only_tokenizer(
    h3_tokens: Sequence[str],
    save_dir: str | Path,
    *,
    pad_token: str = "[PAD]",
    eos_token: str = "[EOS]",
    bos_token: str = "[BOS]",
    unk_token: str = "[UNK]",
) -> PreTrainedTokenizerBase:
    """Create a minimal tokenizer with only H3 tokens and special tokens.

    This creates a character-level tokenizer optimized for trajectory data,
    where the primary tokens are H3 location indices.

    Args:
        h3_tokens: List of H3 token strings
        save_dir: Directory to save the tokenizer
        pad_token: Padding token
        eos_token: End of sequence token
        bos_token: Beginning of sequence token
        unk_token: Unknown token

    Returns:
        The created tokenizer
    """
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    # Build vocabulary
    special_tokens = [pad_token, eos_token, bos_token, unk_token]

    # Additional tokens for the encoding format
    encoding_tokens = [
        "<GEO",
        "<DIST",
        "<TIME",
        ">",  # Tag markers
        "lat=",
        "lon=",
        "short=",
        "medium=",  # Attribute names
        "year_sin=",
        "year_cos=",
        "day_sin=",
        "day_cos=",
        "dt=",  # Time attributes
        "+",
        "-",
        ".",
        " ",  # Number formatting
    ]
    # Add digits
    encoding_tokens.extend([str(i) for i in range(10)])

    all_tokens = special_tokens + encoding_tokens + list(h3_tokens)
    vocab = {token: i for i, token in enumerate(all_tokens)}

    # Create a WordLevel tokenizer
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token=unk_token))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

    # Wrap in HuggingFace tokenizer
    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token=pad_token,
        eos_token=eos_token,
        bos_token=bos_token,
        unk_token=unk_token,
    )

    fast_tokenizer.save_pretrained(save_dir)
    return fast_tokenizer, len(fast_tokenizer)
