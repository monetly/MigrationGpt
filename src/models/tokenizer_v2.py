"""Tokenizer utilities for MigrationGPT v2 discrete token vocabulary.

This module provides:
- V2 vocabulary building from trajectory data
- Custom tokenizer creation with all discrete tokens
- Backoff utilities for zero-shot inference (H3_6 -> UNK)
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import polars as pl
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast, PreTrainedTokenizerBase

from .encoding_v2 import (
    GAP_TOKENS,
    DT_TOKENS,
    DISPLACEMENT_TOKENS,
    DOY_BUCKETS,
    HOD_BUCKETS,
    collect_v2_vocabulary,
)


# ============================================================================
# Vocabulary Building
# ============================================================================

def build_v2_vocabulary_list(
    feature_df: pl.DataFrame,
    include_unk: bool = True,
) -> list[str]:
    """Build complete v2 vocabulary list from feature-engineered data.
    
    Args:
        feature_df: DataFrame with h3_6 and h3_5 columns
        include_unk: Whether to include UNK tokens
    
    Returns:
        Sorted list of all vocabulary tokens
    """
    vocab_dict = collect_v2_vocabulary(feature_df)
    
    all_tokens: set[str] = set()
    
    # Add H3 tokens from training data
    all_tokens.update(vocab_dict["h3_6"])
    all_tokens.update(vocab_dict["h3_5"])
    
    # Add all discrete tokens
    all_tokens.update(vocab_dict["discrete"])
    
    # Add special tokens
    all_tokens.update(vocab_dict["special"])
    
    return sorted(all_tokens)


def save_v2_vocabulary(tokens: Sequence[str], path: str | Path) -> Path:
    """Save vocabulary to JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(sorted(set(tokens)), ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    return path


def load_v2_vocabulary(path: str | Path) -> list[str]:
    """Load vocabulary from JSON file."""
    path = Path(path)
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


# ============================================================================
# Tokenizer Creation
# ============================================================================

def create_v2_tokenizer(
    vocabulary: Sequence[str],
    save_dir: str | Path,
    *,
    pad_token: str = "<PAD>",
    bos_token: str = "<BOS>",
    eos_token: str = "<EOS>",
    unk_token: str = "H3_6:UNK",
) -> tuple[PreTrainedTokenizerFast, int]:
    """Create a v2 tokenizer with discrete migration tokens.
    
    Args:
        vocabulary: List of all tokens (from build_v2_vocabulary_list)
        save_dir: Directory to save the tokenizer
        pad_token: Padding token
        bos_token: Beginning of sequence token
        eos_token: End of sequence token
        unk_token: Unknown token (defaults to H3_6:UNK for backoff)
    
    Returns:
        tuple: (tokenizer, vocabulary_size)
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Ensure special tokens are included
    special_tokens = [pad_token, bos_token, eos_token, unk_token]
    all_tokens = list(special_tokens) + [t for t in vocabulary if t not in special_tokens]
    
    # Create vocabulary dict
    vocab = {token: idx for idx, token in enumerate(all_tokens)}
    
    # Create WordLevel tokenizer (each token is atomic)
    base_tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token=unk_token))
    base_tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    
    # Wrap in HuggingFace tokenizer
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=base_tokenizer,
        pad_token=pad_token,
        bos_token=bos_token,
        eos_token=eos_token,
        unk_token=unk_token,
    )
    
    tokenizer.save_pretrained(save_dir)
    
    return tokenizer, len(all_tokens)


# ============================================================================
# Backoff Utilities for Zero-Shot Inference
# ============================================================================

def apply_h3_backoff(
    tokens: list[str],
    backoff_h3_6: bool = True,
    backoff_h3_5: bool = False,
) -> list[str]:
    """Apply backoff by replacing H3 tokens with UNK.
    
    For zero-shot inference on out-of-distribution regions (e.g., China),
    we replace fine-grained H3_6 tokens with UNK while preserving H3_5.
    
    Args:
        tokens: List of tokens
        backoff_h3_6: Replace all H3_6:* with H3_6:UNK
        backoff_h3_5: Replace all H3_5:* with H3_5:UNK
    
    Returns:
        New list with backoff applied
    """
    result = []
    for token in tokens:
        if backoff_h3_6 and token.startswith("H3_6:") and token != "H3_6:UNK":
            result.append("H3_6:UNK")
        elif backoff_h3_5 and token.startswith("H3_5:") and token != "H3_5:UNK":
            result.append("H3_5:UNK")
        else:
            result.append(token)
    return result


def check_oov_tokens(
    tokens: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> dict[str, int]:
    """Check for out-of-vocabulary tokens and count occurrences.
    
    Useful for diagnosing zero-shot inference issues.
    
    Returns:
        Dict mapping OOV tokens to their occurrence count
    """
    vocab = tokenizer.get_vocab()
    oov_counts: dict[str, int] = {}
    
    for token in tokens:
        if token not in vocab:
            oov_counts[token] = oov_counts.get(token, 0) + 1
    
    return oov_counts


def compute_oov_rate(
    tokens: list[str],
    tokenizer: PreTrainedTokenizerBase,
) -> float:
    """Compute the out-of-vocabulary rate for a token sequence.
    
    Returns:
        OOV rate as a fraction (0.0 to 1.0)
    """
    if not tokens:
        return 0.0
    
    vocab = tokenizer.get_vocab()
    oov_count = sum(1 for t in tokens if t not in vocab)
    return oov_count / len(tokens)


# ============================================================================
# Vocabulary Statistics
# ============================================================================

def get_vocabulary_stats(tokenizer: PreTrainedTokenizerBase) -> dict:
    """Get statistics about the vocabulary composition.
    
    Returns:
        Dict with counts of different token types
    """
    vocab = tokenizer.get_vocab()
    
    stats = {
        "total": len(vocab),
        "h3_6": 0,
        "h3_5": 0,
        "gap": 0,
        "dt": 0,
        "doy": 0,
        "hod": 0,
        "displacement": 0,
        "special": 0,
    }
    
    for token in vocab:
        if token.startswith("H3_6:"):
            stats["h3_6"] += 1
        elif token.startswith("H3_5:"):
            stats["h3_5"] += 1
        elif token.startswith("GAP_"):
            stats["gap"] += 1
        elif token.startswith("DT_"):
            stats["dt"] += 1
        elif token.startswith("DOY_"):
            stats["doy"] += 1
        elif token.startswith("HOD_"):
            stats["hod"] += 1
        elif token.startswith("D") and token[1:].replace("_", "").replace("+", "").isdigit():
            stats["displacement"] += 1
        elif token.startswith("<") or token == "H3_6:UNK" or token == "H3_5:UNK":
            stats["special"] += 1
    
    return stats


# ============================================================================
# Exports
# ============================================================================

__all__ = [
    # Vocabulary building
    "build_v2_vocabulary_list",
    "save_v2_vocabulary",
    "load_v2_vocabulary",
    # Tokenizer creation
    "create_v2_tokenizer",
    # Backoff utilities
    "apply_h3_backoff",
    "check_oov_tokens",
    "compute_oov_rate",
    # Statistics
    "get_vocabulary_stats",
]
