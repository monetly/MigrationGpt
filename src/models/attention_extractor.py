"""Attention extraction utilities for MigrationGPT."""

import torch
from transformers import PreTrainedModel


def extract_attention_weights(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    layer_index: int | None = None,
) -> torch.Tensor:
    """Extract attention weights from model.

    Args:
        model: Transformer model
        input_ids: Input token IDs [batch_size, seq_len]
        attention_mask: Optional attention mask
        layer_index: Specific layer index (None = last layer)

    Returns:
        Attention weights [batch_size, num_heads, seq_len, seq_len]
        or averaged across heads [batch_size, seq_len, seq_len]
    """
    model.eval()

    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_attentions=True,
        )

    # attention is tuple of (layer1, layer2, ..., layerN)
    # each layer: [batch, num_heads, seq_len, seq_len]
    attentions = outputs.attentions

    if layer_index is None:
        # Use last layer
        layer_attn = attentions[-1]
    else:
        layer_attn = attentions[layer_index]

    return layer_attn


def average_attention_heads(attention: torch.Tensor) -> torch.Tensor:
    """Average attention across all heads.

    Args:
        attention: [batch, num_heads, seq_len, seq_len]

    Returns:
        [batch, seq_len, seq_len]
    """
    return attention.mean(dim=1)


def aggregate_attention_all_layers(
    attentions: tuple[torch.Tensor],
    method: str = "mean",
) -> torch.Tensor:
    """Aggregate attention across all layers.

    Args:
        attentions: Tuple of attention tensors from all layers
        method: 'mean', 'max', or 'last'

    Returns:
        Aggregated attention [batch, num_heads, seq_len, seq_len]
    """
    if method == "last":
        return attentions[-1]
    elif method == "mean":
        return torch.stack(attentions).mean(dim=0)
    elif method == "max":
        return torch.stack(attentions).max(dim=0)[0]
    else:
        raise ValueError(f"Unknown aggregation method: {method}")


def get_token_attention_for_position(
    attention: torch.Tensor,
    position: int,
    batch_idx: int = 0,
) -> torch.Tensor:
    """Get attention weights for a specific position.

    Args:
        attention: Attention tensor [batch, seq_len, seq_len]
        position: Target position index
        batch_idx: Batch index

    Returns:
        Attention vector [seq_len] showing what position attends to
    """
    return attention[batch_idx, position, :]


def extract_attention_for_trajectory(
    model: PreTrainedModel,
    tokenizer,
    trajectory_tokens: list[str],
    device: str = "cpu",
) -> dict:
    """Extract attention patterns for a trajectory sequence.

    Args:
        model: Trained model
        tokenizer: Model tokenizer
        trajectory_tokens: List of token strings
        device: Device for computation

    Returns:
        Dictionary with:
            - attention: Attention matrix [seq_len, seq_len]
            - tokens: Token list
            - token_ids: Token IDs
    """
    # Tokenize
    text = " ".join(trajectory_tokens)
    encoded = tokenizer(text, return_tensors="pt")
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded.get("attention_mask", None)

    if attention_mask is not None:
        attention_mask = attention_mask.to(device)

    # Extract attention
    attention_tensor = extract_attention_weights(
        model,
        input_ids,
        attention_mask,
        layer_index=None,  # Last layer
    )

    # Average across heads
    attention_avg = average_attention_heads(attention_tensor)

    # Remove batch dimension
    attention_matrix = attention_avg[0].cpu().numpy()

    return {
        "attention": attention_matrix,
        "tokens": trajectory_tokens,
        "token_ids": input_ids[0].cpu().tolist(),
    }
