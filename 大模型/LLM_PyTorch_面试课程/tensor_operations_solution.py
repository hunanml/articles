"""PyTorch Tensor 操作专项练习参考答案。"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def flatten_batch_time(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError("x must have shape [B, T, C]")
    return x.reshape(-1, x.shape[-1])


def split_last_dim(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    if x.ndim < 1 or num_heads <= 0 or x.shape[-1] % num_heads != 0:
        raise ValueError("the last dimension must be divisible by positive num_heads")
    return x.reshape(*x.shape[:-1], num_heads, x.shape[-1] // num_heads)


def move_heads_before_sequence(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError("x must have shape [B, T, H, D]")
    return x.permute(0, 2, 1, 3)


def pairwise_dot(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    if q.ndim != 4 or k.ndim != 4:
        raise ValueError("q and k must be rank-4 tensors")
    if q.shape[:2] != k.shape[:2] or q.shape[-1] != k.shape[-1]:
        raise ValueError("q and k batch, head, and feature dimensions must match")
    return torch.matmul(q, k.transpose(-2, -1))


def batched_gather_last(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    if values.ndim != 3 or indices.shape != values.shape[:-1]:
        raise ValueError("values must be [B,T,V] and indices [B,T]")
    if indices.dtype != torch.long:
        raise TypeError("indices must have dtype torch.long")
    return values.gather(-1, indices.unsqueeze(-1)).squeeze(-1)


def masked_mean(x: torch.Tensor, mask: torch.Tensor, dim: int) -> torch.Tensor:
    try:
        expanded_mask = torch.broadcast_to(mask.to(dtype=torch.bool, device=x.device), x.shape)
    except RuntimeError as error:
        raise ValueError("mask must be broadcastable to x") from error
    weights = expanded_mask.to(x.dtype)
    numerator = (x * weights).sum(dim=dim)
    denominator = weights.sum(dim=dim)
    safe_denominator = denominator.clamp_min(1)
    result = numerator / safe_denominator
    return torch.where(denominator > 0, result, torch.zeros_like(result))


def key_padding_mask(valid_tokens: torch.Tensor) -> torch.Tensor:
    if valid_tokens.ndim != 2 or valid_tokens.dtype != torch.bool:
        raise ValueError("valid_tokens must be bool [B,T]")
    return valid_tokens[:, None, None, :]


def rectangular_causal_mask(
    past_len: int,
    query_len: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    if past_len < 0 or query_len <= 0:
        raise ValueError("past_len must be non-negative and query_len positive")
    query_positions = past_len + torch.arange(query_len, device=device)
    key_positions = torch.arange(past_len + query_len, device=device)
    return key_positions[None, :] <= query_positions[:, None]


def segment_sum(
    values: torch.Tensor,
    segment_ids: torch.Tensor,
    num_segments: int,
) -> torch.Tensor:
    if values.ndim != 2 or segment_ids.ndim != 1 or values.shape[0] != segment_ids.numel():
        raise ValueError("values must be [N,D] and segment_ids [N]")
    if segment_ids.dtype != torch.long or num_segments < 0:
        raise ValueError("segment_ids must be long and num_segments non-negative")
    if segment_ids.numel() and ((segment_ids < 0).any() or (segment_ids >= num_segments).any()):
        raise ValueError("segment_ids outside valid range")
    output = values.new_zeros((num_segments, values.shape[1]))
    if segment_ids.numel():
        output.index_add_(0, segment_ids, values)
    return output


def segment_mean(
    values: torch.Tensor,
    segment_ids: torch.Tensor,
    num_segments: int,
) -> torch.Tensor:
    sums = segment_sum(values, segment_ids, num_segments)
    counts = values.new_zeros(num_segments)
    if segment_ids.numel():
        counts.index_add_(0, segment_ids, torch.ones_like(segment_ids, dtype=values.dtype))
    return sums / counts.clamp_min(1).unsqueeze(-1)


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    if logits.ndim < 1 or k <= 0 or k > logits.shape[-1]:
        raise ValueError("k must be in [1, vocab_size]")
    top_values, top_indices = logits.topk(k, dim=-1)
    output = torch.full_like(logits, torch.finfo(logits.dtype).min)
    return output.scatter(-1, top_indices, top_values)


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    if logits.ndim < 1 or not 0 < p <= 1:
        raise ValueError("p must be in (0,1]")
    sorted_logits, sorted_indices = torch.sort(logits, descending=True, dim=-1)
    cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
    remove = cumulative > p
    remove[..., 1:] = remove[..., :-1].clone()
    remove[..., 0] = False
    sorted_filtered = sorted_logits.masked_fill(remove, torch.finfo(logits.dtype).min)
    output = torch.empty_like(logits)
    output.scatter_(-1, sorted_indices, sorted_filtered)
    return output


def stable_logsumexp(x: torch.Tensor, dim: int) -> torch.Tensor:
    maximum = x.max(dim=dim, keepdim=True).values
    finite_maximum = torch.where(torch.isfinite(maximum), maximum, torch.zeros_like(maximum))
    result = finite_maximum + (x - finite_maximum).exp().sum(dim=dim, keepdim=True).log()
    return result.squeeze(dim)


def cosine_similarity_matrix(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    if x.ndim != 2:
        raise ValueError("x must have shape [N,D]")
    normalized = x / x.norm(dim=-1, keepdim=True).clamp_min(eps)
    return normalized @ normalized.transpose(0, 1)


def pad_variable_sequences(
    sequences: list[torch.Tensor],
    padding_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not sequences:
        raise ValueError("sequences cannot be empty")
    if any(sequence.ndim != 2 for sequence in sequences):
        raise ValueError("each sequence must have shape [Ti,D]")
    feature_dim = sequences[0].shape[1]
    if any(sequence.shape[1] != feature_dim for sequence in sequences):
        raise ValueError("all feature dimensions must match")
    if any(
        sequence.dtype != sequences[0].dtype or sequence.device != sequences[0].device
        for sequence in sequences
    ):
        raise ValueError("all sequences must have the same dtype and device")
    max_length = max(sequence.shape[0] for sequence in sequences)
    padded = sequences[0].new_full((len(sequences), max_length, feature_dim), padding_value)
    valid = torch.zeros(len(sequences), max_length, dtype=torch.bool, device=sequences[0].device)
    for batch_index, sequence in enumerate(sequences):
        length = sequence.shape[0]
        padded[batch_index, :length] = sequence
        valid[batch_index, :length] = True
    return padded, valid


def unpad_sequences(padded: torch.Tensor, valid_mask: torch.Tensor) -> list[torch.Tensor]:
    if padded.ndim != 3 or valid_mask.shape != padded.shape[:2] or valid_mask.dtype != torch.bool:
        raise ValueError("padded must be [B,T,D] and valid_mask bool [B,T]")
    return [sequence[mask] for sequence, mask in zip(padded, valid_mask)]


def cross_entropy_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    if logits.ndim < 2 or logits.shape[:-1] != targets.shape:
        raise ValueError("targets must match logits dimensions except vocabulary")
    vocab_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size)
    flat_targets = targets.reshape(-1)
    valid = flat_targets != ignore_index
    if not valid.any():
        return logits.sum() * 0.0
    valid_targets = flat_targets[valid]
    if (valid_targets < 0).any() or (valid_targets >= vocab_size).any():
        raise ValueError("targets outside vocabulary")
    log_probs = flat_logits[valid] - stable_logsumexp(flat_logits[valid], dim=-1).unsqueeze(-1)
    return -log_probs.gather(-1, valid_targets[:, None]).mean()


def finite_difference_gradient(fn, x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    if eps <= 0 or not x.is_floating_point():
        raise ValueError("x must be floating point and eps positive")
    gradient = torch.empty_like(x)
    flat_x = x.detach().clone().reshape(-1)
    flat_gradient = gradient.reshape(-1)
    for index in range(flat_x.numel()):
        positive = flat_x.clone()
        negative = flat_x.clone()
        positive[index] += eps
        negative[index] -= eps
        positive_value = fn(positive.reshape_as(x))
        negative_value = fn(negative.reshape_as(x))
        flat_gradient[index] = (positive_value - negative_value) / (2 * eps)
    return gradient


def attention_pool(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if query.ndim != 2 or keys.ndim != 3 or values.shape != keys.shape:
        raise ValueError("query must be [B,D], keys and values [B,N,D]")
    if query.shape[0] != keys.shape[0] or query.shape[1] != keys.shape[2]:
        raise ValueError("query batch and feature dimensions must match")
    scores = torch.einsum("bd,bnd->bn", query, keys) / math.sqrt(keys.shape[-1])
    if valid_mask is not None:
        if valid_mask.shape != keys.shape[:2] or valid_mask.dtype != torch.bool:
            raise ValueError("valid_mask must be bool [B,N]")
        if not valid_mask.any(dim=-1).all():
            raise ValueError("every batch item needs at least one valid key")
        scores = scores.masked_fill(~valid_mask, torch.finfo(scores.dtype).min)
    weights = torch.softmax(scores, dim=-1)
    pooled = torch.einsum("bn,bnd->bd", weights, values)
    return pooled, weights


def confusion_matrix(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    if predictions.ndim != 1 or targets.shape != predictions.shape or num_classes <= 0:
        raise ValueError("predictions and targets must be [N], num_classes positive")
    if predictions.dtype != torch.long or targets.dtype != torch.long:
        raise TypeError("predictions and targets must be long")
    if predictions.numel() and (
        (predictions < 0).any()
        or (predictions >= num_classes).any()
        or (targets < 0).any()
        or (targets >= num_classes).any()
    ):
        raise ValueError("class index outside valid range")
    encoded = targets * num_classes + predictions
    counts = torch.bincount(encoded, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)
