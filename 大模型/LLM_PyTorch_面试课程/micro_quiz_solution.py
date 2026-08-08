"""章节微型编码题参考答案。"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    if x.ndim != 3:
        raise ValueError("x must have shape [B, T, C]")
    if num_heads <= 0 or x.shape[-1] % num_heads != 0:
        raise ValueError("C must be divisible by a positive num_heads")
    batch, seq_len, channels = x.shape
    head_dim = channels // num_heads
    return x.reshape(batch, seq_len, num_heads, head_dim).transpose(1, 2)


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError("x must have shape [B, H, T, D]")
    batch, heads, seq_len, head_dim = x.shape
    return x.transpose(1, 2).contiguous().reshape(batch, seq_len, heads * head_dim)


def manual_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    if weight.ndim != 1 or x.shape[-1] != weight.numel():
        raise ValueError("weight must match the last input dimension")
    input_dtype = x.dtype
    x_float = x.float()
    normalized = x_float * torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + eps)
    return (normalized * weight.float()).to(input_dtype)


def swiglu_reference(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    gate = F.linear(x, gate_weight)
    up = F.linear(x, up_weight)
    if gate.shape != up.shape:
        raise ValueError("gate and up projections must have the same shape")
    return F.linear(F.silu(gate) * up, down_weight)


def causal_attention_weights(scores: torch.Tensor) -> torch.Tensor:
    if scores.ndim != 4 or scores.shape[-2] != scores.shape[-1]:
        raise ValueError("scores must have shape [B, H, T, T]")
    seq_len = scores.shape[-1]
    allowed = torch.ones(seq_len, seq_len, dtype=torch.bool, device=scores.device).tril()
    masked = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
    return torch.softmax(masked, dim=-1)


def repeat_kv(x: torch.Tensor, num_query_heads: int) -> torch.Tensor:
    if x.ndim != 4:
        raise ValueError("x must have shape [B, Hkv, T, D]")
    num_kv_heads = x.shape[1]
    if num_query_heads <= 0 or num_query_heads % num_kv_heads != 0:
        raise ValueError("num_query_heads must be divisible by num_kv_heads")
    return x.repeat_interleave(num_query_heads // num_kv_heads, dim=1)


def cached_causal_mask(
    past_len: int,
    query_len: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    if past_len < 0 or query_len <= 0:
        raise ValueError("past_len must be non-negative and query_len positive")
    query_positions = torch.arange(past_len, past_len + query_len, device=device)
    key_positions = torch.arange(past_len + query_len, device=device)
    return key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)


def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    if logits.ndim < 2 or logits.shape[:-1] != targets.shape:
        raise ValueError("targets shape must equal logits shape without V")
    vocab_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size)
    flat_targets = targets.reshape(-1)
    valid = flat_targets != ignore_index
    if not valid.any():
        return flat_logits.sum() * 0.0
    valid_targets = flat_targets[valid]
    if (valid_targets < 0).any() or (valid_targets >= vocab_size).any():
        raise ValueError("valid targets are outside the vocabulary")
    log_probs = F.log_softmax(flat_logits[valid], dim=-1)
    return -log_probs.gather(-1, valid_targets.unsqueeze(-1)).mean()
