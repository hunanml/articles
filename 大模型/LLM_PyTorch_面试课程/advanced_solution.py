"""进阶 LLM 编码题参考实现。"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class ManualLayerNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.weight.numel():
            raise ValueError("the last input dimension must equal hidden_size")
        mean = x.mean(dim=-1, keepdim=True)
        variance = (x - mean).square().mean(dim=-1, keepdim=True)
        normalized = (x - mean) * torch.rsqrt(variance + self.eps)
        return normalized * self.weight + self.bias


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.weight.numel():
            raise ValueError("the last input dimension must equal hidden_size")
        input_dtype = x.dtype
        x_float = x.float()
        normalized = x_float * torch.rsqrt(x_float.square().mean(dim=-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(input_dtype)


class SwiGLU(nn.Module):
    def __init__(self, hidden_size: int, ffn_hidden_size: int, bias: bool = False) -> None:
        super().__init__()
        if hidden_size <= 0 or ffn_hidden_size <= 0:
            raise ValueError("hidden sizes must be positive")
        self.gate_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, ffn_hidden_size, bias=bias)
        self.down_proj = nn.Linear(ffn_hidden_size, hidden_size, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


def label_smoothed_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smoothing: float = 0.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    if logits.ndim < 2:
        raise ValueError("logits must have at least two dimensions")
    if logits.shape[:-1] != targets.shape:
        raise ValueError("targets shape must equal logits shape without vocab dimension")
    if not 0.0 <= smoothing < 1.0:
        raise ValueError("smoothing must be in [0, 1)")
    if not targets.dtype in (torch.int32, torch.int64):
        raise TypeError("targets must contain integer class indices")

    vocab_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size)
    flat_targets = targets.reshape(-1)
    valid = flat_targets != ignore_index
    if not valid.any():
        return flat_logits.sum() * 0.0

    valid_logits = flat_logits[valid]
    valid_targets = flat_targets[valid]
    if (valid_targets < 0).any() or (valid_targets >= vocab_size).any():
        raise ValueError("non-ignored targets must be in [0, vocab_size)")

    log_probs = F.log_softmax(valid_logits, dim=-1)
    nll = -log_probs.gather(dim=-1, index=valid_targets.unsqueeze(-1)).squeeze(-1)
    smooth_loss = -log_probs.mean(dim=-1)
    return ((1.0 - smoothing) * nll + smoothing * smooth_loss).mean()


def _apply_rope(
    x: torch.Tensor,
    position_offset: int,
    base: float,
) -> torch.Tensor:
    """Apply interleaved-pair RoPE to `[B, H, T, D]`."""
    head_dim = x.shape[-1]
    if head_dim % 2 != 0:
        raise ValueError("RoPE requires an even head dimension")

    positions = torch.arange(
        position_offset,
        position_offset + x.shape[-2],
        device=x.device,
        dtype=torch.float32,
    )
    pair_indices = torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32)
    inv_freq = base ** (-pair_indices / head_dim)
    angles = torch.outer(positions, inv_freq)
    cos = angles.cos().to(x.dtype).view(1, 1, x.shape[-2], head_dim // 2)
    sin = angles.sin().to(x.dtype).view(1, 1, x.shape[-2], head_dim // 2)

    x_float_pairs = x.reshape(*x.shape[:-1], head_dim // 2, 2)
    x_even, x_odd = x_float_pairs.unbind(dim=-1)
    rotated_even = x_even * cos - x_odd * sin
    rotated_odd = x_even * sin + x_odd * cos
    return torch.stack((rotated_even, rotated_odd), dim=-1).flatten(-2)


class RotaryGQAAttention(nn.Module):
    """Causal grouped-query attention with RoPE and a dynamic KV cache."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int,
        rope_base: float = 10_000.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if embed_dim <= 0 or num_heads <= 0 or num_kv_heads <= 0:
            raise ValueError("dimensions and head counts must be positive")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if num_heads % num_kv_heads != 0:
            raise ValueError("num_heads must be divisible by num_kv_heads")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = embed_dim // num_heads
        if self.head_dim % 2 != 0:
            raise ValueError("head_dim must be even for RoPE")
        self.kv_groups = num_heads // num_kv_heads
        self.rope_base = rope_base

        self.q_proj = nn.Linear(embed_dim, num_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, num_kv_heads * self.head_dim, bias=bias)
        self.out_proj = nn.Linear(num_heads * self.head_dim, embed_dim, bias=bias)

    @staticmethod
    def _split_heads(x: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        return x.reshape(batch_size, seq_len, num_heads, head_dim).transpose(1, 2)

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        if x.ndim != 3 or x.shape[-1] != self.embed_dim:
            raise ValueError("x must have shape [batch, seq_len, embed_dim]")
        batch_size, query_len, _ = x.shape
        if query_len == 0:
            raise ValueError("query sequence must not be empty")

        q = self._split_heads(self.q_proj(x), self.num_heads, self.head_dim)
        new_k = self._split_heads(self.k_proj(x), self.num_kv_heads, self.head_dim)
        new_v = self._split_heads(self.v_proj(x), self.num_kv_heads, self.head_dim)

        past_len = 0
        if past_key_value is not None:
            past_k, past_v = past_key_value
            expected_prefix = (batch_size, self.num_kv_heads)
            if past_k.shape[:2] != expected_prefix or past_v.shape != past_k.shape:
                raise ValueError("invalid KV cache shape")
            if past_k.shape[-1] != self.head_dim:
                raise ValueError("invalid KV cache head dimension")
            past_len = past_k.shape[-2]
        else:
            past_k = past_v = None

        q = _apply_rope(q, position_offset=past_len, base=self.rope_base)
        new_k = _apply_rope(new_k, position_offset=past_len, base=self.rope_base)
        if past_k is not None:
            k = torch.cat((past_k, new_k), dim=-2)
            v = torch.cat((past_v, new_v), dim=-2)
        else:
            k, v = new_k, new_v

        present = (k, v) if use_cache else None

        # Logical expansion is simple for interviews; optimized kernels avoid materializing copies.
        expanded_k = k.repeat_interleave(self.kv_groups, dim=1)
        expanded_v = v.repeat_interleave(self.kv_groups, dim=1)
        scores = (q @ expanded_k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        key_len = k.shape[-2]
        query_positions = torch.arange(past_len, past_len + query_len, device=x.device)
        key_positions = torch.arange(key_len, device=x.device)
        allowed = key_positions.unsqueeze(0) <= query_positions.unsqueeze(1)
        scores = scores.masked_fill(~allowed.view(1, 1, query_len, key_len), torch.finfo(scores.dtype).min)
        probabilities = torch.softmax(scores, dim=-1)
        context = probabilities @ expanded_v

        context = context.transpose(1, 2).contiguous().reshape(batch_size, query_len, self.embed_dim)
        return self.out_proj(context), present
