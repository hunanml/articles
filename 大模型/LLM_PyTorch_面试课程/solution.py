"""模拟面试参考实现。"""

from __future__ import annotations

import math

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention with an optional valid-token mask."""

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim <= 0:
            raise ValueError("embed_dim must be positive")
        if num_heads <= 0:
            raise ValueError("num_heads must be positive")
        if embed_dim % num_heads != 0:
            raise ValueError("embed_dim must be divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.attn_dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError("x must have shape [batch, seq_len, embed_dim]")
        batch_size, seq_len, embed_dim = x.shape
        if embed_dim != self.embed_dim:
            raise ValueError(f"expected embed_dim={self.embed_dim}, got {embed_dim}")

        if attention_mask is not None:
            if attention_mask.shape != (batch_size, seq_len):
                raise ValueError("attention_mask must have shape [batch, seq_len]")
            if attention_mask.dtype != torch.bool:
                raise TypeError("attention_mask must be a bool tensor")
            if attention_mask.device != x.device:
                attention_mask = attention_mask.to(x.device)
            if not attention_mask.any(dim=-1).all():
                raise ValueError("each sequence must contain at least one valid token")

        # [B, T, 3C] -> three tensors [B, H, T, D]
        qkv = self.qkv_proj(x)
        qkv = qkv.reshape(batch_size, seq_len, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # [B, H, T, D] @ [B, H, D, T] -> [B, H, T, T]
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # True means an attention edge is allowed.
        allowed = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).tril()
        allowed = allowed.reshape(1, 1, seq_len, seq_len)
        if attention_mask is not None:
            key_is_valid = attention_mask[:, None, None, :]
            allowed = allowed & key_is_valid

        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1)
        weights = self.attn_dropout(weights)

        # [B, H, T, T] @ [B, H, T, D] -> [B, H, T, D]
        context = weights @ v
        context = context.transpose(1, 2).contiguous().reshape(batch_size, seq_len, embed_dim)
        output = self.out_proj(context)

        if attention_mask is not None:
            # The score mask handles keys; this separately zeros invalid queries.
            output = output * attention_mask.unsqueeze(-1).to(output.dtype)
        return output


class RMSNorm(nn.Module):
    """RMSNorm over the last dimension, with float32 accumulation."""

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
