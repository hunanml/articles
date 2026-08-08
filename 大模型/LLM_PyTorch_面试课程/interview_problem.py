"""候选人版：实现一个带 causal/padding mask 的多头自注意力层。

建议限时：45 分钟实现 + 5 分钟测试。
不要查看 solution.py，直到独立完成本文件。
"""

from __future__ import annotations

import torch
from torch import nn


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention.

    约定：
        x: [batch, seq_len, embed_dim]
        attention_mask: 可选 bool tensor [batch, seq_len]，True 表示有效 token。
        返回: [batch, seq_len, embed_dim]

    要求：
        1. embed_dim 必须能被 num_heads 整除。
        2. 使用一个 qkv projection 和一个 output projection。
        3. 使用 scaled dot-product attention 数学公式，但不要调用内置 SDPA。
        4. 必须使用 causal mask，不能关注未来 token。
        5. attention_mask 屏蔽无效 key；无效 query 的最终输出置零。
        6. attention dropout 仅作用于 softmax 后的权重。
        7. 实现应支持 CPU/CUDA 以及浮点 dtype。
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        # TODO: 参数校验并创建 qkv_proj、out_proj 和 dropout。
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.head_dim = embed_dim // num_heads
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.dropout = nn.Dropout(dropout)
        self.scale = self.head_dim ** -0.5

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # TODO: 建议先写每一步的 shape，再完成实现。
        B, T, _ = x.shape
        qkv = self.qkv_proj(x)
        q, k, v = qkv.chunk(3, dim=-1)
        q = q.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) * self.scale
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask[None, None, :, :], torch.finfo(scores.dtype).min)
        if attention_mask is not None:
            attention_mask = attention_mask.to(x.device, dtype=torch.bool)
            key_mask = attention_mask[:, None, None, :]
            scores = scores.masked_fill(~key_mask, torch.finfo(scores.dtype).min)
        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)
        output = attn_weights @ v
        output = output.transpose(1, 2).reshape(B, T, self.embed_dim)
        output = self.out_proj(output)
        if attention_mask is not None:
            output = output.masked_fill(~attention_mask[:, :, None], 0.0)
        return output


# 可选加分题：实现 RMSNorm。
class RMSNorm(nn.Module):
    """RMSNorm over the last dimension, with a learned scale and no bias."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        # TODO
        self.hidden_size = hidden_size
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: 为混合精度考虑 accumulation dtype。
        # scale * x/sqrt(mean(x**2) + eps)
        # 将x转为float类型，计算均方根防止bp16，fp8等溢出导致数值错误
        rms = torch.sqrt(torch.mean(x.float().pow(2), dim=-1, keepdim=True) + self.eps)
        return self.scale * x / rms
