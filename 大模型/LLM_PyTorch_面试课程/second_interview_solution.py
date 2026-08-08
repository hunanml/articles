"""第二次技术面试：prefill 与 KV cache 动手实践参考实现。"""

from __future__ import annotations

import torch

from advanced_solution import RotaryGQAAttention


def kv_cache_size_bytes(
    batch_size: int,
    sequence_length: int,
    num_layers: int,
    num_kv_heads: int,
    head_dim: int,
    dtype_bytes: int = 2,
) -> int:
    """Return cache bytes for K and V across all layers."""
    dimensions = (batch_size, sequence_length, num_layers, num_kv_heads, head_dim, dtype_bytes)
    if any(dimension <= 0 for dimension in dimensions):
        raise ValueError("all cache dimensions must be positive")
    return 2 * batch_size * sequence_length * num_layers * num_kv_heads * head_dim * dtype_bytes


class StaticKVCache:
    """A minimal in-place cache used to contrast static and concatenated caches."""

    def __init__(
        self,
        batch_size: int,
        num_kv_heads: int,
        max_sequence_length: int,
        head_dim: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        shape = (batch_size, num_kv_heads, max_sequence_length, head_dim)
        if any(dimension <= 0 for dimension in shape):
            raise ValueError("all cache dimensions must be positive")
        self.key = torch.empty(shape, device=device, dtype=dtype)
        self.value = torch.empty_like(self.key)
        self.length = 0

    def append(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if key.shape != value.shape:
            raise ValueError("key and value must have the same shape")
        expected = (self.key.shape[0], self.key.shape[1], key.shape[2], self.key.shape[3])
        if key.shape != expected:
            raise ValueError("new key/value tensors have an invalid shape")
        end = self.length + key.shape[2]
        if end > self.key.shape[2]:
            raise ValueError("KV cache capacity exceeded")
        self.key[:, :, self.length : end].copy_(key)
        self.value[:, :, self.length : end].copy_(value)
        self.length = end
        return self.key[:, :, :end], self.value[:, :, :end]


@torch.no_grad()
def prefill_then_decode(
    model: RotaryGQAAttention,
    hidden_states: torch.Tensor,
    prompt_length: int,
) -> torch.Tensor:
    """Run one prompt prefill followed by token-by-token cached decoding."""
    sequence_length = hidden_states.shape[1]
    if not 1 <= prompt_length <= sequence_length:
        raise ValueError("prompt_length must be within the input sequence")

    prompt_output, cache = model(hidden_states[:, :prompt_length], use_cache=True)
    outputs = [prompt_output]
    for position in range(prompt_length, sequence_length):
        output, cache = model(
            hidden_states[:, position : position + 1],
            past_key_value=cache,
            use_cache=True,
        )
        outputs.append(output)
    return torch.cat(outputs, dim=1)


@torch.no_grad()
def chunked_prefill(
    model: RotaryGQAAttention,
    hidden_states: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Process a sequence in cached chunks while preserving causal outputs."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    cache = None
    outputs = []
    for start in range(0, hidden_states.shape[1], chunk_size):
        output, cache = model(
            hidden_states[:, start : start + chunk_size],
            past_key_value=cache,
            use_cache=True,
        )
        outputs.append(output)
    return torch.cat(outputs, dim=1)