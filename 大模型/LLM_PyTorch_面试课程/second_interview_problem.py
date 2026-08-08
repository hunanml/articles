"""候选人版：完成后用 test_second_interview_solution.py 验证。"""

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
    raise NotImplementedError


class StaticKVCache:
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
        raise NotImplementedError

    def append(self, key: torch.Tensor, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raise NotImplementedError


@torch.no_grad()
def prefill_then_decode(
    model: RotaryGQAAttention,
    hidden_states: torch.Tensor,
    prompt_length: int,
) -> torch.Tensor:
    raise NotImplementedError


@torch.no_grad()
def chunked_prefill(
    model: RotaryGQAAttention,
    hidden_states: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    raise NotImplementedError