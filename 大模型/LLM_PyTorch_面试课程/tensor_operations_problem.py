"""PyTorch Tensor 操作专项练习。

目标：每题 2～8 分钟，只使用 PyTorch Tensor 操作，不使用 NumPy。
完成后将 test_tensor_operations_solution.py 的 import 改成本文件并运行测试。
"""

from __future__ import annotations

import torch


def flatten_batch_time(x: torch.Tensor) -> torch.Tensor:
    """[B, T, C] -> [B*T, C]。允许非连续输入。"""
    #raise NotImplementedError
    x = x.reshape(-1, x.shape[-1])
    return x


def split_last_dim(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    """[..., C] -> [..., H, D]，其中 C=H*D。"""
    #raise NotImplementedError
    C = x.shape[-1]
    if C % num_heads != 0:
        raise ValueError(f"embed_dim ({C}) must be divisible by num_heads ({num_heads})")
    D = C // num_heads
    x = x.reshape(*x.shape[:-1], num_heads, D)
    return x


def move_heads_before_sequence(x: torch.Tensor) -> torch.Tensor:
    """[B, T, H, D] -> [B, H, T, D]。"""
    #raise NotImplementedError
    return x.transpose(1, 2)


def pairwise_dot(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """q=[B,H,Tq,D]、k=[B,H,Tk,D]，返回 [B,H,Tq,Tk]。"""
    # raise NotImplementedError
    return q @ k.transpose(-2, -1)


def batched_gather_last(values: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """values=[B,T,V]、indices=[B,T]，返回每个位置指定类别值 [B,T]。"""
    #raise NotImplementedError
    values = values.gather(dim=-1, index=indices.unsqueeze(-1)).squeeze(-1)
    return values


def masked_mean(
    x: torch.Tensor,
    mask: torch.Tensor,
    dim: int,
) -> torch.Tensor:
    """mask 可广播到 x；对指定维做 masked mean，全无效位置返回 0。"""
    raise NotImplementedError


def key_padding_mask(valid_tokens: torch.Tensor) -> torch.Tensor:
    """valid_tokens=[B,T] bool，转为可广播到 [B,H,Tq,T] 的 [B,1,1,T]。"""
    #raise NotImplementedError
    valid_tokens = valid_tokens[:, None, None, :]
    return valid_tokens


def rectangular_causal_mask(
    past_len: int,
    query_len: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """返回 [Tnew,Tpast+Tnew] bool allowed mask，query 使用绝对位置。"""
    raise NotImplementedError


def segment_sum(
    values: torch.Tensor,
    segment_ids: torch.Tensor,
    num_segments: int,
) -> torch.Tensor:
    """values=[N,D]、segment_ids=[N]，返回每个 segment 的和 [S,D]。"""
    raise NotImplementedError


def segment_mean(
    values: torch.Tensor,
    segment_ids: torch.Tensor,
    num_segments: int,
) -> torch.Tensor:
    """values=[N,D]，返回 [S,D]；空 segment 返回 0。"""
    raise NotImplementedError


def top_k_filter(logits: torch.Tensor, k: int) -> torch.Tensor:
    """保留最后一维最大的 k 项，其余填 dtype 最小值。"""
    raise NotImplementedError


def top_p_filter(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Nucleus filtering：保留累计概率首次达到 p 所需的最小前缀。"""
    raise NotImplementedError


def stable_logsumexp(x: torch.Tensor, dim: int) -> torch.Tensor:
    """不用 torch.logsumexp 实现数值稳定版本，消去 dim。"""
    raise NotImplementedError


def cosine_similarity_matrix(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """x=[N,D]，返回两两 cosine similarity [N,N]。"""
    raise NotImplementedError


def pad_variable_sequences(
    sequences: list[torch.Tensor],
    padding_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """将若干 [Ti,D] 补齐成 [B,Tmax,D]，并返回 [B,Tmax] bool valid mask。"""
    raise NotImplementedError


def unpad_sequences(padded: torch.Tensor, valid_mask: torch.Tensor) -> list[torch.Tensor]:
    """将 pad_variable_sequences 的结果恢复为 Tensor 列表。"""
    raise NotImplementedError


def cross_entropy_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """手写稳定 CE，支持 logits=[...,V]、ignore_index 和全 ignore。"""
    raise NotImplementedError


def finite_difference_gradient(
    fn,
    x: torch.Tensor,
    eps: float = 1e-4,
) -> torch.Tensor:
    """用中心差分估计标量函数 fn(x) 对 x 的梯度，仅用于小 Tensor。"""
    raise NotImplementedError


def attention_pool(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """单查询池化。

    query=[B,D]，keys/values=[B,N,D]，valid_mask=[B,N]；
    返回 pooled=[B,D]、weights=[B,N]。每个 batch 至少一个有效项。
    """
    raise NotImplementedError


def confusion_matrix(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> torch.Tensor:
    """predictions/targets=[N]，返回 [C,C]，行是真实类别、列是预测类别。"""
    raise NotImplementedError
