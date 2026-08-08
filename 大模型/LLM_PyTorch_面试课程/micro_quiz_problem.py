"""章节微型编码题。

规则：每个函数限时 3～8 分钟。不要查看 micro_quiz_solution.py。
完成后可把 test_micro_quiz_solution.py 的 import 改为本文件进行测试。
"""

from __future__ import annotations

import torch


def split_heads(x: torch.Tensor, num_heads: int) -> torch.Tensor:
    """[B, T, C] -> [B, H, T, D]，要求 C % H == 0。"""
    B, T, C = x.shape
    if C % num_heads != 0:
        raise ValueError(f"embed_dim ({C}) must be divisible by num_heads ({num_heads})")
    D = C // num_heads
    x = x.reshape(B, T, num_heads, D).transpose(1, 2)
    return x
    #raise NotImplementedError


def merge_heads(x: torch.Tensor) -> torch.Tensor:
    """[B, H, T, D] -> [B, T, H*D]。"""
    #raise NotImplementedError
    B, H, T, D = x.shape
    x = x.transpose(1, 2).reshape(B, T, H * D)
    return x


def manual_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """在最后一维做 RMSNorm；用 float32 accumulation，返回输入 dtype。"""
    #raise NotImplementedError
    x_dtype = x.dtype
    x_float = x.float()
    weight_float = weight.float()
    rms = torch.sqrt(torch.mean(x_float.pow(2), dim=-1, keepdim=True) + eps)
    return (weight_float * x_float / rms).to(x_dtype)


def swiglu_reference(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    """无 bias SwiGLU；weight 均使用 nn.Linear 的 [out, in] 布局。"""
    #raise NotImplementedError
    gate = torch.nn.functional.linear(x, gate_weight)
    up = torch.nn.functional.linear(x, up_weight)
    return torch.nn.functional.linear(up * torch.nn.functional.silu(gate), down_weight)


def causal_attention_weights(scores: torch.Tensor) -> torch.Tensor:
    """将 [B,H,T,T] scores 转为 causal probabilities。"""
    B,H,T,_ = scores.shape
    causal_mask = torch.triu(torch.ones(T,T), diagonal=1).bool().to(scores.device)
    print("causal_mask", causal_mask)
    scores = scores.masked_fill(causal_mask[None, None, :, :], torch.finfo(scores.dtype).min)
    return torch.nn.functional.softmax(scores, dim=-1)
    #raise NotImplementedError

x = torch.rand(2, 3, 4, 4)
attn_weights = causal_attention_weights(x)

def repeat_kv(x: torch.Tensor, num_query_heads: int) -> torch.Tensor:
    """将 [B,Hkv,T,D] 的 KV head 扩展为 [B,Hq,T,D]。"""
    B, Hkv, T, D = x.shape
    if num_query_heads % Hkv != 0:
        raise ValueError(f"num_query_heads ({num_query_heads}) must be divisible by Hkv ({Hkv})")
    num_kvheads_per_queryhead = num_query_heads // Hkv
    return torch.repeat_interleave(x, num_kvheads_per_queryhead, dim=1)
    # raise NotImplementedError


def cached_causal_mask(
    past_len: int,
    query_len: int,
    device: torch.device | None = None,
) -> torch.Tensor:
    """返回 bool allowed mask [Tnew, Tpast+Tnew]，True 表示允许 attention。"""
    query_position = torch.arange(query_len, device=device) + past_len
    key_position = torch.arange(past_len + query_len, device=device)
    query_position = query_position[:, None]
    key_position = key_position[None, :]
    return query_position >= key_position
    # raise NotImplementedError

past_len = 3
query_len = 2
mask = cached_causal_mask(past_len, query_len)
print('mask:', mask)

def masked_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    """实现 smoothing=0 的 CE；支持 [...,V]、ignore_index 和 all-ignore。"""
    # logits -> [B, T, V], targets -> [B, T]
    targets_mask = targets.masked_fill(targets == ignore_index, 0)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    log_probs = torch.gather(log_probs, dim=-1, index=targets_mask.unsqueeze(-1)).squeeze(-1) # [B, T]
    nll_loss = -log_probs.masked_fill(targets == ignore_index, 0.0)
    total_loss = nll_loss.sum()
    num_valid = (targets != ignore_index).sum()
    return total_loss/num_valid if num_valid > 0 else logits.sum() * 0.0
    # raise NotImplementedError
