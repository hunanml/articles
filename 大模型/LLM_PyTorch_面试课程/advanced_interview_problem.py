"""进阶候选人版：按函数上的建议时间完成高频 LLM 编码题。"""

from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F


class ManualLayerNorm(nn.Module):
    """5 分钟题：只使用基础张量操作，在最后一维实现 LayerNorm。"""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        # TODO: 注册 weight 和 bias。
        self.hidden_size = hidden_size
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.bias = nn.Parameter(torch.zeros(hidden_size))
        # raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # TODO: variance 使用总体方差（unbiased=False）。
        # w * ( x - mean(x) ) / sqrt( var(x) + eps ) + b
        input_type = x.dtype
        x_float= x.float()
        mean = x_float.mean(dim=-1, keepdim=True)
        var = x_float.var(dim=-1, keepdim=True, unbiased=False)
        return (self.weight.float() * (x_float - mean) / torch.sqrt(var + self.eps) + self.bias.float()).to(input_type)
        #raise NotImplementedError


class RMSNorm(nn.Module):
    """5 分钟题：在最后一维实现 RMSNorm，使用 float32 accumulation。"""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(hidden_size))
        # raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_type = x.dtype
        x_float = x.float()
        rms = torch.sqrt(torch.mean(x_float.pow(2), dim=-1, keepdim=True) + self.eps)
        return (self.scale.float() * x_float / rms).to(input_type)
        # raise NotImplementedError


class SwiGLU(nn.Module):
    """5～10 分钟题：SiLU(gate(x)) * up(x)，再投影回 hidden_size。"""

    def __init__(self, hidden_size: int, ffn_hidden_size: int, bias: bool = False) -> None:
        super().__init__()
        self.linear1 = nn.Linear(hidden_size, ffn_hidden_size, bias=bias)
        self.linear2 = nn.Linear(hidden_size, ffn_hidden_size, bias=bias)
        self.linear_out = nn.Linear(ffn_hidden_size, hidden_size, bias=bias)
        # raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.linear1(x) * F.silu(self.linear2(x))
        return self.linear_out(x)
        # raise NotImplementedError


def label_smoothed_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    smoothing: float = 0.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    """10～15 分钟题。

    Args:
        logits: `[..., vocab_size]`，未归一化分数。
        targets: `[...]`，整数类别；shape 等于 logits 去掉最后一维。
        smoothing: epsilon，均匀分配到所有 vocab 类别。
        ignore_index: 被忽略的位置不参与 mean reduction。

    若所有位置都被忽略，返回与 logits 计算图相连的标量 0。
    """
    # reshape
    vocab_size = logits.size(-1)
    logits_flat = logits.reshape(-1, vocab_size) # B*T, V
    targets_flat = targets.reshape(-1, 1) # B*T, 1
    # compute log probabilities
    selection_flat = targets_flat.clone()
    selection_flat[selection_flat == ignore_index] = 0 # B*T, 1
    log_probs_flat = F.log_softmax(logits_flat, dim=-1) # B*T, V
    nll_loss = -log_probs_flat.gather(dim=-1, index=selection_flat) # B*T,1
    nll_loss = nll_loss.masked_fill(targets_flat == ignore_index, 0.0) # B*T,1
    smooth_loss = -log_probs_flat.mean(dim=-1, keepdim=True).masked_fill(targets_flat == ignore_index, 0.0) # B*T,1
    loss = (1.0 - smoothing)*nll_loss + smoothing * smooth_loss # B*T,1
    if (targets_flat == ignore_index).all():
        return logits.sum() * 0.0
    else:
        return loss.sum() / (targets_flat != ignore_index).sum()
    # raise NotImplementedError


class RotaryGQAAttention(nn.Module):
    """20～30 分钟主问题：GQA + RoPE + KV cache。

    约定：
        x: `[B, T_new, C]`。
        query heads 为 num_heads，KV heads 为 num_kv_heads。
        past_key_value: 两个 `[B, H_kv, T_past, D]` 的 RoPE 后 K 和原始 V。
        返回 `(output, present)`；use_cache=False 时 present 为 None。
        只要求 causal self-attention，不要求 padding mask 和 dropout。

    必须满足：eval 模式下，一次处理整段与逐 token cached decode 输出一致。
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        num_kv_heads: int,
        rope_base: float = 10_000.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        # TODO: 校验 C % Hq == 0、Hq % Hkv == 0，并创建 q/k/v/out projections。
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        if num_heads % num_kv_heads != 0:
            raise ValueError(f"num_heads ({num_heads}) must be divisible by num_kv_heads ({num_kv_heads})")
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.num_heads_per_kv_head = num_heads // num_kv_heads
        self.head_dim = embed_dim // num_heads

        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(embed_dim, self.head_dim * self.num_kv_heads, bias=bias)
        self.v_proj = nn.Linear(embed_dim, self.head_dim * self.num_kv_heads, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.scale = self.head_dim ** -0.5
        inv_freq = 1.0 / (rope_base ** ( torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.dropout = nn.Dropout(0.0)
    
    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x[..., : x.shape[-1]//2], x[..., x.shape[-1]//2 :]
        return torch.cat([-x2, x1], dim=-1)

    def _rope(self, x: torch.Tensor, offset: int = 0) -> torch.Tensor:
        position = torch.arange(offset, offset + x.shape[-2], device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", position, self.inv_freq).to(x.device, dtype=self.inv_freq.dtype) # [T, D/2]
        emb = torch.cat((freqs, freqs), dim=-1)
        return x * emb.cos() + self._rotate_half(x) * emb.sin()

    def forward(
        self,
        x: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        key_padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        # TODO: projection -> split heads -> RoPE(offset=T_past) -> concat cache
        #       -> expand KV heads -> causal attention -> merge heads -> output projection。
        B, T_new, _ = x.shape
        q = self.q_proj(x).reshape(B, T_new, self.num_heads, self.head_dim).transpose(1, 2) # B, Hq, T_new, D
        k = self.k_proj(x).reshape(B, T_new, self.num_kv_heads, self.head_dim).transpose(1, 2) # B, Hkv, T_new, D
        v = self.v_proj(x).reshape(B, T_new, self.num_kv_heads, self.head_dim).transpose(1, 2) # B, Hkv, T_new, D
        T_past = 0 if past_key_value is None else past_key_value[0].shape[-2]

        #先旋转，然后在拼接过去的k和v，过去的k已经旋转过了
        q = self._rope(q, offset=T_past) # B, Hq, T_new, D
        k = self._rope(k, offset=T_past) # B, Hkv, T_new, D
        if past_key_value is not None:
            k = torch.cat([past_key_value[0], k], dim=-2) # B, Hkv, T_past+T_new, D
            v = torch.cat([past_key_value[1], v], dim=-2) # B, Hkv, T_past+T_new, D

        # 先保存k和v到present_key_value, 不能放到repeat_interleave之后，因为那样会改变k和v的形状
        present_key_value = (k, v) if use_cache else None
        k = k.repeat_interleave(self.num_heads_per_kv_head, dim=1) # B, Hq, T_past+T_new, D
        v = v.repeat_interleave(self.num_heads_per_kv_head, dim=1)
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        T_total = T_past + T_new
        if key_padding_mask is not None:
            if key_padding_mask.shape[-1] != T_total or key_padding_mask.shape[0] != B:
                raise ValueError(f"key_padding_mask shape {key_padding_mask.shape} does not match expected shape {(B, T_total)}")   
        
        query_position = torch.arange(T_new, device=x.device) + T_past
        key_position = torch.arange(T_total, device=x.device)
        causal_mask = query_position[:, None] < key_position[None, :] # [T_new,1] [1, T_total] -> [T_new, T_total]
        attn_weights = attn_weights.masked_fill(causal_mask[None, None, :, :], torch.finfo(attn_weights.dtype).min)
        print('attn_weights before key_padding_mask:', attn_weights)
        attn_weights = attn_weights.masked_fill(key_padding_mask[:, None, None, :], torch.finfo(attn_weights.dtype).min) if key_padding_mask is not None else attn_weights
        print('attn_weights after key_padding_mask:', attn_weights)
        attn_probs = F.softmax(attn_weights, dim=-1)
        attn_probs = self.dropout(attn_probs)
        attn_output = torch.matmul(attn_probs, v) # [B, Hq, T_new, T_toal] [B, Hq, T_total, D] -> [B, Hq, T_new, D]
        attn_output = attn_output.transpose(1, 2).reshape(B, T_new, self.embed_dim) # [B, T_new, Hq, D] -> [B, T_new, C]
        output = self.out_proj(attn_output)
        # present_key_value = (k, v) if use_cache else None
        return output, present_key_value
        # raise NotImplementedError

x = torch.randn(2, 3, 4)
key_padding_mask = torch.tensor([[False, False, True],[True, False, False]])
gqa_attention = RotaryGQAAttention(embed_dim=4, num_heads=2, num_kv_heads=1)
output, present = gqa_attention(x, key_padding_mask=key_padding_mask, use_cache=True)
print("Output shape:", output.shape)
print("Present shape:", present[0].shape, present[1].shape) #[2, 1, 3, 2] [2, 1, 3, 2]

x_new = torch.randn(2, 2, 4)
new_key_padding_mask = torch.tensor([[False, False],[False, False]])
new_key_padding_mask = torch.cat([key_padding_mask, new_key_padding_mask], dim=1)
output_new, present_new = gqa_attention(x_new, past_key_value=present, use_cache=True, key_padding_mask=new_key_padding_mask)
print("New utput shape after caching:", output_new.shape)
print("new present shape after caching:", present_new[0].shape, present_new[1].shape) #[2, 1, 5, 2] [2, 1, 5, 2]
