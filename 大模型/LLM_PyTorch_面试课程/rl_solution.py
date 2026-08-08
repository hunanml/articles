"""LLM 强化学习练习参考实现。"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def q_learning_targets(
    rewards: torch.Tensor,
    next_q_values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    """计算一步 Q-learning target：`r + gamma * (1-done) * max_a Q(s', a)`。"""
    if rewards.ndim != 1 or dones.shape != rewards.shape:
        raise ValueError("rewards and dones must have shape [batch]")
    if next_q_values.ndim != 2 or next_q_values.shape[0] != rewards.shape[0]:
        raise ValueError("next_q_values must have shape [batch, num_actions]")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")

    next_values = next_q_values.detach().max(dim=-1).values
    not_done = 1.0 - dones.to(rewards.dtype)
    return rewards + gamma * not_done * next_values


def action_log_probs(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """从 `[B,T,V]` logits 取出 `[B,T]` 已采样 token 的 log probability。"""
    if logits.ndim != 3:
        raise ValueError("logits must have shape [batch, time, vocab]")
    if actions.shape != logits.shape[:-1]:
        raise ValueError("actions must have shape [batch, time]")
    if actions.dtype not in (torch.int32, torch.int64):
        raise TypeError("actions must contain integer token indices")
    if ((actions < 0) | (actions >= logits.shape[-1])).any():
        raise ValueError("actions must be valid vocabulary indices")

    return F.log_softmax(logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)


def discounted_returns(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 1.0,
) -> torch.Tensor:
    """计算 return-to-go；`dones[:, t]` 表示 t 时刻后轨迹终止。"""
    if rewards.ndim != 2 or dones.shape != rewards.shape:
        raise ValueError("rewards and dones must have the same [batch, time] shape")
    if not 0.0 <= gamma <= 1.0:
        raise ValueError("gamma must be in [0, 1]")

    returns = torch.empty_like(rewards)
    running_return = torch.zeros_like(rewards[:, 0])
    for time_index in range(rewards.shape[1] - 1, -1, -1):
        not_done = 1.0 - dones[:, time_index].to(rewards.dtype)
        running_return = rewards[:, time_index] + gamma * not_done * running_return
        returns[:, time_index] = running_return
    return returns


def group_relative_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """对每个 prompt 的 G 个 completion reward 做组内标准化。"""
    if rewards.ndim != 2:
        raise ValueError("rewards must have shape [batch, group_size]")
    if rewards.shape[1] < 2:
        raise ValueError("group_size must be at least 2")
    if eps <= 0.0:
        raise ValueError("eps must be positive")

    centered = rewards - rewards.mean(dim=1, keepdim=True)
    scale = rewards.std(dim=1, keepdim=True, unbiased=False)
    return centered / (scale + eps)


def ppo_clipped_policy_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """计算 token-level PPO clipped surrogate policy loss。"""
    if new_log_probs.shape != old_log_probs.shape or advantages.shape != new_log_probs.shape:
        raise ValueError("log probabilities and advantages must have identical shapes")
    if clip_epsilon < 0.0:
        raise ValueError("clip_epsilon must be non-negative")

    ratio = torch.exp(new_log_probs - old_log_probs.detach())
    unclipped = ratio * advantages.detach()
    clipped_ratio = ratio.clamp(1.0 - clip_epsilon, 1.0 + clip_epsilon)
    objective = torch.minimum(unclipped, clipped_ratio * advantages.detach())

    if mask is None:
        return -objective.mean()
    if mask.shape != objective.shape:
        raise ValueError("mask must have the same shape as log probabilities")
    valid = mask.to(torch.bool)
    if not valid.any():
        return new_log_probs.sum() * 0.0
    return -objective[valid].mean()
