"""LLM 强化学习候选人版练习。

完成后将 test_rl_solution.py 中的 import 改为 rl_problem 并运行测试。
"""

from __future__ import annotations

import torch


def q_learning_targets(
    rewards: torch.Tensor,
    next_q_values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 0.99,
) -> torch.Tensor:
    """计算一步 Q-learning target：`r + gamma * (1-done) * max_a Q(s', a)`。"""
    raise NotImplementedError


def action_log_probs(logits: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
    """从 `[B,T,V]` logits 取出 `[B,T]` 已采样 token 的 log probability。"""
    raise NotImplementedError


def discounted_returns(
    rewards: torch.Tensor,
    dones: torch.Tensor,
    gamma: float = 1.0,
) -> torch.Tensor:
    """计算 return-to-go；`dones[:, t]` 表示 t 时刻后轨迹终止。"""
    raise NotImplementedError


def group_relative_advantages(rewards: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """对每个 prompt 的 G 个 completion reward 做组内标准化。"""
    raise NotImplementedError


def ppo_clipped_policy_loss(
    new_log_probs: torch.Tensor,
    old_log_probs: torch.Tensor,
    advantages: torch.Tensor,
    clip_epsilon: float = 0.2,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """计算 token-level PPO clipped surrogate policy loss。"""
    raise NotImplementedError
