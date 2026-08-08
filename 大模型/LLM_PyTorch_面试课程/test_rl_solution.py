"""Run with: python test_rl_solution.py"""

import unittest

import torch
import torch.nn.functional as F

from rl_solution import (
    action_log_probs,
    discounted_returns,
    group_relative_advantages,
    ppo_clipped_policy_loss,
    q_learning_targets,
)


class ValueLearningTest(unittest.TestCase):
    def test_q_learning_target_bootstraps_unless_terminal(self) -> None:
        rewards = torch.tensor([1.0, 2.0])
        next_q_values = torch.tensor([[3.0, 4.0], [10.0, 20.0]], requires_grad=True)
        dones = torch.tensor([False, True])
        actual = q_learning_targets(rewards, next_q_values, dones, gamma=0.5)
        torch.testing.assert_close(actual, torch.tensor([3.0, 2.0]))
        self.assertFalse(actual.requires_grad)


class ActionLogProbTest(unittest.TestCase):
    def test_matches_log_softmax_and_gather(self) -> None:
        torch.manual_seed(41)
        logits = torch.randn(2, 3, 5, requires_grad=True)
        actions = torch.tensor([[0, 2, 4], [1, 3, 0]])
        expected = F.log_softmax(logits, dim=-1).gather(-1, actions.unsqueeze(-1)).squeeze(-1)
        actual = action_log_probs(logits, actions)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())


class ReturnAndAdvantageTest(unittest.TestCase):
    def test_discounted_returns_resets_at_terminal(self) -> None:
        rewards = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        dones = torch.tensor([[False, True, False], [False, False, True]])
        actual = discounted_returns(rewards, dones, gamma=0.5)
        expected = torch.tensor([[2.0, 2.0, 3.0], [8.0, 8.0, 6.0]])
        torch.testing.assert_close(actual, expected)

    def test_group_advantages_are_normalized_per_prompt(self) -> None:
        rewards = torch.tensor([[1.0, 2.0, 3.0], [7.0, 7.0, 7.0]])
        advantages = group_relative_advantages(rewards)
        torch.testing.assert_close(advantages[0].mean(), torch.tensor(0.0), atol=1e-6, rtol=0.0)
        torch.testing.assert_close(
            advantages[0].std(unbiased=False), torch.tensor(1.0), atol=1e-6, rtol=0.0
        )
        torch.testing.assert_close(advantages[1], torch.zeros(3))


class PPOLossTest(unittest.TestCase):
    def test_clips_positive_and_negative_advantages(self) -> None:
        old = torch.zeros(2)
        new = torch.log(torch.tensor([2.0, 0.5], requires_grad=True))
        advantages = torch.tensor([1.0, -1.0])
        loss = ppo_clipped_policy_loss(new, old, advantages, clip_epsilon=0.2)
        torch.testing.assert_close(loss, torch.tensor(-0.2))

    def test_mask_excludes_padding_and_all_mask_is_differentiable(self) -> None:
        new = torch.tensor([[0.2, -0.3]], requires_grad=True)
        old = torch.zeros_like(new)
        advantages = torch.ones_like(new)
        loss = ppo_clipped_policy_loss(new, old, advantages, mask=torch.tensor([[True, False]]))
        expected = -torch.exp(torch.tensor(0.2)).clamp(max=1.2)
        torch.testing.assert_close(loss, expected)

        zero_loss = ppo_clipped_policy_loss(
            new, old, advantages, mask=torch.zeros_like(new, dtype=torch.bool)
        )
        zero_loss.backward()
        torch.testing.assert_close(new.grad, torch.zeros_like(new))


if __name__ == "__main__":
    unittest.main(verbosity=2)
