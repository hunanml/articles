"""Run with: python test_micro_quiz_solution.py

练习时可将下面的 import 改为 `from micro_quiz_problem import ...`。
"""

import unittest

import torch
import torch.nn.functional as F

from micro_quiz_solution import (
    cached_causal_mask,
    causal_attention_weights,
    manual_rms_norm,
    masked_cross_entropy,
    merge_heads,
    repeat_kv,
    split_heads,
    swiglu_reference,
)


class ShapeQuizTest(unittest.TestCase):
    def test_split_merge_round_trip(self) -> None:
        x = torch.randn(2, 5, 24)
        split = split_heads(x, 6)
        self.assertEqual(split.shape, (2, 6, 5, 4))
        torch.testing.assert_close(merge_heads(split), x)

    def test_invalid_head_count(self) -> None:
        with self.assertRaises(ValueError):
            split_heads(torch.randn(2, 3, 10), 4)


class LayerQuizTest(unittest.TestCase):
    def test_rms_norm_formula_and_dtype(self) -> None:
        x = torch.randn(2, 3, 8, dtype=torch.float32, requires_grad=True)
        weight = torch.randn(8, requires_grad=True)
        actual = manual_rms_norm(x, weight)
        expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_swiglu_shape_and_formula(self) -> None:
        x = torch.randn(2, 4, 8)
        gate = torch.randn(16, 8)
        up = torch.randn(16, 8)
        down = torch.randn(8, 16)
        actual = swiglu_reference(x, gate, up, down)
        expected = F.linear(F.silu(F.linear(x, gate)) * F.linear(x, up), down)
        self.assertEqual(actual.shape, x.shape)
        torch.testing.assert_close(actual, expected)


class AttentionQuizTest(unittest.TestCase):
    def test_causal_probabilities(self) -> None:
        scores = torch.randn(2, 3, 5, 5)
        probabilities = causal_attention_weights(scores)
        torch.testing.assert_close(probabilities.sum(-1), torch.ones(2, 3, 5))
        future = torch.ones(5, 5, dtype=torch.bool).triu(1)
        torch.testing.assert_close(
            probabilities.masked_select(future),
            torch.zeros_like(probabilities.masked_select(future)),
        )

    def test_repeat_kv(self) -> None:
        kv = torch.arange(2 * 2 * 3 * 4).reshape(2, 2, 3, 4)
        repeated = repeat_kv(kv, num_query_heads=6)
        self.assertEqual(repeated.shape, (2, 6, 3, 4))
        torch.testing.assert_close(repeated[:, 0], repeated[:, 1])
        torch.testing.assert_close(repeated[:, 1], repeated[:, 2])
        torch.testing.assert_close(repeated[:, 3], repeated[:, 4])

    def test_cached_mask(self) -> None:
        actual = cached_causal_mask(past_len=3, query_len=2)
        expected = torch.tensor(
            [[True, True, True, True, False], [True, True, True, True, True]]
        )
        torch.testing.assert_close(actual, expected)


class LossQuizTest(unittest.TestCase):
    def test_masked_ce_matches_pytorch(self) -> None:
        logits = torch.randn(2, 4, 7, requires_grad=True)
        targets = torch.tensor([[1, 2, -100, 4], [0, -100, 3, 6]])
        actual = masked_cross_entropy(logits, targets)
        expected = F.cross_entropy(logits.reshape(-1, 7), targets.reshape(-1))
        torch.testing.assert_close(actual, expected)

    def test_all_ignore_is_differentiable_zero(self) -> None:
        logits = torch.randn(2, 3, 5, requires_grad=True)
        loss = masked_cross_entropy(logits, torch.full((2, 3), -100))
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


if __name__ == "__main__":
    unittest.main(verbosity=2)
