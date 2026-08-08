"""Run with: python test_tensor_operations_solution.py

练习时可将 import 改为 tensor_operations_problem。
"""

import unittest

import torch
import torch.nn.functional as F

from tensor_operations_solution import (
    attention_pool,
    batched_gather_last,
    confusion_matrix,
    cosine_similarity_matrix,
    cross_entropy_from_logits,
    finite_difference_gradient,
    flatten_batch_time,
    key_padding_mask,
    masked_mean,
    move_heads_before_sequence,
    pad_variable_sequences,
    pairwise_dot,
    rectangular_causal_mask,
    segment_mean,
    segment_sum,
    split_last_dim,
    stable_logsumexp,
    top_k_filter,
    top_p_filter,
    unpad_sequences,
)


class ShapeAndLinearAlgebraTest(unittest.TestCase):
    def test_reshape_and_permute(self) -> None:
        base = torch.arange(2 * 5 * 12).reshape(2, 5, 12)
        non_contiguous = base.transpose(0, 1)
        flattened = flatten_batch_time(non_contiguous)
        self.assertEqual(flattened.shape, (10, 12))
        split = split_last_dim(base, 3)
        self.assertEqual(split.shape, (2, 5, 3, 4))
        moved = move_heads_before_sequence(split)
        self.assertEqual(moved.shape, (2, 3, 5, 4))
        torch.testing.assert_close(moved[:, :, 0], split[:, 0])

    def test_pairwise_dot(self) -> None:
        q = torch.randn(2, 3, 4, 5)
        k = torch.randn(2, 3, 7, 5)
        actual = pairwise_dot(q, k)
        expected = torch.einsum("bhtd,bhsd->bhts", q, k)
        self.assertEqual(actual.shape, (2, 3, 4, 7))
        torch.testing.assert_close(actual, expected)

    def test_gather(self) -> None:
        values = torch.randn(2, 4, 7)
        indices = torch.tensor([[0, 1, 2, 3], [6, 5, 4, 3]])
        actual = batched_gather_last(values, indices)
        expected = torch.stack([values[b, torch.arange(4), indices[b]] for b in range(2)])
        torch.testing.assert_close(actual, expected)


class MaskAndReductionTest(unittest.TestCase):
    def test_masked_mean_and_empty_row(self) -> None:
        x = torch.tensor([[1.0, 3.0, 8.0], [2.0, 4.0, 6.0]])
        mask = torch.tensor([[True, True, False], [False, False, False]])
        torch.testing.assert_close(masked_mean(x, mask, dim=1), torch.tensor([2.0, 0.0]))

    def test_masks(self) -> None:
        valid = torch.tensor([[True, True, False], [True, False, False]])
        self.assertEqual(key_padding_mask(valid).shape, (2, 1, 1, 3))
        expected = torch.tensor(
            [[True, True, True, True, False], [True, True, True, True, True]]
        )
        torch.testing.assert_close(rectangular_causal_mask(3, 2), expected)

    def test_segments(self) -> None:
        values = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        ids = torch.tensor([0, 2, 0])
        expected_sum = torch.tensor([[6.0, 8.0], [0.0, 0.0], [3.0, 4.0]])
        expected_mean = torch.tensor([[3.0, 4.0], [0.0, 0.0], [3.0, 4.0]])
        torch.testing.assert_close(segment_sum(values, ids, 3), expected_sum)
        torch.testing.assert_close(segment_mean(values, ids, 3), expected_mean)


class ProbabilityTest(unittest.TestCase):
    def test_top_k(self) -> None:
        logits = torch.tensor([[1.0, 4.0, 3.0, 3.0]])
        filtered = top_k_filter(logits, 2)
        self.assertTrue(torch.isfinite(filtered[0, 1]))
        self.assertEqual(torch.isfinite(filtered).sum().item(), 4)
        self.assertEqual((filtered != torch.finfo(logits.dtype).min).sum().item(), 2)

    def test_top_p_keeps_minimum_prefix(self) -> None:
        logits = torch.log(torch.tensor([[0.50, 0.30, 0.15, 0.05]]))
        filtered = top_p_filter(logits, 0.75)
        kept = filtered != torch.finfo(logits.dtype).min
        torch.testing.assert_close(kept, torch.tensor([[True, True, False, False]]))

    def test_logsumexp(self) -> None:
        x = torch.tensor([[1000.0, 999.0], [-1000.0, -999.0], [-torch.inf, -torch.inf]])
        torch.testing.assert_close(stable_logsumexp(x, -1), torch.logsumexp(x, -1))

    def test_cross_entropy_and_all_ignore(self) -> None:
        logits = torch.randn(2, 3, 5, requires_grad=True)
        targets = torch.tensor([[1, 2, -100], [0, 4, 3]])
        actual = cross_entropy_from_logits(logits, targets)
        expected = F.cross_entropy(logits.reshape(-1, 5), targets.reshape(-1))
        torch.testing.assert_close(actual, expected)
        all_ignore = cross_entropy_from_logits(logits, torch.full((2, 3), -100))
        self.assertEqual(all_ignore.item(), 0.0)


class SequenceAndMetricTest(unittest.TestCase):
    def test_cosine(self) -> None:
        x = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
        actual = cosine_similarity_matrix(x)
        expected = F.normalize(x, dim=-1) @ F.normalize(x, dim=-1).T
        torch.testing.assert_close(actual, expected)

    def test_pad_unpad_round_trip(self) -> None:
        sequences = [torch.randn(2, 4), torch.randn(5, 4), torch.empty(0, 4)]
        padded, mask = pad_variable_sequences(sequences, padding_value=-1.0)
        self.assertEqual(padded.shape, (3, 5, 4))
        self.assertEqual(mask.shape, (3, 5))
        restored = unpad_sequences(padded, mask)
        for actual, expected in zip(restored, sequences):
            torch.testing.assert_close(actual, expected)

    def test_confusion_matrix(self) -> None:
        predictions = torch.tensor([0, 1, 1, 2, 0])
        targets = torch.tensor([0, 0, 1, 2, 2])
        expected = torch.tensor([[1, 1, 0], [0, 1, 0], [1, 0, 1]])
        torch.testing.assert_close(confusion_matrix(predictions, targets, 3), expected)


class GradientAndPoolingTest(unittest.TestCase):
    def test_finite_difference_matches_autograd(self) -> None:
        x = torch.tensor([[0.2, -0.4], [0.7, 1.2]], dtype=torch.float64, requires_grad=True)
        loss = (x.sin() * x.square()).sum()
        loss.backward()
        numeric = finite_difference_gradient(lambda value: (value.sin() * value.square()).sum(), x)
        torch.testing.assert_close(numeric, x.grad, rtol=1e-5, atol=1e-6)

    def test_attention_pool(self) -> None:
        query = torch.randn(2, 4)
        keys = torch.randn(2, 3, 4)
        values = torch.randn(2, 3, 4)
        mask = torch.tensor([[True, True, False], [False, True, True]])
        pooled, weights = attention_pool(query, keys, values, mask)
        self.assertEqual(pooled.shape, (2, 4))
        self.assertEqual(weights.shape, (2, 3))
        torch.testing.assert_close(weights.sum(-1), torch.ones(2))
        torch.testing.assert_close(weights[~mask], torch.zeros_like(weights[~mask]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
