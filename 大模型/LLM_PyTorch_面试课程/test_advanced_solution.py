"""Run with: python test_advanced_solution.py"""

import unittest

import torch
import torch.nn.functional as F

from advanced_solution import (
    ManualLayerNorm,
    RMSNorm,
    RotaryGQAAttention,
    SwiGLU,
    label_smoothed_cross_entropy,
)


class NormAndSoftmaxTest(unittest.TestCase):
    def test_manual_layer_norm_matches_pytorch(self) -> None:
        torch.manual_seed(1)
        custom = ManualLayerNorm(8)
        reference = torch.nn.LayerNorm(8)
        reference.weight.data.copy_(custom.weight.data)
        reference.bias.data.copy_(custom.bias.data)
        x = torch.randn(2, 3, 8, requires_grad=True)
        torch.testing.assert_close(custom(x), reference(x))

    def test_rms_norm_formula(self) -> None:
        norm = RMSNorm(8)
        x = torch.randn(2, 3, 8, requires_grad=True)
        expected = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + norm.eps)
        torch.testing.assert_close(norm(x), expected)
        norm(x).sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_softmax_dim_boundary(self) -> None:
        scores = torch.randn(2, 3, 4, 5)
        probabilities = torch.softmax(scores, dim=-1)
        torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(2, 3, 4))
        # Adding a constant per query must not change its distribution over keys.
        shift = torch.randn(2, 3, 4, 1)
        torch.testing.assert_close(probabilities, torch.softmax(scores + shift, dim=-1))


class SwiGLUTest(unittest.TestCase):
    def test_shape_and_gradients(self) -> None:
        block = SwiGLU(hidden_size=16, ffn_hidden_size=32)
        x = torch.randn(2, 5, 16, requires_grad=True)
        output = block(x)
        self.assertEqual(output.shape, x.shape)
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(all(parameter.grad is not None for parameter in block.parameters()))


class LabelSmoothedCrossEntropyTest(unittest.TestCase):
    def test_zero_smoothing_matches_pytorch_ignore_index(self) -> None:
        logits = torch.randn(2, 4, 7, requires_grad=True)
        targets = torch.tensor([[1, 2, -100, 4], [0, -100, 3, 6]])
        actual = label_smoothed_cross_entropy(logits, targets, ignore_index=-100)
        expected = F.cross_entropy(logits.reshape(-1, 7), targets.reshape(-1), ignore_index=-100)
        torch.testing.assert_close(actual, expected)

    def test_smoothing_matches_pytorch(self) -> None:
        logits = torch.randn(3, 5, 11)
        targets = torch.randint(0, 11, (3, 5))
        targets[0, 0] = -100
        actual = label_smoothed_cross_entropy(logits, targets, smoothing=0.1)
        expected = F.cross_entropy(
            logits.reshape(-1, 11),
            targets.reshape(-1),
            ignore_index=-100,
            label_smoothing=0.1,
        )
        torch.testing.assert_close(actual, expected)

    def test_all_ignored_is_zero_and_differentiable(self) -> None:
        logits = torch.randn(2, 3, 5, requires_grad=True)
        targets = torch.full((2, 3), -100)
        loss = label_smoothed_cross_entropy(logits, targets, smoothing=0.1)
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        torch.testing.assert_close(logits.grad, torch.zeros_like(logits))


class RotaryGQAAttentionTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(11)
        self.model = RotaryGQAAttention(embed_dim=32, num_heads=8, num_kv_heads=2)
        self.model.eval()

    def test_shape_gradients_and_cache_shape(self) -> None:
        x = torch.randn(2, 5, 32, requires_grad=True)
        output, cache = self.model(x, use_cache=True)
        self.assertEqual(output.shape, x.shape)
        self.assertEqual(cache[0].shape, (2, 2, 5, 4))
        self.assertEqual(cache[1].shape, (2, 2, 5, 4))
        output.square().mean().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_cached_decode_matches_full_sequence(self) -> None:
        x = torch.randn(2, 7, 32)
        full_output, _ = self.model(x)

        cache = None
        pieces = []
        for position in range(x.shape[1]):
            output, cache = self.model(
                x[:, position : position + 1],
                past_key_value=cache,
                use_cache=True,
            )
            pieces.append(output)
        cached_output = torch.cat(pieces, dim=1)
        torch.testing.assert_close(full_output, cached_output, atol=1e-5, rtol=1e-5)

    def test_future_tokens_do_not_change_prefix(self) -> None:
        x = torch.randn(1, 6, 32)
        changed = x.clone()
        changed[:, 4:] = torch.randn_like(changed[:, 4:]) * 50
        output, _ = self.model(x)
        changed_output, _ = self.model(changed)
        torch.testing.assert_close(output[:, :4], changed_output[:, :4])

    def test_invalid_gqa_configuration(self) -> None:
        with self.assertRaises(ValueError):
            RotaryGQAAttention(embed_dim=32, num_heads=8, num_kv_heads=3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
