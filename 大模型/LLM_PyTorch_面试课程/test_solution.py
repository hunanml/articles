"""Run with: python test_solution.py"""

import unittest

import torch

from solution import CausalSelfAttention, RMSNorm


class CausalSelfAttentionTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.model = CausalSelfAttention(embed_dim=16, num_heads=4, dropout=0.0)
        self.model.eval()

    def test_shape_finite_and_backward(self) -> None:
        x = torch.randn(2, 5, 16, requires_grad=True)
        output = self.model(x)

        self.assertEqual(output.shape, x.shape)
        self.assertTrue(torch.isfinite(output).all())
        output.square().mean().backward()
        self.assertIsNotNone(x.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(all(parameter.grad is not None for parameter in self.model.parameters()))

    def test_future_tokens_do_not_change_past_outputs(self) -> None:
        original = torch.randn(2, 6, 16)
        modified = original.clone()
        modified[:, 4:] = torch.randn_like(modified[:, 4:]) * 100

        original_output = self.model(original)
        modified_output = self.model(modified)

        torch.testing.assert_close(original_output[:, :4], modified_output[:, :4])

    def test_padding_keys_do_not_affect_valid_outputs(self) -> None:
        mask = torch.tensor([[True, True, True, False, False]])
        original = torch.randn(1, 5, 16)
        modified = original.clone()
        modified[:, 3:] = torch.randn_like(modified[:, 3:]) * 100

        original_output = self.model(original, mask)
        modified_output = self.model(modified, mask)

        torch.testing.assert_close(original_output[:, :3], modified_output[:, :3])
        torch.testing.assert_close(original_output[:, 3:], torch.zeros_like(original_output[:, 3:]))

    def test_invalid_configuration_and_mask(self) -> None:
        with self.assertRaises(ValueError):
            CausalSelfAttention(embed_dim=10, num_heads=3)
        with self.assertRaises(TypeError):
            self.model(torch.randn(1, 3, 16), torch.ones(1, 3))
        with self.assertRaises(ValueError):
            self.model(torch.randn(1, 3, 16), torch.zeros(1, 3, dtype=torch.bool))


class RMSNormTest(unittest.TestCase):
    def test_matches_formula_and_has_gradient(self) -> None:
        norm = RMSNorm(8, eps=1e-6)
        x = torch.randn(2, 3, 8, requires_grad=True)
        output = norm(x)
        expected = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-6)

        torch.testing.assert_close(output, expected)
        output.sum().backward()
        self.assertIsNotNone(x.grad)
        self.assertIsNotNone(norm.weight.grad)


if __name__ == "__main__":
    unittest.main(verbosity=2)
