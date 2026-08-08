"""Run with: python test_second_interview_solution.py"""

import unittest

import torch

from advanced_solution import RotaryGQAAttention
from second_interview_solution import (
    StaticKVCache,
    chunked_prefill,
    kv_cache_size_bytes,
    prefill_then_decode,
)


class PrefillAndKVCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(23)
        self.model = RotaryGQAAttention(embed_dim=32, num_heads=8, num_kv_heads=2)
        self.model.eval()
        self.hidden_states = torch.randn(2, 9, 32)

    def test_prefill_then_decode_matches_full_forward(self) -> None:
        full_output, _ = self.model(self.hidden_states)
        cached_output = prefill_then_decode(self.model, self.hidden_states, prompt_length=5)
        torch.testing.assert_close(cached_output, full_output, atol=1e-5, rtol=1e-5)

    def test_chunked_prefill_matches_full_forward(self) -> None:
        full_output, _ = self.model(self.hidden_states)
        for chunk_size in (1, 2, 4, 9):
            with self.subTest(chunk_size=chunk_size):
                actual = chunked_prefill(self.model, self.hidden_states, chunk_size)
                torch.testing.assert_close(actual, full_output, atol=1e-5, rtol=1e-5)

    def test_kv_cache_size_uses_kv_heads_and_both_tensors(self) -> None:
        actual = kv_cache_size_bytes(2, 4096, 32, 8, 128, dtype_bytes=2)
        self.assertEqual(actual, 1_073_741_824)

    def test_static_cache_appends_without_reallocation(self) -> None:
        cache = StaticKVCache(2, 2, 5, 4)
        key_storage = cache.key.data_ptr()
        first = torch.randn(2, 2, 3, 4)
        second = torch.randn(2, 2, 2, 4)

        key, value = cache.append(first, -first)
        self.assertEqual(key.shape, (2, 2, 3, 4))
        torch.testing.assert_close(value, -first)
        key, _ = cache.append(second, -second)

        self.assertEqual(key.shape, (2, 2, 5, 4))
        self.assertEqual(cache.key.data_ptr(), key_storage)
        torch.testing.assert_close(key[:, :, :3], first)
        torch.testing.assert_close(key[:, :, 3:], second)

    def test_static_cache_rejects_overflow(self) -> None:
        cache = StaticKVCache(1, 2, 2, 4)
        cache.append(torch.randn(1, 2, 2, 4), torch.randn(1, 2, 2, 4))
        with self.assertRaises(ValueError):
            cache.append(torch.randn(1, 2, 1, 4), torch.randn(1, 2, 1, 4))


if __name__ == "__main__":
    unittest.main(verbosity=2)