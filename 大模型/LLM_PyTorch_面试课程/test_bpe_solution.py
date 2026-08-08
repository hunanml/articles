"""Run with: python test_bpe_solution.py"""

import unittest

from bpe_solution import (
    count_adjacent_pairs,
    encode_word,
    merge_pair,
    train_bpe,
)


class PairOperationsTest(unittest.TestCase):
    def test_pair_counts_are_weighted_by_word_frequency(self) -> None:
        vocabulary = {("l", "o", "w"): 3, ("l", "o", "w", "e", "r"): 1}
        counts = count_adjacent_pairs(vocabulary)
        self.assertEqual(counts[("l", "o")], 4)
        self.assertEqual(counts[("o", "w")], 4)
        self.assertEqual(counts[("w", "e")], 1)

    def test_merge_is_left_to_right_and_non_overlapping(self) -> None:
        self.assertEqual(merge_pair(("a", "a", "a"), ("a", "a")), ("aa", "a"))
        self.assertEqual(
            merge_pair(("l", "o", "w", "e", "r"), ("l", "o")),
            ("lo", "w", "e", "r"),
        )


class BPETrainingTest(unittest.TestCase):
    def test_training_uses_frequency_and_deterministic_ties(self) -> None:
        rules = train_bpe(["low low low", "lower"], num_merges=2)
        self.assertEqual(rules, [("l", "o"), ("lo", "w")])

    def test_training_stops_when_no_pairs_remain(self) -> None:
        self.assertEqual(train_bpe(["a b c"], num_merges=10), [])

    def test_encoding_applies_learned_rules_in_order(self) -> None:
        rules = [("l", "o"), ("lo", "w")]
        self.assertEqual(encode_word("lower", rules), ("low", "e", "r"))
        self.assertEqual(encode_word("lowest", rules), ("low", "e", "s", "t"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
