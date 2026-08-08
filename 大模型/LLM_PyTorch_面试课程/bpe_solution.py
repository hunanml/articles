"""BPE 动手题参考实现。"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

SymbolSequence = tuple[str, ...]
Pair = tuple[str, str]


def count_adjacent_pairs(
    vocabulary: Mapping[SymbolSequence, int],
) -> Counter[Pair]:
    """按词频统计所有词内相邻 symbol pair。"""
    pair_counts: Counter[Pair] = Counter()
    for symbols, frequency in vocabulary.items():
        if frequency < 0:
            raise ValueError("word frequencies must be non-negative")
        for left, right in zip(symbols, symbols[1:]):
            pair_counts[(left, right)] += frequency
    return pair_counts


def merge_pair(symbols: SymbolSequence, pair: Pair) -> SymbolSequence:
    """从左到右非重叠地合并指定 pair。"""
    merged: list[str] = []
    index = 0
    while index < len(symbols):
        if index + 1 < len(symbols) and symbols[index : index + 2] == pair:
            merged.append(pair[0] + pair[1])
            index += 2
        else:
            merged.append(symbols[index])
            index += 1
    return tuple(merged)


def train_bpe(corpus: Iterable[str], num_merges: int) -> list[Pair]:
    """从按空白分词的语料中学习 BPE merge rules。"""
    if num_merges < 0:
        raise ValueError("num_merges must be non-negative")

    word_counts = Counter(word for text in corpus for word in text.split())
    vocabulary: dict[SymbolSequence, int] = {
        tuple(word): frequency for word, frequency in word_counts.items() if word
    }
    merge_rules: list[Pair] = []

    for _ in range(num_merges):
        pair_counts = count_adjacent_pairs(vocabulary)
        if not pair_counts:
            break
        best_pair = min(pair_counts, key=lambda pair: (-pair_counts[pair], pair))
        merge_rules.append(best_pair)

        updated: dict[SymbolSequence, int] = {}
        for symbols, frequency in vocabulary.items():
            merged_symbols = merge_pair(symbols, best_pair)
            updated[merged_symbols] = updated.get(merged_symbols, 0) + frequency
        vocabulary = updated

    return merge_rules


def encode_word(word: str, merge_rules: Sequence[Pair]) -> SymbolSequence:
    """按训练顺序应用 merge rules，将单词编码为 subword symbols。"""
    symbols = tuple(word)
    for pair in merge_rules:
        symbols = merge_pair(symbols, pair)
    return symbols
