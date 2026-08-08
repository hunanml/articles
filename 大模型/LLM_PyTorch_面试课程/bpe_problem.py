"""BPE 候选人版练习。

规则：只使用 Python 标准库，不调用现成 tokenizer。
完成后将 test_bpe_solution.py 中的 import 改为 bpe_problem 并运行测试。
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence

SymbolSequence = tuple[str, ...]
Pair = tuple[str, str]


def count_adjacent_pairs(
    vocabulary: Mapping[SymbolSequence, int],
) -> Counter[Pair]:
    """按词频统计所有词内相邻 symbol pair。"""
    raise NotImplementedError


def merge_pair(symbols: SymbolSequence, pair: Pair) -> SymbolSequence:
    """从左到右非重叠地合并指定 pair。"""
    raise NotImplementedError


def train_bpe(corpus: Iterable[str], num_merges: int) -> list[Pair]:
    """从按空白分词的语料中学习 BPE merge rules。

    每轮选择加权频次最高的 pair；频次相同时选择字典序较小者，
    使训练结果可复现。
    """
    raise NotImplementedError


def encode_word(word: str, merge_rules: Sequence[Pair]) -> SymbolSequence:
    """按训练顺序应用 merge rules，将单词编码为 subword symbols。"""
    raise NotImplementedError
