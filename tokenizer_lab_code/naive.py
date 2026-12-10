"""A 版：全量重统计。只填写 A1-A4，主循环由教师提供。"""

from collections import Counter

from .common import (
    MergeStep,
    Pair,
    Sequence,
    TrainingResult,
    Word,
    adjacent_pairs,
    check_record,
    initialize,
)  # 新增 import adjacent_pairs


def count_pairs(words: list[Word]) -> Counter[Pair]:
    result = Counter()
    for word in words:
        local = adjacent_pairs(word.tokens)
        for pair, cnt in local.items():
            result[pair] += cnt * word.frequency
    return result


def select_pair(pair_counts: Counter[Pair]) -> Pair | None:
    if not pair_counts:
        return None
    pair = max(pair_counts, key=lambda p: (pair_counts[p], p))
    return pair if pair_counts[pair] > 0 else None


def merge_sequence(sequence: Sequence, pair: Pair) -> Sequence:
    result = []
    i = 0
    while i < len(sequence):
        if i + 1 < len(sequence) and (sequence[i], sequence[i + 1]) == pair:
            result.append(pair[0] + pair[1])
            i += 2
        else:
            result.append(sequence[i])
            i += 1
    return tuple(result)


def record_merge(result: TrainingResult, pair: Pair) -> None:
    result.merges.append(pair)
    result.register_token(pair[0] + pair[1])


def train(
    counts: Counter[bytes],
    vocab_size: int,
    special_tokens: list[str] | None = None,
    *,
    trace: bool = False,
) -> TrainingResult:
    """教师提供：停止条件、训练调度与观察记录。"""
    words, result = initialize(counts, vocab_size, special_tokens)
    while len(result.vocab) < vocab_size:
        pair_counts = count_pairs(words)
        pair = select_pair(pair_counts)
        if pair is None:
            break
        old_length = sum(len(word.tokens) for word in words)
        for word in words:
            word.tokens = merge_sequence(word.tokens, pair)
        if sum(len(word.tokens) for word in words) >= old_length:
            raise AssertionError("A2/A3 没有产生有效合并，请检查候选和序列更新")
        previous = len(result.merges)
        record_merge(result, pair)
        check_record(result, pair, previous)
        if trace:
            result.trace.append(MergeStep(previous, pair, pair_counts[pair]))
    return result
