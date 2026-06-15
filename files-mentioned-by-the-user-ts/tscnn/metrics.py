from __future__ import annotations

from collections.abc import Sequence


def edit_distance(reference: Sequence[int], hypothesis: Sequence[int]) -> int:
    rows, cols = len(reference) + 1, len(hypothesis) + 1
    dp = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        dp[i][0] = i
    for j in range(cols):
        dp[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if reference[i - 1] == hypothesis[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,
                dp[i][j - 1] + 1,
                dp[i - 1][j - 1] + cost,
            )
    return dp[-1][-1]


def word_error_rate(references: Sequence[Sequence[int]], hypotheses: Sequence[Sequence[int]]) -> float:
    edits = 0
    words = 0
    for reference, hypothesis in zip(references, hypotheses):
        edits += edit_distance(reference, hypothesis)
        words += len(reference)
    return edits / max(words, 1)

