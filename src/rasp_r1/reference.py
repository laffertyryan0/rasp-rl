"""Independent task-level reference functions for verifier tests.

These functions deliberately do not call the interpreter, parser or AST.  They
are small, direct specifications of benchmark-style task families and are used
for randomized differential testing.  Each entry in ``REFERENCE_PROGRAMS``
pairs a DSL program with the reference function it must match exactly.
"""

from __future__ import annotations

from collections.abc import Sequence


def _check_tokens(tokens: Sequence[str]) -> tuple[str, ...]:
    values = tuple(tokens)
    if any(not isinstance(token, str) for token in values):
        raise TypeError("tokens must be strings")
    return values


def previous_index(tokens: Sequence[str]) -> tuple[float, ...]:
    """Index ``i - 1`` at position ``i``; position 0 uses the 0.0 default."""

    values = _check_tokens(tokens)
    return tuple(float(i - 1) if i else 0.0 for i in range(len(values)))


def occurrence_count_so_far(tokens: Sequence[str]) -> tuple[int, ...]:
    """Number of positions ``j <= i`` with the same token as position ``i``."""

    values = _check_tokens(tokens)
    return tuple(
        sum(1 for j in range(i + 1) if values[j] == values[i])
        for i in range(len(values))
    )


def prefix_index_sum(tokens: Sequence[str]) -> tuple[int, ...]:
    """Inclusive prefix sum of position indices: ``i * (i + 1) / 2``."""

    values = _check_tokens(tokens)
    return tuple(i * (i + 1) // 2 for i in range(len(values)))


def average_occurrence_index(tokens: Sequence[str]) -> tuple[float, ...]:
    """Mean index of previous occurrences of the current token."""

    values = _check_tokens(tokens)
    output: list[float] = []
    for i, token in enumerate(values):
        indices = [j for j in range(i + 1) if values[j] == token]
        output.append(sum(indices) / len(indices) if indices else 0.0)
    return tuple(output)


def full_token_count(tokens: Sequence[str]) -> tuple[int, ...]:
    """Total occurrences of the current token over the whole sequence."""

    values = _check_tokens(tokens)
    return tuple(values.count(token) for token in values)


def strict_prefix_width(tokens: Sequence[str]) -> tuple[int, ...]:
    """Width of the strict causal index mask ``j < i`` (zero at position 0)."""

    values = _check_tokens(tokens)
    return tuple(i for i in range(len(values)))


def causal_or_width(tokens: Sequence[str]) -> tuple[int, ...]:
    """Width of ``(j < i) or (j == i)`` under the causal mask: ``i + 1``."""

    values = _check_tokens(tokens)
    return tuple(i + 1 for i in range(len(values)))


def causal_complement_width(tokens: Sequence[str]) -> tuple[int, ...]:
    """Width of the causal complement idiom: only the diagonal is visible."""

    values = _check_tokens(tokens)
    return tuple(1 for _ in values)


REFERENCE_PROGRAMS: dict[str, tuple[str, object]] = {
    "previous_index": (
        """(program previous_index causal
             (aggregate
               (select (indices) (sequence_map sub (indices) 1) eq :causal true)
               (indices)))""",
        previous_index,
    ),
    "occurrence_count_so_far": (
        """(program occurrence_count_so_far causal
             (selector_width (select (tokens) (tokens) eq :causal true)))""",
        occurrence_count_so_far,
    ),
    "prefix_index_sum": (
        "(program prefix_index_sum causal (prefix_sum (indices)))",
        prefix_index_sum,
    ),
    "average_occurrence_index": (
        """(program average_occurrence_index causal
             (aggregate (select (tokens) (tokens) eq :causal true) (indices)))""",
        average_occurrence_index,
    ),
    "full_token_count": (
        """(program full_token_count full_sequence
             (selector_width (select (tokens) (tokens) eq :causal false)))""",
        full_token_count,
    ),
    "strict_prefix_width": (
        """(program strict_prefix_width causal
             (selector_width (select (indices) (indices) lt :causal true)))""",
        strict_prefix_width,
    ),
    "causal_or_width": (
        """(program causal_or_width causal
             (selector_width
               (selector_or
                 (select (indices) (indices) lt :causal true)
                 (select (indices) (indices) eq :causal true))))""",
        causal_or_width,
    ),
    "causal_complement_width": (
        """(program causal_complement_width causal
             (selector_width
               (selector_and
                 (selector_not (select (indices) (indices) lt :causal true))
                 (select (indices) (indices) le :causal true))))""",
        causal_complement_width,
    ),
}


__all__ = [
    "REFERENCE_PROGRAMS",
    "average_occurrence_index",
    "causal_complement_width",
    "causal_or_width",
    "full_token_count",
    "occurrence_count_so_far",
    "prefix_index_sum",
    "previous_index",
    "strict_prefix_width",
]