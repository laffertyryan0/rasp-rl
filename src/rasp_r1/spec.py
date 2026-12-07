"""RASP-R1 DSL specification constants and primitive registry.

This module is the machine-readable part of the DSL specification.  The
human-readable grammar and semantics live in ``docs/DSL.md``.  Keep both in
sync.  Nothing here parses or executes programs; the parser and bounded
interpreter are later milestones.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# ---------------------------------------------------------------------------
# Resource limits (static bounds; the interpreter will enforce dynamic ones)
# ---------------------------------------------------------------------------

MAX_PROGRAM_NAME_LENGTH = 64
MAX_NAME_LENGTH = 64
MAX_TOKEN_LENGTH = 64
MAX_STATEMENTS = 64
MAX_EXPRESSION_NODES = 256
MAX_NESTING_DEPTH = 32
MAX_SEQUENCE_LENGTH = 4096
MIN_INT = -(2**31)
MAX_INT = 2**31 - 1


class Mode(str, Enum):
    """Execution mode of a program.

    ``CAUSAL`` requires every selector to be causal (key index <= query
    index), which makes prefix invariance a syntactic property.  Selecting
    with ``causal=False`` is only legal in ``FULL_SEQUENCE`` mode and is an
    explicit extension beyond the causal core.
    """

    CAUSAL = "causal"
    FULL_SEQUENCE = "full_sequence"


class UnaryFunc(str, Enum):
    IDENTITY = "identity"
    NOT = "not"
    NEG = "neg"
    ABS = "abs"


class BinaryFunc(str, Enum):
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    MIN = "min"
    MAX = "max"
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"
    AND = "and"
    OR = "or"
    XOR = "xor"


class CompareOp(str, Enum):
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"


class Reduction(str, Enum):
    SUM = "sum"
    MEAN = "mean"
    MAX = "max"
    MIN = "min"
    FIRST = "first"
    LAST = "last"


@dataclass(frozen=True)
class PrimitiveSpec:
    """Provenance metadata for one DSL primitive.

    ``standard_rasp`` is True when the primitive exists in the original RASP
    formulation (Weiss et al., 2021).  Extensions are explicitly marked so
    that later Tracr compilation and paper claims do not silently assume
    standard RASP semantics.
    """

    name: str
    standard_rasp: bool
    note: str


PRIMITIVES: dict[str, PrimitiveSpec] = {
    "tokens": PrimitiveSpec("tokens", True, "Input token sequence."),
    "indices": PrimitiveSpec("indices", True, "0..n-1 index sequence."),
    "map": PrimitiveSpec("map", True, "Elementwise unary map."),
    "sequence_map": PrimitiveSpec(
        "sequence_map", True, "Elementwise binary map over two sequences."
    ),
    "select": PrimitiveSpec(
        "select", True, "Build a selector from query/key sequences and a predicate."
    ),
    "aggregate_mean": PrimitiveSpec(
        "aggregate_mean", True, "Standard RASP aggregate is a mean over selected values."
    ),
    "selector_width": PrimitiveSpec(
        "selector_width", True, "Number of selected keys per query position."
    ),
    "selector_and": PrimitiveSpec("selector_and", True, "Selector intersection."),
    "selector_or": PrimitiveSpec("selector_or", True, "Selector union."),
    "selector_not": PrimitiveSpec(
        "selector_not",
        True,
        "Selector complement; causal mode uses the causal complement.",
    ),
    "compare": PrimitiveSpec(
        "compare", True, "Comparisons are expressed through sequence_map predicates."
    ),
    "broadcast_scalar": PrimitiveSpec(
        "broadcast_scalar",
        False,
        "Scalar operand broadcast in sequence_map; standard RASP uses two sequences.",
    ),
    "aggregate_sum": PrimitiveSpec(
        "aggregate_sum", False, "Sum reduction; standard RASP aggregate is mean."
    ),
    "aggregate_max": PrimitiveSpec(
        "aggregate_max", False, "Max reduction; extension beyond standard RASP."
    ),
    "aggregate_min": PrimitiveSpec(
        "aggregate_min", False, "Min reduction; extension beyond standard RASP."
    ),
    "aggregate_first": PrimitiveSpec(
        "aggregate_first",
        False,
        "First selected value in ascending key order; extension for copying.",
    ),
    "aggregate_last": PrimitiveSpec(
        "aggregate_last",
        False,
        "Last selected value in ascending key order; extension for copying.",
    ),
    "explicit_default": PrimitiveSpec(
        "explicit_default",
        False,
        "Explicit empty-selection default; standard RASP uses an implicit zero.",
    ),
    "causal_masking": PrimitiveSpec(
        "causal_masking",
        False,
        "Restriction to key <= query, not an extension of standard RASP.",
    ),
    "typed_scalars": PrimitiveSpec(
        "typed_scalars",
        False,
        "Static token/int/bool scalar types; standard RASP is dynamically typed.",
    ),
    "bounded_integers": PrimitiveSpec(
        "bounded_integers",
        False,
        "Checked 32-bit integer arithmetic; overflow is a verification error.",
    ),
}


def primitive(name: str) -> PrimitiveSpec:
    """Look up primitive provenance, raising ``KeyError`` for unknown names."""

    return PRIMITIVES[name]


def is_standard_rasp(name: str) -> bool:
    return PRIMITIVES[name].standard_rasp