"""Abstract syntax and static types for the bounded RASP DSL.

This module is data only: it has no parser and no evaluator.  The normative
language specification is ``SPEC.md`` in this directory.  Generated programs
must be represented by these nodes; they are never Python source and must not
be evaluated with ``eval``/``exec``.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Union


class DslError(ValueError):
    """Base class for DSL validation and typing errors."""


class ValidationError(DslError):
    """The program violates structural or resource bounds."""


class TypeCheckError(DslError):
    """An expression is not well typed."""


class Mode(str, Enum):
    """Visibility mode for every selector in a program."""

    CAUSAL = "causal"
    FULL = "full"


class ScalarType(str, Enum):
    INT = "int"
    RAT = "rat"
    BOOL = "bool"

    @property
    def is_numeric(self) -> bool:
        return self in (ScalarType.INT, ScalarType.RAT)


INT = ScalarType.INT
RAT = ScalarType.RAT
BOOL = ScalarType.BOOL


@dataclass(frozen=True)
class SeqType:
    """Type of a length-``n`` sequence with elements of ``element``."""

    element: ScalarType

    def __post_init__(self) -> None:
        if not isinstance(self.element, ScalarType):
            raise TypeError("SeqType.element must be a ScalarType")


@dataclass(frozen=True)
class SelectorType:
    """Type of a Boolean ``n`` by ``n`` selector matrix."""


SELECTOR = SelectorType()

DslType = Union[ScalarType, SeqType, SelectorType]


class UnaryOp(str, Enum):
    NEG = "neg"
    NOT = "not"


class BinaryOp(str, Enum):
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


class Predicate(str, Enum):
    """Predicates allowed in ``Select`` (key first, query second)."""

    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"


class Expr:
    """Base class for immutable typed expressions."""

    __slots__ = ()


@dataclass(frozen=True)
class Tokens(Expr):
    """Input token IDs, of type ``seq[int]``."""


@dataclass(frozen=True)
class Indices(Expr):
    """The sequence ``[0, 1, ..., n-1]``, of type ``seq[int]``."""


@dataclass(frozen=True)
class Const(Expr):
    """A scalar broadcast to every position, of type ``seq[int]``/``seq[bool]``."""

    value: Union[int, bool]


@dataclass(frozen=True)
class Map(Expr):
    """Elementwise unary map."""

    op: UnaryOp
    arg: Expr


@dataclass(frozen=True)
class SequenceMap(Expr):
    """Elementwise binary map over two equal-length sequences."""

    op: BinaryOp
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Select(Expr):
    """Build a selector; row ``i`` is query position, column ``j`` is key position.

    In full mode ``S[i, j] = predicate(key[j], query[i])``.  In causal mode
    positions with ``j > i`` are additionally forced to false.
    """

    key: Expr
    query: Expr
    predicate: Predicate


@dataclass(frozen=True)
class SelectorAnd(Expr):
    left: Expr
    right: Expr


@dataclass(frozen=True)
class SelectorOr(Expr):
    left: Expr
    right: Expr


@dataclass(frozen=True)
class SelectorNot(Expr):
    arg: Expr


@dataclass(frozen=True)
class Aggregate(Expr):
    """Average values over selected keys; empty selections produce exact 0."""

    selector: Expr
    value: Expr


@dataclass(frozen=True)
class SelectorWidth(Expr):
    """Number of true entries in each selector row."""

    selector: Expr


@dataclass(frozen=True)
class Program:
    """A complete DSL program.

    ``mode`` is explicit so full-sequence and causal tasks cannot be confused.
    ``name`` is optional metadata and is not part of program semantics.
    """

    body: Expr
    mode: Mode = Mode.CAUSAL
    name: Optional[str] = None


# Resource limits.  AST limits are enforced by ``check_program`` now; input
# length and runtime value limits are normative for the future interpreter.
MAX_INPUT_LENGTH = 4096
MAX_AST_NODES = 512
MAX_AST_DEPTH = 64
MIN_INT = -(1 << 31)
MAX_INT = (1 << 31) - 1
MAX_NAME_LENGTH = 128