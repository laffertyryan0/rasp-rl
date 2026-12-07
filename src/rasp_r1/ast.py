"""Typed abstract syntax tree for the RASP-R1 DSL.

Nodes are immutable and validate their local structure on construction.
Cross-node rules (name resolution, type agreement, mode restrictions and
resource totals) are enforced by :class:`Program` and by
``rasp_r1.checker``.  There is no parser yet; programs are built directly
from these nodes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .errors import ValidationError
from .spec import (
    MAX_EXPRESSION_NODES,
    MAX_NAME_LENGTH,
    MAX_NESTING_DEPTH,
    MAX_PROGRAM_NAME_LENGTH,
    MAX_STATEMENTS,
    MAX_TOKEN_LENGTH,
    MAX_INT,
    MIN_INT,
    BinaryFunc,
    CompareOp,
    Mode,
    Reduction,
    UnaryFunc,
)
from .types import ValueType, is_value_type

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_name(name: object, *, what: str = "name") -> str:
    if not isinstance(name, str):
        raise ValidationError(f"{what} must be a string, got {name!r}")
    if not (1 <= len(name) <= MAX_NAME_LENGTH):
        raise ValidationError(f"{what} length must be in [1, {MAX_NAME_LENGTH}]")
    if not _IDENT_RE.fullmatch(name):
        raise ValidationError(f"invalid {what}: {name!r}")
    return name


def _require_expr(value: object, field: str) -> None:
    if not isinstance(value, Expr):
        raise ValidationError(f"{field} must be an expression, got {value!r}")


@dataclass(frozen=True)
class Node:
    """Base class for all AST nodes."""

    def children(self) -> tuple[Node, ...]:
        return ()

    def walk(self):
        yield self
        for child in self.children():
            yield from child.walk()

    def node_count(self) -> int:
        return 1 + sum(child.node_count() for child in self.children())

    def depth(self) -> int:
        return 1 + max((child.depth() for child in self.children()), default=0)


@dataclass(frozen=True)
class Expr(Node):
    """Base class for expressions."""


@dataclass(frozen=True)
class Stmt(Node):
    """Base class for statements."""


# ---------------------------------------------------------------------------
# Literals and inputs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TokenLit(Expr):
    value: str

    def __post_init__(self) -> None:
        if not isinstance(self.value, str):
            raise ValidationError(f"token literal must be a string, got {self.value!r}")
        if not (1 <= len(self.value) <= MAX_TOKEN_LENGTH):
            raise ValidationError(
                f"token literal length must be in [1, {MAX_TOKEN_LENGTH}]"
            )
        if self.value != self.value.strip() or not self.value.isprintable():
            raise ValidationError(f"invalid token literal: {self.value!r}")


@dataclass(frozen=True)
class IntLit(Expr):
    value: int

    def __post_init__(self) -> None:
        if not isinstance(self.value, int) or isinstance(self.value, bool):
            raise ValidationError(f"int literal must be an int, got {self.value!r}")
        if not (MIN_INT <= self.value <= MAX_INT):
            raise ValidationError(
                f"int literal {self.value} outside [{MIN_INT}, {MAX_INT}]"
            )


@dataclass(frozen=True)
class BoolLit(Expr):
    value: bool

    def __post_init__(self) -> None:
        if not isinstance(self.value, bool):
            raise ValidationError(f"bool literal must be a bool, got {self.value!r}")


@dataclass(frozen=True)
class Tokens(Expr):
    """The input token sequence, type ``Seq<token>``."""


@dataclass(frozen=True)
class Indices(Expr):
    """The input index sequence ``[0, 1, ..., n-1]``, type ``Seq<int>``."""


@dataclass(frozen=True)
class Var(Expr):
    name: str

    def __post_init__(self) -> None:
        validate_name(self.name, what="variable name")


# ---------------------------------------------------------------------------
# Expressions
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Map(Expr):
    func: UnaryFunc
    arg: Expr

    def __post_init__(self) -> None:
        if not isinstance(self.func, UnaryFunc):
            raise ValidationError(f"map function must be a UnaryFunc, got {self.func!r}")
        _require_expr(self.arg, "map argument")

    def children(self) -> tuple[Node, ...]:
        return (self.arg,)


@dataclass(frozen=True)
class SequenceMap(Expr):
    func: BinaryFunc
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        if not isinstance(self.func, BinaryFunc):
            raise ValidationError(
                f"sequence_map function must be a BinaryFunc, got {self.func!r}"
            )
        _require_expr(self.left, "sequence_map left operand")
        _require_expr(self.right, "sequence_map right operand")

    def children(self) -> tuple[Node, ...]:
        return (self.left, self.right)


@dataclass(frozen=True)
class Select(Expr):
    """Build a selector.

    ``query`` and ``key`` must have the same scalar element type.  Entry
    ``[q, k]`` is ``predicate(query[q], key[k])`` and, when ``causal`` is
    true, also requires ``k <= q``.  Query/key orientation is explicit:
    the first sequence is always the query and the second is the key.
    """

    query: Expr
    key: Expr
    predicate: CompareOp
    causal: bool = True

    def __post_init__(self) -> None:
        _require_expr(self.query, "select query")
        _require_expr(self.key, "select key")
        if not isinstance(self.predicate, CompareOp):
            raise ValidationError(
                f"select predicate must be a CompareOp, got {self.predicate!r}"
            )
        if not isinstance(self.causal, bool):
            raise ValidationError(f"select causal flag must be bool, got {self.causal!r}")

    def children(self) -> tuple[Node, ...]:
        return (self.query, self.key)


@dataclass(frozen=True)
class Aggregate(Expr):
    """Reduce selected values for each query position.

    ``default`` is returned when the selector row is empty.  ``SUM``, ``MEAN``,
    ``MAX`` and ``MIN`` require ``Seq<int>`` values; ``FIRST`` and ``LAST``
    accept any scalar element type and return the first/last selected value in
    ascending key order.
    """

    selector: Expr
    values: Expr
    reduction: Reduction
    default: Expr

    def __post_init__(self) -> None:
        _require_expr(self.selector, "aggregate selector")
        _require_expr(self.values, "aggregate values")
        if not isinstance(self.reduction, Reduction):
            raise ValidationError(
                f"aggregate reduction must be a Reduction, got {self.reduction!r}"
            )
        _require_expr(self.default, "aggregate default")

    def children(self) -> tuple[Node, ...]:
        return (self.selector, self.values, self.default)


@dataclass(frozen=True)
class SelectorWidth(Expr):
    selector: Expr

    def __post_init__(self) -> None:
        _require_expr(self.selector, "selector_width argument")

    def children(self) -> tuple[Node, ...]:
        return (self.selector,)


@dataclass(frozen=True)
class SelectorNot(Expr):
    operand: Expr

    def __post_init__(self) -> None:
        _require_expr(self.operand, "selector_not operand")

    def children(self) -> tuple[Node, ...]:
        return (self.operand,)


@dataclass(frozen=True)
class SelectorAnd(Expr):
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        _require_expr(self.left, "selector_and left operand")
        _require_expr(self.right, "selector_and right operand")

    def children(self) -> tuple[Node, ...]:
        return (self.left, self.right)


@dataclass(frozen=True)
class SelectorOr(Expr):
    left: Expr
    right: Expr

    def __post_init__(self) -> None:
        _require_expr(self.left, "selector_or left operand")
        _require_expr(self.right, "selector_or right operand")

    def children(self) -> tuple[Node, ...]:
        return (self.left, self.right)


# ---------------------------------------------------------------------------
# Statements and programs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Let(Stmt):
    name: str
    annotation: ValueType
    value: Expr

    def __post_init__(self) -> None:
        validate_name(self.name, what="let binding name")
        if not is_value_type(self.annotation):
            raise ValidationError(f"invalid type annotation: {self.annotation!r}")
        _require_expr(self.value, "let value")

    def children(self) -> tuple[Node, ...]:
        return (self.value,)


@dataclass(frozen=True)
class Return(Stmt):
    value: Expr

    def __post_init__(self) -> None:
        _require_expr(self.value, "return value")

    def children(self) -> tuple[Node, ...]:
        return (self.value,)


@dataclass(frozen=True)
class Program(Node):
    """A named, typed, bounded RASP program.

    Structural rules enforced here:

    * 1..``MAX_STATEMENTS`` statements, ending in exactly one ``Return``.
    * ``Let`` names are unique; references may only point backwards.
    * Total expression nodes and nesting depth are bounded.
    * ``mode`` is a :class:`~rasp_r1.spec.Mode`.
    """

    name: str
    body: tuple[Stmt, ...]
    mode: Mode = Mode.CAUSAL

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise ValidationError(f"program name must be a string, got {self.name!r}")
        if not (1 <= len(self.name) <= MAX_PROGRAM_NAME_LENGTH):
            raise ValidationError(
                f"program name length must be in [1, {MAX_PROGRAM_NAME_LENGTH}]"
            )
        if not _IDENT_RE.fullmatch(self.name):
            raise ValidationError(f"invalid program name: {self.name!r}")
        if not isinstance(self.mode, Mode):
            raise ValidationError(f"program mode must be a Mode, got {self.mode!r}")
        if not isinstance(self.body, tuple):
            if isinstance(self.body, list):
                object.__setattr__(self, "body", tuple(self.body))
            else:
                raise ValidationError("program body must be a tuple of statements")
        if not (1 <= len(self.body) <= MAX_STATEMENTS):
            raise ValidationError(
                f"program must have 1..{MAX_STATEMENTS} statements, got {len(self.body)}"
            )
        for index, stmt in enumerate(self.body):
            if not isinstance(stmt, Stmt):
                raise ValidationError(f"statement {index} is not a Stmt: {stmt!r}")
            if isinstance(stmt, Return) and index != len(self.body) - 1:
                raise ValidationError("Return is only allowed as the final statement")
        if not isinstance(self.body[-1], Return):
            raise ValidationError("program must end with a Return statement")
        names: set[str] = set()
        for stmt in self.body[:-1]:
            if not isinstance(stmt, Let):
                raise ValidationError(
                    f"only Let statements may precede Return, got {type(stmt).__name__}"
                )
            if stmt.name in names:
                raise ValidationError(f"duplicate let binding: {stmt.name!r}")
            names.add(stmt.name)
        total_nodes = sum(stmt.node_count() for stmt in self.body)
        if total_nodes > MAX_EXPRESSION_NODES:
            raise ValidationError(
                f"program has {total_nodes} AST nodes, limit is {MAX_EXPRESSION_NODES}"
            )
        deepest = max(stmt.depth() for stmt in self.body)
        if deepest > MAX_NESTING_DEPTH:
            raise ValidationError(
                f"program nesting depth {deepest} exceeds limit {MAX_NESTING_DEPTH}"
            )

    def children(self) -> tuple[Node, ...]:
        return tuple(self.body)

    @property
    def return_stmt(self) -> Return:
        return self.body[-1]  # type: ignore[return-value]

    def lets(self) -> tuple[Let, ...]:
        return tuple(stmt for stmt in self.body if isinstance(stmt, Let))