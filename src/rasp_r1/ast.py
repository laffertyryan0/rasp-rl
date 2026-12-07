"""Abstract syntax tree and static checker for the RASP-R1 DSL.

This module defines the *entire* executable surface of generated programs.
There is deliberately no ``eval``/``exec`` path, no imports, no I/O and no
unbounded loop construct.  Parsing and interpretation are later milestones;
this module is the stable, testable AST and type layer they will consume.

Explicit key/query orientation
------------------------------
``Select(keys, queries, predicate, causal)`` builds a selector whose entry at
query position ``i`` and key position ``j`` is

    predicate(keys[j], queries[i])

When ``causal=True`` only entries with ``j <= i`` are visible.  ``Aggregate``
then computes, for each query position ``i``,

    sum_j selector[i, j] * values[j] / sum_j selector[i, j]

with the RASP default ``0.0`` when the denominator is zero.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Iterator

from .types import (
    BOOL,
    FLOAT,
    INT,
    NUMERIC_KINDS,
    TOKEN,
    ScalarKind,
    ScalarType,
    SelectorType,
    SequenceType,
    Type,
    comparable,
    is_numeric,
    promote_numeric,
)

DSL_VERSION = "0.1"


class DSLError(ValueError):
    """Base class for DSL validation failures."""


class DSLTypeError(DSLError):
    """A well-formed AST node has an invalid type."""


class ResourceLimitError(DSLError):
    """A program exceeds the static resource bounds."""


class UnaryFunction(Enum):
    NEG = "neg"
    NOT = "not"
    INDICATOR = "indicator"


class BinaryFunction(Enum):
    ADD = "add"
    SUB = "sub"
    MUL = "mul"
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"
    AND = "and"
    OR = "or"


class Predicate(Enum):
    EQ = "eq"
    NE = "ne"
    LT = "lt"
    LE = "le"
    GT = "gt"
    GE = "ge"


class Mode(Enum):
    CAUSAL = "causal"
    FULL_SEQUENCE = "full_sequence"


@dataclass(frozen=True)
class Expr:
    """Base class for all DSL expressions."""


@dataclass(frozen=True)
class Literal(Expr):
    """A scalar constant: bool, finite int/float, or token string."""

    value: bool | int | float | str


@dataclass(frozen=True)
class Tokens(Expr):
    """The input token sequence; ``tokens[i]`` is the token at position i."""


@dataclass(frozen=True)
class Indices(Expr):
    """The position sequence ``[0, 1, ..., length-1]`` (int, causal)."""


@dataclass(frozen=True)
class Map(Expr):
    """Elementwise unary map over a scalar or sequence."""

    function: UnaryFunction
    operand: Expr


@dataclass(frozen=True)
class SequenceMap(Expr):
    """Elementwise binary map with scalar broadcasting."""

    function: BinaryFunction
    left: Expr
    right: Expr


@dataclass(frozen=True)
class Select(Expr):
    """Build a selector from keys, queries and a comparison predicate."""

    keys: Expr
    queries: Expr
    predicate: Predicate
    causal: bool = True


@dataclass(frozen=True)
class Aggregate(Expr):
    """Weighted average of ``values`` under ``selector`` (default 0.0)."""

    selector: Expr
    values: Expr


@dataclass(frozen=True)
class SelectorWidth(Expr):
    """Number of visible keys per query position."""

    selector: Expr


@dataclass(frozen=True)
class SelectorAnd(Expr):
    """Intersection of two selectors."""

    left: Expr
    right: Expr


@dataclass(frozen=True)
class SelectorOr(Expr):
    """Union of two selectors."""

    left: Expr
    right: Expr


@dataclass(frozen=True)
class SelectorNot(Expr):
    """Complement of a selector over the full square attention matrix.

    Consequently the result is non-causal: complementing a causal selector
    exposes future positions.  A causal complement can be written as
    ``SelectorAnd(SelectorNot(s), causal_mask)`` where ``causal_mask`` is
    ``Select(Indices(), Indices(), Predicate.LE, causal=True)``.
    """

    selector: Expr


@dataclass(frozen=True)
class PrefixSum(Expr):
    """RASP-R1 extension: inclusive causal prefix sum of a numeric sequence.

    This is not a primitive of standard RASP.  It is provided as a bounded
    extension because causal prefix computations are a core task family.
    """

    values: Expr


def children(expr: Expr) -> tuple[Expr, ...]:
    """Return the direct expression children of ``expr``."""

    if isinstance(expr, Map):
        return (expr.operand,)
    if isinstance(expr, SequenceMap):
        return (expr.left, expr.right)
    if isinstance(expr, Select):
        return (expr.keys, expr.queries)
    if isinstance(expr, Aggregate):
        return (expr.selector, expr.values)
    if isinstance(expr, SelectorWidth):
        return (expr.selector,)
    if isinstance(expr, SelectorAnd):
        return (expr.left, expr.right)
    if isinstance(expr, SelectorOr):
        return (expr.left, expr.right)
    if isinstance(expr, SelectorNot):
        return (expr.selector,)
    if isinstance(expr, PrefixSum):
        return (expr.values,)
    return ()


def walk(expr: Expr) -> Iterator[Expr]:
    """Yield ``expr`` and all descendants in pre-order."""

    yield expr
    for child in children(expr):
        yield from walk(child)


def depth(expr: Expr) -> int:
    """Return the maximum node depth, counting a leaf as depth 1."""

    child_depths = [depth(child) for child in children(expr)]
    return 1 + max(child_depths, default=0)


def _fail(path: str, message: str) -> None:
    raise DSLTypeError(f"{path}: {message}")


def _unary_type(function: UnaryFunction, operand: ScalarType, path: str) -> ScalarType:
    if not isinstance(function, UnaryFunction):
        _fail(path, f"unknown unary function {function!r}")
    if function is UnaryFunction.NEG:
        if not is_numeric(operand):
            _fail(path, f"neg requires int or float, got {operand}")
        return ScalarType(operand.kind)
    if function is UnaryFunction.NOT:
        if operand.kind is not ScalarKind.BOOL:
            _fail(path, f"not requires bool, got {operand}")
        return BOOL
    if function is UnaryFunction.INDICATOR:
        if operand.kind is not ScalarKind.BOOL:
            _fail(path, f"indicator requires bool, got {operand}")
        return INT
    _fail(path, f"unsupported unary function {function!r}")
    raise AssertionError("unreachable")


def _binary_type(
    function: BinaryFunction,
    left: ScalarType,
    right: ScalarType,
    path: str,
) -> ScalarType:
    if not isinstance(function, BinaryFunction):
        _fail(path, f"unknown binary function {function!r}")
    if function in (BinaryFunction.ADD, BinaryFunction.SUB, BinaryFunction.MUL):
        promoted = promote_numeric(left, right)
        if promoted is None:
            _fail(path, f"{function.value} requires numeric operands, got {left} and {right}")
        return promoted
    if function in (BinaryFunction.EQ, BinaryFunction.NE):
        if not comparable(left, right):
            _fail(path, f"{function.value} requires comparable operands, got {left} and {right}")
        return BOOL
    if function in (
        BinaryFunction.LT,
        BinaryFunction.LE,
        BinaryFunction.GT,
        BinaryFunction.GE,
    ):
        if not (is_numeric(left) and is_numeric(right)):
            _fail(path, f"{function.value} requires numeric operands, got {left} and {right}")
        return BOOL
    if function in (BinaryFunction.AND, BinaryFunction.OR):
        if left.kind is not ScalarKind.BOOL or right.kind is not ScalarKind.BOOL:
            _fail(path, f"{function.value} requires bool operands, got {left} and {right}")
        return BOOL
    _fail(path, f"unsupported binary function {function!r}")
    raise AssertionError("unreachable")


def _predicate_type(predicate: Predicate, keys: ScalarType, queries: ScalarType, path: str) -> None:
    if not isinstance(predicate, Predicate):
        _fail(path, f"unknown predicate {predicate!r}")
    if predicate in (Predicate.EQ, Predicate.NE):
        if not comparable(keys, queries):
            _fail(
                path,
                f"{predicate.value} requires comparable key/query types, got {keys} and {queries}",
            )
        return
    if not (is_numeric(keys) and is_numeric(queries)):
        _fail(
            path,
            f"{predicate.value} requires numeric key/query types, got {keys} and {queries}",
        )


def infer_type(expr: Expr, *, path: str = "expr") -> Type:
    """Infer the static type of ``expr`` or raise :class:`DSLTypeError`."""

    if isinstance(expr, Literal):
        value = expr.value
        if isinstance(value, bool):
            return BOOL
        if isinstance(value, int):
            return INT
        if isinstance(value, float):
            if not math.isfinite(value):
                _fail(path, "float literals must be finite")
            return FLOAT
        if isinstance(value, str):
            return TOKEN
        _fail(path, f"unsupported literal {value!r}")
    if isinstance(expr, Tokens):
        return SequenceType(TOKEN, causal=True)
    if isinstance(expr, Indices):
        return SequenceType(INT, causal=True)
    if isinstance(expr, Map):
        operand = infer_type(expr.operand, path=f"{path}.operand")
        if isinstance(operand, SelectorType):
            _fail(path, "map is not defined on selectors")
        if isinstance(operand, SequenceType):
            element = _unary_type(expr.function, operand.element, path)
            return SequenceType(element, causal=operand.causal)
        return _unary_type(expr.function, operand, path)
    if isinstance(expr, SequenceMap):
        left = infer_type(expr.left, path=f"{path}.left")
        right = infer_type(expr.right, path=f"{path}.right")
        if isinstance(left, SelectorType) or isinstance(right, SelectorType):
            _fail(path, "sequence_map is not defined on selectors")
        left_scalar = left.element if isinstance(left, SequenceType) else left
        right_scalar = right.element if isinstance(right, SequenceType) else right
        result = _binary_type(expr.function, left_scalar, right_scalar, path)
        if isinstance(left, SequenceType) or isinstance(right, SequenceType):
            causal = True
            if isinstance(left, SequenceType):
                causal = causal and left.causal
            if isinstance(right, SequenceType):
                causal = causal and right.causal
            return SequenceType(result, causal=causal)
        return result
    if isinstance(expr, Select):
        if not isinstance(expr.causal, bool):
            _fail(path, "select causal flag must be bool")
        keys = infer_type(expr.keys, path=f"{path}.keys")
        queries = infer_type(expr.queries, path=f"{path}.queries")
        if not isinstance(keys, SequenceType):
            _fail(f"{path}.keys", f"select keys must be a sequence, got {keys}")
        if not isinstance(queries, SequenceType):
            _fail(f"{path}.queries", f"select queries must be a sequence, got {queries}")
        _predicate_type(expr.predicate, keys.element, queries.element, path)
        return SelectorType(causal=expr.causal and keys.causal and queries.causal)
    if isinstance(expr, Aggregate):
        selector = infer_type(expr.selector, path=f"{path}.selector")
        values = infer_type(expr.values, path=f"{path}.values")
        if not isinstance(selector, SelectorType):
            _fail(f"{path}.selector", f"aggregate selector must be a selector, got {selector}")
        if not isinstance(values, SequenceType):
            _fail(f"{path}.values", f"aggregate values must be a sequence, got {values}")
        if values.element.kind not in NUMERIC_KINDS:
            _fail(f"{path}.values", f"aggregate values must be numeric, got {values.element}")
        return SequenceType(FLOAT, causal=selector.causal and values.causal)
    if isinstance(expr, SelectorWidth):
        selector = infer_type(expr.selector, path=f"{path}.selector")
        if not isinstance(selector, SelectorType):
            _fail(f"{path}.selector", f"selector_width expects a selector, got {selector}")
        return SequenceType(INT, causal=selector.causal)
    if isinstance(expr, SelectorAnd):
        left = infer_type(expr.left, path=f"{path}.left")
        right = infer_type(expr.right, path=f"{path}.right")
        if not isinstance(left, SelectorType) or not isinstance(right, SelectorType):
            _fail(path, f"selector_and expects selectors, got {left} and {right}")
        # Intersection is causal when either input has no future entries.
        return SelectorType(causal=left.causal or right.causal)
    if isinstance(expr, SelectorOr):
        left = infer_type(expr.left, path=f"{path}.left")
        right = infer_type(expr.right, path=f"{path}.right")
        if not isinstance(left, SelectorType) or not isinstance(right, SelectorType):
            _fail(path, f"selector_or expects selectors, got {left} and {right}")
        # Union is causal only when both inputs are causal.
        return SelectorType(causal=left.causal and right.causal)
    if isinstance(expr, SelectorNot):
        selector = infer_type(expr.selector, path=f"{path}.selector")
        if not isinstance(selector, SelectorType):
            _fail(f"{path}.selector", f"selector_not expects a selector, got {selector}")
        return SelectorType(causal=False)
    if isinstance(expr, PrefixSum):
        values = infer_type(expr.values, path=f"{path}.values")
        if not isinstance(values, SequenceType):
            _fail(f"{path}.values", f"prefix_sum expects a sequence, got {values}")
        if values.element.kind not in NUMERIC_KINDS:
            _fail(f"{path}.values", f"prefix_sum expects numeric values, got {values.element}")
        return SequenceType(values.element, causal=values.causal)
    _fail(path, f"unknown expression node {type(expr).__name__}")
    raise AssertionError("unreachable")


@dataclass(frozen=True)
class ResourceLimits:
    """Static and runtime bounds for a single program.

    ``max_nodes`` and ``max_depth`` are checked here.  ``max_sequence_length``
    is a runtime bound for the future interpreter; it is recorded in the AST
    layer so programs and benchmarks share one explicit budget.
    """

    max_nodes: int = 256
    max_depth: int = 32
    max_sequence_length: int = 4096
    max_abs_int: int = 2**63 - 1

    def validate(self) -> None:
        for name in ("max_nodes", "max_depth", "max_sequence_length", "max_abs_int"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ResourceLimitError(f"{name} must be a positive integer, got {value!r}")


DEFAULT_LIMITS = ResourceLimits()


@dataclass(frozen=True)
class Program:
    """A named DSL program with an explicit execution mode."""

    name: str
    body: Expr
    mode: Mode = Mode.CAUSAL
    limits: ResourceLimits = DEFAULT_LIMITS

    def validate(self) -> SequenceType:
        """Type-check and bounds-check the program, returning its body type."""

        if not isinstance(self.name, str) or not self.name:
            raise DSLError("program name must be a non-empty string")
        if not isinstance(self.mode, Mode):
            raise DSLError(f"program mode must be a Mode, got {self.mode!r}")
        if not isinstance(self.limits, ResourceLimits):
            raise DSLError("program limits must be ResourceLimits")
        self.limits.validate()

        nodes = list(walk(self.body))
        if len(nodes) > self.limits.max_nodes:
            raise ResourceLimitError(
                f"program has {len(nodes)} nodes, limit is {self.limits.max_nodes}"
            )
        actual_depth = depth(self.body)
        if actual_depth > self.limits.max_depth:
            raise ResourceLimitError(
                f"program depth is {actual_depth}, limit is {self.limits.max_depth}"
            )
        for node in nodes:
            if isinstance(node, Literal) and isinstance(node.value, int) and not isinstance(
                node.value, bool
            ):
                if abs(node.value) > self.limits.max_abs_int:
                    raise ResourceLimitError(
                        f"integer literal {node.value} exceeds max_abs_int="
                        f"{self.limits.max_abs_int}"
                    )

        body_type = infer_type(self.body, path="body")
        if not isinstance(body_type, SequenceType):
            raise DSLTypeError(f"program body must be a sequence, got {body_type}")
        if self.mode is Mode.CAUSAL and not body_type.causal:
            raise DSLTypeError(
                "causal program has a non-causal body; use mode=Mode.FULL_SEQUENCE "
                "or remove future-dependent operations"
            )
        return body_type

    def extensions(self) -> tuple[str, ...]:
        """Return the sorted names of non-standard RASP primitives used."""

        return extensions_used(self.body)


def extensions_used(expr: Expr) -> tuple[str, ...]:
    """Return sorted extension primitive names used in ``expr``."""

    names = {
        EXTENSION_PRIMITIVES[type(node)]
        for node in walk(expr)
        if type(node) in EXTENSION_PRIMITIVES
    }
    return tuple(sorted(names))


# Nodes that go beyond standard RASP.  Keep this explicit so the parser,
# benchmark and reports can distinguish standard RASP from RASP-R1 extensions.
EXTENSION_PRIMITIVES: dict[type[Expr], str] = {
    PrefixSum: "prefix_sum",
}


__all__ = [
    "Aggregate",
    "BinaryFunction",
    "DEFAULT_LIMITS",
    "DSL_VERSION",
    "DSLError",
    "DSLTypeError",
    "Expr",
    "EXTENSION_PRIMITIVES",
    "Indices",
    "Literal",
    "Map",
    "Mode",
    "Predicate",
    "PrefixSum",
    "Program",
    "ResourceLimitError",
    "ResourceLimits",
    "Select",
    "SelectorAnd",
    "SelectorNot",
    "SelectorOr",
    "SelectorWidth",
    "SequenceMap",
    "Tokens",
    "UnaryFunction",
    "children",
    "depth",
    "extensions_used",
    "infer_type",
    "walk",
]