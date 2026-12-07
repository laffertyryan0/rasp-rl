"""Static type checker for the RASP-R1 DSL.

The checker is intentionally small and total: every well-formed AST either
receives a unique type or raises :class:`TypeCheckError`.  It also enforces
the causal-mode restriction on selectors.  No evaluation happens here.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from . import ast as A
from .errors import TypeCheckError
from .spec import BinaryFunc, CompareOp, Mode, Reduction, UnaryFunc
from .types import (
    BOOL,
    INT,
    TOKEN,
    ScalarType,
    SelectorType,
    SeqType,
    ValueType,
    is_scalar,
    is_selector,
    is_sequence,
)


@dataclass(frozen=True)
class CheckedProgram:
    """A program that passed type checking."""

    program: A.Program
    bindings: Mapping[str, ValueType]
    return_type: ValueType


_BINARY_RULES: dict[BinaryFunc, tuple[str, ScalarType | None, ScalarType]] = {
    BinaryFunc.ADD: ("int", INT, INT),
    BinaryFunc.SUB: ("int", INT, INT),
    BinaryFunc.MUL: ("int", INT, INT),
    BinaryFunc.MIN: ("int", INT, INT),
    BinaryFunc.MAX: ("int", INT, INT),
    BinaryFunc.EQ: ("equality", None, BOOL),
    BinaryFunc.NE: ("equality", None, BOOL),
    BinaryFunc.LT: ("ordering", INT, BOOL),
    BinaryFunc.LE: ("ordering", INT, BOOL),
    BinaryFunc.GT: ("ordering", INT, BOOL),
    BinaryFunc.GE: ("ordering", INT, BOOL),
    BinaryFunc.AND: ("bool", BOOL, BOOL),
    BinaryFunc.OR: ("bool", BOOL, BOOL),
    BinaryFunc.XOR: ("bool", BOOL, BOOL),
}

_ORDERING_OPS = {CompareOp.LT, CompareOp.LE, CompareOp.GT, CompareOp.GE}


def _unary_result(func: UnaryFunc, arg: ScalarType) -> ScalarType:
    if func is UnaryFunc.IDENTITY:
        return arg
    if func is UnaryFunc.NOT:
        if arg != BOOL:
            raise TypeCheckError(f"not expects bool, got {arg}")
        return BOOL
    if func in (UnaryFunc.NEG, UnaryFunc.ABS):
        if arg != INT:
            raise TypeCheckError(f"{func.value} expects int, got {arg}")
        return INT
    raise TypeCheckError(f"unknown unary function: {func!r}")


def _binary_result(func: BinaryFunc, left: ScalarType, right: ScalarType) -> ScalarType:
    rule = _BINARY_RULES[func]
    kind = rule[0]
    if kind == "int":
        if left != INT or right != INT:
            raise TypeCheckError(f"{func.value} expects (int, int), got ({left}, {right})")
        return INT
    if kind == "bool":
        if left != BOOL or right != BOOL:
            raise TypeCheckError(
                f"{func.value} expects (bool, bool), got ({left}, {right})"
            )
        return BOOL
    if kind == "ordering":
        if left != INT or right != INT:
            raise TypeCheckError(
                f"{func.value} expects (int, int), got ({left}, {right})"
            )
        return BOOL
    if kind == "equality":
        if left != right:
            raise TypeCheckError(
                f"{func.value} expects matching operand types, got ({left}, {right})"
            )
        return BOOL
    raise TypeCheckError(f"unknown binary function: {func!r}")


def _sequence_operand(value: ValueType, *, side: str) -> ScalarType:
    if is_sequence(value):
        return value.element  # type: ignore[union-attr]
    if is_scalar(value):
        return value  # type: ignore[return-value]
    raise TypeCheckError(f"sequence_map {side} operand must be scalar or sequence, got {value}")


def infer_type(
    expr: A.Expr,
    env: Mapping[str, ValueType],
    mode: Mode = Mode.CAUSAL,
) -> ValueType:
    """Infer the type of ``expr`` under ``env`` and ``mode``."""

    if isinstance(expr, A.TokenLit):
        return TOKEN
    if isinstance(expr, A.IntLit):
        return INT
    if isinstance(expr, A.BoolLit):
        return BOOL
    if isinstance(expr, A.Tokens):
        return SeqType(TOKEN)
    if isinstance(expr, A.Indices):
        return SeqType(INT)
    if isinstance(expr, A.Var):
        if expr.name not in env:
            raise TypeCheckError(f"unbound variable: {expr.name!r}")
        return env[expr.name]
    if isinstance(expr, A.Map):
        arg = infer_type(expr.arg, env, mode)
        if not is_sequence(arg):
            raise TypeCheckError(f"map expects a sequence, got {arg}")
        return SeqType(_unary_result(expr.func, arg.element))  # type: ignore[union-attr]
    if isinstance(expr, A.SequenceMap):
        left = infer_type(expr.left, env, mode)
        right = infer_type(expr.right, env, mode)
        if is_selector(left) or is_selector(right):
            raise TypeCheckError("sequence_map operands cannot be selectors")
        if not is_sequence(left) and not is_sequence(right):
            raise TypeCheckError("sequence_map requires at least one sequence operand")
        left_scalar = _sequence_operand(left, side="left")
        right_scalar = _sequence_operand(right, side="right")
        return SeqType(_binary_result(expr.func, left_scalar, right_scalar))
    if isinstance(expr, A.Select):
        query = infer_type(expr.query, env, mode)
        key = infer_type(expr.key, env, mode)
        if not is_sequence(query) or not is_sequence(key):
            raise TypeCheckError(f"select query and key must be sequences, got {query}, {key}")
        if query.element != key.element:  # type: ignore[union-attr]
            raise TypeCheckError(
                f"select query/key element types differ: {query.element} vs {key.element}"  # type: ignore[union-attr]
            )
        element = query.element  # type: ignore[union-attr]
        if expr.predicate in _ORDERING_OPS and element != INT:
            raise TypeCheckError(
                f"ordering predicate {expr.predicate.value} requires Seq<int>, got Seq<{element}>"
            )
        if mode is Mode.CAUSAL and not expr.causal:
            raise TypeCheckError(
                "non-causal select is not allowed in a causal program; "
                "use Mode.FULL_SEQUENCE for full-sequence tasks"
            )
        return SelectorType(causal=expr.causal)
    if isinstance(expr, A.Aggregate):
        selector = infer_type(expr.selector, env, mode)
        if not is_selector(selector):
            raise TypeCheckError(f"aggregate selector must be a selector, got {selector}")
        values = infer_type(expr.values, env, mode)
        if not is_sequence(values):
            raise TypeCheckError(f"aggregate values must be a sequence, got {values}")
        default = infer_type(expr.default, env, mode)
        element = values.element  # type: ignore[union-attr]
        if expr.reduction in (Reduction.SUM, Reduction.MEAN, Reduction.MAX, Reduction.MIN):
            if element != INT:
                raise TypeCheckError(
                    f"aggregate {expr.reduction.value} requires Seq<int>, got Seq<{element}>"
                )
        if default != element:
            raise TypeCheckError(
                f"aggregate default has type {default}, expected {element}"
            )
        return SeqType(element)
    if isinstance(expr, A.SelectorWidth):
        selector = infer_type(expr.selector, env, mode)
        if not is_selector(selector):
            raise TypeCheckError(f"selector_width expects a selector, got {selector}")
        return SeqType(INT)
    if isinstance(expr, A.SelectorNot):
        selector = infer_type(expr.operand, env, mode)
        if not is_selector(selector):
            raise TypeCheckError(f"selector_not expects a selector, got {selector}")
        return SelectorType(causal=selector.causal)  # type: ignore[union-attr]
    if isinstance(expr, (A.SelectorAnd, A.SelectorOr)):
        left = infer_type(expr.left, env, mode)
        right = infer_type(expr.right, env, mode)
        if not is_selector(left) or not is_selector(right):
            raise TypeCheckError(
                f"selector logic expects selectors, got {left} and {right}")
        if left.causal != right.causal:  # type: ignore[union-attr]
            raise TypeCheckError(
                "selector logic cannot mix causal and full-sequence selectors"
            )
        return SelectorType(causal=left.causal)  # type: ignore[union-attr]
    raise TypeCheckError(f"unknown expression node: {type(expr).__name__}")


def check_program(program: A.Program) -> CheckedProgram:
    """Type-check a complete program and return its binding/return types."""

    if not isinstance(program, A.Program):
        raise TypeCheckError(f"expected a Program, got {program!r}")
    env: dict[str, ValueType] = {}
    for stmt in program.lets():
        value_type = infer_type(stmt.value, env, program.mode)
        if value_type != stmt.annotation:
            raise TypeCheckError(
                f"let {stmt.name!r} annotated {stmt.annotation} but value has type "
                f"{value_type}"
            )
        env[stmt.name] = value_type
    return_type = infer_type(program.return_stmt.value, env, program.mode)
    return CheckedProgram(
        program=program,
        bindings=MappingProxyType(dict(env)),
        return_type=return_type,
    )