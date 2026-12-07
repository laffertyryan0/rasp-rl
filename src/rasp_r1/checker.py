"""Static validation and type inference for the bounded RASP DSL.

``check_program`` is the single entry point a future parser/interpreter should
use before execution.  It validates the mode, metadata, AST resource bounds,
and static types, and returns the result sequence type.
"""

from dataclasses import fields, is_dataclass
from typing import Iterator, Tuple

from .dsl import (
    BOOL,
    INT,
    RAT,
    SELECTOR,
    Aggregate,
    BinaryOp,
    Const,
    DslType,
    Expr,
    Indices,
    Map,
    Mode,
    Predicate,
    Program,
    ScalarType,
    Select,
    SelectorAnd,
    SelectorNot,
    SelectorOr,
    SelectorType,
    SelectorWidth,
    SeqType,
    SequenceMap,
    Tokens,
    TypeCheckError,
    UnaryOp,
    ValidationError,
    MAX_AST_DEPTH,
    MAX_AST_NODES,
    MAX_INT,
    MAX_NAME_LENGTH,
    MIN_INT,
)

_ARITHMETIC_OPS = {
    BinaryOp.ADD,
    BinaryOp.SUB,
    BinaryOp.MUL,
    BinaryOp.MIN,
    BinaryOp.MAX,
}
_ORDERING_OPS = {
    BinaryOp.LT,
    BinaryOp.LE,
    BinaryOp.GT,
    BinaryOp.GE,
}
_EQUALITY_OPS = {BinaryOp.EQ, BinaryOp.NE}
_LOGICAL_OPS = {BinaryOp.AND, BinaryOp.OR}


def format_type(value: DslType) -> str:
    """Human-readable type name used in diagnostics."""

    if isinstance(value, ScalarType):
        return value.value
    if isinstance(value, SeqType):
        return f"seq[{value.element.value}]"
    if isinstance(value, SelectorType):
        return "selector"
    return type(value).__name__


def _require_sequence(value: DslType, path: str) -> SeqType:
    if not isinstance(value, SeqType):
        raise TypeCheckError(
            f"{path}: expected a sequence, got {format_type(value)}"
        )
    return value


def _require_selector(value: DslType, path: str) -> SelectorType:
    if not isinstance(value, SelectorType):
        raise TypeCheckError(
            f"{path}: expected a selector, got {format_type(value)}"
        )
    return value


def _numeric_join(left: SeqType, right: SeqType, path: str, op: str) -> SeqType:
    if not left.element.is_numeric or not right.element.is_numeric:
        raise TypeCheckError(
            f"{path}: {op} requires numeric sequences, got "
            f"{format_type(left)} and {format_type(right)} "
            f"(operands: {path}.left, {path}.right)"
        )
    if RAT in (left.element, right.element):
        return SeqType(RAT)
    return SeqType(INT)


def _require_numeric_sequence(value: DslType, path: str, op: str) -> SeqType:
    seq = _require_sequence(value, path)
    if not seq.element.is_numeric:
        raise TypeCheckError(
            f"{path}: {op} requires a numeric sequence, got {format_type(seq)}"
        )
    return seq


def _child_expressions(node: Expr) -> Iterator[Expr]:
    if not is_dataclass(node):
        return
    for field in fields(node):
        value = getattr(node, field.name)
        if isinstance(value, Expr):
            yield value


def measure_ast(root: Expr) -> Tuple[int, int]:
    """Return ``(node_count, maximum_depth)`` for an expression tree.

    Traversal is iterative so malformed or hostile deep trees cannot consume
    the Python call stack before the depth limit is checked.  It also stops as
    soon as ``MAX_AST_NODES`` is exceeded, so a DAG that reuses immutable
    subtrees cannot cause exponential expansion work.

    Raises:
        ValidationError: the tree has more than ``MAX_AST_NODES`` nodes.
    """

    count = 0
    max_depth = 0
    stack = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        if not isinstance(node, Expr):
            raise ValidationError(
                f"AST child: expected an expression, got {type(node).__name__}"
            )
        count += 1
        if count > MAX_AST_NODES:
            raise ValidationError(
                f"AST node count exceeds limit {MAX_AST_NODES}"
            )
        max_depth = max(max_depth, depth)
        stack.extend((child, depth + 1) for child in _child_expressions(node))
    return count, max_depth


def type_of(expr: Expr, *, path: str = "expr") -> DslType:
    """Infer the type of ``expr`` or raise :class:`TypeCheckError`."""

    if isinstance(expr, Tokens):
        return SeqType(INT)

    if isinstance(expr, Indices):
        return SeqType(INT)

    if isinstance(expr, Const):
        value = expr.value
        if isinstance(value, bool):
            return SeqType(BOOL)
        if isinstance(value, int):
            if not MIN_INT <= value <= MAX_INT:
                raise TypeCheckError(
                    f"{path}: integer constant {value} is outside "
                    f"[{MIN_INT}, {MAX_INT}]"
                )
            return SeqType(INT)
        raise TypeCheckError(
            f"{path}: constant must be an int or bool, got {type(value).__name__}"
        )

    if isinstance(expr, Map):
        if not isinstance(expr.op, UnaryOp):
            raise TypeCheckError(f"{path}: invalid map operator {expr.op!r}")
        arg = _require_sequence(type_of(expr.arg, path=f"{path}.arg"), f"{path}.arg")
        if expr.op is UnaryOp.NEG:
            if not arg.element.is_numeric:
                raise TypeCheckError(
                    f"{path}: neg requires a numeric sequence, got {format_type(arg)}"
                )
            return arg
        if arg.element is not BOOL:
            raise TypeCheckError(
                f"{path}: not requires seq[bool], got {format_type(arg)}"
            )
        return arg

    if isinstance(expr, SequenceMap):
        if not isinstance(expr.op, BinaryOp):
            raise TypeCheckError(
                f"{path}: invalid sequence_map operator {expr.op!r}"
            )
        left = _require_sequence(
            type_of(expr.left, path=f"{path}.left"), f"{path}.left"
        )
        right = _require_sequence(
            type_of(expr.right, path=f"{path}.right"), f"{path}.right"
        )
        if expr.op in _ARITHMETIC_OPS:
            return _numeric_join(left, right, path, expr.op.value)
        if expr.op in _LOGICAL_OPS:
            if left.element is not BOOL or right.element is not BOOL:
                raise TypeCheckError(
                    f"{path}: {expr.op.value} requires seq[bool] operands, got "
                    f"{format_type(left)} and {format_type(right)}"
                )
            return SeqType(BOOL)
        if expr.op in _EQUALITY_OPS:
            if left.element is BOOL and right.element is BOOL:
                return SeqType(BOOL)
            _numeric_join(left, right, path, expr.op.value)
            return SeqType(BOOL)
        if expr.op in _ORDERING_OPS:
            if not left.element.is_numeric or not right.element.is_numeric:
                raise TypeCheckError(
                    f"{path}: {expr.op.value} requires numeric sequences, got "
                    f"{format_type(left)} and {format_type(right)}"
                )
            return SeqType(BOOL)
        raise TypeCheckError(f"{path}: unsupported operator {expr.op!r}")

    if isinstance(expr, Select):
        if not isinstance(expr.predicate, Predicate):
            raise TypeCheckError(
                f"{path}: invalid select predicate {expr.predicate!r}"
            )
        key = _require_sequence(
            type_of(expr.key, path=f"{path}.key"), f"{path}.key"
        )
        query = _require_sequence(
            type_of(expr.query, path=f"{path}.query"), f"{path}.query"
        )
        if expr.predicate in (Predicate.EQ, Predicate.NE):
            compatible = (
                key.element is BOOL and query.element is BOOL
            ) or (key.element.is_numeric and query.element.is_numeric)
        else:
            compatible = key.element.is_numeric and query.element.is_numeric
        if not compatible:
            raise TypeCheckError(
                f"{path}: predicate {expr.predicate.value} is not defined for "
                f"key {format_type(key)} and query {format_type(query)}"
            )
        return SELECTOR

    if isinstance(expr, (SelectorAnd, SelectorOr)):
        _require_selector(
            type_of(expr.left, path=f"{path}.left"), f"{path}.left"
        )
        _require_selector(
            type_of(expr.right, path=f"{path}.right"), f"{path}.right"
        )
        return SELECTOR

    if isinstance(expr, SelectorNot):
        _require_selector(type_of(expr.arg, path=f"{path}.arg"), f"{path}.arg")
        return SELECTOR

    if isinstance(expr, Aggregate):
        _require_selector(
            type_of(expr.selector, path=f"{path}.selector"),
            f"{path}.selector",
        )
        _require_numeric_sequence(
            type_of(expr.value, path=f"{path}.value"), f"{path}.value", "aggregate"
        )
        return SeqType(RAT)

    if isinstance(expr, SelectorWidth):
        _require_selector(
            type_of(expr.selector, path=f"{path}.selector"),
            f"{path}.selector",
        )
        return SeqType(INT)

    raise TypeCheckError(
        f"{path}: unsupported expression node {type(expr).__name__}"
    )


def check_program(program: Program) -> SeqType:
    """Validate ``program`` and return its result sequence type.

    Raises:
        ValidationError: malformed program, invalid mode/name, or AST bounds.
        TypeCheckError: the body is not a well-typed sequence expression.
    """

    if not isinstance(program, Program):
        raise ValidationError(
            f"program: expected Program, got {type(program).__name__}"
        )
    if not isinstance(program.mode, Mode):
        raise ValidationError(f"program.mode: expected Mode, got {program.mode!r}")
    if program.name is not None:
        if not isinstance(program.name, str) or not program.name:
            raise ValidationError("program.name: expected a non-empty string")
        if len(program.name) > MAX_NAME_LENGTH:
            raise ValidationError(
                f"program.name: longer than {MAX_NAME_LENGTH} characters"
            )
    if not isinstance(program.body, Expr):
        raise ValidationError("program.body: expected an expression")

    _, depth = measure_ast(program.body)
    if depth > MAX_AST_DEPTH:
        raise ValidationError(
            f"program.body: AST depth {depth} exceeds limit {MAX_AST_DEPTH}"
        )

    result = type_of(program.body, path="program.body")
    if not isinstance(result, SeqType):
        raise TypeCheckError(
            "program.body: program result must be a sequence, got "
            f"{format_type(result)}"
        )
    return result