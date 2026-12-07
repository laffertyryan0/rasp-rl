"""Bounded deterministic interpreter and verifier for RASP-R1 programs.

The interpreter consumes validated ASTs from :mod:`rasp_r1.ast`; it never
parses or evaluates Python.  Execution is deterministic, allocation-bounded
and independent of the parser: callers may build ASTs directly or use
``parse_program``/``execute_source``.

Runtime bounds complement the static ``ResourceLimits``:

* ``Program.limits.max_sequence_length`` bounds the input length.
* ``RuntimeLimits.max_steps`` bounds primitive/element operations.
* ``RuntimeLimits.max_workspace_cells`` bounds cumulative materialized
  sequence/selector storage.  A selector over ``n`` positions charges
  ``n * n`` cells, so dense selectors cannot exhaust memory at the default
  sequence-length limit.
* ``Program.limits.max_abs_int`` bounds every integer literal and integer
  arithmetic result.  Non-finite float results are rejected.

Selector matrices are represented as tuples of Python integer bit rows:
bit ``j`` of row ``i`` is ``selector[i, j]``.  This keeps boolean semantics
exact while making intersection, union, complement and width inexpensive.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from .ast import (
    Aggregate,
    BinaryFunction,
    DSLError,
    Expr,
    Indices,
    Literal,
    Map,
    Mode,
    Predicate,
    PrefixSum,
    Program,
    ResourceLimitError,
    Select,
    SelectorAnd,
    SelectorNot,
    SelectorOr,
    SelectorWidth,
    SequenceMap,
    Tokens,
    UnaryFunction,
)
from .types import ScalarKind, SequenceType

Scalar = bool | int | float | str
SelectorRows = tuple[int, ...]
Value = Scalar | tuple[Scalar, ...] | SelectorRows


class ExecutionError(DSLError):
    """Base class for runtime execution failures."""


class InputError(ExecutionError):
    """The input token sequence is malformed or exceeds its bound."""


class NumericError(ExecutionError):
    """Integer overflow or a non-finite floating-point result."""


class RuntimeLimitError(ResourceLimitError, ExecutionError):
    """A runtime step or workspace bound was exceeded."""


@dataclass(frozen=True)
class RuntimeLimits:
    """Per-execution bounds independent of the static AST limits."""

    max_steps: int = 1_000_000
    max_workspace_cells: int = 4_000_000

    def validate(self) -> None:
        for name in ("max_steps", "max_workspace_cells"):
            value = getattr(self, name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ResourceLimitError(
                    f"{name} must be a positive integer, got {value!r}"
                )


DEFAULT_RUNTIME_LIMITS = RuntimeLimits()


@dataclass(frozen=True)
class ExecutionResult:
    """The output sequence plus deterministic resource accounting."""

    program: str
    mode: Mode
    values: tuple[Scalar, ...]
    steps: int
    workspace_cells: int
    extensions: tuple[str, ...]


@dataclass(frozen=True)
class PrefixInvarianceReport:
    """Result of comparing a full execution against prefix executions."""

    ok: bool
    checked_prefixes: tuple[int, ...]
    mismatch_prefix: int | None = None
    expected: tuple[Scalar, ...] | None = None
    actual: tuple[Scalar, ...] | None = None


@dataclass
class _Context:
    length: int
    max_abs_int: int
    limits: RuntimeLimits
    steps: int = 0
    workspace_cells: int = 0

    def tick(self, amount: int = 1) -> None:
        self.steps += amount
        if self.steps > self.limits.max_steps:
            raise RuntimeLimitError(
                f"execution exceeded max_steps={self.limits.max_steps}"
            )

    def workspace(self, cells: int) -> None:
        self.workspace_cells += cells
        if self.workspace_cells > self.limits.max_workspace_cells:
            raise RuntimeLimitError(
                "execution exceeded "
                f"max_workspace_cells={self.limits.max_workspace_cells}"
            )


def _is_bool(value: object) -> bool:
    return isinstance(value, bool)


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return _is_int(value) or isinstance(value, float)


def _is_sequence(value: Value) -> bool:
    return isinstance(value, tuple)


def _validate_inputs(inputs: Sequence[str], max_length: int) -> tuple[str, ...]:
    if isinstance(inputs, (str, bytes)) or not isinstance(inputs, Sequence):
        raise InputError("inputs must be a sequence of token strings")
    if len(inputs) > max_length:
        raise InputError(
            f"input length {len(inputs)} exceeds max_sequence_length={max_length}"
        )
    tokens = tuple(inputs)
    for index, token in enumerate(tokens):
        if not isinstance(token, str):
            raise InputError(
                f"token at position {index} must be a string, "
                f"got {type(token).__name__}"
            )
    return tokens


def _check_int(value: int, context: _Context) -> int:
    if abs(value) > context.max_abs_int:
        raise NumericError(
            f"integer result {value} exceeds max_abs_int={context.max_abs_int}"
        )
    return value


def _check_float(value: float) -> float:
    if not math.isfinite(value):
        raise NumericError("non-finite floating-point result")
    return value


def _unary(function: UnaryFunction, value: Scalar, context: _Context) -> Scalar:
    if function is UnaryFunction.NEG:
        if not _is_number(value):
            raise ExecutionError(f"neg expects a number, got {value!r}")
        if _is_int(value):
            return _check_int(-value, context)
        return _check_float(-value)
    if function is UnaryFunction.NOT:
        if not _is_bool(value):
            raise ExecutionError(f"not expects bool, got {value!r}")
        return not value
    if function is UnaryFunction.INDICATOR:
        if not _is_bool(value):
            raise ExecutionError(f"indicator expects bool, got {value!r}")
        return 1 if value else 0
    raise ExecutionError(f"unknown unary function {function!r}")


def _equal(left: Scalar, right: Scalar) -> bool:
    if _is_number(left) and _is_number(right):
        return bool(left == right)
    if _is_bool(left) and _is_bool(right):
        return left == right
    if isinstance(left, str) and isinstance(right, str):
        return left == right
    raise ExecutionError(f"values are not comparable: {left!r}, {right!r}")


def _binary(
    function: BinaryFunction,
    left: Scalar,
    right: Scalar,
    context: _Context,
) -> Scalar:
    if function in (BinaryFunction.ADD, BinaryFunction.SUB, BinaryFunction.MUL):
        if not (_is_number(left) and _is_number(right)):
            raise ExecutionError(
                f"{function.value} expects numeric operands, got {left!r}, {right!r}"
            )
        if function is BinaryFunction.ADD:
            result = left + right
        elif function is BinaryFunction.SUB:
            result = left - right
        else:
            result = left * right
        if _is_int(left) and _is_int(right):
            return _check_int(result, context)
        return _check_float(float(result))
    if function in (BinaryFunction.EQ, BinaryFunction.NE):
        equal = _equal(left, right)
        return equal if function is BinaryFunction.EQ else not equal
    if function in (
        BinaryFunction.LT,
        BinaryFunction.LE,
        BinaryFunction.GT,
        BinaryFunction.GE,
    ):
        if not (_is_number(left) and _is_number(right)):
            raise ExecutionError(
                f"{function.value} expects numeric operands, got {left!r}, {right!r}"
            )
        if function is BinaryFunction.LT:
            return bool(left < right)
        if function is BinaryFunction.LE:
            return bool(left <= right)
        if function is BinaryFunction.GT:
            return bool(left > right)
        return bool(left >= right)
    if function in (BinaryFunction.AND, BinaryFunction.OR):
        if not (_is_bool(left) and _is_bool(right)):
            raise ExecutionError(
                f"{function.value} expects bool operands, got {left!r}, {right!r}"
            )
        return (left and right) if function is BinaryFunction.AND else (left or right)
    raise ExecutionError(f"unknown binary function {function!r}")


def _predicate(predicate: Predicate, key: Scalar, query: Scalar) -> bool:
    if predicate in (Predicate.EQ, Predicate.NE):
        equal = _equal(key, query)
        return equal if predicate is Predicate.EQ else not equal
    if not (_is_number(key) and _is_number(query)):
        raise ExecutionError(
            f"{predicate.value} expects numeric operands, got {key!r}, {query!r}"
        )
    if predicate is Predicate.LT:
        return bool(key < query)
    if predicate is Predicate.LE:
        return bool(key <= query)
    if predicate is Predicate.GT:
        return bool(key > query)
    if predicate is Predicate.GE:
        return bool(key >= query)
    raise ExecutionError(f"unknown predicate {predicate!r}")


def _eval(expr: Expr, tokens: tuple[str, ...], context: _Context) -> Value:
    context.tick()
    n = context.length

    if isinstance(expr, Literal):
        return expr.value
    if isinstance(expr, Tokens):
        context.workspace(n)
        return tokens
    if isinstance(expr, Indices):
        context.workspace(n)
        return tuple(range(n))

    if isinstance(expr, Map):
        operand = _eval(expr.operand, tokens, context)
        if _is_sequence(operand):
            context.tick(n)
            context.workspace(n)
            return tuple(_unary(expr.function, value, context) for value in operand)
        return _unary(expr.function, operand, context)

    if isinstance(expr, SequenceMap):
        left = _eval(expr.left, tokens, context)
        right = _eval(expr.right, tokens, context)
        left_seq = _is_sequence(left)
        right_seq = _is_sequence(right)
        if left_seq and right_seq:
            context.tick(n)
            context.workspace(n)
            return tuple(
                _binary(expr.function, l, r, context) for l, r in zip(left, right)
            )
        if left_seq or right_seq:
            sequence = left if left_seq else right
            scalar = right if left_seq else left
            context.tick(n)
            context.workspace(n)
            if left_seq:
                return tuple(
                    _binary(expr.function, value, scalar, context)
                    for value in sequence
                )
            return tuple(
                _binary(expr.function, scalar, value, context) for value in sequence
            )
        return _binary(expr.function, left, right, context)

    if isinstance(expr, Select):
        keys = _eval(expr.keys, tokens, context)
        queries = _eval(expr.queries, tokens, context)
        if not (_is_sequence(keys) and _is_sequence(queries)):
            raise ExecutionError("select keys and queries must be sequences")
        context.workspace(n * n)
        context.tick(n * n)
        rows: list[int] = []
        for i in range(n):
            query = queries[i]
            visible = i + 1 if expr.causal else n
            row = 0
            for j in range(visible):
                if _predicate(expr.predicate, keys[j], query):
                    row |= 1 << j
            rows.append(row)
        return tuple(rows)

    if isinstance(expr, Aggregate):
        selector = _eval(expr.selector, tokens, context)
        values = _eval(expr.values, tokens, context)
        if not isinstance(selector, tuple) or not all(
            _is_int(row) for row in selector
        ):
            raise ExecutionError("aggregate selector must be a selector")
        if not _is_sequence(values):
            raise ExecutionError("aggregate values must be a sequence")
        context.tick(n)
        context.workspace(n)
        selected_entries = sum(row.bit_count() for row in selector)
        context.tick(selected_entries)
        output: list[float] = []
        for row in selector:
            total = 0.0
            count = 0
            while row:
                lowest = row & -row
                j = lowest.bit_length() - 1
                total = _check_float(total + float(values[j]))
                count += 1
                row ^= lowest
            output.append(total / count if count else 0.0)
        return tuple(output)

    if isinstance(expr, SelectorWidth):
        selector = _eval(expr.selector, tokens, context)
        if not isinstance(selector, tuple) or not all(
            _is_int(row) for row in selector
        ):
            raise ExecutionError("selector_width expects a selector")
        context.tick(n)
        context.workspace(n)
        return tuple(row.bit_count() for row in selector)

    if isinstance(expr, SelectorAnd) or isinstance(expr, SelectorOr):
        left = _eval(expr.left, tokens, context)
        right = _eval(expr.right, tokens, context)
        if not (
            isinstance(left, tuple)
            and isinstance(right, tuple)
            and all(_is_int(row) for row in left)
            and all(_is_int(row) for row in right)
        ):
            raise ExecutionError("selector logic expects selectors")
        context.workspace(n * n)
        context.tick(n)
        if isinstance(expr, SelectorAnd):
            return tuple(l & r for l, r in zip(left, right))
        return tuple(l | r for l, r in zip(left, right))

    if isinstance(expr, SelectorNot):
        selector = _eval(expr.selector, tokens, context)
        if not isinstance(selector, tuple) or not all(
            _is_int(row) for row in selector
        ):
            raise ExecutionError("selector_not expects a selector")
        context.workspace(n * n)
        context.tick(n)
        full_row = (1 << n) - 1
        return tuple(full_row ^ row for row in selector)

    if isinstance(expr, PrefixSum):
        values = _eval(expr.values, tokens, context)
        if not _is_sequence(values):
            raise ExecutionError("prefix_sum expects a sequence")
        context.tick(n)
        context.workspace(n)
        output: list[Scalar] = []
        if values and isinstance(values[0], float):
            running_float = 0.0
            for value in values:
                running_float = _check_float(running_float + float(value))
                output.append(running_float)
        else:
            running_int = 0
            for value in values:
                if not _is_int(value):
                    raise ExecutionError(
                        f"prefix_sum expects numeric values, got {value!r}"
                    )
                running_int = _check_int(running_int + value, context)
                output.append(running_int)
        return tuple(output)

    raise ExecutionError(f"unknown expression node {type(expr).__name__}")


def _check_output(values: tuple[Scalar, ...], body_type: SequenceType) -> None:
    expected = body_type.element.kind
    for index, value in enumerate(values):
        if expected is ScalarKind.BOOL:
            valid = _is_bool(value)
        elif expected is ScalarKind.INT:
            valid = _is_int(value)
        elif expected is ScalarKind.FLOAT:
            valid = isinstance(value, float)
        elif expected is ScalarKind.TOKEN:
            valid = isinstance(value, str)
        else:  # pragma: no cover - ScalarKind is exhaustive
            valid = False
        if not valid:
            raise ExecutionError(
                f"output position {index} has {type(value).__name__}, "
                f"expected {body_type.element}"
            )


def _prepare(
    program: Program,
    inputs: Sequence[str],
    runtime_limits: RuntimeLimits | None,
) -> tuple[tuple[str, ...], RuntimeLimits, SequenceType]:
    if not isinstance(program, Program):
        raise ExecutionError(f"program must be a Program, got {type(program).__name__}")
    body_type = program.validate()
    if runtime_limits is None:
        runtime_limits = DEFAULT_RUNTIME_LIMITS
    if not isinstance(runtime_limits, RuntimeLimits):
        raise ExecutionError("runtime_limits must be RuntimeLimits")
    runtime_limits.validate()
    tokens = _validate_inputs(inputs, program.limits.max_sequence_length)
    return tokens, runtime_limits, body_type


def execute(
    program: Program,
    inputs: Sequence[str],
    *,
    runtime_limits: RuntimeLimits | None = None,
) -> ExecutionResult:
    """Validate and execute ``program`` on ``inputs`` deterministically."""

    tokens, limits, body_type = _prepare(program, inputs, runtime_limits)
    context = _Context(
        length=len(tokens),
        max_abs_int=program.limits.max_abs_int,
        limits=limits,
    )
    value = _eval(program.body, tokens, context)
    if not _is_sequence(value):
        raise ExecutionError("program body did not evaluate to a sequence")
    _check_output(value, body_type)
    return ExecutionResult(
        program=program.name,
        mode=program.mode,
        values=value,
        steps=context.steps,
        workspace_cells=context.workspace_cells,
        extensions=program.extensions(),
    )


def execute_source(
    source: str,
    inputs: Sequence[str],
    *,
    runtime_limits: RuntimeLimits | None = None,
) -> ExecutionResult:
    """Parse, validate and execute one ``(program ...)`` source string."""

    from .parser import parse_program

    return execute(parse_program(source), inputs, runtime_limits=runtime_limits)


def verify_causal_prefix(
    program: Program,
    inputs: Sequence[str],
    *,
    prefix_lengths: Sequence[int] | None = None,
    runtime_limits: RuntimeLimits | None = None,
    max_prefix_checks: int = 64,
) -> PrefixInvarianceReport:
    """Check that causal outputs on prefixes equal prefixes of the full output.

    The full input is executed once.  Each selected prefix is then executed
    independently and compared exactly.  By default every prefix is checked
    for inputs up to 64 tokens; longer inputs use a bounded evenly spaced
    sample that always includes the empty and full prefixes, plus the
    singleton when at least three checks are requested.
    """

    if (
        not isinstance(max_prefix_checks, int)
        or isinstance(max_prefix_checks, bool)
        or max_prefix_checks <= 0
    ):
        raise ValueError("max_prefix_checks must be a positive integer")
    tokens, limits, _ = _prepare(program, inputs, runtime_limits)
    full = execute(program, tokens, runtime_limits=limits)
    n = len(tokens)

    if prefix_lengths is None:
        if n + 1 <= max_prefix_checks:
            lengths = tuple(range(n + 1))
        elif max_prefix_checks == 1:
            lengths = (n,)
        elif max_prefix_checks == 2:
            lengths = (0, n)
        else:
            # Reserve slots for empty, singleton and full prefixes, then
            # spread the remaining checks over the interior.
            sampled = {0, 1, n}
            interior = max_prefix_checks - 3
            for index in range(1, interior + 1):
                sampled.add(1 + (index * (n - 1)) // (interior + 1))
            lengths = tuple(sorted(sampled))
    else:
        if isinstance(prefix_lengths, int) and not isinstance(prefix_lengths, bool):
            lengths = (prefix_lengths,)
        else:
            try:
                lengths = tuple(prefix_lengths)
            except TypeError as exc:
                raise InputError("prefix_lengths must be an integer sequence") from exc
        for length in lengths:
            if (
                not isinstance(length, int)
                or isinstance(length, bool)
                or not 0 <= length <= n
            ):
                raise InputError(
                    f"prefix length must be an integer in [0, {n}], got {length!r}"
                )

    for length in lengths:
        prefix = execute(program, tokens[:length], runtime_limits=limits)
        expected = full.values[:length]
        if prefix.values != expected:
            return PrefixInvarianceReport(
                ok=False,
                checked_prefixes=lengths,
                mismatch_prefix=length,
                expected=expected,
                actual=prefix.values,
            )
    return PrefixInvarianceReport(ok=True, checked_prefixes=lengths)


__all__ = [
    "DEFAULT_RUNTIME_LIMITS",
    "ExecutionError",
    "ExecutionResult",
    "InputError",
    "NumericError",
    "PrefixInvarianceReport",
    "RuntimeLimitError",
    "RuntimeLimits",
    "execute",
    "execute_source",
    "verify_causal_prefix",
]