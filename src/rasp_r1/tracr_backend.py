"""Tracr backend capability analysis and conformance harness (milestone 3).

Tracr is an optional, capability-limited backend, not the system IR.  The
development container does not have Tracr, JAX or Haiku installed, and this
module deliberately performs no network installs and no import-time dependency
on them.  The time-boxed milestone-3 spike therefore delivers the bounded
interpreter side of the feasibility study:

* :func:`analyze_program` classifies every construct as ``supported``,
  ``lowerable`` or ``unsupported`` and records the lowering/restriction;
* :func:`differential_test` compares any compiled callable against the
  independent bounded interpreter on shared cases, with explicit numerical
  tolerances and mismatch reporting;
* :func:`compile_program` validates support and fails cleanly with
  :class:`BackendUnavailableError` until the optional dependency is installed
  and a compile adapter can be exercised.

No compiled artifact, compile-time measurement or artifact-size measurement is
claimed in this revision.  See ``docs/TRACR.md`` for the capability report and
the verification steps required before enabling compilation.
"""

from __future__ import annotations

import importlib.util
import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import Enum

from .ast import (
    Aggregate,
    BinaryFunction,
    DSLError,
    Expr,
    Indices,
    Literal,
    Map,
    PrefixSum,
    Program,
    Select,
    SelectorAnd,
    SelectorNot,
    SelectorOr,
    SelectorWidth,
    SequenceMap,
    Tokens,
    UnaryFunction,
    children,
    infer_type,
)
from .interpreter import Scalar, execute
from .types import ScalarKind, SequenceType

TRACR_BACKEND = "tracr"
TRACR_BACKEND_VERSION = "unverified-optional"

#: Proposed starting tolerance for float32 compiled output.  It is a test
#: parameter, not a measured Tracr result; exact comparisons use 0.0/0.0.
DEFAULT_RTOL = 1e-5
DEFAULT_ATOL = 1e-6

TRACR_RESTRICTIONS: tuple[str, ...] = (
    "Tracr compiles a fixed max_seq_len; compile one artifact per length and "
    "record compile cost and artifact size.",
    "Tracr prepends a BOS token; compiled outputs must be aligned to DSL input "
    "positions by removing BOS/padding before comparison.",
    "The token vocabulary must be known at compile time; unseen tokens are "
    "outside the compiled categorical vocabulary.",
    "Tracr executes in JAX float32; use explicit rtol/atol and do not assume "
    "exact integer equality beyond the float32 exact range (2^24).",
    "Verify empty-selection aggregate defaults, causal prefix invariance and "
    "determinism against the reference interpreter.",
    "Tracr is an optional backend, not the system IR; unsupported constructs "
    "must fail explicitly rather than change semantics.",
)


class BackendUnavailableError(DSLError):
    """The optional Tracr dependency is not installed or not usable."""


class UnsupportedConstructError(DSLError):
    """A program uses constructs outside the conservative Tracr subset."""

    def __init__(self, report: "CapabilityReport"):
        self.report = report
        unsupported = sorted(
            {item.construct for item in report.constructs
             if item.level is SupportLevel.UNSUPPORTED}
        )
        super().__init__(
            f"program {report.program!r} is outside the Tracr subset: "
            + ", ".join(unsupported)
        )


class SupportLevel(Enum):
    SUPPORTED = "supported"
    LOWERABLE = "lowerable"
    UNSUPPORTED = "unsupported"


@dataclass(frozen=True)
class ConstructReport:
    """Capability classification for one construct kind used by a program."""

    construct: str
    level: SupportLevel
    reason: str
    lowering: str = ""
    count: int = 1
    example_path: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "construct": self.construct,
            "level": self.level.value,
            "reason": self.reason,
            "lowering": self.lowering,
            "count": self.count,
            "example_path": self.example_path,
        }


@dataclass(frozen=True)
class CapabilityReport:
    """Machine-checkable Tracr capability report for one program."""

    program: str
    backend: str
    backend_version: str
    backend_available: bool
    compilable: bool
    constructs: tuple[ConstructReport, ...]
    restrictions: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "program": self.program,
            "backend": self.backend,
            "backend_version": self.backend_version,
            "backend_available": self.backend_available,
            "compilable": self.compilable,
            "constructs": [item.to_dict() for item in self.constructs],
            "restrictions": list(self.restrictions),
        }


@dataclass(frozen=True)
class ConformanceMismatch:
    case_index: int
    inputs: tuple[str, ...]
    expected: tuple[Scalar, ...]
    actual: tuple[Scalar, ...] | None
    detail: str


@dataclass(frozen=True)
class ConformanceReport:
    """Result of differential-testing a compiled callable."""

    program: str
    ok: bool
    cases_run: int
    compared_values: int
    max_abs_error: float
    rtol: float
    atol: float
    mismatches: tuple[ConformanceMismatch, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "program": self.program,
            "ok": self.ok,
            "cases_run": self.cases_run,
            "compared_values": self.compared_values,
            "max_abs_error": self.max_abs_error,
            "rtol": self.rtol,
            "atol": self.atol,
            "mismatches": [
                {
                    "case_index": item.case_index,
                    "inputs": list(item.inputs),
                    "expected": list(item.expected),
                    "actual": None if item.actual is None else list(item.actual),
                    "detail": item.detail,
                }
                for item in self.mismatches
            ],
        }


def _module_available(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def tracr_available() -> bool:
    """Return whether Tracr and its runtime dependencies are importable.

    This only checks module discovery; it does not import or initialize JAX.
    """

    return all(_module_available(name) for name in ("tracr", "jax", "haiku"))


def _is_sequence_type(expr_type: object) -> bool:
    return isinstance(expr_type, SequenceType)


def _is_numeric_literal(expr: Expr) -> bool:
    return (
        isinstance(expr, Literal)
        and isinstance(expr.value, (int, float))
        and not isinstance(expr.value, bool)
    )


def _classify(expr: Expr, path: str) -> ConstructReport:
    """Classify one AST node for the conservative Tracr subset."""

    if isinstance(expr, Literal):
        return ConstructReport(
            "literal",
            SupportLevel.SUPPORTED,
            "scalar constant; a consuming lowering materializes it as a "
            "constant sequence when required",
            example_path=path,
        )
    if isinstance(expr, Tokens):
        return ConstructReport(
            "tokens", SupportLevel.SUPPORTED,
            "direct Tracr token input", example_path=path,
        )
    if isinstance(expr, Indices):
        return ConstructReport(
            "indices", SupportLevel.SUPPORTED,
            "direct Tracr index input", example_path=path,
        )
    if isinstance(expr, Map):
        operand_type = infer_type(expr.operand)
        if not _is_sequence_type(operand_type):
            return ConstructReport(
                "map", SupportLevel.UNSUPPORTED,
                "scalar map subexpressions must be constant-folded before "
                "compilation; Tracr values are sequences",
                example_path=path,
            )
        if expr.function is UnaryFunction.NOT:
            return ConstructReport(
                "map", SupportLevel.SUPPORTED,
                "categorical Map over Boolean values", example_path=path,
            )
        if expr.function is UnaryFunction.INDICATOR:
            return ConstructReport(
                "map", SupportLevel.LOWERABLE,
                "encode bool categorically and map to numeric 0/1; verify the "
                "categorical-to-numerical encoding",
                lowering="Map({False: 0, True: 1}, operand)",
                example_path=path,
            )
        if expr.function is UnaryFunction.NEG:
            return ConstructReport(
                "map", SupportLevel.LOWERABLE,
                "numeric negation is linear",
                lowering="LinearSequenceMap(lambda x: -x, operand)",
                example_path=path,
            )
        return ConstructReport(
            "map", SupportLevel.UNSUPPORTED,
            f"unknown unary function {expr.function!r}", example_path=path,
        )
    if isinstance(expr, SequenceMap):
        left_type = infer_type(expr.left)
        right_type = infer_type(expr.right)
        left_sequence = _is_sequence_type(left_type)
        right_sequence = _is_sequence_type(right_type)
        function = expr.function
        if not left_sequence and not right_sequence:
            return ConstructReport(
                "sequence_map", SupportLevel.UNSUPPORTED,
                "scalar-only subexpressions must be constant-folded before "
                "compilation; Tracr values are sequences",
                example_path=path,
            )
        if function in (BinaryFunction.AND, BinaryFunction.OR):
            return ConstructReport(
                "sequence_map", SupportLevel.SUPPORTED,
                "categorical pair Map over Boolean values",
                example_path=path,
            )
        if function in (BinaryFunction.EQ, BinaryFunction.NE):
            left_kind = (
                left_type.element.kind if left_sequence else left_type.kind
            )
            right_kind = (
                right_type.element.kind if right_sequence else right_type.kind
            )
            if left_kind in (ScalarKind.BOOL, ScalarKind.TOKEN) and (
                right_kind == left_kind
            ):
                return ConstructReport(
                    "sequence_map", SupportLevel.SUPPORTED,
                    "categorical pair Map for equality/inequality",
                    example_path=path,
                )
            return ConstructReport(
                "sequence_map", SupportLevel.UNSUPPORTED,
                "general numeric equality is outside the conservative Tracr "
                "subset; express comparisons through select",
                example_path=path,
            )
        if function in (
            BinaryFunction.LT,
            BinaryFunction.LE,
            BinaryFunction.GT,
            BinaryFunction.GE,
        ):
            return ConstructReport(
                "sequence_map", SupportLevel.UNSUPPORTED,
                "numeric ordering as a sequence map is outside the "
                "conservative Tracr subset; express comparisons through select",
                example_path=path,
            )
        if function in (
            BinaryFunction.ADD,
            BinaryFunction.SUB,
            BinaryFunction.MUL,
        ):
            if left_sequence and right_sequence:
                return ConstructReport(
                    "sequence_map", SupportLevel.UNSUPPORTED,
                    "arithmetic between two sequences requires a verified "
                    "numerical SequenceMap; not in the conservative subset",
                    example_path=path,
                )
            scalar = expr.right if left_sequence else expr.left
            if not _is_numeric_literal(scalar):
                return ConstructReport(
                    "sequence_map", SupportLevel.UNSUPPORTED,
                    "the broadcast scalar must be a numeric literal for the "
                    "LinearSequenceMap lowering",
                    example_path=path,
                )
            value = scalar.value
            if function is BinaryFunction.ADD:
                lowering = f"LinearSequenceMap(lambda x: x + {value!r}, sequence)"
            elif function is BinaryFunction.MUL:
                lowering = f"LinearSequenceMap(lambda x: {value!r} * x, sequence)"
            elif left_sequence:
                lowering = f"LinearSequenceMap(lambda x: x - {value!r}, sequence)"
            else:
                lowering = f"LinearSequenceMap(lambda x: {value!r} - x, sequence)"
            return ConstructReport(
                "sequence_map", SupportLevel.LOWERABLE,
                "affine scalar broadcast is a linear sequence map",
                lowering=lowering,
                example_path=path,
            )
        return ConstructReport(
            "sequence_map", SupportLevel.UNSUPPORTED,
            f"unknown binary function {function!r}", example_path=path,
        )
    if isinstance(expr, Select):
        if expr.causal:
            return ConstructReport(
                "select", SupportLevel.LOWERABLE,
                "Tracr Select has no causal flag; intersect with the causal "
                "index mask",
                lowering=(
                    "SelectorAnd(Select(keys, queries, predicate), "
                    "Select(indices, indices, LE))"
                ),
                example_path=path,
            )
        return ConstructReport(
            "select", SupportLevel.SUPPORTED,
            "direct Tracr Select with a comparison predicate",
            example_path=path,
        )
    if isinstance(expr, Aggregate):
        return ConstructReport(
            "aggregate", SupportLevel.SUPPORTED,
            "direct Tracr Aggregate; verify empty-selection default and "
            "float32 tolerance",
            example_path=path,
        )
    if isinstance(expr, SelectorWidth):
        return ConstructReport(
            "selector_width", SupportLevel.SUPPORTED,
            "direct Tracr SelectorWidth", example_path=path,
        )
    if isinstance(expr, SelectorAnd):
        return ConstructReport(
            "selector_and", SupportLevel.SUPPORTED,
            "direct Tracr SelectorAnd", example_path=path,
        )
    if isinstance(expr, SelectorOr):
        return ConstructReport(
            "selector_or", SupportLevel.SUPPORTED,
            "direct Tracr SelectorOr", example_path=path,
        )
    if isinstance(expr, SelectorNot):
        return ConstructReport(
            "selector_not", SupportLevel.SUPPORTED,
            "direct Tracr SelectorNot (full-matrix complement); causal use "
            "still requires an explicit causal mask",
            example_path=path,
        )
    if isinstance(expr, PrefixSum):
        return ConstructReport(
            "prefix_sum", SupportLevel.UNSUPPORTED,
            "RASP-R1 extension with no Tracr primitive; do not emulate it by "
            "unrolling in this spike",
            example_path=path,
        )
    return ConstructReport(
        type(expr).__name__, SupportLevel.UNSUPPORTED,
        "unknown expression node", example_path=path,
    )


def analyze_program(
    program: Program,
    *,
    backend_available: bool | None = None,
) -> CapabilityReport:
    """Classify ``program`` against the conservative Tracr subset.

    The program is validated first, so an invalid AST raises the usual
    :class:`DSLError` rather than producing a misleading capability report.
    """

    if not isinstance(program, Program):
        raise TypeError(f"program must be a Program, got {type(program).__name__}")
    program.validate()
    if backend_available is None:
        backend_available = tracr_available()

    grouped: dict[tuple[str, SupportLevel, str, str], ConstructReport] = {}
    for path, node in _walk_with_paths(program.body):
        item = _classify(node, path)
        key = (item.construct, item.level, item.reason, item.lowering)
        if key in grouped:
            previous = grouped[key]
            grouped[key] = ConstructReport(
                previous.construct,
                previous.level,
                previous.reason,
                previous.lowering,
                count=previous.count + 1,
                example_path=previous.example_path,
            )
        else:
            grouped[key] = item

    constructs = tuple(grouped.values())
    compilable = all(
        item.level is not SupportLevel.UNSUPPORTED for item in constructs
    )
    return CapabilityReport(
        program=program.name,
        backend=TRACR_BACKEND,
        backend_version=TRACR_BACKEND_VERSION,
        backend_available=backend_available,
        compilable=compilable,
        constructs=constructs,
        restrictions=TRACR_RESTRICTIONS,
    )


def _walk_with_paths(expr: Expr, path: str = "body") -> list[tuple[str, Expr]]:
    """Return ``(path, node)`` pairs in pre-order for capability reporting."""

    result = [(path, expr)]
    for index, child in enumerate(children(expr)):
        result.extend(_walk_with_paths(child, f"{path}.{index}"))
    return result


def compile_program(
    program: Program,
    *,
    max_seq_len: int | None = None,
) -> object:
    """Compile a supported program with Tracr, if the optional backend exists.

    Milestone 3 is a time-boxed spike.  The development container has no
    Tracr/JAX/Haiku, so this entry point validates support and then raises
    :class:`BackendUnavailableError`.  If Tracr is importable but no verified
    adapter exists, it raises :class:`NotImplementedError` rather than guessing
    at a Tracr API.  Unsupported programs always raise
    :class:`UnsupportedConstructError` first.
    """

    report = analyze_program(program)
    if not report.compilable:
        raise UnsupportedConstructError(report)
    if max_seq_len is None:
        max_seq_len = min(program.limits.max_sequence_length, 32)
    if (
        not isinstance(max_seq_len, int)
        or isinstance(max_seq_len, bool)
        or max_seq_len <= 0
    ):
        raise ValueError("max_seq_len must be a positive integer")
    if max_seq_len > program.limits.max_sequence_length:
        raise ValueError(
            f"max_seq_len={max_seq_len} exceeds the program limit "
            f"max_sequence_length={program.limits.max_sequence_length}"
        )
    if not tracr_available():
        raise BackendUnavailableError(
            "Tracr/JAX/Haiku are not installed in this environment; milestone "
            "3 stops at the capability report. Install and pin the optional "
            "backend in a separate environment to exercise compilation."
        )
    raise NotImplementedError(
        "Tracr is importable, but the milestone-3 compile adapter is not "
        "implemented in this revision; see docs/TRACR.md for the required "
        "verification steps."
    )


def conformance_cases(
    lengths: Sequence[int] = (0, 1, 2, 3, 5, 8, 13),
    *,
    alphabet: Sequence[str] = ("a", "b", "c"),
    seed: int = 0,
) -> tuple[tuple[str, ...], ...]:
    """Build deterministic shared cases: empty, boundary, duplicate, random."""

    if isinstance(alphabet, (str, bytes)) or not alphabet:
        raise ValueError("alphabet must be a non-empty sequence of token strings")
    tokens = tuple(alphabet)
    if any(not isinstance(token, str) for token in tokens):
        raise ValueError("alphabet must contain only token strings")
    cases: list[tuple[str, ...]] = []
    for length in lengths:
        if (
            not isinstance(length, int)
            or isinstance(length, bool)
            or length < 0
        ):
            raise ValueError("lengths must be non-negative integers")
        rng = random.Random(seed + length)
        cases.append(tuple(tokens[index % len(tokens)] for index in range(length)))
        cases.append(tuple(rng.choice(tokens) for _ in range(length)))
        cases.append(tuple(tokens[0] for _ in range(length)))
    # Preserve order while removing duplicates.
    return tuple(dict.fromkeys(cases))


def _compare_values(
    expected: tuple[Scalar, ...],
    actual: tuple[Scalar, ...],
    *,
    rtol: float,
    atol: float,
) -> tuple[bool, float, str]:
    if len(expected) != len(actual):
        return (
            False,
            0.0,
            f"output length {len(actual)} does not match expected {len(expected)}",
        )
    max_abs_error = 0.0
    for index, (want, got) in enumerate(zip(expected, actual)):
        if isinstance(want, bool) or isinstance(got, bool):
            if type(want) is not type(got) or want != got:
                return False, max_abs_error, (
                    f"position {index}: expected {want!r}, got {got!r}"
                )
            continue
        if isinstance(want, (int, float)) and isinstance(got, (int, float)):
            error = abs(float(want) - float(got))
            max_abs_error = max(max_abs_error, error)
            if not math.isclose(
                float(want), float(got), rel_tol=rtol, abs_tol=atol
            ):
                return False, max_abs_error, (
                    f"position {index}: expected {want!r}, got {got!r} "
                    f"(abs error {error:g})"
                )
            continue
        if type(want) is not type(got) or want != got:
            return False, max_abs_error, (
                f"position {index}: expected {want!r}, got {got!r}"
            )
    return True, max_abs_error, ""


def differential_test(
    program: Program,
    compiled: Callable[[Sequence[str]], Sequence[Scalar]],
    cases: Sequence[Sequence[str]],
    *,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
    max_mismatches: int = 5,
) -> ConformanceReport:
    """Compare a compiled callable against the bounded reference interpreter.

    ``compiled`` receives the DSL input tokens (without BOS/padding) and must
    return one scalar per input position.  Boolean/token outputs are compared
    exactly; numeric outputs use ``rtol``/``atol``.  Compiled exceptions and
    length mismatches are recorded as mismatches rather than raised.
    """

    if not isinstance(program, Program):
        raise TypeError(f"program must be a Program, got {type(program).__name__}")
    if not callable(compiled):
        raise TypeError("compiled must be callable")
    if rtol < 0 or atol < 0:
        raise ValueError("rtol and atol must be non-negative")
    if (
        not isinstance(max_mismatches, int)
        or isinstance(max_mismatches, bool)
        or max_mismatches <= 0
    ):
        raise ValueError("max_mismatches must be a positive integer")
    program.validate()

    mismatches: list[ConformanceMismatch] = []
    cases_run = 0
    compared_values = 0
    max_abs_error = 0.0
    for case_index, raw_inputs in enumerate(cases):
        inputs = tuple(raw_inputs)
        expected = execute(program, inputs).values
        cases_run += 1
        try:
            raw_actual = compiled(inputs)
            if isinstance(raw_actual, (str, bytes)):
                raise TypeError("compiled result must be a scalar sequence")
            actual = tuple(raw_actual)
        except Exception as exc:  # compiled backend failures are findings
            mismatches.append(
                ConformanceMismatch(
                    case_index,
                    inputs,
                    expected,
                    None,
                    f"compiled callable raised {type(exc).__name__}: {exc}",
                )
            )
            if len(mismatches) >= max_mismatches:
                break
            continue
        ok, case_error, detail = _compare_values(
            expected, actual, rtol=rtol, atol=atol
        )
        max_abs_error = max(max_abs_error, case_error)
        compared_values += len(expected)
        if not ok:
            mismatches.append(
                ConformanceMismatch(case_index, inputs, expected, actual, detail)
            )
            if len(mismatches) >= max_mismatches:
                break

    return ConformanceReport(
        program=program.name,
        ok=not mismatches,
        cases_run=cases_run,
        compared_values=compared_values,
        max_abs_error=max_abs_error,
        rtol=rtol,
        atol=atol,
        mismatches=tuple(mismatches),
    )


__all__ = [
    "BackendUnavailableError",
    "CapabilityReport",
    "ConformanceMismatch",
    "ConformanceReport",
    "ConstructReport",
    "DEFAULT_ATOL",
    "DEFAULT_RTOL",
    "SupportLevel",
    "TRACR_BACKEND",
    "TRACR_BACKEND_VERSION",
    "TRACR_RESTRICTIONS",
    "UnsupportedConstructError",
    "analyze_program",
    "compile_program",
    "conformance_cases",
    "differential_test",
    "tracr_available",
]