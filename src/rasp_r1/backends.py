"""Backend capability analysis and differential conformance (milestone 3).

This module is the bounded interpreter side of the compilation feasibility
spike.  It deliberately does not import or require Tracr, JAX, Haiku or NumPy.
It provides three things:

* a conservative *candidate subset* analysis for a first Tracr attempt;
* an availability/capability report that records what is and is not verified;
* a backend-independent conformance harness that compares candidate outputs
  against the independent reference interpreter with explicit tolerances.

No compiled artifact, compile time or backend support claim is fabricated.  A
backend is only "locally verified" after its adapter passes ``run_conformance``
on ``standard_conformance_cases`` and the results are recorded.
"""

from __future__ import annotations

import importlib.util
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .ast import (
    Aggregate,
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
    children,
    walk,
)
from .interpreter import Scalar, execute
from .parser import parse_program
from .reference import REFERENCE_PROGRAMS


class BackendError(DSLError):
    """Base class for backend capability/compilation failures."""


class BackendUnavailableError(BackendError):
    """A backend's optional dependencies are not installed locally."""


class UnsupportedConstructError(BackendError):
    """A program is outside the backend's declared candidate subset."""

    def __init__(self, backend: str, issues: Sequence[ConstructIssue]) -> None:
        self.backend = backend
        self.issues = tuple(issues)
        detail = "; ".join(
            f"{issue.path} ({issue.primitive}): {issue.reason}" for issue in self.issues
        )
        super().__init__(
            f"{backend} candidate subset rejects {len(self.issues)} construct(s): "
            f"{detail}"
        )


@dataclass(frozen=True)
class ConstructIssue:
    """One reason a program is outside the initial compilation subset."""

    path: str
    primitive: str
    reason: str


@dataclass(frozen=True)
class ProgramRequirements:
    """Static facts a backend needs before it can compile ``program``."""

    primitives: tuple[str, ...]
    primitive_counts: tuple[tuple[str, int], ...]
    extensions: tuple[str, ...]
    output_type: str
    token_literals: tuple[str, ...]
    max_abs_int_literal: int
    uses_float_literals: bool
    issues: tuple[ConstructIssue, ...]

    @property
    def candidate_subset(self) -> bool:
        return not self.issues


@dataclass(frozen=True)
class DependencyStatus:
    name: str
    available: bool


@dataclass(frozen=True)
class BackendAvailability:
    """Result of a local, import-free dependency probe."""

    backend: str
    dependencies: tuple[DependencyStatus, ...]

    @property
    def available(self) -> bool:
        return all(dependency.available for dependency in self.dependencies)

    @property
    def missing(self) -> tuple[str, ...]:
        return tuple(
            dependency.name
            for dependency in self.dependencies
            if not dependency.available
        )


@dataclass(frozen=True)
class TracrCapabilityReport:
    """Honest capability snapshot; ``locally_verified`` stays false for now."""

    backend: str
    dependency_available: bool
    missing_dependencies: tuple[str, ...]
    locally_verified: bool
    candidate_primitives: tuple[str, ...]
    excluded_constructs: tuple[str, ...]
    requirements: tuple[str, ...]
    notes: tuple[str, ...]


@dataclass(frozen=True)
class Tolerance:
    """Numeric comparison policy for backend conformance.

    Integer, bool and token outputs are always exact.  Float outputs use
    ``abs(actual - expected) <= atol + rtol * abs(expected)``.  Mixed int/float
    outputs are rejected unless ``allow_int_float`` is true, which is useful
    for backends that represent every number as a float.
    """

    atol: float = 0.0
    rtol: float = 0.0
    allow_int_float: bool = False

    def __post_init__(self) -> None:
        for name in ("atol", "rtol"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(f"{name} must be a finite non-negative number")
        if not isinstance(self.allow_int_float, bool):
            raise ValueError("allow_int_float must be bool")


EXACT_TOLERANCE = Tolerance()


@dataclass(frozen=True)
class ValueComparison:
    ok: bool
    max_abs_error: float = 0.0
    mismatch_index: int | None = None
    expected: Scalar | None = None
    actual: Scalar | None = None
    message: str = ""


@dataclass(frozen=True)
class ConformanceCase:
    """One program/input pair for differential backend testing."""

    name: str
    program: Program
    inputs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("case name must be a non-empty string")
        if not isinstance(self.program, Program):
            raise ValueError("case program must be a Program")
        if isinstance(self.inputs, (str, bytes)) or not isinstance(
            self.inputs, Sequence
        ):
            raise ValueError("case inputs must be a sequence of token strings")
        values = tuple(self.inputs)
        if any(not isinstance(token, str) for token in values):
            raise ValueError("case inputs must be a sequence of token strings")
        object.__setattr__(self, "inputs", values)

    @property
    def length(self) -> int:
        return len(self.inputs)


@dataclass(frozen=True)
class ConformanceCaseResult:
    name: str
    length: int
    ok: bool
    seconds: float
    max_abs_error: float = 0.0
    mismatch_index: int | None = None
    expected: tuple[Scalar, ...] | None = None
    actual: tuple[Scalar, ...] | None = None
    error: str = ""


@dataclass(frozen=True)
class ConformanceReport:
    backend: str
    tolerance: Tolerance
    cases: tuple[ConformanceCaseResult, ...]
    compile_seconds: float | None = None
    artifact_bytes: int | None = None

    @property
    def ok(self) -> bool:
        return all(case.ok for case in self.cases)

    @property
    def failures(self) -> tuple[ConformanceCaseResult, ...]:
        return tuple(case for case in self.cases if not case.ok)

    @property
    def max_abs_error(self) -> float:
        return max((case.max_abs_error for case in self.cases), default=0.0)


_NODE_PRIMITIVES: dict[type[Expr], str] = {
    Literal: "literal",
    Tokens: "tokens",
    Indices: "indices",
    Map: "map",
    SequenceMap: "sequence_map",
    Select: "select",
    Aggregate: "aggregate",
    SelectorWidth: "selector_width",
    SelectorAnd: "selector_and",
    SelectorOr: "selector_or",
    SelectorNot: "selector_not",
    PrefixSum: "prefix_sum",
}

TRACR_CANDIDATE_PRIMITIVES: tuple[str, ...] = (
    "literal",
    "tokens",
    "indices",
    "map",
    "sequence_map",
    "select",
    "aggregate",
    "selector_width",
    "selector_and",
    "selector_or",
)

TRACR_EXCLUDED_CONSTRUCTS: tuple[str, ...] = (
    "prefix_sum (RASP-R1 extension, not standard RASP)",
    "selector_not (full-matrix complement; verify separately)",
    "float literals (numeric encoding/tolerance not yet verified)",
)

_TRACR_REQUIREMENTS: tuple[str, ...] = (
    "static sequence length fixed at compile time",
    "closed token vocabulary covering every input and token literal",
    "verified numeric encoding, range and precision for indices/aggregates",
    "causal mask and empty-selection (0.0) semantics matching the interpreter",
    "explicit output dtype/type mapping, including integer-valued outputs",
    "determinism across repeated compilations and executions",
)

_TRACR_NOTES: tuple[str, ...] = (
    "Tracr is treated as one capability-limited backend, not the system IR.",
    "The candidate subset is a scoping decision, not a claim of Tracr support.",
    "No compile time or artifact size is reported until a real compile runs.",
    "Standard Tracr output is not assumed to be differentiable.",
)

# Small programs that exercise candidate primitives not covered by the
# task-level reference programs (map, arithmetic, selector intersection).
_CANDIDATE_SMOKE_SOURCES: dict[str, str] = {
    "indices": "(program indices causal (indices))",
    "map_neg": "(program map_neg causal (map neg (indices)))",
    "map_not_indicator": """
        (program map_not_indicator causal
          (map indicator (map not (sequence_map lt (indices) 2))))
    """,
    "sequence_map_arith": """
        (program sequence_map_arith causal
          (sequence_map mul (sequence_map add (indices) 1) 2))
    """,
    "selector_and_width": """
        (program selector_and_width causal
          (selector_width
            (selector_and
              (select (indices) (indices) lt :causal true)
              (select (indices) (indices) gt :causal true))))
    """,
    "token_equality": """
        (program token_equality causal
          (map indicator (sequence_map eq (tokens) "a")))
    """,
}

_STANDARD_TOKEN_SEQUENCES: tuple[tuple[str, ...], ...] = (
    (),
    ("a",),
    ("a", "a"),
    ("a", "b", "a", "c", "b", "a"),
    tuple("abcdefghij"),
    tuple("ab" * 16),
)


def _iter_paths(expr: Expr, path: str = "body") -> Sequence[tuple[str, Expr]]:
    found = [(path, expr)]
    for index, child in enumerate(children(expr)):
        found.extend(_iter_paths(child, f"{path}.{index}"))
    return found


def analyze_program(program: Program) -> ProgramRequirements:
    """Return static compilation requirements and candidate-subset issues.

    The candidate subset is intentionally conservative: standard RASP-shaped
    primitives with bool/int/token literals.  ``prefix_sum``, ``selector_not``
    and float literals are excluded until their backend semantics are verified.
    """

    if not isinstance(program, Program):
        raise BackendError(f"program must be a Program, got {type(program).__name__}")
    body_type = program.validate()
    nodes = list(walk(program.body))
    counts: dict[str, int] = {}
    token_literals: set[str] = set()
    max_abs_int_literal = 0
    uses_float_literals = False
    issues: list[ConstructIssue] = []

    for path, node in _iter_paths(program.body):
        primitive = _NODE_PRIMITIVES.get(type(node), type(node).__name__)
        counts[primitive] = counts.get(primitive, 0) + 1
        if isinstance(node, PrefixSum):
            issues.append(
                ConstructIssue(
                    path,
                    primitive,
                    "RASP-R1 extension; outside standard-RASP compilation subset",
                )
            )
        elif isinstance(node, SelectorNot):
            issues.append(
                ConstructIssue(
                    path,
                    primitive,
                    "full-matrix complement is non-causal; verify separately",
                )
            )
        elif isinstance(node, Literal):
            if isinstance(node.value, bool):
                pass
            elif isinstance(node.value, int):
                max_abs_int_literal = max(max_abs_int_literal, abs(node.value))
            elif isinstance(node.value, float):
                uses_float_literals = True
                issues.append(
                    ConstructIssue(
                        path,
                        primitive,
                        "float literal requires verified numeric encoding/tolerance",
                    )
                )
            elif isinstance(node.value, str):
                token_literals.add(node.value)

    return ProgramRequirements(
        primitives=tuple(sorted(counts)),
        primitive_counts=tuple(sorted(counts.items())),
        extensions=program.extensions(),
        output_type=str(body_type),
        token_literals=tuple(sorted(token_literals)),
        max_abs_int_literal=max_abs_int_literal,
        uses_float_literals=uses_float_literals,
        issues=tuple(issues),
    )


def _find_spec(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def tracr_availability() -> BackendAvailability:
    """Probe Tracr's dependency stack without importing it."""

    return BackendAvailability(
        backend="tracr",
        dependencies=tuple(
            DependencyStatus(name, _find_spec(name))
            for name in ("tracr", "jax", "haiku", "numpy")
        ),
    )


def tracr_capability_report() -> TracrCapabilityReport:
    """Return the current, explicitly unverified Tracr capability snapshot."""

    availability = tracr_availability()
    return TracrCapabilityReport(
        backend="tracr",
        dependency_available=availability.available,
        missing_dependencies=availability.missing,
        locally_verified=False,
        candidate_primitives=TRACR_CANDIDATE_PRIMITIVES,
        excluded_constructs=TRACR_EXCLUDED_CONSTRUCTS,
        requirements=_TRACR_REQUIREMENTS,
        notes=_TRACR_NOTES,
    )


def _validate_compile_arguments(
    program: Program,
    sequence_length: int,
    vocabulary: Sequence[str],
) -> tuple[str, ...]:
    if not isinstance(program, Program):
        raise BackendError(f"program must be a Program, got {type(program).__name__}")
    if (
        not isinstance(sequence_length, int)
        or isinstance(sequence_length, bool)
        or sequence_length <= 0
    ):
        raise BackendError("sequence_length must be a positive integer")
    if sequence_length > program.limits.max_sequence_length:
        raise BackendError(
            f"sequence_length {sequence_length} exceeds program limit "
            f"max_sequence_length={program.limits.max_sequence_length}"
        )
    if isinstance(vocabulary, (str, bytes)) or not isinstance(vocabulary, Sequence):
        raise BackendError("vocabulary must be a sequence of token strings")
    vocab = tuple(vocabulary)
    if not vocab:
        raise BackendError("vocabulary must be non-empty")
    if any(not isinstance(token, str) for token in vocab):
        raise BackendError("vocabulary must be a sequence of token strings")
    if len(set(vocab)) != len(vocab):
        raise BackendError("vocabulary must not contain duplicates")
    return vocab


def compile_with_tracr(
    program: Program,
    *,
    sequence_length: int,
    vocabulary: Sequence[str],
) -> None:
    """Gate a future Tracr compile; never silently falls back or installs.

    Raises ``UnsupportedConstructError`` for out-of-subset programs and
    ``BackendUnavailableError`` when the optional dependency stack is absent.
    If dependencies are present, this revision still refuses to claim a
    compilation because no adapter has been implemented or verified.
    """

    requirements = analyze_program(program)
    if not requirements.candidate_subset:
        raise UnsupportedConstructError("tracr", requirements.issues)
    vocab = _validate_compile_arguments(program, sequence_length, vocabulary)
    missing_literals = tuple(
        token for token in requirements.token_literals if token not in vocab
    )
    if missing_literals:
        raise BackendError(
            "vocabulary is missing token literals used by the program: "
            f"{missing_literals}"
        )
    availability = tracr_availability()
    if not availability.available:
        raise BackendUnavailableError(
            "Tracr backend unavailable; missing optional dependencies: "
            f"{availability.missing}. No network install was attempted. "
            "See docs/TRACR_FEASIBILITY.md."
        )
    raise BackendError(
        "Tracr dependencies are present, but the RASP-R1 Tracr adapter has not "
        "been implemented or verified in this revision; no compilation claim "
        "is made. See docs/TRACR_FEASIBILITY.md."
    )


def _kind(value: object) -> str:
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "token"
    return "other"


def _as_sequence(values: Sequence[Scalar], label: str) -> tuple[Scalar, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{label} must be a sequence of scalar values")
    return tuple(values)


def compare_values(
    expected: Sequence[Scalar],
    actual: Sequence[Scalar],
    *,
    tolerance: Tolerance = EXACT_TOLERANCE,
) -> ValueComparison:
    """Compare backend output against reference output element by element."""

    if not isinstance(tolerance, Tolerance):
        raise TypeError("tolerance must be a Tolerance")
    expected_values = _as_sequence(expected, "expected")
    actual_values = _as_sequence(actual, "actual")
    if len(expected_values) != len(actual_values):
        index = min(len(expected_values), len(actual_values))
        return ValueComparison(
            ok=False,
            mismatch_index=index,
            expected=expected_values[index] if index < len(expected_values) else None,
            actual=actual_values[index] if index < len(actual_values) else None,
            message=(
                f"length mismatch: expected {len(expected_values)}, "
                f"got {len(actual_values)}"
            ),
        )

    max_abs_error = 0.0
    for index, (want, got) in enumerate(zip(expected_values, actual_values)):
        want_kind = _kind(want)
        got_kind = _kind(got)
        if want_kind == "bool" or got_kind == "bool":
            if want_kind == "bool" and got_kind == "bool" and want == got:
                continue
            return _mismatch(index, want, got, max_abs_error, "bool mismatch")
        if want_kind == "token" or got_kind == "token":
            if want_kind == "token" and got_kind == "token" and want == got:
                continue
            return _mismatch(index, want, got, max_abs_error, "token mismatch")
        if want_kind in ("int", "float") and got_kind in ("int", "float"):
            if want_kind == "int" and got_kind == "int":
                if want == got:
                    continue
                return _mismatch(index, want, got, max_abs_error, "integer mismatch")
            if want_kind != got_kind and not tolerance.allow_int_float:
                return _mismatch(
                    index,
                    want,
                    got,
                    max_abs_error,
                    f"numeric type mismatch ({want_kind} vs {got_kind})",
                )
            try:
                want_float = float(want)
                got_float = float(got)
            except OverflowError:
                return _mismatch(
                    index, want, got, max_abs_error, "numeric value out of range"
                )
            difference = abs(got_float - want_float)
            if not math.isfinite(difference):
                return _mismatch(
                    index, want, got, max_abs_error, "non-finite numeric result"
                )
            max_abs_error = max(max_abs_error, difference)
            if difference > tolerance.atol + tolerance.rtol * abs(want_float):
                return _mismatch(
                    index,
                    want,
                    got,
                    max_abs_error,
                    "float mismatch beyond tolerance",
                )
            continue
        return _mismatch(index, want, got, max_abs_error, "type mismatch")

    return ValueComparison(ok=True, max_abs_error=max_abs_error)


def _mismatch(
    index: int,
    expected: Scalar,
    actual: Scalar,
    max_abs_error: float,
    message: str,
) -> ValueComparison:
    return ValueComparison(
        ok=False,
        max_abs_error=max_abs_error,
        mismatch_index=index,
        expected=expected,
        actual=actual,
        message=f"position {index}: {message}: expected {expected!r}, got {actual!r}",
    )


def run_conformance(
    backend: str,
    runner: Callable[[Program, Sequence[str]], Sequence[Scalar]],
    cases: Sequence[ConformanceCase],
    *,
    tolerance: Tolerance = EXACT_TOLERANCE,
    compile_seconds: float | None = None,
    artifact_bytes: int | None = None,
) -> ConformanceReport:
    """Run ``runner`` against the reference interpreter on ``cases``.

    ``runner`` receives ``(program, inputs)`` and returns an output sequence.
    ``compile_seconds`` and ``artifact_bytes`` are measurements supplied by a
    real backend adapter; this harness never invents them.
    """

    if not isinstance(backend, str) or not backend:
        raise ValueError("backend must be a non-empty string")
    if not callable(runner):
        raise TypeError("runner must be callable")
    if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence):
        raise TypeError("cases must be a sequence of ConformanceCase")
    if not isinstance(tolerance, Tolerance):
        raise TypeError("tolerance must be a Tolerance")
    if compile_seconds is not None and (
        isinstance(compile_seconds, bool)
        or not isinstance(compile_seconds, (int, float))
        or not math.isfinite(compile_seconds)
        or compile_seconds < 0
    ):
        raise ValueError("compile_seconds must be a finite non-negative number")
    if artifact_bytes is not None and (
        not isinstance(artifact_bytes, int)
        or isinstance(artifact_bytes, bool)
        or artifact_bytes < 0
    ):
        raise ValueError("artifact_bytes must be a non-negative integer")

    results: list[ConformanceCaseResult] = []
    for case in cases:
        if not isinstance(case, ConformanceCase):
            raise TypeError("cases must contain ConformanceCase instances")
        expected = execute(case.program, case.inputs).values
        started = time.perf_counter()
        try:
            actual = _as_sequence(runner(case.program, case.inputs), "runner output")
        except Exception as exc:  # backend failures are case results, not crashes
            elapsed = time.perf_counter() - started
            results.append(
                ConformanceCaseResult(
                    name=case.name,
                    length=len(case.inputs),
                    ok=False,
                    seconds=elapsed,
                    expected=expected,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            continue
        elapsed = time.perf_counter() - started
        comparison = compare_values(expected, actual, tolerance=tolerance)
        results.append(
            ConformanceCaseResult(
                name=case.name,
                length=len(case.inputs),
                ok=comparison.ok,
                seconds=elapsed,
                max_abs_error=comparison.max_abs_error,
                mismatch_index=comparison.mismatch_index,
                expected=expected,
                actual=actual,
                error=comparison.message,
            )
        )
    return ConformanceReport(
        backend=backend,
        tolerance=tolerance,
        cases=tuple(results),
        compile_seconds=compile_seconds,
        artifact_bytes=artifact_bytes,
    )


def standard_conformance_cases(*, candidate_only: bool = True) -> tuple[ConformanceCase, ...]:
    """Return shared cases covering candidate primitives and edge inputs.

    Cases include empty input, singleton, duplicate tokens, mixed tokens,
    distinct tokens, and a 32-token boundary length.  With ``candidate_only``
    (the default), programs outside the initial compilation subset are omitted.
    """

    programs: dict[str, Program] = {}
    for name, source in _CANDIDATE_SMOKE_SOURCES.items():
        programs[f"smoke/{name}"] = parse_program(source)
    for name, (source, _) in REFERENCE_PROGRAMS.items():
        program = parse_program(source)
        if candidate_only and not analyze_program(program).candidate_subset:
            continue
        programs[name] = program

    cases: list[ConformanceCase] = []
    for name, program in programs.items():
        for index, tokens in enumerate(_STANDARD_TOKEN_SEQUENCES):
            cases.append(
                ConformanceCase(
                    name=f"{name}/case{index}/len{len(tokens)}",
                    program=program,
                    inputs=tokens,
                )
            )
    return tuple(cases)


__all__ = [
    "BackendAvailability",
    "BackendError",
    "BackendUnavailableError",
    "ConformanceCase",
    "ConformanceCaseResult",
    "ConformanceReport",
    "ConstructIssue",
    "DependencyStatus",
    "EXACT_TOLERANCE",
    "ProgramRequirements",
    "TRACR_CANDIDATE_PRIMITIVES",
    "TRACR_EXCLUDED_CONSTRUCTS",
    "Tolerance",
    "TracrCapabilityReport",
    "UnsupportedConstructError",
    "ValueComparison",
    "analyze_program",
    "compare_values",
    "compile_with_tracr",
    "run_conformance",
    "standard_conformance_cases",
    "tracr_availability",
    "tracr_capability_report",
]