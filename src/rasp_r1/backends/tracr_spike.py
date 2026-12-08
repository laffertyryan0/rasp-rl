"""Time-boxed Tracr feasibility spike (milestone 3).

The development environment has no Tracr/JAX/Haiku installation, so this
module deliberately separates what can be verified locally from what requires
a real Tracr stack:

* a static capability table for the documented Tracr RASP surface;
* a bounded static analyzer that rejects unsupported programs explicitly;
* a JSON-serializable execution plan with static cost proxies;
* an optional compiler contract with fail-closed Tracr loading;
* a differential conformance harness that compares a backend runner against
  the independent bounded interpreter.

No function here imports Tracr at module import time, installs packages, or
claims compiled equivalence.  ``compile_tracr`` raises
``TracrUnavailableError`` when Tracr is absent and
``TracrAdapterNotVerifiedError`` when Tracr is importable but no adapter has
been validated against that installation.  A caller may supply an explicit
compiler callable to exercise the compile/conformance contracts.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from types import MappingProxyType

from ..ast import (
    Aggregate,
    DSLError,
    Expr,
    Indices,
    Literal,
    Map,
    Mode,
    Predicate,
    PrefixSum,
    Program,
    Select,
    SelectorAnd,
    SelectorNot,
    SelectorOr,
    SelectorWidth,
    SequenceMap,
    Tokens,
)
from ..interpreter import Scalar, execute
from ..spec import PRIMITIVES

# Provisional numerical contract for a future Tracr differential run.  Tracr
# uses float32 internally; these values are starting hypotheses, not measured
# results, and must be confirmed (or tightened) by the first real compile.
DEFAULT_ATOL = 1e-6
DEFAULT_RTOL = 1e-6

# Largest integer magnitude exactly representable by every IEEE-754 binary32
# integer.  Beyond this, Tracr's numerical paths cannot be assumed exact.
EXACT_FLOAT32_INT_LIMIT = 2**24


class TracrBackendError(DSLError):
    """Base class for Tracr backend feasibility failures."""


class TracrUnavailableError(TracrBackendError):
    """Tracr is not installed; nothing was installed or downloaded."""


class TracrAdapterNotVerifiedError(TracrBackendError):
    """Tracr is importable but no adapter has been validated against it."""


class UnsupportedProgramError(TracrBackendError):
    """A program is outside the bounded Tracr-compilable subset."""

    def __init__(self, report: TracrCapabilityReport):
        self.report = report
        errors = "; ".join(
            f"{issue.path}: {issue.message}"
            for issue in report.issues
            if issue.severity is IssueSeverity.ERROR
        )
        super().__init__(
            f"program {report.program!r} is outside the Tracr spike subset"
            + (f": {errors}" if errors else "")
        )


class SupportLevel(Enum):
    """How a DSL primitive maps onto the candidate Tracr surface."""

    SUPPORTED = "supported"
    EMULATED = "emulated"
    UNSUPPORTED = "unsupported"


class IssueSeverity(Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


@dataclass(frozen=True)
class PrimitiveCapability:
    """Static expectation for one DSL primitive.

    ``tracr_primitive`` names the documented Tracr RASP counterpart when one
    is expected.  These are expectations from Tracr's published RASP surface,
    not results verified against an installed version.
    """

    name: str
    level: SupportLevel
    tracr_primitive: str | None
    notes: str


TRACR_CAPABILITIES: Mapping[str, PrimitiveCapability] = MappingProxyType(
    {
        capability.name: capability
        for capability in (
            PrimitiveCapability(
                "literal",
                SupportLevel.SUPPORTED,
                None,
                "Tracr has no standalone literal expression; scalar constants "
                "must be folded into a parent map/sequence_map or select "
                "predicate. Integer literals beyond 2^24 are an exactness risk.",
            ),
            PrimitiveCapability(
                "tokens",
                SupportLevel.SUPPORTED,
                "rasp.tokens",
                "Candidate input primitive. A compiled model has a fixed input "
                "vocabulary and BOS/length convention that must be verified.",
            ),
            PrimitiveCapability(
                "indices",
                SupportLevel.SUPPORTED,
                "rasp.indices",
                "Candidate position primitive; verify dtype, BOS offset and "
                "empty-input behavior.",
            ),
            PrimitiveCapability(
                "map",
                SupportLevel.SUPPORTED,
                "rasp.Map",
                "neg/not/indicator are candidates via constant-folded "
                "Map/SequenceMap expressions; categorical versus numerical "
                "behavior must be checked.",
            ),
            PrimitiveCapability(
                "sequence_map",
                SupportLevel.SUPPORTED,
                "rasp.SequenceMap",
                "add/sub/mul, comparisons and boolean logic are candidates "
                "with sequence or literal operands. Tracr numeric paths are "
                "float32, so large integers and float reductions need an "
                "explicit tolerance/exactness decision.",
            ),
            PrimitiveCapability(
                "select",
                SupportLevel.SUPPORTED,
                "rasp.Select",
                "Candidate selector primitive. Verify key/query orientation "
                "selector[i, j] = predicate(keys[j], queries[i]), the causal "
                "flag, and empty rows.",
            ),
            PrimitiveCapability(
                "aggregate",
                SupportLevel.SUPPORTED,
                "rasp.Aggregate",
                "Candidate weighted-average primitive with the RASP 0.0 "
                "default. Empty-selection behavior and floating reduction "
                "order must be differential-tested.",
            ),
            PrimitiveCapability(
                "selector_width",
                SupportLevel.SUPPORTED,
                "rasp.SelectorWidth",
                "Candidate visible-key count primitive; verify integer "
                "output decoding.",
            ),
            PrimitiveCapability(
                "selector_and",
                SupportLevel.EMULATED,
                None,
                "Outside the initial time-boxed subset. A Tracr selector "
                "intersection or an equivalent rewrite must be verified "
                "before it is enabled.",
            ),
            PrimitiveCapability(
                "selector_or",
                SupportLevel.EMULATED,
                None,
                "Outside the initial time-boxed subset. A Tracr selector "
                "union or an equivalent rewrite must be verified before it "
                "is enabled.",
            ),
            PrimitiveCapability(
                "selector_not",
                SupportLevel.EMULATED,
                None,
                "Full-matrix complement is non-causal and has no verified "
                "Tracr primitive. Do not silently replace it with the causal "
                "complement idiom.",
            ),
            PrimitiveCapability(
                "prefix_sum",
                SupportLevel.EMULATED,
                None,
                "RASP-R1 extension with no Tracr primitive. A candidate "
                "rewrite is aggregate multiplied by selector_width over a "
                "causal <= selector, but exact integer/float behavior is not "
                "verified and the rewrite is not enabled.",
            ),
        )
    }
)


@dataclass(frozen=True)
class TracrAvailability:
    """Result of a side-effect-free Tracr installation probe."""

    available: bool
    version: str | None
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "available": self.available,
            "version": self.version,
            "detail": self.detail,
        }


def tracr_availability() -> TracrAvailability:
    """Probe for Tracr without importing it or changing the environment."""

    try:
        spec = importlib.util.find_spec("tracr")
    except (ImportError, ValueError) as exc:
        return TracrAvailability(False, None, f"find_spec failed: {exc}")
    if spec is None:
        return TracrAvailability(False, None, "tracr is not installed")
    try:
        version = importlib.metadata.version("tracr")
    except importlib.metadata.PackageNotFoundError:
        return TracrAvailability(
            True, None, "tracr is importable; distribution version not found"
        )
    except Exception as exc:  # pragma: no cover - defensive metadata handling
        return TracrAvailability(
            True, None, f"tracr is importable; version lookup failed: {exc}"
        )
    return TracrAvailability(True, version, "tracr is importable")


@dataclass(frozen=True)
class TracrIssue:
    severity: IssueSeverity
    path: str
    primitive: str
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "severity": self.severity.value,
            "path": self.path,
            "primitive": self.primitive,
            "message": self.message,
        }


@dataclass(frozen=True)
class TracrCapabilityReport:
    """Static, non-executing assessment of one program."""

    program: str
    supported: bool
    primitives_used: tuple[str, ...]
    issues: tuple[TracrIssue, ...]
    max_seq_len: int | None
    tracr_available: bool
    tracr_version: str | None
    notes: tuple[str, ...]

    @property
    def errors(self) -> tuple[TracrIssue, ...]:
        return tuple(
            issue for issue in self.issues if issue.severity is IssueSeverity.ERROR
        )

    @property
    def warnings(self) -> tuple[TracrIssue, ...]:
        return tuple(
            issue for issue in self.issues if issue.severity is IssueSeverity.WARNING
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "program": self.program,
            "supported": self.supported,
            "primitives_used": list(self.primitives_used),
            "issues": [issue.to_dict() for issue in self.issues],
            "max_seq_len": self.max_seq_len,
            "tracr_available": self.tracr_available,
            "tracr_version": self.tracr_version,
            "notes": list(self.notes),
        }


_NODE_PRIMITIVE: dict[type[Expr], str] = {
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


def _named_children(expr: Expr) -> tuple[tuple[str, Expr], ...]:
    if isinstance(expr, Map):
        return (("operand", expr.operand),)
    if isinstance(expr, SequenceMap):
        return (("left", expr.left), ("right", expr.right))
    if isinstance(expr, Select):
        return (("keys", expr.keys), ("queries", expr.queries))
    if isinstance(expr, Aggregate):
        return (("selector", expr.selector), ("values", expr.values))
    if isinstance(expr, SelectorWidth):
        return (("selector", expr.selector),)
    if isinstance(expr, SelectorAnd) or isinstance(expr, SelectorOr):
        return (("left", expr.left), ("right", expr.right))
    if isinstance(expr, SelectorNot):
        return (("selector", expr.selector),)
    if isinstance(expr, PrefixSum):
        return (("values", expr.values),)
    return ()


def _iter_paths(expr: Expr, path: str = "body"):
    yield path, expr
    for name, child in _named_children(expr):
        yield from _iter_paths(child, f"{path}.{name}")


def _validate_max_seq_len(max_seq_len: int | None) -> int | None:
    if max_seq_len is None:
        return None
    if (
        not isinstance(max_seq_len, int)
        or isinstance(max_seq_len, bool)
        or max_seq_len <= 0
    ):
        raise ValueError(
            f"max_seq_len must be a positive integer, got {max_seq_len!r}"
        )
    return max_seq_len


def _validate_tolerance(name: str, value: float) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(f"{name} must be a finite non-negative number, got {value!r}")
    return float(value)


def _static_notes() -> tuple[str, ...]:
    return (
        "This report is static: it does not compile or execute Tracr.",
        "Tracr compilation requires a fixed max_seq_len and a fixed input "
        "vocabulary/BOS convention; empty-input behavior must be verified.",
        "Tracr numeric execution is float32: integers are only assumed exact "
        f"through 2^24 ({EXACT_FLOAT32_INT_LIMIT}), and float outputs require "
        "an explicit tolerance.",
        "Key/query orientation, causal masking, empty-selection aggregate "
        "defaults and output decoding require differential conformance before "
        "any compiled result is trusted.",
    )


def analyze_tracr_support(
    program: Program,
    *,
    max_seq_len: int | None = None,
) -> TracrCapabilityReport:
    """Statically assess ``program`` against the candidate Tracr subset.

    The program is validated first.  Unsupported extensions/selector logic
    produce error issues; numerical and shape caveats produce warnings/info.
    ``supported`` is true exactly when no error issue is present.
    """

    if not isinstance(program, Program):
        raise TypeError(f"program must be a Program, got {type(program).__name__}")
    program.validate()
    max_seq_len = _validate_max_seq_len(max_seq_len)
    availability = tracr_availability()

    issues: list[TracrIssue] = []
    used: set[str] = set()

    for path, node in _iter_paths(program.body):
        primitive = _NODE_PRIMITIVE.get(type(node))
        if primitive is None:  # pragma: no cover - AST node set is closed
            issues.append(
                TracrIssue(
                    IssueSeverity.ERROR,
                    path,
                    type(node).__name__,
                    f"unknown AST node {type(node).__name__}",
                )
            )
            continue
        used.add(primitive)
        capability = TRACR_CAPABILITIES[primitive]
        if capability.level is not SupportLevel.SUPPORTED:
            issues.append(
                TracrIssue(
                    IssueSeverity.ERROR,
                    path,
                    primitive,
                    f"{primitive} is {capability.level.value} in this spike: "
                    f"{capability.notes}",
                )
            )
        if isinstance(node, Literal) and isinstance(node.value, int) and not isinstance(
            node.value, bool
        ):
            if abs(node.value) > EXACT_FLOAT32_INT_LIMIT:
                issues.append(
                    TracrIssue(
                        IssueSeverity.WARNING,
                        path,
                        primitive,
                        f"integer literal {node.value} exceeds exact float32 "
                        f"integer magnitude {EXACT_FLOAT32_INT_LIMIT}; Tracr "
                        "numeric paths may lose exactness",
                    )
                )
        if isinstance(node, Select) and not node.causal:
            issues.append(
                TracrIssue(
                    IssueSeverity.INFO,
                    path,
                    primitive,
                    "non-causal selector: the compiled backend must support "
                    "full-sequence attention and preserve full_sequence mode",
                )
            )

    if program.mode is Mode.FULL_SEQUENCE:
        issues.append(
            TracrIssue(
                IssueSeverity.INFO,
                "program.mode",
                "mode",
                "full_sequence program: verify non-causal selectors and "
                "full-sequence output extraction",
            )
        )
    if max_seq_len is None:
        issues.append(
            TracrIssue(
                IssueSeverity.INFO,
                "program",
                "shape",
                "no fixed compile length selected; Tracr requires an explicit "
                "max_seq_len",
            )
        )
    elif max_seq_len < program.limits.max_sequence_length:
        issues.append(
            TracrIssue(
                IssueSeverity.WARNING,
                "program.limits",
                "shape",
                f"compile length {max_seq_len} is below the program limit "
                f"{program.limits.max_sequence_length}; the backend must reject "
                "longer inputs rather than truncate them",
            )
        )

    supported = not any(
        issue.severity is IssueSeverity.ERROR for issue in issues
    )
    return TracrCapabilityReport(
        program=program.name,
        supported=supported,
        primitives_used=tuple(sorted(used)),
        issues=tuple(issues),
        max_seq_len=max_seq_len,
        tracr_available=availability.available,
        tracr_version=availability.version,
        notes=_static_notes(),
    )


@dataclass(frozen=True)
class TracrPlannedOp:
    """One primitive in a backend execution plan (children before parents)."""

    path: str
    primitive: str
    detail: Mapping[str, object]

    def to_dict(self) -> dict[str, object]:
        return {
            "path": self.path,
            "primitive": self.primitive,
            "detail": dict(self.detail),
        }


@dataclass(frozen=True)
class TracrPlan:
    """JSON-serializable plan for a future Tracr compile.

    ``primitive_count``, ``selector_count`` and ``estimated_selector_cells``
    are static cost proxies only.  They are not compile time, memory use, or
    compiled artifact size.
    """

    program: str
    mode: Mode
    max_seq_len: int
    ops: tuple[TracrPlannedOp, ...]
    input_vocabulary: tuple[str, ...] | None
    atol: float
    rtol: float
    notes: tuple[str, ...]

    @property
    def primitive_count(self) -> int:
        return len(self.ops)

    @property
    def selector_count(self) -> int:
        return sum(
            1
            for op in self.ops
            if op.primitive
            in {"select", "selector_and", "selector_or", "selector_not"}
        )

    @property
    def estimated_selector_cells(self) -> int:
        return self.selector_count * self.max_seq_len * self.max_seq_len

    def to_dict(self) -> dict[str, object]:
        return {
            "program": self.program,
            "mode": self.mode.value,
            "max_seq_len": self.max_seq_len,
            "ops": [op.to_dict() for op in self.ops],
            "input_vocabulary": (
                list(self.input_vocabulary)
                if self.input_vocabulary is not None
                else None
            ),
            "atol": self.atol,
            "rtol": self.rtol,
            "static_cost_proxies": {
                "primitive_count": self.primitive_count,
                "selector_count": self.selector_count,
                "estimated_selector_cells": self.estimated_selector_cells,
                "note": "proxies only; not compile time or artifact bytes",
            },
            "notes": list(self.notes),
        }


def _plan_ops(expr: Expr, path: str = "body") -> list[TracrPlannedOp]:
    ops: list[TracrPlannedOp] = []
    for name, child in _named_children(expr):
        ops.extend(_plan_ops(child, f"{path}.{name}"))
    primitive = _NODE_PRIMITIVE[type(expr)]
    detail: dict[str, object] = {}
    if isinstance(expr, Literal):
        detail["value"] = expr.value
    elif isinstance(expr, Map):
        detail["function"] = expr.function.value
    elif isinstance(expr, SequenceMap):
        detail["function"] = expr.function.value
    elif isinstance(expr, Select):
        detail["predicate"] = expr.predicate.value
        detail["causal"] = expr.causal
    ops.append(TracrPlannedOp(path=path, primitive=primitive, detail=detail))
    return ops


def _validate_vocabulary(vocabulary: Sequence[str] | None) -> tuple[str, ...] | None:
    if vocabulary is None:
        return None
    if isinstance(vocabulary, (str, bytes)) or not isinstance(vocabulary, Sequence):
        raise TypeError("input_vocabulary must be a sequence of token strings")
    values = tuple(vocabulary)
    if not values:
        raise ValueError("input_vocabulary must not be empty when provided")
    if any(not isinstance(token, str) for token in values):
        raise TypeError("input_vocabulary must contain only token strings")
    if len(set(values)) != len(values):
        raise ValueError("input_vocabulary must not contain duplicates")
    return values


def build_tracr_plan(
    program: Program,
    *,
    max_seq_len: int,
    input_vocabulary: Sequence[str] | None = None,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> TracrPlan:
    """Build a plan for ``program`` or raise ``UnsupportedProgramError``."""

    max_seq_len = _validate_max_seq_len(max_seq_len)
    assert max_seq_len is not None  # validated as required by the signature
    report = analyze_tracr_support(program, max_seq_len=max_seq_len)
    if not report.supported:
        raise UnsupportedProgramError(report)
    vocabulary = _validate_vocabulary(input_vocabulary)
    return TracrPlan(
        program=program.name,
        mode=program.mode,
        max_seq_len=max_seq_len,
        ops=tuple(_plan_ops(program.body)),
        input_vocabulary=vocabulary,
        atol=_validate_tolerance("atol", atol),
        rtol=_validate_tolerance("rtol", rtol),
        notes=(
            "Plan only: no Tracr compilation or execution has occurred.",
            "Static cost proxies are not compile time, memory, or artifact size.",
            "A future adapter must reject inputs longer than max_seq_len and "
            "tokens outside the compiled vocabulary.",
        ),
    )


@dataclass(frozen=True)
class CompiledArtifact:
    """Opaque compiled payload plus measurable artifact metadata."""

    backend: str
    payload: object
    artifact_bytes: int | None = None
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str) or not self.backend:
            raise ValueError("backend must be a non-empty string")
        if self.artifact_bytes is not None and (
            isinstance(self.artifact_bytes, bool)
            or not isinstance(self.artifact_bytes, int)
            or self.artifact_bytes < 0
        ):
            raise ValueError("artifact_bytes must be a non-negative integer or None")
        if not isinstance(self.metadata, Mapping):
            raise TypeError("metadata must be a mapping")


@dataclass(frozen=True)
class CompilationResult:
    """Result of invoking a caller-supplied compiler on a plan."""

    plan: TracrPlan
    artifact: CompiledArtifact
    compile_seconds: float

    def to_dict(self) -> dict[str, object]:
        return {
            "program": self.plan.program,
            "backend": self.artifact.backend,
            "compile_seconds": self.compile_seconds,
            "artifact_bytes": self.artifact.artifact_bytes,
            "metadata": dict(self.artifact.metadata),
        }


Compiler = Callable[[TracrPlan], CompiledArtifact]


def load_tracr_compiler() -> Compiler:
    """Fail closed: no unverified Tracr API calls are made.

    A future revision may implement a compiler after installing and pinning a
    Tracr stack in a separate verification environment.  Until then an
    explicit compiler callable is required even when Tracr is importable.
    """

    availability = tracr_availability()
    if not availability.available:
        raise TracrUnavailableError(
            f"Tracr is unavailable ({availability.detail}); no network install "
            "was attempted. Install a pinned Tracr/JAX/Haiku stack in a "
            "separate verification environment and supply a verified compiler "
            "callable."
        )
    raise TracrAdapterNotVerifiedError(
        "Tracr is importable, but no compile adapter has been validated "
        f"against it (version={availability.version!r}). Refusing to guess the "
        "Tracr API; pass an explicit compiler callable to compile_tracr_plan "
        "or compile_tracr."
    )


def compile_tracr_plan(
    plan: TracrPlan,
    compiler: Compiler | None = None,
    *,
    timer: Callable[[], float] = time.perf_counter,
) -> CompilationResult:
    """Compile ``plan`` with an explicit callable, measuring wall time.

    If ``compiler`` is omitted, :func:`load_tracr_compiler` fails closed.  The
    callable receives the plan and must return a :class:`CompiledArtifact`.
    """

    if not isinstance(plan, TracrPlan):
        raise TypeError(f"plan must be a TracrPlan, got {type(plan).__name__}")
    if compiler is None:
        compiler = load_tracr_compiler()
    if not callable(compiler):
        raise TypeError("compiler must be callable")

    def read_timer() -> float:
        value = timer()
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"timer must return a number, got {value!r}")
        if not math.isfinite(value):
            raise ValueError(f"timer returned non-finite value {value!r}")
        return float(value)

    start = read_timer()
    artifact = compiler(plan)
    elapsed = read_timer() - start
    if not isinstance(artifact, CompiledArtifact):
        raise TypeError(
            "compiler must return CompiledArtifact, "
            f"got {type(artifact).__name__}"
        )
    if not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError(f"timer returned invalid elapsed time {elapsed!r}")
    return CompilationResult(
        plan=plan,
        artifact=artifact,
        compile_seconds=float(elapsed),
    )


def compile_tracr(
    program: Program,
    *,
    max_seq_len: int,
    compiler: Compiler | None = None,
    input_vocabulary: Sequence[str] | None = None,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    timer: Callable[[], float] = time.perf_counter,
) -> CompilationResult:
    """Plan and compile a supported program, failing closed without Tracr."""

    plan = build_tracr_plan(
        program,
        max_seq_len=max_seq_len,
        input_vocabulary=input_vocabulary,
        atol=atol,
        rtol=rtol,
    )
    return compile_tracr_plan(plan, compiler, timer=timer)


@dataclass(frozen=True)
class ConformanceCase:
    """One token sequence used for backend conformance."""

    name: str
    tokens: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("case name must be a non-empty string")
        if isinstance(self.tokens, (str, bytes)):
            raise TypeError("case tokens must be a sequence of token strings")
        try:
            values = tuple(self.tokens)
        except TypeError as exc:
            raise TypeError("case tokens must be a sequence of token strings") from exc
        if any(not isinstance(token, str) for token in values):
            raise TypeError("case tokens must contain only strings")
        object.__setattr__(self, "tokens", values)


@dataclass(frozen=True)
class ConformanceCaseResult:
    name: str
    tokens: tuple[str, ...]
    ok: bool
    expected: tuple[Scalar, ...] | None
    actual: tuple[Scalar, ...] | None
    max_abs_error: float | None
    error: str | None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "tokens": list(self.tokens),
            "ok": self.ok,
            "expected": list(self.expected) if self.expected is not None else None,
            "actual": list(self.actual) if self.actual is not None else None,
            "max_abs_error": self.max_abs_error,
            "error": self.error,
        }


@dataclass(frozen=True)
class ConformanceReport:
    """Differential result for one program and one backend runner."""

    program: str
    backend: str
    ok: bool
    cases: tuple[ConformanceCaseResult, ...]
    atol: float
    rtol: float
    compile_seconds: float | None = None
    artifact_bytes: int | None = None
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "program": self.program,
            "backend": self.backend,
            "ok": self.ok,
            "cases": [case.to_dict() for case in self.cases],
            "atol": self.atol,
            "rtol": self.rtol,
            "compile_seconds": self.compile_seconds,
            "artifact_bytes": self.artifact_bytes,
            "notes": list(self.notes),
        }


def standard_tracr_conformance_cases() -> tuple[ConformanceCase, ...]:
    """Shared edge-case suite for a future Tracr differential run.

    Covers empty input, singleton, duplicate tokens, boundary positions,
    repeated/alternating patterns and a longer deterministic sequence.
    """

    return (
        ConformanceCase("empty", ()),
        ConformanceCase("singleton", ("a",)),
        ConformanceCase("duplicate_pair", ("a", "a")),
        ConformanceCase("distinct_pair", ("a", "b")),
        ConformanceCase("reversed_pair", ("b", "a")),
        ConformanceCase("alternating", ("a", "b", "a", "b")),
        ConformanceCase("all_same", ("x", "x", "x", "x")),
        ConformanceCase("previous_occurrence", ("a", "b", "a", "c", "b", "a")),
        ConformanceCase("boundary_indices", ("a", "b", "c", "d", "e")),
        ConformanceCase("longer", tuple("abacabadabacaba")),
    )


def _compare_values(
    expected: Sequence[Scalar],
    actual: Sequence[Scalar],
    *,
    atol: float,
    rtol: float,
) -> tuple[bool, float | None, str | None]:
    if len(expected) != len(actual):
        return (
            False,
            None,
            f"length mismatch: expected {len(expected)}, got {len(actual)}",
        )
    max_abs_error: float | None = None
    for index, (want, got) in enumerate(zip(expected, actual)):
        if isinstance(want, bool):
            if type(got) is not bool or got != want:
                return (
                    False,
                    max_abs_error,
                    f"position {index}: expected bool {want!r}, got {got!r}",
                )
            continue
        if isinstance(want, int):
            if isinstance(got, bool) or not isinstance(got, (int, float)):
                return (
                    False,
                    max_abs_error,
                    f"position {index}: expected int {want!r}, got {got!r}",
                )
            if isinstance(got, int):
                error = float(abs(want - got))
                if got != want:
                    return (
                        False,
                        max_abs_error,
                        f"position {index}: expected int {want!r}, got {got!r}",
                    )
            else:
                if not math.isfinite(got):
                    return (
                        False,
                        max_abs_error,
                        f"position {index}: non-finite value {got!r}",
                    )
                error = abs(float(want) - got)
                if not math.isclose(float(want), got, rel_tol=rtol, abs_tol=atol):
                    return (
                        False,
                        max_abs_error,
                        f"position {index}: expected int {want!r}, got {got!r} "
                        f"(atol={atol}, rtol={rtol})",
                    )
            max_abs_error = (
                error if max_abs_error is None else max(max_abs_error, error)
            )
            continue
        if isinstance(want, float):
            if isinstance(got, bool) or not isinstance(got, (int, float)):
                return (
                    False,
                    max_abs_error,
                    f"position {index}: expected float {want!r}, got {got!r}",
                )
            if not math.isfinite(float(got)):
                return (
                    False,
                    max_abs_error,
                    f"position {index}: non-finite value {got!r}",
                )
            error = abs(want - float(got))
            if not math.isclose(want, float(got), rel_tol=rtol, abs_tol=atol):
                return (
                    False,
                    max_abs_error,
                    f"position {index}: expected float {want!r}, got {got!r} "
                    f"(atol={atol}, rtol={rtol})",
                )
            max_abs_error = (
                error if max_abs_error is None else max(max_abs_error, error)
            )
            continue
        if isinstance(want, str):
            if not isinstance(got, str) or got != want:
                return (
                    False,
                    max_abs_error,
                    f"position {index}: expected token {want!r}, got {got!r}",
                )
            continue
        return (
            False,
            max_abs_error,
            f"position {index}: unsupported expected value {want!r}",
        )
    return True, max_abs_error, None


def run_tracr_conformance(
    program: Program,
    runner: Callable[[Sequence[str]], Sequence[Scalar]],
    *,
    cases: Sequence[ConformanceCase] | None = None,
    backend: str = "callable",
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    compile_seconds: float | None = None,
    artifact_bytes: int | None = None,
    notes: Sequence[str] = (),
) -> ConformanceReport:
    """Compare a backend runner against the bounded interpreter.

    ``runner`` receives a token sequence and must return one scalar per input
    position.  Expected values always come from :func:`rasp_r1.execute` (the
    independent interpreter), never from the runner.  Exceptions are captured
    per case so one backend failure does not hide later cases.
    """

    if not isinstance(program, Program):
        raise TypeError(f"program must be a Program, got {type(program).__name__}")
    program.validate()
    if not callable(runner):
        raise TypeError("runner must be callable")
    if not isinstance(backend, str) or not backend:
        raise ValueError("backend must be a non-empty string")
    atol = _validate_tolerance("atol", atol)
    rtol = _validate_tolerance("rtol", rtol)
    if cases is None:
        selected_cases = standard_tracr_conformance_cases()
    else:
        if isinstance(cases, (str, bytes)) or not isinstance(cases, Sequence):
            raise TypeError("cases must be a sequence of ConformanceCase")
        selected_cases = tuple(cases)
        if any(not isinstance(case, ConformanceCase) for case in selected_cases):
            raise TypeError("cases must contain only ConformanceCase values")
    if compile_seconds is not None and (
        isinstance(compile_seconds, bool)
        or not isinstance(compile_seconds, (int, float))
        or not math.isfinite(compile_seconds)
        or compile_seconds < 0
    ):
        raise ValueError("compile_seconds must be a finite non-negative number")
    if artifact_bytes is not None and (
        isinstance(artifact_bytes, bool)
        or not isinstance(artifact_bytes, int)
        or artifact_bytes < 0
    ):
        raise ValueError("artifact_bytes must be a non-negative integer")

    results: list[ConformanceCaseResult] = []
    for case in selected_cases:
        expected: tuple[Scalar, ...] | None = None
        actual: tuple[Scalar, ...] | None = None
        try:
            expected = execute(program, case.tokens).values
            raw = runner(case.tokens)
            if isinstance(raw, (str, bytes)) or not isinstance(raw, Sequence):
                raise TypeError(
                    "runner must return a sequence of scalar values, "
                    f"got {type(raw).__name__}"
                )
            actual = tuple(raw)
            ok, max_abs_error, message = _compare_values(
                expected, actual, atol=atol, rtol=rtol
            )
            results.append(
                ConformanceCaseResult(
                    name=case.name,
                    tokens=case.tokens,
                    ok=ok,
                    expected=expected,
                    actual=actual,
                    max_abs_error=max_abs_error,
                    error=message,
                )
            )
        except Exception as exc:
            results.append(
                ConformanceCaseResult(
                    name=case.name,
                    tokens=case.tokens,
                    ok=False,
                    expected=expected,
                    actual=actual,
                    max_abs_error=None,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
    return ConformanceReport(
        program=program.name,
        backend=backend,
        ok=all(result.ok for result in results),
        cases=tuple(results),
        atol=atol,
        rtol=rtol,
        compile_seconds=(
            float(compile_seconds) if compile_seconds is not None else None
        ),
        artifact_bytes=artifact_bytes,
        notes=tuple(notes)
        + (
            "Expected values come from the bounded interpreter; independent "
            "reference functions are used by tests where available.",
            "bool and token outputs are compared exactly; numeric outputs use "
            "atol/rtol and backend dtype may differ.",
        ),
    )


# Guard against drift between the capability table and the DSL inventory.
_missing = {primitive.name for primitive in PRIMITIVES} - set(TRACR_CAPABILITIES)
if _missing:  # pragma: no cover - import-time invariant
    raise RuntimeError(f"missing Tracr capability entries: {sorted(_missing)}")


__all__ = [
    "DEFAULT_ATOL",
    "DEFAULT_RTOL",
    "EXACT_FLOAT32_INT_LIMIT",
    "TRACR_CAPABILITIES",
    "CompilationResult",
    "CompiledArtifact",
    "Compiler",
    "ConformanceCase",
    "ConformanceCaseResult",
    "ConformanceReport",
    "IssueSeverity",
    "PrimitiveCapability",
    "SupportLevel",
    "TracrAdapterNotVerifiedError",
    "TracrAvailability",
    "TracrBackendError",
    "TracrCapabilityReport",
    "TracrIssue",
    "TracrPlan",
    "TracrPlannedOp",
    "TracrUnavailableError",
    "UnsupportedProgramError",
    "analyze_tracr_support",
    "build_tracr_plan",
    "compile_tracr",
    "compile_tracr_plan",
    "load_tracr_compiler",
    "run_tracr_conformance",
    "standard_tracr_conformance_cases",
    "tracr_availability",
]
