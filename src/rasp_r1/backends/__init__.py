"""Backend capability and conformance tooling.

Milestone 3 introduces a bounded Tracr feasibility slice.  The only backend
module currently is :mod:`rasp_r1.backends.tracr_spike`; it is deliberately
fail-closed: it never imports or installs Tracr unless a caller supplies a
verified compiler callable, and it never treats a static capability report as
evidence of compiled equivalence.
"""

from .tracr_spike import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    EXACT_FLOAT32_INT_LIMIT,
    TRACR_CAPABILITIES,
    CompilationResult,
    CompiledArtifact,
    ConformanceCase,
    ConformanceCaseResult,
    ConformanceReport,
    IssueSeverity,
    PrimitiveCapability,
    SupportLevel,
    TracrAdapterNotVerifiedError,
    TracrAvailability,
    TracrBackendError,
    TracrCapabilityReport,
    TracrIssue,
    TracrPlan,
    TracrPlannedOp,
    TracrUnavailableError,
    UnsupportedProgramError,
    analyze_tracr_support,
    build_tracr_plan,
    compile_tracr,
    compile_tracr_plan,
    load_tracr_compiler,
    run_tracr_conformance,
    standard_tracr_conformance_cases,
    tracr_availability,
)

__all__ = [
    "DEFAULT_ATOL",
    "DEFAULT_RTOL",
    "EXACT_FLOAT32_INT_LIMIT",
    "TRACR_CAPABILITIES",
    "CompilationResult",
    "CompiledArtifact",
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
