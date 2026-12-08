# Tracr compilation feasibility report (milestone 3)

Date: 2026-12-08. Scope: the time-boxed spike in `project/ROADMAP.md` and
`docs/RESEARCH.md`. This is a **capability report from the bounded interpreter
side**. No compiled artifact, compile time, artifact size, or numerical
agreement with Tracr is claimed.

## Local dependency check

The spike first probed for the optional compilation stack without importing or
installing anything:

```bash
PYTHONPATH=src python3 -c "from rasp_r1.backends import tracr_availability; print(tracr_availability())"
```

Actual result on 2026-12-08: `tracr`, `jax`, `haiku`, and `numpy` were all
**not installed**. No network install, paid call, or credential access was
attempted. `compile_with_tracr()` therefore fails cleanly with
`BackendUnavailableError`; it never silently substitutes another backend.

Because the dependency is unavailable, the "compile a small supported subset"
step could not be performed locally. The reusable analysis and conformance
layers below were implemented instead, so a future disposable environment with
an owner-approved Tracr install can produce real differential evidence without
redesigning the harness.

## Implemented local layer

`src/rasp_r1/backends.py` provides:

- `analyze_program(program)`: validates the AST and reports primitives,
  extensions, output type, token literals, integer-literal magnitude, and
  candidate-subset issues with AST paths.
- `tracr_availability()` / `tracr_capability_report()`: import-free dependency
  probe and an explicitly `locally_verified=False` capability snapshot.
- `compile_with_tracr(program, sequence_length=..., vocabulary=...)`: a gate
  that rejects out-of-subset programs, invalid static shapes/vocabularies, and
  missing dependencies. If dependencies are present it still refuses to claim
  compilation until a real adapter is implemented and verified.
- `compare_values(...)` / `run_conformance(...)`: differential testing against
  the independent interpreter with exact bool/int/token semantics and explicit
  `atol`/`rtol` plus an `allow_int_float` policy for float-oriented backends.
- `standard_conformance_cases()`: shared cases covering every candidate
  primitive, empty input, singleton, duplicate tokens, mixed/distinct tokens,
  and a 32-token boundary length.

## Candidate subset for the first real compile attempt

This is a **scoping decision, not a claim of Tracr support**:

| Candidate primitives | Notes |
| --- | --- |
| `literal` (bool/int/token), `tokens`, `indices` | Closed vocabulary and static length required. |
| `map`, `sequence_map` | Elementwise arithmetic, comparisons, boolean logic, `indicator`. |
| `select`, `selector_and`, `selector_or` | Explicit key/query orientation and causal flags must be preserved. |
| `aggregate`, `selector_width` | Empty-selection default `0.0` and width semantics must match exactly. |

Excluded until separately verified (not asserted to be impossible in Tracr):

- `prefix_sum`: RASP-R1 extension, not standard RASP.
- `selector_not`: full-matrix complement and therefore non-causal.
- Float literals: numeric encoding, range, precision, and tolerance must be
  established before they enter the candidate subset.

## What a future compile attempt must record

1. Tracr/JAX/Haiku versions, platform, and the exact RASP-R1 revision.
2. Supported primitives and any semantic gaps discovered by differential tests.
3. Static sequence-length and vocabulary restrictions; behavior at length 0/1
   and at the compiled length boundary.
4. Numeric encoding, range, precision, output dtype mapping, and the declared
   `Tolerance` used for float comparisons.
5. Causal-prefix invariance, empty selections, duplicate tokens, and boundary
   indices, using `standard_conformance_cases()` plus adversarial cases.
6. Actual compile wall time and serialized artifact bytes, supplied by the
   adapter to `run_conformance`; unsupported constructs must fail cleanly.
7. Determinism across repeated compiles/runs and any compilation failures.

A result is only "locally verified" after the adapter passes the conformance
suite and the measurements are recorded here. Until then Tracr remains one
capability-limited backend, not the system IR, and no memory or accuracy claim
is made from compilation.

## Local verification of this slice

- `bash project/check.sh`: 130 tests, OK (includes the new backend/conformance
  tests and all prior DSL/parser/interpreter tests).
- `python3 -m unittest discover -s automation/tests -v`: run separately; see
  `project/STATE.md` for the actual result.
- No Tracr compile, live API call, training run, network install, or spending
  occurred.