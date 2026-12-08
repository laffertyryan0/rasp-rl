# Tracr compilation capability report (milestone 3)

Status: **time-boxed feasibility spike concluded on the bounded-interpreter
side**. Tracr, JAX and Haiku are **not installed** in the development
container. No network install, compiled artifact, compile-time measurement or
artifact-size measurement was performed. This document is the capability
report required by `project/ROADMAP.md`; it does not claim a successful
compilation.

Tracr is an optional, capability-limited backend. It is **not the system IR**
and does not change the v0.1 surface DSL. The reference interpreter remains
the correctness oracle.

## What is implemented and locally verified

- `src/rasp_r1/tracr_backend.py`:
  - `analyze_program(program)` validates the AST and classifies every construct
    as `supported`, `lowerable` or `unsupported`, including the exact lowering
    and a count/example path for each construct.
  - `compile_program(program, max_seq_len=...)` rejects unsupported programs
    with `UnsupportedConstructError`, then raises `BackendUnavailableError`
    when Tracr/JAX/Haiku are absent. If Tracr becomes importable, it raises
    `NotImplementedError` rather than guessing at an unverified API.
  - `differential_test(program, compiled, cases, rtol=..., atol=...)` compares a
    compiled callable against the independent bounded interpreter. Boolean and
    token outputs are exact; numeric outputs use explicit `rtol`/`atol`.
    Compiled exceptions, length mismatches and value mismatches are reported.
  - `conformance_cases(...)` builds deterministic shared cases covering empty
    input, singleton, duplicate-heavy inputs, boundary lengths and seeded
    random inputs.
- `tests/test_tracr_backend.py` exercises classification, lowering metadata,
  clean failures, package exports, the conformance harness (including a
  deliberately wrong compiled callable) and this report's required content.

## Conservative supported subset

The subset below is intentionally small. "Supported" means a direct Tracr
primitive is expected; "lowerable" means a documented composition of Tracr
primitives. Both still require differential verification once the dependency
is available. Numeric `sequence_map` operations beyond affine scalar
broadcasts are excluded rather than assumed to work.

| DSL construct | Classification | Lowering / verification note |
| --- | --- | --- |
| `tokens`, `indices` | supported | Direct Tracr inputs. |
| `select` with `:causal false` | supported | Direct Tracr `Select` with a comparison predicate. |
| `select` with `:causal true` | lowerable | `SelectorAnd(Select(keys, queries, predicate), Select(indices, indices, LE))`, because Tracr `Select` has no causal flag. |
| `aggregate` | supported | Direct Tracr `Aggregate`; verify empty-selection default and float32 behavior. |
| `selector_width` | supported | Direct Tracr `SelectorWidth`. |
| `selector_and`, `selector_or` | supported | Direct Tracr selector logic. |
| `selector_not` | supported | Direct full-matrix complement; causal use still needs an explicit causal mask. |
| `map not` | supported | Categorical map over Boolean values. |
| `map indicator` | lowerable | Categorical-to-numerical map `{False: 0, True: 1}`; verify encoding. |
| `map neg` | lowerable | `LinearSequenceMap(lambda x: -x, operand)`. |
| `sequence_map and/or` | supported | Categorical pair map over Boolean values. |
| `sequence_map eq/ne` on bool/token | supported | Categorical pair map. |
| `sequence_map add/sub/mul` with one numeric literal | lowerable | `LinearSequenceMap` affine form, e.g. `x + c`, `c - x`, `c * x`. |
| `sequence_map` numeric ordering/equality | unsupported | Express comparisons through `select`; do not assume a numerical pair map. |
| `sequence_map add/sub/mul` between two sequences | unsupported | Requires a verified numerical `SequenceMap`; excluded from this spike. |
| scalar-only map/arithmetic subexpressions | unsupported | Constant-fold before compilation; Tracr values are sequences. |
| `prefix_sum` | unsupported | RASP-R1 extension with no Tracr primitive; do not unroll it in this spike. |

### Reference-program classification

`analyze_program` was run over every entry in `REFERENCE_PROGRAMS`:

| Program | Compilable in the conservative subset? |
| --- | --- |
| `previous_index` | yes (affine `indices - 1`, causal select, aggregate) |
| `occurrence_count_so_far` | yes (causal select, selector width) |
| `prefix_index_sum` | **no** (`prefix_sum` extension) |
| `average_occurrence_index` | yes (causal select, aggregate) |
| `full_token_count` | yes (non-causal select, selector width) |
| `strict_prefix_width` | yes (causal select, selector width) |
| `causal_or_width` | yes (selector union) |
| `causal_complement_width` | yes (complement plus causal mask) |

Seven of eight reference programs are in the subset. The extension program is
rejected explicitly; this is a capability finding, not a verifier failure.

## Shape, vocabulary and numerical restrictions

- **Fixed length.** Tracr compiles for a fixed `max_seq_len`. Each length needs
  its own artifact; compile cost and artifact size must be recorded per length.
  The spike's default `max_seq_len` is capped at 32 to keep any future local
  check small.
- **BOS/alignment.** Tracr prepends a BOS token. A compiled callable must
  remove BOS/padding and return exactly one scalar per DSL input position
  before calling `differential_test`.
- **Vocabulary.** The token vocabulary must be known at compile time. Unseen
  tokens are outside the compiled categorical vocabulary and must fail
  explicitly.
- **Precision.** Tracr executes in JAX float32. The conformance harness defaults
  to `rtol=1e-5`, `atol=1e-6`; these are proposed test parameters, not measured
  Tracr results. Exact integer equality is only meaningful within the float32
  exact range (2^24); use exact comparison (`rtol=atol=0`) only where the
  compiled representation is known to be exact.
- **Semantics to verify.** Empty-selection `aggregate` defaults, causal prefix
  invariance, determinism across repeated runs, and behavior at the compiled
  length boundary all require differential tests.
- **Cost.** Compile time, compile memory and artifact size are **not measured**
  because the dependency is unavailable. Do not infer them from interpreter
  workspace accounting.

## Conformance harness usage

```python
from rasp_r1.parser import parse_program
from rasp_r1.tracr_backend import conformance_cases, differential_test

program = parse_program(source)

def compiled(tokens):
    # Adapt the Tracr model: prepend BOS, apply, strip BOS/padding, and return
    # one scalar per input token.
    ...

report = differential_test(
    program,
    compiled,
    conformance_cases((0, 1, 2, 3, 5, 8)),
    rtol=1e-5,
    atol=1e-6,
)
assert report.ok, report.mismatches
```

The harness is locally tested with an interpreter-backed callable (exact
match), a noisy float callable (tolerance behavior), wrong values, wrong
lengths and a raising callable. Those tests validate the harness itself; they
are not evidence about Tracr.

## Required steps before enabling compilation

1. In a separate optional environment, install and pin Tracr, JAX and Haiku;
   record versions and licenses. Do not make them required for the default
   test suite.
2. Verify the current Tracr API and the subset/lowerings above against that
   pinned version; correct this report rather than forcing unsupported
   constructs into the DSL.
3. Implement the compile adapter behind `compile_program`, including BOS
   handling, fixed-length artifacts, vocabulary handling and explicit
   unsupported-feature failures.
4. Differential-test every supported reference program over shared cases,
   causal prefixes, empty selections, duplicate tokens, boundary indices and
   multiple lengths. Record actual tolerances and any semantic mismatches.
5. Record compile time, compile memory and artifact size per program/length.
   Keep Tracr a backend; do not make it the system IR or start large
   compiled-model synthesis.