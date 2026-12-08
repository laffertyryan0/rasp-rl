# Tracr compilation feasibility report (milestone 3)

Status: **local capability/conformance slice implemented; Tracr compilation
not performed**.  Date: 2026-12-08.

This is the time-boxed milestone 3 spike required by `docs/RESEARCH.md` and
`project/ROADMAP.md`.  It does not make Tracr the system IR, does not start
compiled-model synthesis, and does not authorize any installation, network
call, training run or spending.

## Environment check and outcome

The development container has Python 3.11.2.  Import probes for `tracr`, `jax`
and `haiku` each failed with `ModuleNotFoundError`.  No network install was
attempted, in keeping with the secret-free/no-network test policy and the
state handoff's instruction to work from the bounded interpreter side.

Consequently:

- **No Tracr model was compiled, no compiled artifact exists, and no
  compiled-vs-interpreter comparison has been run.**  Compile time, artifact
  size and real numerical agreement are **not measured**.
- The locally implemented and tested artifacts are the static capability
  analyzer, JSON-serializable execution plans with static cost proxies, an
  optional compiler contract with fail-closed Tracr loading, and a differential
  conformance harness.
- `compile_tracr` raises `TracrUnavailableError` when Tracr is absent and
  `TracrAdapterNotVerifiedError` when Tracr is importable but no adapter has
  been validated against that installation.  It never guesses the Tracr API.

## Implemented local artifacts

- `src/rasp_r1/backends/tracr_spike.py`:
  - `TRACR_CAPABILITIES`: one entry per DSL primitive, distinguishing
    `SUPPORTED` (candidate direct/constant-folded mapping), `EMULATED`
    (candidate rewrite exists but is not enabled) and `UNSUPPORTED`.
  - `tracr_availability()`: side-effect-free probe using
    `importlib.util.find_spec` and distribution metadata; it does not import
    Tracr.
  - `analyze_tracr_support(program, max_seq_len=...)`: validates the program
    and returns a `TracrCapabilityReport` with per-path issues, primitives
    used, shape/numerical warnings, and the availability probe.
  - `build_tracr_plan(program, max_seq_len=...)`: returns a `TracrPlan` with
    post-order primitive operations, optional fixed input vocabulary,
    tolerances, and static cost proxies.  Unsupported programs raise
    `UnsupportedProgramError` carrying the report.
  - `compile_tracr` / `compile_tracr_plan`: accept an explicit compiler
    callable `(TracrPlan) -> CompiledArtifact`, measure wall time, and record
    `artifact_bytes`/`metadata`.  With no callable they fail closed as above.
  - `run_tracr_conformance(program, runner, ...)`: compares a backend runner
    against the bounded interpreter on shared cases, capturing per-case
    errors, exact bool/token checks, numeric tolerance, compile time and
    artifact bytes.
  - `standard_tracr_conformance_cases()`: ten deterministic cases covering
    empty input, singleton, duplicate tokens, boundary positions,
    repeated/alternating patterns and a longer sequence.
- `src/rasp_r1/backends/__init__.py` and `src/rasp_r1/__init__.py`: exports.
- `tests/test_tracr_spike.py`: 35 tests for the inventory, fail-closed
  behavior, plans, compiler contract (with a fake compiler), and conformance
  harness.  The conformance harness is differential-tested against the
  independent task-level functions in `src/rasp_r1/reference.py`, including
  exact int/bool/token checks and an explicit float-tolerance case.

The reference-backed conformance runs validate the **harness and
interpreter**.  They are not evidence about Tracr.

## Candidate supported subset (static expectations, not verified)

The table records expectations from Tracr's published RASP surface.  Every
row still requires verification against a pinned Tracr version; none is a
claim of compiled equivalence.

| DSL primitive | Expected Tracr mapping | Constraints to verify |
| --- | --- | --- |
| `tokens` | `rasp.tokens` | Fixed input vocabulary, BOS token, empty-input and length conventions. |
| `indices` | `rasp.indices` | Position dtype, BOS offset, empty-input behavior. |
| `literal` | constant folded into parent operation | No standalone Tracr literal expression; integer literals above 2^24 are an exactness risk. |
| `map` (`neg`/`not`/`indicator`) | `rasp.Map` or constant-folded `SequenceMap` | Categorical versus numerical map behavior; bool-to-int conversion; output dtype. |
| `sequence_map` (`add`/`sub`/`mul`, comparisons, `and`/`or`) | `rasp.SequenceMap` | Supported function set, broadcasting, float32 precision, integer exactness, comparison semantics. |
| `select` | `rasp.Select` | Orientation `selector[i, j] = predicate(keys[j], queries[i])`, `causal` flag, empty rows, full-sequence mode. |
| `aggregate` | `rasp.Aggregate` | Weighted-average semantics, 0.0 default on empty selections, float reduction order/tolerance. |
| `selector_width` | `rasp.SelectorWidth` | Visible-key count and integer output decoding. |

## Unsupported or not enabled in this spike

| Construct | Status | Reason / candidate follow-up |
| --- | --- | --- |
| `prefix_sum` | `EMULATED`, rejected | RASP-R1 extension, not a Tracr primitive. Candidate rewrite: `aggregate` over a causal `<=` selector multiplied by its `selector_width`. Not enabled because the product must reproduce exact integer/float semantics and Tracr's aggregate/width behavior is unverified. |
| `selector_and` | `EMULATED`, rejected | Outside the time-boxed subset. Verify a Tracr selector intersection or an equivalent rewrite first. |
| `selector_or` | `EMULATED`, rejected | Outside the time-boxed subset. Verify a Tracr selector union or an equivalent rewrite first. |
| `selector_not` | `EMULATED`, rejected | Full-matrix complement is non-causal and has no verified Tracr primitive. Do not silently substitute the causal-complement idiom. |
| Dynamic/unknown input length | rejected by contract | A plan fixes `max_seq_len`; the adapter must reject longer inputs, never truncate. |
| Tokens outside the compiled vocabulary | rejected by contract | A future adapter must reject them explicitly; the plan records an optional fixed vocabulary. |
| Integer exactness above 2^24 | warning | Tracr numeric paths are float32. The analyzer flags literals above 2^24; this is a risk flag, not a proof that all smaller computations are exact. |

## Shape and length restrictions

- `max_seq_len` is required for every plan and must be a positive integer.
- The program's `max_sequence_length` may be larger than the compiled length;
  the analyzer emits a warning in that case.  The backend must reject longer
  inputs rather than truncate.
- Causal and `full_sequence` programs are both analyzable because Tracr has a
  causal/full selector distinction, but full-sequence attention and output
  extraction are unverified.
- Empty input is a required conformance case.  Tracr's BOS/length conventions
  may make it special; no assumption is made here.
- Static plan cost for the reference programs at `max_seq_len=8` (generated by
  `build_tracr_plan`, not measured from Tracr):

  | Program | Supported | Primitives | Selectors | `estimated_selector_cells` |
  | --- | --- | ---: | ---: | ---: |
  | `previous_index` | yes | 7 | 1 | 64 |
  | `occurrence_count_so_far` | yes | 4 | 1 | 64 |
  | `average_occurrence_index` | yes | 5 | 1 | 64 |
  | `full_token_count` | yes | 4 | 1 | 64 |
  | `strict_prefix_width` | yes | 4 | 1 | 64 |
  | `prefix_index_sum` | no (`prefix_sum`) | - | - | - |
  | `causal_or_width` | no (`selector_or`) | - | - | - |
  | `causal_complement_width` | no (`selector_and`, `selector_not`) | - | - | - |

  `estimated_selector_cells = selector_count * max_seq_len^2`.  These are
  static proxies only: **not compile time, memory use, or artifact bytes**.

## Numerical contract

- Tracr numeric execution is float32.  Integer literals/results are only
  assumed exact through magnitude 2^24 (16,777,216); larger literals are
  flagged as warnings.
- Provisional starting tolerances are `atol=1e-6` and `rtol=1e-6`.  They are
  hypotheses to confirm or tighten on the first real differential run, not
  measured agreement.
- Conformance compares bool and token outputs exactly.  Integer outputs are
  exact when the backend returns integers; a backend may return an
  integer-valued float, which is compared with the stated tolerance.  Float
  outputs use `math.isclose` with the recorded tolerances.  Backend dtype may
  differ and is not silently coerced for bool/token outputs.
- Non-finite backend values, length mismatches and runner exceptions fail the
  affected case.

## Compile cost and artifact size

**Not measured.**  There is no Tracr installation and no compiled artifact.
`CompilationResult` and `ConformanceReport` already carry `compile_seconds`,
`artifact_bytes` and metadata so the first verified adapter can record real
values without changing the harness.  A fake compiler tests that accounting
locally; it does not stand in for Tracr results.

## How to resume when a Tracr stack is available

1. In a separate verification environment, install and pin Tracr with
   compatible JAX/Haiku versions.  Keep network-dependent work out of the
   default secret-free CI job.
2. Verify the current Tracr API names and semantics against the capability
   table; update expectations rather than assuming this report is correct.
3. Implement a compiler callable `(TracrPlan) -> CompiledArtifact` in a new
   adapter, then pass it explicitly to `compile_tracr` or
   `compile_tracr_plan`.  Keep the default fail-closed loader until the
   adapter has passed conformance.
4. Build a vocabulary covering the conformance tokens, compile at an explicit
   small `max_seq_len`, and run `run_tracr_conformance`.  Add targeted checks
   for key/query orientation, causal prefixes (`verify_causal_prefix`), empty
   selections, BOS/empty-input behavior, and full-sequence mode.
5. Record exact versions, `max_seq_len`, measured `compile_seconds`,
   `artifact_bytes`, per-case errors and final tolerances in this report and
   `project/STATE.md`.  Stop with the capability report; do not expand into
   large compiled-model synthesis or make Tracr the system IR.

Local test command for this slice:

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p 'test_tracr_spike.py' -v
```
