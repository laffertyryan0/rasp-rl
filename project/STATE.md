# State — RASP-R1

Bootstrap: specialized overlay for the autonomous-development template. The reusable OpenCode/GitHub Actions infrastructure exists but requires live owner smoke testing; this does not block local DSL implementation. No live API calls, model training, experiments or costs have been authorized or performed. Tinker credentials are not configured.

## Implemented and locally verified

Milestone 1 (DSL specification and AST/types) is implemented:

- `src/rasp_r1/types.py`: scalar (`bool`/`int`/`float`/`token`), sequence and selector types. Sequence/selector types carry a conservative `causal` flag.
- `src/rasp_r1/ast.py`: frozen AST nodes for literals, `tokens`, `indices`, `map`, `sequence_map`, `select` (explicit key/query orientation and optional causal mask), `aggregate`, `selector_width`, selector `and`/`or`/`not`, and the marked `prefix_sum` extension. Includes `Program`, `Mode` (`causal` vs `full_sequence`), `ResourceLimits`, type inference, causal-mode validation, node/depth/literal bounds, and extension reporting. No interpreter yet; no `eval`/`exec`.
- `src/rasp_r1/spec.py`: primitive registry, standard-RASP/extension partition, and EBNF grammar used by the parser.
- `docs/DSL.md`: grammar, type rules, key/query orientation, empty-selection defaults (`aggregate` 0.0, `selector_width` 0), numeric semantics, causal propagation rules, resource limits, and examples.
- Tests in `tests/test_dsl_types.py` and `tests/test_dsl_program.py` cover typing, broadcasting/promotion, causal propagation, selector logic (including the causal-complement idiom), extension marking, resource-limit rejection, and spec/doc consistency.

Design choices recorded for review: `aggregate` accepts numeric sequences only and returns `seq<float>`; bool-to-number conversion is explicit via `indicator`; `selector_not` is full-matrix complement and therefore non-causal; `prefix_sum` is the only non-standard RASP extension. Default limits: 256 nodes, depth 32, sequence length 4096 (runtime enforcement is milestone 2), integer literals up to 2^63-1.

Milestone 2 parser slice is implemented:

- `src/rasp_r1/parser.py`: bounded tokenizer and recursive-descent parser for the `spec.GRAMMAR` S-expressions. It builds AST nodes directly (no `eval`/`exec`, imports or arbitrary objects), supports every primitive, bool/int/float/JSON-string literals, optional `causal`/`full_sequence` mode, and `:causal` flags. `ParseError` (a `DSLError`) reports line/column. Source size is capped at 1,000,000 characters and expression nesting at 256 by default; both fail cleanly before Python recursion/memory limits.
- `parse_program(source)` validates by default through `Program.validate()`; `validate=False` returns the raw AST. `parse_expression(source)` parses one expression without validation. Exports added to `src/rasp_r1/__init__.py`; `docs/DSL.md` now documents the parser.
- `tests/test_parser.py` covers all documented examples, every primitive, literals/escapes, key/query orientation, mode and causal flags, token locations, syntax errors, nesting limits, and parser/validation integration (non-causal rejection, custom node limits, integer literal bounds).

Milestone 2 interpreter/verifier slice is implemented:

- `src/rasp_r1/interpreter.py`: deterministic direct AST interpreter (no `eval`/`exec`) for every primitive. Inputs must be token strings; empty inputs are valid. `execute`/`execute_source` return an `ExecutionResult` with values, mode, extensions, steps and workspace accounting. Selector matrices use exact integer bit rows.
- Runtime bounds: `Program.limits.max_sequence_length` is enforced; new `RuntimeLimits` adds `max_steps` (default 1,000,000) and `max_workspace_cells` (default 4,000,000). Workspace accounting is cumulative materialization: a selector over `n` positions charges `n*n` cells, so dense selectors fail cleanly before memory exhaustion. Integer results are checked against `max_abs_int`; non-finite float results raise `NumericError`. Runtime errors are `DSLError` subclasses (`InputError`, `NumericError`, `RuntimeLimitError`, `ExecutionError`).
- `verify_causal_prefix` compares a full execution against independent prefix executions with exact equality and returns a `PrefixInvarianceReport`. It checks every prefix up to 64 tokens by default, then a bounded sample including empty/full (and singleton when at least three checks are requested). It detects full-sequence dependence in a non-causal program.
- `src/rasp_r1/reference.py`: independent task-level reference functions (no parser/interpreter calls) for previous-index, occurrence count, prefix sum, occurrence-average lookup, full-sequence count, and selector logic. `REFERENCE_PROGRAMS` pairs each with its DSL source.
- `tests/test_interpreter.py`: primitive semantics, empty selections, duplicate tokens, boundary indices, exact int/float behavior, runtime limits, malformed inputs, invalid programs, overflow, non-finite floats, workspace/step bounds, package exports, fixed and seeded randomized differential tests over held-out lengths (including 0, 1, 31/32/33, 63/64/65), and prefix-invariance tests.

Milestone 3 (time-boxed Tracr compilation feasibility spike) is closed with a
negative/blocked compilation result and a reusable local verification layer:

- Local probe on 2026-12-08 found `tracr`, `jax`, `haiku` and `numpy` all
  unavailable. No network install, live call, credential access or spending was
  attempted. No compiled artifact, compile time, artifact size or Tracr
  numerical agreement is claimed.
- `src/rasp_r1/backends.py`: `analyze_program` reports primitives, extensions,
  output type, token literals, integer-literal magnitude and candidate-subset
  issues with AST paths. The initial candidate subset is standard RASP-shaped
  bool/int/token programs; `prefix_sum`, `selector_not` and float literals are
  excluded pending verified backend semantics (a scoping decision, not a claim
  about Tracr).
- `tracr_availability()` is an import-free dependency probe;
  `tracr_capability_report()` is explicitly `locally_verified=False`;
  `compile_with_tracr(...)` rejects out-of-subset programs, invalid static
  lengths/vocabularies and missing dependencies, and refuses to claim a compile
  even if dependencies appear until a real adapter is implemented.
- `compare_values`/`run_conformance` provide backend-independent differential
  testing against the independent interpreter with exact bool/int/token
  semantics, explicit `atol`/`rtol`, an `allow_int_float` policy, per-case
  mismatch locations, backend exception capture, and adapter-supplied (never
  invented) compile-time/artifact-size fields.
  `standard_conformance_cases()` covers every candidate primitive plus empty,
  singleton, duplicate-token, mixed/distinct-token and 32-token boundary cases.
- `docs/TRACR_FEASIBILITY.md` records the actual dependency result, candidate
  subset, exclusions and the measurements a future real compile must supply.
  `docs/RESEARCH.md` and `project/ROADMAP.md` link the report; milestones 2
  and 3 are marked complete (milestone 3 as a time-boxed spike, not a
  successful compilation).
- `tests/test_backends.py` covers capability analysis, candidate coverage,
  dependency/capability reporting, compile gates, comparison/tolerance
  semantics, oracle and deliberately lossy/broken backends, exception capture,
  standard-case filtering and package exports.
  `tests/test_research_docs.py` guards the feasibility report and roadmap link.

Architecture documentation update (owner-requested scalability review, this revision):

- `docs/RESEARCH.md` now defines the layered path from the bounded surface AST to a future module/graph IR, tensor/model IR and backend/execution plans. It records known v0.1 scaling limits, reusable acyclic modules, symbolic parameter/buffer references, explicit shapes/dtypes, separation of boolean selectors from real-valued/softmax attention, backend capability/conformance contracts, hierarchical-synthesis limits, outer-RL versus inner-gradient training, and full inference/training memory accounting. These are design constraints only; no advanced runtime or IR features were implemented.
- `project/ROADMAP.md` inserts milestone 3, a time-boxed Tracr differential-compilation feasibility spike immediately after the interpreter/verifier and before benchmark/curriculum. Later milestones are renumbered (benchmark 4, efficient execution 5, Tinker 6, generator 7, language 8, synthesis/optimization 9, report 10). Large compiled-model synthesis remains in milestone 9.
- `project/DECISIONS.md` records that the current AST is not the final model IR, Tracr is one capability-limited backend, the two training levels are distinct, and memory claims must include parameters, constants, tables, compiled weights, caches, workspaces and runtime.
- `tests/test_research_docs.py` guards the required architecture concepts, roadmap ordering/numbering and decision guardrails.

Actual local results on this revision:

- `bash project/check.sh`: 131 tests, OK.
- `python3 -m unittest discover -s automation/tests -v`: 21 tests, OK (automation unchanged).

**Next coding task:** milestone 4 — benchmark/curriculum, first bounded slice.
Define versioned task-family specifications and deterministic procedural
generators for a few existing reference families (for example shifts/previous
index, counting/occurrence, prefix sums, lookup/average occurrence, selector
logic), with explicit train/held-out family and length splits, saved seeds and
benchmark hashes. Add verifier-backed scoring (exact correctness first,
pass@1/pass@k utilities for candidate sets) using the existing bounded
interpreter/reference functions, plus tests for determinism, split isolation,
hash stability and scoring edge cases. Do not call models, start training, or
add efficiency/size rewards before correctness. Keep generated programs within
the existing DSL/resource limits and preserve the milestone 3 backend
conformance layer for later compiled-backend evaluation.

Owner-only deployment checks: confirm external cap, branch protection and first successful PR. Local implementation and tests may proceed without waiting for those confirmations. Verify Tinker free-tier availability and exact limits before proposing live training. Paid research remains disabled. See project/DECISIONS.md and ROADMAP.md.
