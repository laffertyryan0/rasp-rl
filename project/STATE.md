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

Milestone 3 (time-boxed Tracr feasibility spike) is concluded on the bounded-interpreter side:

- `src/rasp_r1/tracr_backend.py`: optional-backend capability analysis with no import-time Tracr dependency and no network installs. `analyze_program` validates the AST and classifies each construct as `supported`, `lowerable` or `unsupported`, with lowering, count and example path. `compile_program` rejects unsupported programs with `UnsupportedConstructError`, raises `BackendUnavailableError` when Tracr/JAX/Haiku are absent, and raises `NotImplementedError` rather than guessing if they become importable. `differential_test` compares any compiled callable against the independent interpreter with exact bool/token semantics, explicit float `rtol`/`atol`, and length/exception/mismatch reporting. `conformance_cases` builds deterministic empty, singleton, duplicate-heavy, boundary-length and seeded-random cases.
- `docs/TRACR.md`: capability report. Conservative subset: `tokens`/`indices`, `select` (causal `select` lowered to `SelectorAnd(Select(keys, queries, predicate), Select(indices, indices, LE))`), `aggregate`, selector width/logic, categorical maps and affine scalar broadcasts via `LinearSequenceMap`. Unsupported: `prefix_sum`, general numeric sequence maps and scalar-only subexpressions requiring constant folding. Restrictions: fixed `max_seq_len`, BOS alignment, compile-time vocabulary, float32 tolerances, and verification still required for empty-selection defaults/determinism. Compile cost and artifact size are explicitly unmeasured.
- `tests/test_tracr_backend.py`: classification of all eight reference programs (seven compilable; `prefix_index_sum` rejected), lowering metadata, clean backend/unsupported failures, `max_seq_len` validation, conformance-harness exact/tolerance/mismatch/exception/length/type behavior, deterministic cases, package exports and documentation guards.
- `docs/RESEARCH.md` and `project/ROADMAP.md` record the spike conclusion. Enabling the compile adapter requires a separate optional pinned Tracr environment and does not block milestone 4. No Tracr compilation is claimed or live-tested.

Architecture documentation update (owner-requested scalability review, this revision):

- `docs/RESEARCH.md` now defines the layered path from the bounded surface AST to a future module/graph IR, tensor/model IR and backend/execution plans. It records known v0.1 scaling limits, reusable acyclic modules, symbolic parameter/buffer references, explicit shapes/dtypes, separation of boolean selectors from real-valued/softmax attention, backend capability/conformance contracts, hierarchical-synthesis limits, outer-RL versus inner-gradient training, and full inference/training memory accounting. These are design constraints only; no advanced runtime or IR features were implemented.
- `project/ROADMAP.md` inserts milestone 3, a time-boxed Tracr differential-compilation feasibility spike immediately after the interpreter/verifier and before benchmark/curriculum. Later milestones are renumbered (benchmark 4, efficient execution 5, Tinker 6, generator 7, language 8, synthesis/optimization 9, report 10). Large compiled-model synthesis remains in milestone 9.
- `project/DECISIONS.md` records that the current AST is not the final model IR, Tracr is one capability-limited backend, the two training levels are distinct, and memory claims must include parameters, constants, tables, compiled weights, caches, workspaces and runtime.
- `tests/test_research_docs.py` guards the required architecture concepts, roadmap ordering/numbering and decision guardrails.

Actual local results on this revision:

- `bash project/check.sh`: 123 tests, OK.
- `python3 -m unittest discover -s automation/tests -v`: 21 tests, OK (automation unchanged).

**Next coding task:** milestone 4 first slice — a versioned task-family registry and deterministic procedural generators for a few algorithmic families (for example shift/previous-index, counting and causal prefix sums), with natural-language prompt templates, disjoint train/held-out family and length splits, seed/hash manifests, and local scoring against the independent reference functions using the bounded interpreter. Save benchmark seeds and hashes; keep all generation and scoring offline and deterministic, with no model calls or training. Do not implement the Tracr compile adapter unless the optional dependency is separately made available.

Owner-only deployment checks: confirm external cap, branch protection and first successful PR. Local implementation and tests may proceed without waiting for those confirmations. Verify Tinker free-tier availability and exact limits before proposing live training. Paid research remains disabled. See project/DECISIONS.md and ROADMAP.md.
