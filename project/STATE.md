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

Architecture documentation update (owner-requested scalability review, this revision):

- `docs/RESEARCH.md` now defines the layered path from the bounded surface AST to a future module/graph IR, tensor/model IR and backend/execution plans. It records known v0.1 scaling limits, reusable acyclic modules, symbolic parameter/buffer references, explicit shapes/dtypes, separation of boolean selectors from real-valued/softmax attention, backend capability/conformance contracts, hierarchical-synthesis limits, outer-RL versus inner-gradient training, and full inference/training memory accounting. These are design constraints only; no advanced runtime or IR features were implemented.
- `project/ROADMAP.md` inserts milestone 3, a time-boxed Tracr differential-compilation feasibility spike immediately after the interpreter/verifier and before benchmark/curriculum. Later milestones are renumbered (benchmark 4, efficient execution 5, Tinker 6, generator 7, language 8, synthesis/optimization 9, report 10). Large compiled-model synthesis remains in milestone 9.
- `project/DECISIONS.md` records that the current AST is not the final model IR, Tracr is one capability-limited backend, the two training levels are distinct, and memory claims must include parameters, constants, tables, compiled weights, caches, workspaces and runtime.
- `tests/test_research_docs.py` guards the required architecture concepts, roadmap ordering/numbering and decision guardrails.

Actual local results on this revision:

- `bash project/check.sh`: 78 tests, OK.
- `python3 -m unittest discover -s automation/tests -v`: 19 tests, OK (automation unchanged).

**Next coding task:** milestone 2 — implement the bounded deterministic interpreter/verifier for parsed and validated ASTs. Enforce `max_sequence_length`, step/workspace bounds, empty selections, duplicate tokens and boundary indices; add independent reference functions and randomized/adversarial verifier tests, including causal prefix invariance. Keep all execution local and credential-free. After that, milestone 3 is the time-boxed Tracr compilation spike; do not start large compiled-model synthesis or advanced IR implementation early.

Owner-only deployment checks: confirm external cap, branch protection and first successful PR. Local implementation and tests may proceed without waiting for those confirmations. Verify Tinker free-tier availability and exact limits before proposing live training. Paid research remains disabled. See project/DECISIONS.md and ROADMAP.md.
