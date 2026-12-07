# State — RASP-R1

Bootstrap: specialized overlay for the autonomous-development template. The reusable OpenCode/GitHub Actions infrastructure exists but requires live owner smoke testing; this does not block local DSL implementation. No live API calls, model training, experiments or costs have been authorized or performed. Tinker credentials are not configured.

## Implemented and locally verified

Milestone 1 (DSL specification and AST/types) is implemented:

- `src/rasp_r1/types.py`: scalar (`bool`/`int`/`float`/`token`), sequence and selector types. Sequence/selector types carry a conservative `causal` flag.
- `src/rasp_r1/ast.py`: frozen AST nodes for literals, `tokens`, `indices`, `map`, `sequence_map`, `select` (explicit key/query orientation and optional causal mask), `aggregate`, `selector_width`, selector `and`/`or`/`not`, and the marked `prefix_sum` extension. Includes `Program`, `Mode` (`causal` vs `full_sequence`), `ResourceLimits`, type inference, causal-mode validation, node/depth/literal bounds, and extension reporting. No parser or interpreter yet; no `eval`/`exec`.
- `src/rasp_r1/spec.py`: primitive registry, standard-RASP/extension partition, and EBNF grammar for the future parser.
- `docs/DSL.md`: grammar, type rules, key/query orientation, empty-selection defaults (`aggregate` 0.0, `selector_width` 0), numeric semantics, causal propagation rules, resource limits, and examples.
- Tests in `tests/test_dsl_types.py` and `tests/test_dsl_program.py` cover typing, broadcasting/promotion, causal propagation, selector logic (including the causal-complement idiom), extension marking, resource-limit rejection, and spec/doc consistency.

Design choices recorded for review: `aggregate` accepts numeric sequences only and returns `seq<float>`; bool-to-number conversion is explicit via `indicator`; `selector_not` is full-matrix complement and therefore non-causal; `prefix_sum` is the only non-standard RASP extension. Default limits: 256 nodes, depth 32, sequence length 4096 (runtime enforcement is milestone 2), integer literals up to 2^63-1.

Actual local results on this revision:

- `bash project/check.sh`: 54 tests, OK.
- `python3 -m unittest discover -s automation/tests -v`: 19 tests, OK (automation unchanged).

**Next coding task:** milestone 2 — implement the S-expression parser and bounded deterministic interpreter/verifier for this AST. Enforce `max_sequence_length`, step/workspace bounds, empty selections, duplicate tokens and boundary indices; add independent reference functions and randomized/adversarial verifier tests, including causal prefix invariance. Keep all execution local and credential-free.

Owner-only deployment checks: confirm external cap, branch protection and first successful PR. Local implementation and tests may proceed without waiting for those confirmations. Verify Tinker free-tier availability and exact limits before proposing live training. Paid research remains disabled. See project/DECISIONS.md and ROADMAP.md.
