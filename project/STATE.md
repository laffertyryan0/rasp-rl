# State — RASP-R1

Bootstrap: specialized overlay for the autonomous-development template. The reusable OpenCode/GitHub Actions infrastructure exists but requires live owner smoke testing; this does not block local DSL implementation. No RASP parser, interpreter, trainer, optimizer or benchmark has been implemented yet. No live API calls, model training, experiments or costs have been authorized or performed.

## Latest local increment (Milestone 1)

Implemented and **locally verified** the first DSL specification/AST/type-checking increment:

- `src/rasp_r1/SPEC.md`: normative v0.1 grammar, types, exact integer/rational semantics, resource bounds, standard-RASP versus extension notes, and future verifier obligations.
- `src/rasp_r1/dsl.py`: immutable AST nodes (`tokens`, `indices`, constants, Map, SequenceMap, Select, selector logic, Aggregate, SelectorWidth), explicit `causal`/`full` modes, scalar/sequence/selector types, operators, and limits.
- `src/rasp_r1/checker.py`: `check_program`, `type_of`, `measure_ast`; validates mode/name, AST node/depth budgets, and static types. AST measurement is iterative and stops at the node budget so shared-subtree DAGs cannot cause exponential traversal.
- `src/rasp_r1/__init__.py`: public exports.
- `tests/test_dsl.py`, `tests/test_checker.py`: 51 new tests covering types, operators, key/query orientation, invalid operands, constants, empty-aggregate result typing, program modes, AST limits and boundary sizes.

Semantic decisions recorded in the spec: `Select(key, query, p)` uses `S[i,j] = visible(mode,i,j) and p(key[j], query[i])`; causal visibility is `j <= i`; selector complement is relative to the mode's visibility mask (a documented extension); `Aggregate` is an exact weighted average over selected values, returns `rat`, and uses exact zero for empty selections; numeric promotion is `int` to `rat`, with no implicit `bool`/number conversion.

Validation actually run in this workspace:

- `bash project/check.sh` — 53 tests, all passed.
- `python3 -m unittest discover -s automation/tests -v` — 12 tests, all passed (no automation changes; run as a regression check).

This is not yet CI-verified or live-tested; trusted automation must run the secret-free verification job and PR CI. No automation/control-plane files were changed, so there are no inert automation proposals to promote.

Owner-only deployment checks remain: confirm external cap, branch protection and first successful PR. They do not block local implementation. Tinker credentials are not configured. Verify free-tier availability and exact limits before proposing live training. Paid research remains disabled.

**Next coding task:** Milestone 2, first increment: implement a bounded concrete parser (S-expression or JSON) for the specified abstract grammar in `src/rasp_r1/`, with parse/round-trip/malformed-input tests, and route all parsed programs through `check_program`. Then implement the deterministic bounded interpreter and verifier, including independent reference functions and randomized causal-prefix-invariance, empty-selection, duplicate-token and boundary-index tests.