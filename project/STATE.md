# State — RASP-R1

Bootstrap: specialized overlay for the autonomous-development template. The reusable NanoBot/GitHub Actions infrastructure exists but requires live owner smoke testing. No RASP parser/interpreter, trainer, optimizer or benchmark has been implemented yet. No live API calls, model training, experiments or costs have been authorized or performed by this starter.

## Latest run (2026-12-07) — milestone 1: DSL specification, AST and types

Implemented the first coding task from ROADMAP.md:

- `docs/DSL.md`: normative grammar, type rules, selector/aggregate semantics, edge-case requirements (empty selections, duplicate tokens, boundary indices, checked numeric semantics), resource limits, standard-RASP-vs-extension table, and examples.
- `src/rasp_r1/types.py`: `token`/`int`/`bool` scalars, `Seq<T>`, causal-aware `Selector`/`Selector<full>`.
- `src/rasp_r1/ast.py`: immutable, self-validating nodes for literals, `tokens`, `indices`, variables, `map`, `sequence_map`, `select` (explicit query/key orientation and causal flag), `aggregate` (sum/mean/max/min/first/last with explicit default), `selector_width`, selector logic, `let`, `return`, and bounded `Program`.
- `src/rasp_r1/checker.py`: static type inference/checking, binding resolution (no forward references), causal-mode enforcement, and read-only `CheckedProgram` results.
- `src/rasp_r1/spec.py`: resource limits and primitive provenance registry distinguishing standard RASP from marked extensions/restrictions.
- `src/rasp_r1/errors.py` and package exports.
- Tests: `tests/test_dsl_types.py`, `tests/test_dsl_ast.py`, `tests/test_dsl_checker.py`, `tests/test_dsl_spec.py` (79 tests total including the pre-existing bootstrap tests).

Design choices recorded in the spec: checked signed 32-bit integers (overflow is a verification error); `mean` truncates toward zero; empty selections return the explicit default; causal `selector_not` is the causal complement so prefix invariance is preserved; `first`/`last` make duplicate-key tie-breaking explicit; scalar broadcast, non-mean reductions, explicit defaults, typed scalars and causal masking are marked as extensions/restrictions rather than standard RASP.

Verification (local, this run):

- `bash project/check.sh` → 79 tests, `OK`, exit 0.
- `python3 -m unittest discover -s automation/tests -v` → 9 tests, `OK`, exit 0 (no automation changes; run as a regression check).
- `python3 -m compileall -q src tests` → success.

Status: implemented and locally verified. Not yet CI-verified or live-tested; no parser, interpreter, verifier, benchmark, Tinker integration, training, paid calls or external resource creation was performed or authorized.

**Next coding task:** milestone 2 — implement a parser for the documented grammar plus a bounded deterministic interpreter and verifier in `src/rasp_r1/`, with independent reference functions and randomized tests for causal prefix invariance, empty selections, duplicate tokens, boundary indices, numeric overflow/mean semantics, and resource limits. Keep execution free of arbitrary Python/`eval`/`exec`.

Owner blockers: select capped development endpoint/model; verify branch protections, budget and first agent run. Tinker credentials are not configured. Verify free-tier availability and exact limits before proposing live training. Paid research remains disabled. See project/DECISIONS.md and ROADMAP.md.