# State — RASP-R1

Bootstrap: specialized overlay for the autonomous-development template. The reusable OpenCode/GitHub Actions infrastructure exists but requires live owner smoke testing; this does not block local DSL implementation. No RASP parser/interpreter, trainer, optimizer or benchmark has been implemented yet. No live API calls, model training, experiments or costs have been authorized or performed by this starter.

**Next coding task:** implement a minimal typed causal RASP DSL specification and AST/types in `src/rasp_r1/` with unit tests. Keep the grammar narrow, specify numeric and selector semantics, distinguish standard RASP from extensions, and document bounds. Run `bash project/check.sh`. Then proceed to interpreter and verifier.

Owner-only deployment checks: confirm external cap, branch protection and first successful PR. Local implementation and tests may proceed without waiting for those confirmations. Tinker credentials are not configured. Verify free-tier availability and exact limits before proposing live training. Paid research remains disabled. See project/DECISIONS.md and ROADMAP.md.
