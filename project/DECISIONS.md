# Research decisions and owner approval boundaries

## Established direction
- AI-led development via OpenCode with shell, scheduled Actions and human-reviewed PRs. Improve generic automation in upstream where appropriate.
- Research objective: RLVR specialization of a pretrained program-generating LLM, followed by efficient RASP-native language model synthesis. Use Tinker with Inkling 2 Mini free tier as initial candidate, subject to verification.
- Candidate model ID from prior planning: `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Verify against current official model list before use. Never substitute a paid model silently.
- Python initially; direct bounded interpreter before Tracr compilation. Mock all remote integrations first. All verifier tests run without credentials or paid calls.
- Prefer accuracy and generalization before efficiency penalties. Compare baselines and count all memory, including constants/learned tables.

## Architecture direction (owner-requested review, 2026-12-07)
- The v0.1 AST is the bounded surface/authoring representation, **not the final model IR**. Preserve it and lower it later through a versioned module/graph IR to a tensor/model IR and backend-specific execution plans. Do not rewrite the working DSL or implement the advanced layers before their milestones.
- Future module IRs must provide reusable modules with explicit interfaces and an initially acyclic call graph; explicit shapes/dtypes; and symbolic parameter/buffer references. Keep boolean RASP selector/`aggregate` semantics separate from future real-valued/softmax attention. Version operator semantics and require backend capability declarations and conformance tests.
- Tracr is one capability-limited backend, not an architectural dependency or the system IR. Milestone 3 is a time-boxed differential-compilation feasibility spike after the interpreter/verifier; unsupported constructs must fail cleanly, and standard Tracr output is not assumed differentiable.
- Tracr compilation is fail-closed (2026-12-08). With no local Tracr/JAX/Haiku installation, the milestone 3 slice may report static capability expectations and test the conformance harness against independent references, but it must not guess the Tracr API. `compile_tracr` requires a separately installed, pinned stack or an explicit compiler callable; static reports, fake compilers and interpreter/reference agreement are not evidence of compiled equivalence. Compile time, artifact size and numerical agreement remain unmeasured until that verification occurs.
- Distinguish outer RL over discrete program/module structure from optional inner gradient training of continuous parameters with structure fixed. Inner training is separately budgeted and remains unauthorized.
- Evaluate direct execution with lazy/tiled/incremental plans and total memory accounting: parameters, constants, tables, compiled weights, caches, workspaces and runtime overhead. Program source size alone is not a memory result.

## Not yet authorized
- No paid training, GPU rentals, external services, checkpoint/storage costs or paid fallback. A live free-tier run also requires owner configuration and explicit bounded authorization; free tokens do not establish zero total cost.
- The earlier $100 initial research budget and $25/month development cap were suggestions, not approved limits. Owner sets actual hard caps outside the agent.
- Proposals must specify exact model, corpus/version/license, token and step limits, maximum charges including storage, code revision, termination and evaluation; a merged PR alone is not a paid-run authorization. See experiments/README.md.

Record actual owner-approved decisions here, including scope and date. Do not infer approval from silence or a previous budget estimate.
