# Research roadmap — RASP-R1

Each scheduled run selects one bounded task. Keep milestones testable and update STATE.md. Do not skip ahead to paid training. Milestone 0 is an owner-only deployment check, not a prerequisite to local coding; start milestone 1 immediately.

- [ ] **0 — Automation smoke test.** Owner confirms external cap, GitHub branch protections, OpenCode shell, tests and PR cycle. Generic improvements go upstream as inert proposals.
- [ ] **1 — DSL specification and AST.** Define minimal typed causal language, grammar, scalar/sequence/selector types, allowed functions, semantics and resource limits. First coding task: spec and AST/type tests.
- [ ] **2 — Interpreter and verifier.** Parse, type-check, execute bounded programs; reject invalid or noncausal constructs; independent references and randomized tests.
- [ ] **3 — Benchmark/curriculum.** Procedural program/task generation, natural-language task prompts, held-out families and lengths, scoring and pass@k. Save seeds and benchmark hashes.
- [ ] **4 — Efficient execution.** Implement reference-vs-optimized differential tests and memory benchmarks. Lazy selectors, special reductions, incremental state where valid.
- [ ] **5 — Tinker integration (mock first).** Verify current official API, free model ID, terms/rate limits, checkpoint charges. Implement mocked sampler/trainer, strict model allowlist, bounded runs and no paid fallback. Propose separate credentialed free-run workflow for owner review.
- [ ] **6 — RASP-specialized generator.** Evaluate untuned model; compare SFT/GRPO and inference-time search at equal budgets. Begin with small, owner-authorized runs, then scale only with evidence. Measure generalization, correctness and exact usage.
- [ ] **7 — Natural-language prediction.** TinyStories or other appropriately licensed corpus, tokenizer, probability semantics, n-gram and tiny transformer baselines, optional teacher distillation. Avoid future leakage.
- [ ] **8 — Synthesis and memory/accuracy optimization.** Reward predictive performance plus total bytes/runtime; retain Pareto frontier; evaluate direct and compiled execution, learned table storage and generalization. No unsupported compression claims.
- [ ] **9 — Research report.** Reproducible artifacts, ablations, limitations and negative results. Paid scaling requires a separate bounded proposal and explicit owner approval.

Primary sources: original RASP paper https://proceedings.mlr.press/v139/weiss21a.html ; Tracr https://github.com/google-deepmind/tracr ; Tinker cookbook https://github.com/thinking-machines-lab/tinker-cookbook ; Tinker pricing https://thinkingmachines.ai/tinker/pricing/ . Check current documentation before use.
