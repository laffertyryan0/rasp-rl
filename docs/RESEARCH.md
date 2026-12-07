# RASP-R1 research design notes

## Training loop
Generate candidate typed causal RASP programs with an existing LLM. Parse, type-check and run them locally on hidden tests; return bounded scalar reward. Train the synthesizer via Tinker (GRPO-style, following current documented APIs), then evaluate on disjoint tasks. The synthesizer is not required at inference time for the discovered program.

Start with validity and correctness rewards; only reward memory and runtime conditional on correctness. Test program-size measures against hidden constants and tables. For language modeling, use held-out next-token negative log likelihood plus normalized efficiency penalties. Evaluate with fixed budgets and report uncertainty. Avoid arbitrary generated Python and execution outside the interpreter.

## Initial experiment concept (not approved)
Use Inkling 2 Mini free-tier sampling/training if available. Candidate group sizes 4–8 and initially short completions are starting hypotheses, not fixed choices. Baseline first, then tiny training smoke test, then held-out comparison. Do not assume Tinker is free without verifying current storage and rate limits. Local CPU verification and mocked API tests are the first implementation steps.

## Long-term hypothesis
A compact RASP program may implement an algorithm more economically than a compiled transformer. It need not replicate a conventional LLM exactly; matching held-out performance under a smaller total memory budget is the measurable objective. Start with algorithmic tasks, then simple language prediction. Report actual tradeoffs and failures, not hypothetical compression as results.
