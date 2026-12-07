# Research decisions and owner approval boundaries

## Established direction
- AI-led development via OpenCode with shell, scheduled Actions and human-reviewed PRs. Improve generic automation in upstream where appropriate.
- Research objective: RLVR specialization of a pretrained program-generating LLM, followed by efficient RASP-native language model synthesis. Use Tinker with Inkling 2 Mini free tier as initial candidate, subject to verification.
- Candidate model ID from prior planning: `thinkingmachines/Inkling-2-Mini:peft:65536:free`. Verify against current official model list before use. Never substitute a paid model silently.
- Python initially; direct bounded interpreter before Tracr compilation. Mock all remote integrations first. All verifier tests run without credentials or paid calls.
- Prefer accuracy and generalization before efficiency penalties. Compare baselines and count all memory, including constants/learned tables.

## Not yet authorized
- No paid training, GPU rentals, external services, checkpoint/storage costs or paid fallback. A live free-tier run also requires owner configuration and explicit bounded authorization; free tokens do not establish zero total cost.
- The earlier $100 initial research budget and $25/month development cap were suggestions, not approved limits. Owner sets actual hard caps outside the agent.
- Proposals must specify exact model, corpus/version/license, token and step limits, maximum charges including storage, code revision, termination and evaluation; a merged PR alone is not a paid-run authorization. See experiments/README.md.

Record actual owner-approved decisions here, including scope and date. Do not infer approval from silence or a previous budget estimate.
