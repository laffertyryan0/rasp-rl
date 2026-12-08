# RASP-R1 research design notes

## Goal and current boundary

The long-term objective is a reinforcement-learned generator that can construct
increasingly large, **trainable** transformer models through hierarchical
program synthesis. The current v0.1 scalar/sequence/selector DSL, AST and
parser are a bounded authoring surface for algorithmic RASP; they are not the
final model representation. The milestone 2 interpreter/verifier remains the
immediate implementation priority.

The scalability requirements below are design constraints, not permission to
implement every advanced feature now. Introduce each layer only when a
roadmap milestone needs it, with tests and evidence.

## Layered representation and execution architecture

Keep the safe surface language and lower it through explicit, versioned layers
rather than making the current tree AST carry every future concern:

1. **Surface DSL and AST (implemented).** Bounded, typed, serializable
   S-expressions with no `eval`/`exec`, imports, I/O or unbounded loops. This is
   the stable program-generation and validation surface.
2. **Module/graph IR (future).** A typed graph with reusable modules, explicit
   typed inputs/outputs, lexical names, and an initially acyclic call graph.
   Parameters and buffers are symbolic references with shape, dtype,
   initialization and trainability metadata, not oversized literals. Shapes,
   masks and cross-position dependencies are explicit. Resource checks apply to
   the expanded graph as well as to individual modules.
3. **Tensor/model IR (future).** First-class vectors and tensors with explicit
   shape, dtype and layout; collections of parameters/buffers; and numerically
   specified transformer operations. Real-valued attention and softmax are new
   operations here, not a redefinition of boolean RASP selectors.
4. **Backend/execution plan (future).** A concrete plan for sequence lengths,
   devices and a backend: the reference interpreter, optimized direct
   execution, Tracr, or another backend. Plans record backend capabilities,
   versions, numerical tolerances and unsupported-feature failures.

Lowering between layers must be semantics-preserving and versioned. A backend
that cannot represent a construct must reject it explicitly rather than
silently changing behavior. Shared modules should remain shared in the graph
so hierarchical synthesis does not cause exponential source or compiled-model
growth through repeated inlining.

## Architectural limits to resolve before scaling

These are known limitations of the v0.1 surface, not reasons to destabilize
the working parser/AST during milestone 2:

| Current limitation | Scaling risk | Required later response |
| --- | --- | --- |
| Tree AST without named definitions | Reuse is impossible; expansion can grow exponentially | Module/graph IR with interfaces, sharing and expansion budgets |
| Scalar, sequence and selector values only | No vector residual streams, heads or tensor layouts | Tensor/model IR with explicit shape/dtype/layout semantics |
| Literal constants only | Learned state is confused with program structure | Symbolic parameter/buffer references, initialization and serialization |
| Boolean selector/`aggregate` semantics | Selection can be conflated with differentiable attention | Separate exact selector operations from real-valued/softmax attention |
| Implicit sequence lengths and dependencies | Dynamic shapes and backend behavior become ambiguous | Explicit shape, mask and dependency metadata checked during lowering |
| Fixed primitive semantics in one Python package | Backends drift or the DSL becomes compiler-specific | Versioned operator schemas, capability declarations and conformance tests |
| Eager pairwise interpretation of selectors | Quadratic memory and redundant work at long lengths | Lazy/tiled/incremental execution plans equivalent to the reference semantics |
| Node/depth limits only | Module expansion, parameters and compiled artifacts hide true cost | Budgets over expanded graphs, storage, workspace and compiled outputs |

## Hierarchical synthesis and two-level training

- **Outer loop: reinforcement learning over discrete structure.** Generate
  module choices, program topology and primitive choices; verify behavior and
  return bounded rewards. Correctness and generalization come before program
  size or efficiency penalties. Hierarchical synthesis needs bounded module
  depth/count, interface checks, per-module verification and caching of
  verified components; no unbounded recursion.
- **Inner loop: optional gradient-based training.** With discrete structure
  fixed, a differentiable backend may train continuous parameters or tables.
  This is a separate, explicitly budgeted workflow and is not authorized by
  the existence of a compiler. Do not assume standard Tracr output is
  differentiable.
- Report training memory (parameters, gradients and optimizer state) separately
  from inference memory. A synthesized architecture is not evidence of a
  memory saving until its trained parameters and runtime are included.

## Compilation and backend conformance

Tracr is one capability-limited backend, not the architectural center and not
the system IR. The initial compilation milestone is a **time-boxed
feasibility spike immediately after the bounded interpreter/verifier and before
the full benchmark/curriculum**:

- compile a few small programs from a documented supported subset;
- differential-test compiled outputs against the independent interpreter on
  shared cases, including causal prefixes, empty selections, duplicate tokens,
  boundary indices and multiple lengths;
- record supported primitives, shape/length restrictions, numerical tolerances,
  unsupported constructs, compile time and compiled artifact size;
- stop with a capability report rather than expanding the DSL or compiler scope
  to force a fit.

Every later backend needs a conformance suite against the reference semantics,
plus declared operator/dtype/shape support, version and determinism behavior.
Approximate floating-point agreement must state tolerances. Large compiled-model
synthesis and learned-parameter training remain later optimization work.

The milestone-3 spike concluded with `docs/TRACR.md`: Tracr/JAX/Haiku are not
installed in the development container, so no compilation or cost/size
measurement was claimed. The locally verified deliverables are the
conservative capability classification in `src/rasp_r1/tracr_backend.py` and a
differential conformance harness. Seven of eight reference programs are in the
subset; `prefix_sum` is explicitly unsupported. Enabling the compile adapter
requires a separate optional, pinned Tracr environment and does not block the
benchmark milestone.

## Direct execution and total memory accounting

Use the simple bounded interpreter as the correctness oracle. Later optimized
direct execution may use implicit selectors, prefix statistics, tiled or lazy
evaluation, specialized reductions, fusion and incremental state, but each
optimization requires reference-differential and adversarial tests.

Measure total inference memory, not source size alone: program and module
metadata, constants and learned tables, parameters, compiled weights, caches,
workspaces, interpreter/runtime overhead and I/O buffers. Report peak memory,
latency, throughput and scaling with sequence length, and compare against
appropriately optimized dense baselines at comparable accuracy. Training-only
state is accounted separately.

## Training loop

Generate candidate typed causal RASP programs with an existing LLM. Parse,
type-check and run them locally on hidden tests; return bounded scalar reward.
Train the synthesizer via Tinker (GRPO-style, following current documented
APIs), then evaluate on disjoint tasks. The synthesizer is not required at
inference time for the discovered program.

Start with validity and correctness rewards; only reward memory and runtime
conditional on correctness. Test program-size measures against hidden constants
and tables. For language modeling, use held-out next-token negative log
likelihood plus normalized efficiency penalties. Evaluate with fixed budgets
and report uncertainty. Avoid arbitrary generated Python and execution outside
the interpreter.

## Initial experiment concept (not approved)

Use Inkling 2 Mini free-tier sampling/training if available. Candidate group
sizes 4–8 and initially short completions are starting hypotheses, not fixed
choices. Baseline first, then tiny training smoke test, then held-out
comparison. Do not assume Tinker is free without verifying current storage and
rate limits. Local CPU verification and mocked API tests are the first
implementation steps.

## Long-term hypothesis

A compact RASP program may implement an algorithm more economically than a
compiled transformer. It need not replicate a conventional LLM exactly;
matching held-out performance under a smaller total memory budget is the
measurable objective. Start with algorithmic tasks, then simple language
prediction. Report actual tradeoffs and failures, not hypothetical compression
as results.