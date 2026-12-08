# RASP-R1 DSL specification (v0.1)

Status: **milestone 1 (specification/AST/types) and the milestone 2
S-expression parser and bounded deterministic interpreter/verifier are
implemented**. The AST in `src/rasp_r1/ast.py` is the authoritative executable
surface; this document defines its intended semantics. Generated programs must
never be executed as Python.

## Design boundaries

- Typed, bounded, deterministic, causal-aware RASP. No imports, I/O, network,
  `eval`/`exec`, unrestricted lambdas, mutable state or unbounded loops.
- Standard RASP primitives are distinguished from RASP-R1 extensions.
  `prefix_sum` is currently the only extension; `Program.extensions()` and
  `spec.EXTENSION_PRIMITIVES` report extension use.
- Full-sequence and causal programs are separate modes. A causal program is
  rejected unless its body type is causal.
- Accuracy/correctness is established before any program-size or efficiency
  objective.

## Grammar

The parser in `src/rasp_r1/parser.py` implements the S-expression grammar in
`src/rasp_r1/spec.py` (`GRAMMAR`). Sketch:

```text
(program NAME [causal|full_sequence] EXPR)

EXPR := BOOL | INT | FLOAT | STRING
      | (tokens) | (indices)
      | (map UNARY EXPR)
      | (sequence_map BINARY EXPR EXPR)
      | (select EXPR EXPR PREDICATE [:causal BOOL])
      | (aggregate EXPR EXPR)
      | (selector_width EXPR)
      | (selector_and EXPR EXPR)
      | (selector_or EXPR EXPR)
      | (selector_not EXPR)
      | (prefix_sum EXPR)
```

`STRING` literals are token constants. There are no variable bindings, loops,
function definitions, or arbitrary function calls.

## Types

| Type | Meaning |
| --- | --- |
| `bool`, `int`, `float`, `token` | Scalar types. Tokens are opaque categorical values. |
| `seq<T; causal>` / `seq<T; noncausal>` | One scalar of type `T` per input position. |
| `selector<causal>` / `selector<noncausal>` | Boolean matrix over query/key positions. |

`causal` is a conservative static property: a causal value at position `i`
depends only on input positions `0..i`. `noncausal` means "may depend on the
future". Scalars are always position-independent constants/results.

There are no implicit bool/token-to-number conversions. Use
`(map indicator bool_expr)` to obtain an `int` 0/1 sequence.

## Primitive semantics

### Inputs and constants

- `(tokens)`: input token sequence, `seq<token; causal>`.
- `(indices)`: `[0, 1, ..., n-1]`, `seq<int; causal>`.
- Literals: `bool`, finite `int`, finite `float`, or token string.

### Elementwise operations

- `(map neg x)`: numeric negation, preserving `int`/`float`.
- `(map not x)`: boolean negation.
- `(map indicator x)`: `bool -> int` (false 0, true 1).
- `(sequence_map add|sub|mul x y)`: numeric arithmetic. `int` with `float`
  promotes to `float`; otherwise the numeric type is preserved.
- `(sequence_map eq|ne x y)`: equality for numeric, bool, or token operands.
- `(sequence_map lt|le|gt|ge x y)`: numeric ordering.
- `(sequence_map and|or x y)`: boolean logic.
- A scalar operand is broadcast when the other operand is a sequence. If both
  operands are sequences, the result is causal only when both are causal.

### Selectors and aggregation

`(select keys queries PREDICATE [:causal BOOL])` has explicit orientation:

```text
selector[i, j] = PREDICATE(keys[j], queries[i])
```

With `:causal true` (the default), only entries with `j <= i` are visible;
entries with `j > i` are forced false.
Key/query element types must be comparable for `eq`/`ne`, or numeric for
ordering predicates. A selector is causal only if the causal mask is enabled
*and* both key and query sequences are causal.

`(aggregate selector values)` requires a numeric sequence `values` and returns
`seq<float>`:

```text
out[i] = sum_j selector[i, j] * values[j] / sum_j selector[i, j]
out[i] = 0.0                     when no key is visible (RASP default)
```

`(selector_width selector)` returns `seq<int>`, the number of visible keys per
query position (0 for an empty selection).

### Selector logic

- `(selector_and a b)`: intersection. Causal if **either** input is causal,
  because a causal input has no future entries to intersect.
- `(selector_or a b)`: union. Causal only if **both** inputs are causal.
- `(selector_not a)`: full-matrix complement, hence non-causal. A causal
  complement is expressible as
  `(selector_and (selector_not a) (select (indices) (indices) le :causal true))`.

### Extension

`(prefix_sum x)` is a RASP-R1 extension, not a standard RASP primitive. It
returns the inclusive prefix sum of a numeric sequence, preserving `int`/`float`
and the input's causality. It is bounded by the same node/depth/sequence
limits as every other primitive.

## Causality and modes

A program declares `causal` (default) or `full_sequence` mode.

- `causal`: the body must be a causal sequence. This is the mode for causal
  prefix tasks and prefix-invariance testing.
- `full_sequence`: non-causal bodies are allowed, for example a
  `selector_not` or an unmasked `select`. Use this for bidirectional tasks.

The type checker propagates causality through every primitive. A non-causal
sequence can never become causal by passing through `map`, `sequence_map`,
`aggregate`, `selector_width`, or `prefix_sum`; only selector intersection can
restore causality when the other operand is causal.

## Numeric semantics

- `int` is mathematical integer arithmetic, subject to the literal bound and
  runtime step/overflow bounds. No division is provided.
- `float` is IEEE-754 binary64 with finite literals only. NaN and infinities
  are rejected at the AST boundary. The interpreter must use deterministic
  operations and document any reduction-order dependence.
- `aggregate` always returns `float`, including for `int` inputs, because a
  weighted average need not be integral. Empty selections return `0.0`.
- `selector_width` returns `int`.

## Resource limits

`ResourceLimits` defaults (per program):

| Limit | Default | Enforcement |
| --- | --- | --- |
| `max_nodes` | 256 | static, `Program.validate()` |
| `max_depth` | 32 | static, `Program.validate()` |
| `max_abs_int` | 2^63 - 1 | static literal magnitude |
| `max_sequence_length` | 4096 | runtime interpreter bound (milestone 2) |

Limits must be positive integers.

## Interpreter and verifier

`src/rasp_r1/interpreter.py` executes validated ASTs directly; it never uses
Python `eval`/`exec`. `execute(program, tokens)` returns an `ExecutionResult`
with the output sequence and deterministic step/workspace accounting.
`execute_source(source, tokens)` parses, validates and executes one program.
Inputs must be token strings; empty inputs are valid and produce empty output
sequences.

Runtime bounds are explicit and are not silently weakened:

| Bound | Default | Meaning |
| --- | --- | --- |
| `max_sequence_length` | 4096 | Input length, from `Program.limits` |
| `max_steps` | 1,000,000 | Primitive evaluations plus element/selector operations |
| `max_workspace_cells` | 4,000,000 | Cumulative materialized sequence/selector cells |

A selector over `n` positions charges `n * n` workspace cells even though the
implementation stores rows as integer bit sets. This conservative accounting
keeps dense selectors bounded. `RuntimeLimits` can be tightened per execution;
the program's static limits remain authoritative. Integer arithmetic results
are checked against `max_abs_int`, and non-finite float results are rejected.

`verify_causal_prefix(program, tokens)` executes the full input and independent
prefix executions, then compares each prefix output exactly with the
corresponding full-output prefix. It returns a `PrefixInvarianceReport`; a
non-causal program can be shown to fail the check. By default every prefix is
checked up to 64 tokens, then a bounded sample always including empty and full
prefixes (and the singleton when at least three checks are requested).

`src/rasp_r1/reference.py` contains independent task-level reference functions
(no parser or interpreter calls) for previous-index, occurrence-count,
prefix-sum, lookup/average, full-sequence counting and selector-logic families.
Randomized differential tests compare exact outputs on duplicate-heavy tokens,
empty inputs, boundary indices and held-out lengths.

## Examples

Copy the previous position index (causal), with position 0 defaulting to the
RASP zero value because no key is visible:

```text
(program previous_index causal
  (aggregate
    (select (indices) (sequence_map sub (indices) 1) eq :causal true)
    (indices)))
```

Count occurrences of the current token up to and including the current
position (causal):

```text
(program occurrence_count_so_far causal
  (selector_width
    (select (tokens) (tokens) eq :causal true)))
```

Inclusive prefix sum of position indices (uses the extension):

```text
(program prefix_index_sum causal
  (prefix_sum (indices)))
```

## Validation and tests

`parse_program(source)` parses a complete `(program ...)` form and calls
`Program.validate()` by default; `validate=False` returns the raw AST.
`parse_expression(source)` parses one expression without validation.
`ParseError` reports line/column for syntax errors. Parser source-size and
nesting bounds (1,000,000 characters and 256 nested expressions by default)
fail cleanly before Python recursion or memory limits. `Program.validate()`
checks name/mode/limits, node count, depth, integer literal bounds, body type,
and causal-mode compliance.

Unit tests in `tests/` cover scalar/sequence/selector typing, broadcasting,
numeric promotion, key/query orientation, empty-selection defaults at the
type/semantics level, causal propagation, selector logic, extension
reporting, resource-limit rejection, parser behavior (all primitives,
documented examples, literals, modes, causal flags, syntax errors and
parser/validation integration), interpreter semantics, runtime bounds,
randomized differential checks against independent references, causal prefix
invariance, and adversarial verifier cases (invalid programs, malformed
inputs, overflow, non-finite floats, dense-selector workspace and step
limits).

## Backend feasibility (milestone 3)

The v0.1 surface is not tied to a compiler backend.
`src/rasp_r1/backends/tracr_spike.py` provides a fail-closed Tracr capability
report, JSON-serializable execution plans and a differential conformance
harness.  Tracr/JAX/Haiku are not installed in the development environment, so
no compilation or compiled equivalence is claimed.  See
`docs/TRACR_FEASIBILITY.md` for the supported-subset expectations, numerical
contract, shape restrictions and the exact steps needed to resume with a
pinned Tracr stack.

## Future representation

The v0.1 AST is the bounded executable surface, not the final model IR.
Reusable modules, learned parameters, vector/tensor state and multiple compiler
backends will be introduced through versioned lower IRs and execution plans as
described in `docs/RESEARCH.md`. Those future layers do not change v0.1
semantics and are not implemented by the current parser/AST.