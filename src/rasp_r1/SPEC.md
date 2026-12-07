# Bounded causal RASP DSL — specification v0.1

Status: **normative for AST/type work (roadmap milestone 1)**. A parser and an
interpreter are not implemented yet. This document defines the language those
components must accept; it is not a claim that execution exists.

## 1. Scope and safety

The DSL is a small, typed, deterministic language for sequence-to-sequence
programs in the RASP family. Programs are data (an AST), never Python source.
Implementations must not use `eval`, `exec`, imports, reflection, I/O, network
access, unbounded loops, unrestricted lambda bodies, or arbitrary selector
matrices supplied by generated code.

All sequences have the input length `n`. `n` may be zero. Every operation is
total for every well-typed input, including empty selections and duplicate
tokens. Evaluation order does not affect results.

### Modes

A `Program` has an explicit mode:

- `causal`: position `i` may only observe key positions `j <= i`.
- `full`: every position may observe every key position.

Full-sequence and causal tasks are therefore separate programs; a causal
program must not silently become a full-sequence program. Define the
**visibility relation**:

```
visible(mode, i, j) = (j <= i)        if mode = causal
                      true            if mode = full
```

All selectors are subsets of `visible`. This is what guarantees causal prefix
invariance: for a causal program, output position `i` is unchanged when tokens
after `i` are replaced.

## 2. Types

| Type | Meaning |
| --- | --- |
| `int` | Exact integer in `[MIN_INT, MAX_INT]`. |
| `rat` | Exact rational number (numerator/denominator reduced). |
| `bool` | `false` or `true`. Not a numeric type. |
| `seq[T]` | Sequence of `n` values of scalar type `T`. |
| `selector` | Boolean `n x n` matrix; row `i` is query position, column `j` key position. |

`int` is promoted to `rat` when an operation mixes the two. There are no
implicit conversions from `bool` to numbers or from numbers to `bool`.

Every AST node has a static type. A well-typed `Program` must produce a
`seq[int]`, `seq[rat]`, or `seq[bool]`; a bare selector is not a task output.

## 3. Grammar

The concrete parser is future work. This is the abstract grammar, with
constructors corresponding one-to-one to `rasp_r1.dsl` nodes:

```
program        := Program(body, mode, name?)
mode           := causal | full

body           := tokens
               |  indices
               |  Const(int_literal | true | false)
               |  Map(unary_op, body)
               |  SequenceMap(binary_op, body, body)
               |  Select(body, body, predicate)        # key, query
               |  SelectorAnd(body, body)
               |  SelectorOr(body, body)
               |  SelectorNot(body)
               |  Aggregate(body, body)                # selector, value
               |  SelectorWidth(body)

unary_op       := neg | not
binary_op      := add | sub | mul | min | max
               |  eq | ne | lt | le | gt | ge
               |  and | or
predicate      := eq | ne | lt | le | gt | ge
```

`and`, `or`, and `not` in `SequenceMap`/`Map` operate on `seq[bool]`.
`SelectorAnd`, `SelectorOr`, and `SelectorNot` operate on selectors. They are
deliberately separate operations.

## 4. Static semantics

### 4.1 Leaves

- `tokens : seq[int]`. Runtime token IDs must be in `[0, MAX_INT]`; a task's
  vocabulary may impose a tighter bound.
- `indices : seq[int]`, with `indices[i] = i`.
- `Const(c) : seq[int]` when `c` is an integer, and `seq[bool]` when `c` is
  `true` or `false`. The scalar is broadcast to all `n` positions. A Python
  `bool` is not accepted as an integer constant.

### 4.2 Elementwise operations

- `Map(neg, seq[int]) : seq[int]`; `Map(neg, seq[rat]) : seq[rat]`.
- `Map(not, seq[bool]) : seq[bool]`.
- `SequenceMap(add|sub|mul|min|max, seq[T], seq[U]) : seq[V]` where `T` and
  `U` are numeric and `V` is their numeric join (`int` if both are `int`,
  otherwise `rat`).
- `SequenceMap(lt|le|gt|ge, seq[T], seq[U]) : seq[bool]`, with `T` and `U`
  numeric.
- `SequenceMap(eq|ne, seq[T], seq[U]) : seq[bool]` when both operands are
  numeric or both are `bool`.
- `SequenceMap(and|or, seq[bool], seq[bool]) : seq[bool]`.

No other operand combinations are valid. There is no division operator, so
exact arithmetic cannot fail because of a zero denominator.

### 4.3 Select and key/query orientation

`Select(key, query, predicate)` has type `selector` when `key` and `query` are
sequences and the predicate is defined for their element types. Ordering
predicates require numeric operands. `eq` and `ne` also accept two Boolean
sequences.

Entry semantics are explicit:

```
S[i, j] = visible(mode, i, j) and predicate(key[j], query[i])
```

- `i` is the **query row**, `j` is the **key column**.
- The first argument is `key`, the second is `query`.
- Causal mode masks `j > i` to false; it does not swap key and query.

Example ("previous token", causal): `Select(indices, SequenceMap(sub, indices,
Const(1)), eq)`. Row `i` selects key column `i-1`; row `0` selects nothing.

### 4.4 Selector logic

For `A : selector` and `B : selector`:

```
SelectorAnd(A, B)[i, j] = A[i, j] and B[i, j]
SelectorOr(A, B)[i, j]  = A[i, j] or B[i, j]
SelectorNot(A)[i, j]    = visible(mode, i, j) and not A[i, j]
```

`SelectorNot` is the complement **relative to the mode's visibility mask**.
In `full` mode this is ordinary complement. In `causal` mode it is the causal
complement, so it cannot reintroduce future positions. This relative-complement
behavior is an explicit causal extension, not standard RASP.

### 4.5 Aggregation and default behavior

`Aggregate(S, v)` requires `S : selector` and `v : seq[T]` with numeric `T`,
and returns `seq[rat]`:

```
width[i] = sum_j S[i, j]
A[i]     = (sum_j S[i, j] * v[j]) / width[i]   if width[i] > 0
           0                                    if width[i] = 0
```

Thus an empty selection has default value exact zero, matching standard RASP's
empty-aggregate convention. The default is not configurable in v0.1. A
weighted average is used (not a sum), and an integral result is still typed
`rat`; it is not implicitly narrowed to `int`.

`SelectorWidth(S)` requires `S : selector` and returns `seq[int]` with
`width[i]` as above.

## 5. Numeric semantics

- Integers are exact and bounded by `[MIN_INT, MAX_INT]`.
- Rationals are exact reduced fractions, never binary floating point. The
  implementation may use `fractions.Fraction`.
- Comparisons and equality use exact mathematical values; there is no NaN,
  infinity, signed zero, rounding mode, or tolerance.
- Runtime arithmetic on `int` must remain within bounds; a verifier must reject
  or classify out-of-range results rather than silently wrapping.
- `rat` values produced by aggregation have a denominator of at most the
  maximum input length and a numerator bounded by the value/width bounds.

## 6. Resource limits (v0.1)

| Limit | Value | Enforced by |
| --- | ---: | --- |
| `MAX_INPUT_LENGTH` | 4096 | Future interpreter/verifier |
| `MAX_AST_NODES` | 512 | `check_program` |
| `MAX_AST_DEPTH` | 64 | `check_program` |
| `MIN_INT` | -2147483648 | `check_program` for constants; runtime later |
| `MAX_INT` | 2147483647 | `check_program` for constants; runtime later |
| `MAX_NAME_LENGTH` | 128 | `check_program` |

A program must be validated before execution. Invalid types, modes, metadata,
or resource use are rejected, not repaired.

## 7. Standard RASP versus extensions

The core constructs `tokens`, `indices`, `Map`, `SequenceMap`, `Select`,
`Aggregate`, `SelectorWidth`, constants, comparisons, and Boolean selector
combinators correspond to standard RASP. The primitive set is intentionally
narrow and is a restriction, not a claim that other elementwise functions are
impossible in RASP.

Explicit extensions/restrictions in this project:

1. **Causal mode with a visibility mask** on every selector, including relative
   complement for `SelectorNot` (Tracr-style causal restriction, not original
   full-sequence RASP).
2. **Exact rational aggregation** rather than floating-point weighted averages,
   with a fixed empty-selection default of zero.
3. **Static scalar/sequence/selector types**, explicit program modes, and
   bounded AST/input resources. These are verifier-oriented restrictions.
4. **`min`, `max`, and `neg` primitives** as named representatives of the
   elementwise functions RASP permits; they do not change expressiveness.

## 8. Required future verifier properties

The interpreter and randomized tests must cover at least:

- causal prefix invariance for every causal operator;
- full-mode behavior separately from causal mode;
- empty selections (aggregation default and zero width), `n = 0`, and `n = 1`;
- duplicate tokens and repeated keys, including all-true/all-false selectors;
- boundary indices (`0`, `n-1`, and attempted out-of-range access);
- exact integer/rational semantics and type-directed rejection;
- AST depth/node limits and input-length limits;
- independent reference implementations and held-out randomized programs,
  plus adversarial attempts to smuggle Python or future information.

## 9. Non-goals for v0.1

No parser, interpreter, Tracr compiler, learned parameters, function
definitions, recursion, loops, lambda bodies, mutable state, dynamic shapes,
imports, file/network access, probabilistic operations, or implicit execution
of generated Python. Those require separate review and, where applicable,
owner authorization.