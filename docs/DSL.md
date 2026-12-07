# RASP-R1 DSL specification (milestone 1)

Status: **implemented and locally tested** as an AST plus static type checker.
There is no parser or interpreter yet. Programs are constructed from the
immutable nodes in `src/rasp_r1/ast.py` and checked with
`rasp_r1.check_program`. This document is the normative grammar and semantics;
`src/rasp_r1/spec.py` holds the matching machine-readable limits and
standard-RASP/extension registry.

## 1. Design goals and non-goals

The language is a typed, bounded, causal core RASP with explicit extensions.
It is designed so that:

- generated programs can be parsed, type-checked and executed without
  arbitrary Python, `eval`, `exec`, imports, I/O, network or unbounded loops;
- causal programs are prefix invariant by construction: every selector entry
  `[q, k]` has `k <= q`, so output position `q` depends only on input
  positions `0..q`;
- resource use is statically bounded before execution;
- standard RASP primitives are distinguished from extensions, so later Tracr
  compilation and research claims do not silently assume standard semantics.

Non-goals for this milestone: parsing concrete syntax, executing programs,
training, Tracr compilation, learned/token-table parameters, and
natural-language probability semantics.

## 2. Types

```
scalar   := token | int | bool
sequence := Seq<scalar>
selector := Selector | Selector<full>
type     := scalar | sequence | selector
```

- `token` is an opaque symbol from a finite vocabulary. Token literals are
  non-empty printable strings of at most 64 characters with no leading or
  trailing whitespace. Tokens support equality only.
- `int` is a checked signed 32-bit integer in
  `[-2147483648, 2147483647]`. Arithmetic overflow is a verification error,
  never a wraparound.
- `bool` is `true` or `false`.
- `Seq<T>` is a finite sequence of scalars whose length is the input length
  `n`, with `0 <= n <= MAX_SEQUENCE_LENGTH` (4096). All sequences in one
  program have the same length.
- `Selector` is a boolean matrix over query/key positions. `Selector` (causal)
  may only contain entries with `k <= q`; `Selector<full>` may contain any
  entry and is only constructible in `full_sequence` mode.

## 3. Abstract grammar

The concrete syntax below is a documentation notation, not a parser grammar.
`IDENT` matches `[A-Za-z_][A-Za-z0-9_]*` and is at most 64 characters.

```
program   := "program" IDENT mode "{" statement* "return" expr "}"
mode      := ":causal" | ":full_sequence"
statement := "let" IDENT ":" type "=" expr

expr      := token_literal | int_literal | bool_literal
           | "tokens" | "indices" | IDENT
           | "map" "(" unary "," expr ")"
           | "sequence_map" "(" binary "," expr "," expr ")"
           | "select" "(" expr "," expr "," compare ["," "causal"|"," "full"] ")"
           | "aggregate" "(" expr "," expr "," reduction "," expr ")"
           | "selector_width" "(" expr ")"
           | "selector_not" "(" expr ")"
           | "selector_and" "(" expr "," expr ")"
           | "selector_or" "(" expr "," expr ")"

unary     := "identity" | "not" | "neg" | "abs"
binary    := "add" | "sub" | "mul" | "min" | "max"
           | "eq" | "ne" | "lt" | "le" | "gt" | "ge"
           | "and" | "or" | "xor"
compare   := "eq" | "ne" | "lt" | "le" | "gt" | "ge"
reduction := "sum" | "mean" | "max" | "min" | "first" | "last"
```

Structural rules:

- A program has 1..64 statements, ends with exactly one `return`, and contains
  only `let` statements before it.
- Bindings are unique and may only reference earlier bindings (no recursion,
  forward references, shadowing or mutation).
- The whole program has at most 256 AST nodes and nesting depth at most 32.
- `select` defaults to `causal`; `full` is legal only in `full_sequence` mode.

## 4. Typing rules

`map(f, x)` requires `x : Seq<T>` and returns `Seq<U>`:

| f | T | U |
|---|---|---|
| `identity` | any scalar | same |
| `not` | bool | bool |
| `neg`, `abs` | int | int |

`sequence_map(f, a, b)` requires at least one operand to be a sequence. A
scalar operand is broadcast to the sequence length (extension
`broadcast_scalar`). If both operands are sequences they must have the same
length at run time. Result is `Seq<U>`:

| f | operand scalars | U |
|---|---|---|
| `add`, `sub`, `mul`, `min`, `max` | int, int | int |
| `lt`, `le`, `gt`, `ge` | int, int | bool |
| `and`, `or`, `xor` | bool, bool | bool |
| `eq`, `ne` | T, T (same scalar type) | bool |

`select(query, key, pred, orientation)` requires
`query : Seq<T]`, `key : Seq<T]` with the same `T`. `eq`/`ne` accept any
scalar; `lt`/`le`/`gt`/`ge` require `T = int`. Result is `Selector` for
`causal` orientation and `Selector<full>` for `full` orientation.

`aggregate(selector, values, reduction, default)` requires a selector and
`values : Seq<T]`, and `default : T`. `sum`, `mean`, `max`, `min` require
`T = int`; `first` and `last` accept any scalar. Result is `Seq<T]`.

`selector_width(s)` requires a selector and returns `Seq<int>`. `selector_not`,
`selector_and` and `selector_or` require selectors with matching causal flags
and preserve that flag.

## 5. Semantics

For an input of length `n`, positions are `q, k in [0, n)`.

- `tokens[q]` is the input token at `q`; `indices[q] = q`.
- `map` and `sequence_map` are positionwise. Broadcast scalars are treated as
  constant sequences.
- `select(query, key, pred, causal)[q, k]` is
  `pred(query[q], key[k]) AND (k <= q)`. With `full` orientation the causal
  conjunct is omitted. Query is the first argument and key is the second;
  this orientation is part of the AST, not an implementation detail.
- `aggregate(s, values, reduction, default)[q]` reduces
  `[values[k] for k in 0..n if s[q, k]]` in ascending key order:
  - `sum`: checked integer sum;
  - `mean`: `trunc(sum / count)` toward zero;
  - `max` / `min`: greatest / least selected value;
  - `first` / `last`: first / last selected value in ascending key order;
  - empty selection: `default` for every reduction.
- `selector_width(s)[q]` is the number of `k` with `s[q, k]`.
- `selector_and` / `selector_or` are pointwise conjunction / disjunction.
  `selector_not` on a causal selector is the **causal complement**
  `not(s[q, k]) AND k <= q`, so it preserves prefix invariance. On a
  full-sequence selector it is ordinary complement.

### Edge-case requirements for the future interpreter

- Empty selections must return the explicit default, including for `mean`,
  `max`, `min`, `first` and `last`; `selector_width` returns 0.
- Duplicate tokens are ordinary values: `select(..., eq)` may select multiple
  keys, and `first`/`last` make the tie-breaking rule explicit.
- Boundary indices: `indices[0] = 0`; a causal selector at `q = 0` can only
  select `k = 0`; shifts that produce `-1` simply select nothing at `q = 0`.
- Integer arithmetic is checked. `mean` truncates toward zero. Division by
  zero cannot occur because empty selections use the default.
- Causal programs must satisfy prefix invariance: for every prefix length
  `m <= n`, running on the prefix of length `m` equals the first `m` outputs
  of running on the full input. This will be a randomized interpreter test.

## 6. Standard RASP versus extensions

`src/rasp_r1/spec.py` records provenance per primitive. Standard RASP
(Weiss et al., 2021): `tokens`, `indices`, `map`, `sequence_map`, `select`,
`aggregate` with mean, `selector_width`, selector logic, and comparisons.
Marked extensions/restrictions:

- `broadcast_scalar`: scalar operand broadcast in `sequence_map`;
- `aggregate_sum`, `aggregate_max`, `aggregate_min`, `aggregate_first`,
  `aggregate_last`: non-mean reductions;
- `explicit_default`: explicit empty-selection default instead of implicit 0;
- `causal_masking`: restriction to `k <= q` (a restriction, not an extension);
- `typed_scalars`: static token/int/bool typing;
- `bounded_integers`: checked 32-bit arithmetic.

Do not assume extensions compile to Tracr. Compilation is a later milestone
and must compare outputs on test cases.

## 7. Resource limits

| Limit | Value |
|---|---|
| statements per program | 64 |
| AST nodes per program | 256 |
| nesting depth | 32 |
| sequence length | 4096 |
| integer range | signed 32-bit, checked |
| token literal length | 64 |
| identifier length | 64 |

The interpreter milestone will additionally enforce step, selector-cell and
wall-clock budgets. No generated program may import, perform I/O, access the
network, loop without bound, or call arbitrary Python.

## 8. Examples

Copy tokens (standard `map`):

```
program copy :causal {
  let x : Seq<token> = map(identity, tokens)
  return x
}
```

Causal previous-index selector (standard `select`, explicit query/key):

```
program previous :causal {
  let prev : Seq<int] = sequence_map(sub, indices, 1)
  let s : Selector = select(prev, indices, eq, causal)
  return selector_width(s)
}
```

At position 0 the query is `-1`, so the selector row is empty and the width is
0; at position `q > 0` it selects exactly key `q - 1`.

Count earlier tokens equal to the current token (standard RASP plus explicit
default):

```
program induction_count :causal {
  let s : Selector = select(tokens, tokens, eq, causal)
  let w : Seq<int] = selector_width(s)
  return w
}
```

Full-sequence (non-causal) selection is rejected unless the program mode is
`full_sequence`:

```
program future :full_sequence {
  let s : Selector<full> = select(tokens, tokens, eq, full)
  return selector_width(s)
}
```

## 9. API sketch

```python
from rasp_r1 import *

program = Program(
    "previous",
    (
        Let("prev", SeqType(INT), SequenceMap(BinaryFunc.SUB, Indices(), IntLit(1))),
        Let(
            "s",
            SelectorType(causal=True),
            Select(Var("prev"), Indices(), CompareOp.EQ, causal=True),
        ),
        Return(SelectorWidth(Var("s"))),
    ),
)
checked = check_program(program)
assert checked.return_type == SeqType(INT)
```

Next milestone: parser, bounded interpreter and verifier with independent
reference functions and randomized causal/edge-case tests.