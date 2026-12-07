"""Machine-readable summary of the RASP-R1 DSL specification.

The human-readable grammar, semantics and bounds live in ``docs/DSL.md``.
This module keeps the primitive inventory and standard-RASP/extension
classification in one place so tests and future parsers can check them.
"""

from __future__ import annotations

from dataclasses import dataclass

from .ast import DSL_VERSION


@dataclass(frozen=True)
class PrimitiveSpec:
    name: str
    category: str
    standard_rasp: bool
    summary: str


PRIMITIVES: tuple[PrimitiveSpec, ...] = (
    PrimitiveSpec("literal", "scalar", True, "bool/int/float/token constant"),
    PrimitiveSpec("tokens", "sequence", True, "input token sequence"),
    PrimitiveSpec("indices", "sequence", True, "position sequence [0, 1, ...]"),
    PrimitiveSpec("map", "scalar/sequence", True, "elementwise neg/not/indicator"),
    PrimitiveSpec(
        "sequence_map",
        "scalar/sequence",
        True,
        "elementwise arithmetic, comparison and boolean logic with broadcasting",
    ),
    PrimitiveSpec(
        "select",
        "selector",
        True,
        "selector from keys/queries and a comparison, optionally causal-masked",
    ),
    PrimitiveSpec(
        "aggregate",
        "sequence",
        True,
        "selector-weighted average of a numeric sequence, default 0.0",
    ),
    PrimitiveSpec("selector_width", "sequence", True, "visible key count per query"),
    PrimitiveSpec("selector_and", "selector", True, "selector intersection"),
    PrimitiveSpec("selector_or", "selector", True, "selector union"),
    PrimitiveSpec(
        "selector_not",
        "selector",
        True,
        "full-matrix selector complement (therefore non-causal)",
    ),
    PrimitiveSpec(
        "prefix_sum",
        "sequence",
        False,
        "RASP-R1 extension: inclusive prefix sum of a numeric sequence",
    ),
)

PRIMITIVE_BY_NAME = {primitive.name: primitive for primitive in PRIMITIVES}

STANDARD_PRIMITIVES = tuple(p.name for p in PRIMITIVES if p.standard_rasp)
EXTENSION_PRIMITIVES = tuple(p.name for p in PRIMITIVES if not p.standard_rasp)

# EBNF for the future parser.  Expressions are written in a prefix-free
# S-expression-like form so the grammar stays unambiguous and easy to bound.
GRAMMAR = r"""
program     = "(program", IDENT, [ "causal" | "full_sequence" ], expr, ")" ;
expr        = literal | tokens | indices | map | sequence_map
            | select | aggregate | selector_width
            | selector_and | selector_or | selector_not | prefix_sum ;
literal     = BOOL | INT | FLOAT | STRING ;
tokens      = "(tokens)" ;
indices     = "(indices)" ;
map         = "(map", unary_fn, expr, ")" ;
sequence_map= "(sequence_map", binary_fn, expr, expr, ")" ;
select      = "(select", expr, expr, predicate, [ ":causal", BOOL ], ")" ;
aggregate   = "(aggregate", expr, expr, ")" ;
selector_width = "(selector_width", expr, ")" ;
selector_and= "(selector_and", expr, expr, ")" ;
selector_or = "(selector_or", expr, expr, ")" ;
selector_not= "(selector_not", expr, ")" ;
prefix_sum  = "(prefix_sum", expr, ")" ;
unary_fn    = "neg" | "not" | "indicator" ;
binary_fn   = "add" | "sub" | "mul" | "eq" | "ne" | "lt" | "le"
            | "gt" | "ge" | "and" | "or" ;
predicate   = "eq" | "ne" | "lt" | "le" | "gt" | "ge" ;
"""


__all__ = [
    "DSL_VERSION",
    "EXTENSION_PRIMITIVES",
    "GRAMMAR",
    "PRIMITIVES",
    "PRIMITIVE_BY_NAME",
    "PrimitiveSpec",
    "STANDARD_PRIMITIVES",
]