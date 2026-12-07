"""Static types for the RASP-R1 domain-specific language.

The DSL is *typed* and *causal-aware*.  Every sequence and selector type
carries a ``causal`` flag.  A causal value at position ``i`` may depend only
on input positions ``0 .. i``; a non-causal value may also depend on later
positions.  The flag is conservative: ``False`` means "may depend on the
future", not "definitely does".

Scalar types are ``bool``, ``int``, ``float`` and ``token``.  Tokens are
opaque categorical values; they support equality but no ordering or
arithmetic.  There is no implicit coercion from tokens/bools to numbers:
use ``indicator`` to turn a boolean into an integer explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ScalarKind(Enum):
    BOOL = "bool"
    INT = "int"
    FLOAT = "float"
    TOKEN = "token"


@dataclass(frozen=True)
class ScalarType:
    kind: ScalarKind

    def __str__(self) -> str:
        return self.kind.value


@dataclass(frozen=True)
class SequenceType:
    """A sequence of scalars, one per input position."""

    element: ScalarType
    causal: bool = True

    def __str__(self) -> str:
        suffix = "causal" if self.causal else "noncausal"
        return f"seq<{self.element}; {suffix}>"


@dataclass(frozen=True)
class SelectorType:
    """A boolean attention matrix over (query position, key position).

    A causal selector may have true entries only at key positions ``j <= i``
    for query position ``i``.
    """

    causal: bool = True

    def __str__(self) -> str:
        return "selector<causal>" if self.causal else "selector<noncausal>"


Type = ScalarType | SequenceType | SelectorType

BOOL = ScalarType(ScalarKind.BOOL)
INT = ScalarType(ScalarKind.INT)
FLOAT = ScalarType(ScalarKind.FLOAT)
TOKEN = ScalarType(ScalarKind.TOKEN)

NUMERIC_KINDS = frozenset({ScalarKind.INT, ScalarKind.FLOAT})


def is_numeric(scalar: ScalarType) -> bool:
    return scalar.kind in NUMERIC_KINDS


def promote_numeric(left: ScalarType, right: ScalarType) -> ScalarType | None:
    """Return the numeric promotion of two scalar types, if both numeric."""

    if not (is_numeric(left) and is_numeric(right)):
        return None
    if ScalarKind.FLOAT in (left.kind, right.kind):
        return FLOAT
    return INT


def comparable(left: ScalarType, right: ScalarType) -> bool:
    """Whether ``left == right``/``left != right`` is well typed."""

    if is_numeric(left) and is_numeric(right):
        return True
    return left.kind == right.kind and left.kind in (ScalarKind.BOOL, ScalarKind.TOKEN)


__all__ = [
    "BOOL",
    "FLOAT",
    "INT",
    "NUMERIC_KINDS",
    "ScalarKind",
    "ScalarType",
    "SequenceType",
    "SelectorType",
    "TOKEN",
    "Type",
    "comparable",
    "is_numeric",
    "promote_numeric",
]