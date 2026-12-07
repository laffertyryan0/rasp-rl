"""Static types for the RASP-R1 DSL.

The type system is deliberately small: three scalar types (``token``,
``int``, ``bool``), sequences of scalars, and selectors.  Selectors carry a
``causal`` flag so that causal prefix invariance can be checked statically.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TypeAlias


class ScalarKind(str, Enum):
    TOKEN = "token"
    INT = "int"
    BOOL = "bool"


@dataclass(frozen=True)
class ScalarType:
    kind: ScalarKind

    def __str__(self) -> str:
        return self.kind.value


TOKEN = ScalarType(ScalarKind.TOKEN)
INT = ScalarType(ScalarKind.INT)
BOOL = ScalarType(ScalarKind.BOOL)


@dataclass(frozen=True)
class SeqType:
    element: ScalarType

    def __post_init__(self) -> None:
        if not isinstance(self.element, ScalarType):
            raise TypeError(f"sequence element must be a scalar type, got {self.element!r}")

    def __str__(self) -> str:
        return f"Seq<{self.element}>"


@dataclass(frozen=True)
class SelectorType:
    causal: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.causal, bool):
            raise TypeError(f"selector causal flag must be bool, got {self.causal!r}")

    def __str__(self) -> str:
        return "Selector" if self.causal else "Selector<full>"


ValueType: TypeAlias = ScalarType | SeqType | SelectorType

SCALAR_TYPES = (TOKEN, INT, BOOL)


def is_scalar(value: object) -> bool:
    return isinstance(value, ScalarType)


def is_sequence(value: object) -> bool:
    return isinstance(value, SeqType)


def is_selector(value: object) -> bool:
    return isinstance(value, SelectorType)


def is_value_type(value: object) -> bool:
    return isinstance(value, (ScalarType, SeqType, SelectorType))


def scalar_name(value: ScalarType) -> str:
    return value.kind.value