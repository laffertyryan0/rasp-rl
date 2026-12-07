"""RASP-R1: typed causal RASP DSL, AST and static type checker.

The parser, bounded interpreter, verifier and benchmark are later
milestones.  See ``docs/DSL.md`` for the language specification.
"""

from . import ast, checker, errors, spec, types
from .ast import (
    Aggregate,
    BoolLit,
    Expr,
    Indices,
    IntLit,
    Let,
    Map,
    Node,
    Program,
    Return,
    Select,
    SelectorAnd,
    SelectorNot,
    SelectorOr,
    SelectorWidth,
    SequenceMap,
    Stmt,
    TokenLit,
    Tokens,
    Var,
)
from .checker import CheckedProgram, check_program, infer_type
from .errors import DSLError, TypeCheckError, ValidationError
from .spec import (
    MAX_EXPRESSION_NODES,
    MAX_NESTING_DEPTH,
    MAX_SEQUENCE_LENGTH,
    MAX_STATEMENTS,
    BinaryFunc,
    CompareOp,
    Mode,
    Reduction,
    UnaryFunc,
)
from .types import BOOL, INT, TOKEN, ScalarType, SelectorType, SeqType, ValueType

__all__ = [
    "Aggregate",
    "BOOL",
    "BinaryFunc",
    "BoolLit",
    "CheckedProgram",
    "CompareOp",
    "DSLError",
    "Expr",
    "INT",
    "Indices",
    "IntLit",
    "Let",
    "MAX_EXPRESSION_NODES",
    "MAX_NESTING_DEPTH",
    "MAX_SEQUENCE_LENGTH",
    "MAX_STATEMENTS",
    "Map",
    "Mode",
    "Node",
    "Program",
    "Reduction",
    "Return",
    "ScalarType",
    "Select",
    "SelectorAnd",
    "SelectorNot",
    "SelectorOr",
    "SelectorType",
    "SelectorWidth",
    "SeqType",
    "SequenceMap",
    "Stmt",
    "TOKEN",
    "TypeCheckError",
    "TokenLit",
    "Tokens",
    "UnaryFunc",
    "ValidationError",
    "ValueType",
    "Var",
    "ast",
    "check_program",
    "checker",
    "errors",
    "infer_type",
    "spec",
    "types",
]

__version__ = "0.1.0"