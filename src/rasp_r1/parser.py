"""Bounded S-expression parser for the RASP-R1 DSL.

The parser consumes the grammar recorded in :data:`rasp_r1.spec.GRAMMAR` and
builds the frozen AST from :mod:`rasp_r1.ast`.  It never evaluates source
text: there is no ``eval``/``exec``, no imports, and no arbitrary Python
objects.  String literals are decoded with :mod:`json`, which accepts only
JSON string escapes.

Parsing and static validation are separate concerns.  ``parse_program``
validates by default so callers get a well-typed, bounds-checked program;
pass ``validate=False`` to inspect a raw parse.  Syntax errors raise
:class:`ParseError`, a :class:`~rasp_r1.ast.DSLError` subclass.
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass

from .ast import (
    Aggregate,
    BinaryFunction,
    DSLError,
    Expr,
    Indices,
    Literal,
    Map,
    Mode,
    Predicate,
    PrefixSum,
    Program,
    Select,
    SelectorAnd,
    SelectorNot,
    SelectorOr,
    SelectorWidth,
    SequenceMap,
    Tokens,
    UnaryFunction,
)

MAX_SOURCE_CHARS = 1_000_000
DEFAULT_MAX_NESTING = 256

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*\Z")
_INT_RE = re.compile(r"[+-]?[0-9]+\Z")
_FLOAT_RE = re.compile(
    r"[+-]?(?:"
    r"(?:[0-9]+\.[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
    r"|[0-9]+[eE][+-]?[0-9]+"
    r")\Z"
)


class ParseError(DSLError):
    """The source is not a valid RASP-R1 S-expression."""


@dataclass(frozen=True)
class Token:
    """One lexical token with a 1-based source location."""

    kind: str  # "lparen" | "rparen" | "atom" | "string"
    value: str
    line: int
    column: int


def tokenize(source: str) -> list[Token]:
    """Tokenize ``source`` without evaluating it.

    Parentheses, quoted strings and bare atoms are the only lexical forms.
    Whitespace separates tokens.  Quoted strings use JSON string syntax and
    may not contain literal newlines.
    """

    if not isinstance(source, str):
        raise ParseError(f"source must be a string, got {type(source).__name__}")
    if len(source) > MAX_SOURCE_CHARS:
        raise ParseError(
            f"source is {len(source)} characters, limit is {MAX_SOURCE_CHARS}"
        )

    tokens: list[Token] = []
    index = 0
    line = 1
    column = 1
    length = len(source)

    while index < length:
        char = source[index]
        if char in " \t\r\n":
            if char == "\n":
                line += 1
                column = 1
            else:
                column += 1
            index += 1
            continue
        if char == "(":
            tokens.append(Token("lparen", "(", line, column))
            index += 1
            column += 1
            continue
        if char == ")":
            tokens.append(Token("rparen", ")", line, column))
            index += 1
            column += 1
            continue
        if char == '"':
            start_line, start_column = line, column
            end = index + 1
            escaped = False
            while end < length:
                current = source[end]
                if current in "\r\n":
                    raise ParseError(
                        f"line {start_line}, column {start_column}: "
                        "unterminated string literal"
                    )
                if escaped:
                    escaped = False
                elif current == "\\":
                    escaped = True
                elif current == '"':
                    break
                end += 1
            if end >= length:
                raise ParseError(
                    f"line {start_line}, column {start_column}: "
                    "unterminated string literal"
                )
            raw = source[index : end + 1]
            try:
                value = json.loads(raw)
            except ValueError as exc:
                raise ParseError(
                    f"line {start_line}, column {start_column}: "
                    f"invalid string literal: {exc}"
                ) from exc
            tokens.append(Token("string", value, start_line, start_column))
            column += end + 1 - index
            index = end + 1
            continue

        start = index
        start_column = column
        while index < length and source[index] not in ' \t\r\n()"':
            index += 1
        if start == index:
            raise ParseError(
                f"line {line}, column {column}: unexpected character {char!r}"
            )
        tokens.append(
            Token("atom", source[start:index], line, start_column)
        )
        column += index - start

    return tokens


def _describe(token: Token) -> str:
    if token.kind == "string":
        return f"string {token.value!r}"
    return repr(token.value)


def _atom_literal(token: Token) -> bool | int | float | None:
    """Return the literal value of an atom token, or ``None`` if it is not one."""

    text = token.value
    if text == "true":
        return True
    if text == "false":
        return False
    if _INT_RE.fullmatch(text):
        try:
            return int(text)
        except ValueError as exc:
            raise ParseError(
                f"line {token.line}, column {token.column}: "
                f"invalid integer literal {text!r}: {exc}"
            ) from exc
    if _FLOAT_RE.fullmatch(text):
        value = float(text)
        if not math.isfinite(value):
            raise ParseError(
                f"line {token.line}, column {token.column}: "
                "float literals must be finite"
            )
        return value
    return None


class Parser:
    """Recursive-descent parser over :func:`tokenize` output."""

    def __init__(self, source: str, *, max_nesting: int = DEFAULT_MAX_NESTING):
        if (
            not isinstance(max_nesting, int)
            or isinstance(max_nesting, bool)
            or max_nesting <= 0
        ):
            raise ValueError(f"max_nesting must be a positive integer, got {max_nesting!r}")
        self._tokens = tokenize(source)
        self._position = 0
        self._max_nesting = max_nesting

    def _peek(self) -> Token | None:
        if self._position >= len(self._tokens):
            return None
        return self._tokens[self._position]

    def _pop(self) -> Token:
        token = self._peek()
        if token is None:
            raise ParseError("unexpected end of input")
        self._position += 1
        return token

    def _fail(self, message: str, token: Token | None = None) -> None:
        if token is not None:
            message = f"line {token.line}, column {token.column}: {message}"
        raise ParseError(message)

    def _expect(self, kind: str) -> Token:
        token = self._peek()
        if token is None:
            self._fail(f"unexpected end of input; expected {kind}")
        if token.kind != kind:
            self._fail(f"expected {kind}, got {_describe(token)}", token)
        self._position += 1
        return token

    def _expect_end(self) -> None:
        token = self._peek()
        if token is not None:
            self._fail(f"unexpected trailing input {_describe(token)}", token)

    def _accept_atom(self, value: str) -> Token | None:
        token = self._peek()
        if token is not None and token.kind == "atom" and token.value == value:
            self._position += 1
            return token
        return None

    def parse(self) -> Program:
        """Parse a complete ``(program ...)`` form."""

        try:
            return self._parse_program()
        except RecursionError as exc:
            raise ParseError("expression nesting is too deep") from exc

    def parse_expression_only(self) -> Expr:
        """Parse one expression followed by end of input."""

        try:
            expression = self._parse_expr(0)
        except RecursionError as exc:
            raise ParseError("expression nesting is too deep") from exc
        self._expect_end()
        return expression

    def _parse_program(self) -> Program:
        self._expect("lparen")
        operator = self._expect("atom")
        if operator.value != "program":
            self._fail(
                f"expected 'program' form, got {operator.value!r}", operator
            )
        name_token = self._expect("atom")
        if not _IDENT_RE.fullmatch(name_token.value):
            self._fail(
                f"invalid program name {name_token.value!r}; expected "
                "[A-Za-z_][A-Za-z0-9_-]*",
                name_token,
            )

        mode = Mode.CAUSAL
        mode_token = self._peek()
        if (
            mode_token is not None
            and mode_token.kind == "atom"
            and mode_token.value in ("causal", "full_sequence")
        ):
            self._position += 1
            mode = Mode.CAUSAL if mode_token.value == "causal" else Mode.FULL_SEQUENCE

        body = self._parse_expr(0)
        self._expect("rparen")
        self._expect_end()
        return Program(name_token.value, body, mode=mode)

    def _parse_expr(self, nesting: int) -> Expr:
        if nesting > self._max_nesting:
            self._fail(
                f"expression nesting exceeds parser limit {self._max_nesting}"
            )
        token = self._peek()
        if token is None:
            self._fail("unexpected end of input; expected expression")
        if token.kind == "atom":
            self._position += 1
            literal = _atom_literal(token)
            if literal is None:
                self._fail(f"expected expression, got {token.value!r}", token)
            return Literal(literal)
        if token.kind == "string":
            self._position += 1
            return Literal(token.value)
        if token.kind == "rparen":
            self._fail("unexpected ')'", token)
        if token.kind != "lparen":
            self._fail(f"expected expression, got {_describe(token)}", token)

        self._position += 1
        operator_token = self._peek()
        if operator_token is None:
            self._fail("unexpected end of input; expected primitive name")
        if operator_token.kind != "atom":
            self._fail(
                f"expected primitive name, got {_describe(operator_token)}",
                operator_token,
            )
        operator = operator_token.value
        self._position += 1

        if operator in ("tokens", "indices"):
            self._expect("rparen")
            return Tokens() if operator == "tokens" else Indices()
        if operator == "map":
            function = self._parse_unary_function()
            operand = self._parse_expr(nesting + 1)
            self._expect("rparen")
            return Map(function, operand)
        if operator == "sequence_map":
            function = self._parse_binary_function()
            left = self._parse_expr(nesting + 1)
            right = self._parse_expr(nesting + 1)
            self._expect("rparen")
            return SequenceMap(function, left, right)
        if operator == "select":
            keys = self._parse_expr(nesting + 1)
            queries = self._parse_expr(nesting + 1)
            predicate = self._parse_predicate()
            causal = True
            if self._accept_atom(":causal") is not None:
                causal = self._parse_bool()
            self._expect("rparen")
            return Select(keys, queries, predicate, causal=causal)
        if operator == "aggregate":
            selector = self._parse_expr(nesting + 1)
            values = self._parse_expr(nesting + 1)
            self._expect("rparen")
            return Aggregate(selector, values)
        if operator == "selector_width":
            selector = self._parse_expr(nesting + 1)
            self._expect("rparen")
            return SelectorWidth(selector)
        if operator == "selector_and":
            left = self._parse_expr(nesting + 1)
            right = self._parse_expr(nesting + 1)
            self._expect("rparen")
            return SelectorAnd(left, right)
        if operator == "selector_or":
            left = self._parse_expr(nesting + 1)
            right = self._parse_expr(nesting + 1)
            self._expect("rparen")
            return SelectorOr(left, right)
        if operator == "selector_not":
            selector = self._parse_expr(nesting + 1)
            self._expect("rparen")
            return SelectorNot(selector)
        if operator == "prefix_sum":
            values = self._parse_expr(nesting + 1)
            self._expect("rparen")
            return PrefixSum(values)

        self._fail(f"unknown primitive {operator!r}", operator_token)
        raise AssertionError("unreachable")

    def _parse_unary_function(self) -> UnaryFunction:
        token = self._expect("atom")
        try:
            return UnaryFunction(token.value)
        except ValueError:
            valid = ", ".join(function.value for function in UnaryFunction)
            self._fail(
                f"unknown unary function {token.value!r}; expected one of {valid}",
                token,
            )
            raise AssertionError("unreachable")

    def _parse_binary_function(self) -> BinaryFunction:
        token = self._expect("atom")
        try:
            return BinaryFunction(token.value)
        except ValueError:
            valid = ", ".join(function.value for function in BinaryFunction)
            self._fail(
                f"unknown binary function {token.value!r}; expected one of {valid}",
                token,
            )
            raise AssertionError("unreachable")

    def _parse_predicate(self) -> Predicate:
        token = self._expect("atom")
        try:
            return Predicate(token.value)
        except ValueError:
            valid = ", ".join(predicate.value for predicate in Predicate)
            self._fail(
                f"unknown predicate {token.value!r}; expected one of {valid}",
                token,
            )
            raise AssertionError("unreachable")

    def _parse_bool(self) -> bool:
        token = self._expect("atom")
        if token.value == "true":
            return True
        if token.value == "false":
            return False
        self._fail(f"expected true or false, got {token.value!r}", token)
        raise AssertionError("unreachable")


def parse_program(
    source: str,
    *,
    validate: bool = True,
    max_nesting: int = DEFAULT_MAX_NESTING,
) -> Program:
    """Parse ``source`` into a :class:`~rasp_r1.ast.Program`.

    By default the program is statically validated (types, causal mode,
    resource limits).  Pass ``validate=False`` to obtain the raw AST.
    """

    program = Parser(source, max_nesting=max_nesting).parse()
    if validate:
        program.validate()
    return program


def parse_expression(
    source: str,
    *,
    max_nesting: int = DEFAULT_MAX_NESTING,
) -> Expr:
    """Parse a single expression followed by end of input (no validation)."""

    return Parser(source, max_nesting=max_nesting).parse_expression_only()


__all__ = [
    "DEFAULT_MAX_NESTING",
    "MAX_SOURCE_CHARS",
    "ParseError",
    "Parser",
    "Token",
    "parse_expression",
    "parse_program",
    "tokenize",
]