"""Fast SBML infix expression to C translation without SymPy."""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum, auto

from stochmod.model_spec import ModelSpec

_TOKEN_RE = re.compile(
    r"state\[\d+\]|compartments\[\d+\]|params\[\d+\]"
    r"|\d+(?:\.\d+)?(?:[eE][+-]?\d+)?"
    r"|[()+\-*/^]"
)


class _Kind(Enum):
    NUMBER = auto()
    IDENT = auto()
    OP = auto()
    LPAREN = auto()
    RPAREN = auto()


@dataclass
class _Token:
    kind: _Kind
    value: str


def _tokenize(expr: str) -> list[_Token]:
    pos = 0
    tokens: list[_Token] = []
    while pos < len(expr):
        if expr[pos].isspace():
            pos += 1
            continue
        match = _TOKEN_RE.match(expr, pos)
        if not match:
            raise ValueError(f"Unsupported syntax near: {expr[pos : pos + 24]!r}")
        text = match.group(0)
        if text == "(":
            kind = _Kind.LPAREN
        elif text == ")":
            kind = _Kind.RPAREN
        elif text in {"+", "-", "*", "/", "^"}:
            kind = _Kind.OP
        elif text[0].isdigit():
            kind = _Kind.NUMBER
        else:
            kind = _Kind.IDENT
        tokens.append(_Token(kind, text))
        pos = match.end()
    return tokens


class _Parser:
    def __init__(self, tokens: list[_Token]) -> None:
        self.tokens = tokens
        self.pos = 0

    def _peek(self) -> _Token | None:
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def _consume(self) -> _Token:
        token = self.tokens[self.pos]
        self.pos += 1
        return token

    def parse(self) -> str:
        expr = self._parse_expr()
        if self.pos != len(self.tokens):
            raise ValueError("Trailing tokens in expression")
        return expr

    def _parse_expr(self) -> str:
        left = self._parse_term()
        while (tok := self._peek()) is not None and tok.kind == _Kind.OP and tok.value in {"+", "-"}:
            self._consume()
            right = self._parse_term()
            left = f"({left} {tok.value} {right})"
        return left

    def _parse_term(self) -> str:
        left = self._parse_power()
        while (tok := self._peek()) is not None and tok.kind == _Kind.OP and tok.value in {"*", "/"}:
            self._consume()
            right = self._parse_power()
            left = f"({left} {tok.value} {right})"
        return left

    def _parse_power(self) -> str:
        left = self._parse_unary()
        if (tok := self._peek()) is not None and tok.kind == _Kind.OP and tok.value == "^":
            self._consume()
            right = self._parse_power()
            return f"pow({left}, {right})"
        return left

    def _parse_unary(self) -> str:
        tok = self._peek()
        if tok is not None and tok.kind == _Kind.OP and tok.value in {"+", "-"}:
            self._consume()
            if tok.value == "+":
                return self._parse_unary()
            return f"(-{self._parse_unary()})"
        return self._parse_atom()

    def _parse_atom(self) -> str:
        tok = self._peek()
        if tok is None:
            raise ValueError("Unexpected end of expression")
        if tok.kind in {_Kind.NUMBER, _Kind.IDENT}:
            self._consume()
            return tok.value
        if tok.kind == _Kind.LPAREN:
            self._consume()
            expr = self._parse_expr()
            if (close := self._peek()) is None or close.kind != _Kind.RPAREN:
                raise ValueError("Missing closing parenthesis")
            self._consume()
            return f"({expr})"
        raise ValueError(f"Unexpected token: {tok.value}")


def build_entity_to_c(spec: ModelSpec) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for i, sid in enumerate(spec.species_ids):
        mapping[sid] = f"state[{i}]"
    for i, pid in enumerate(spec.parameter_ids):
        mapping[pid] = f"params[{i}]"
    for i, cid in enumerate(spec.compartment_ids):
        mapping[cid] = f"compartments[{i}]"
    return mapping


_ENTITY_TOKEN_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")


def substitute_entity_ids(expr_str: str, entity_to_c: dict[str, str]) -> str:
    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        return entity_to_c.get(token, token)

    return _ENTITY_TOKEN_RE.sub(_replace, expr_str)


def sbml_expr_to_c(expr_str: str, entity_to_c: dict[str, str]) -> str:
    """Translate an SBML L3 propensity string directly to a C arithmetic expression."""
    substituted = substitute_entity_ids(expr_str, entity_to_c)
    tokens = _tokenize(substituted)
    return _Parser(tokens).parse()
