#!/usr/bin/env python3
"""Structural parser and AST transformations for FASTEXPR expressions.

Why a parser instead of regexes: downstream analysis needs the syntax tree,
not the raw string. Regex extraction cannot distinguish an assignment target
from a call argument, cannot see that ``eps`` is a bound local variable, and
cannot tell when two expressions differ only in numeric constants.

What the tree provides:

* **Exact field sets.** Locals bound by ``a = ...`` are excluded automatically
  rather than misclassified as unknown fields.
* **Skeletons.** Replacing every field with ``F`` and every literal with ``L``
  produces a structural key so parameter variants of the same construction are
  detected without pairwise PnL calls.
* **Composition.** Scaling a subtree, substituting one field family for another,
  or splicing subexpressions operates on parsed nodes rather than substrings.

Nothing in this module hard-codes BRAIN field or operator names.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = [
    "ParseError",
    "canonical",
    "Node",
    "Number",
    "String",
    "Field",
    "Call",
    "BinOp",
    "UnaryOp",
    "Ternary",
    "Program",
    "Annotation",
    "parse",
    "parse_program",
    "skeleton",
    "field_names",
    "is_named_literal",
    "numeric_value",
    "operator_names",
    "map_children",
    "rewrite_node",
    "additive_terms",
    "substitute",
    "map_fields",
    "find_matching_paren",
    "split_top_level_spans",
    "call_argument_spans",
]

_NAMED_LITERALS = frozenset({"true", "false", "nan", "inf", "null", "none"})


def is_named_literal(name: str) -> bool:
    """Return whether a bare identifier is a case-insensitive literal."""
    return name.lower() in _NAMED_LITERALS


def numeric_value(node, *, allow_unary_plus: bool = False) -> float | None:
    """Return the float value of a numeric literal node, or ``None``.

    Evaluates bare :class:`Number` nodes and chained :class:`UnaryOp` sign
    prefixes iteratively. Prefix ``"-"`` flips the sign; prefix ``"+"`` is
    skipped only when ``allow_unary_plus`` is true. Returns ``None`` for any
    other node or an unparseable numeric literal.
    """
    sign = 1
    while isinstance(node, UnaryOp):
        if node.op == "-":
            sign = -sign
        elif allow_unary_plus and node.op == "+":
            pass
        else:
            return None
        node = node.operand
    if isinstance(node, Number):
        try:
            return sign * float(node.text)
        except ValueError:
            return None
    return None


class ParseError(ValueError):
    """Raised for input this grammar cannot read, with the offending offset."""

    def __init__(self, message, expression, offset):
        window = expression[max(0, offset - 24): offset + 24]
        caret = " " * min(offset, 24) + "^"
        super().__init__(f"{message} at offset {offset}\n  {window}\n  {caret}")
        self.offset = offset


# --------------------------------------------------------------------------- tree


@dataclass(frozen=True)
class Node:
    """Base class. Every node renders back to FASTEXPR with :meth:`render`."""

    def render(self, parent_precedence: int = 0) -> str:  # pragma: no cover - abstract
        raise NotImplementedError

    def walk(self):
        yield self


@dataclass(frozen=True)
class Number(Node):
    """A numeric literal, kept as written so 0.50 renders as 0.50."""

    text: str

    def render(self, parent_precedence: int = 0) -> str:
        return self.text


@dataclass(frozen=True)
class String(Node):
    """A quoted literal, quotes included; never interpreted."""

    text: str  # includes the surrounding quotes as written

    def render(self, parent_precedence: int = 0) -> str:
        return self.text


@dataclass(frozen=True)
class Field(Node):
    """A bare identifier: a datafield, unless the program binds it."""

    name: str

    def render(self, parent_precedence: int = 0) -> str:
        return self.name


@dataclass(frozen=True)
class Call(Node):
    """``name(args..., key=value)``; the only node that can be an operator."""

    name: str
    args: tuple = ()
    kwargs: tuple = ()  # ((key, Node), ...) so the node stays hashable

    def render(self, parent_precedence: int = 0) -> str:
        parts = [arg.render() for arg in self.args]
        parts += [f"{key}={value.render()}" for key, value in self.kwargs]
        return f"{self.name}({', '.join(parts)})"

    def walk(self):
        yield self
        for child in self.args:
            yield from child.walk()
        for _key, value in self.kwargs:
            yield from value.walk()


_PRECEDENCE = {
    "||": 1,
    "&&": 2,
    "==": 3, "!=": 3, "<": 3, ">": 3, "<=": 3, ">=": 3,
    "+": 4, "-": 4,
    "*": 5, "/": 5,
    "^": 7,
}


@dataclass(frozen=True)
class BinOp(Node):
    """A binary operator; precedence lives in _PRECEDENCE, not in the tree."""

    op: str
    left: Node
    right: Node

    def render(self, parent_precedence: int = 0) -> str:
        precedence = _PRECEDENCE[self.op]
        right_prec = precedence + (1 if self.op in {"-", "/"} else 0)
        text = f"{self.left.render(precedence)} {self.op} {self.right.render(right_prec)}"
        return f"({text})" if precedence < parent_precedence else text

    def walk(self):
        yield self
        yield from self.left.walk()
        yield from self.right.walk()


@dataclass(frozen=True)
class UnaryOp(Node):
    """Prefix ``-`` or ``!``, applied to one subtree."""

    op: str
    operand: Node

    def render(self, parent_precedence: int = 0) -> str:
        inner = self.operand.render(6)
        text = f"{self.op}{inner}"
        return f"({text})" if 6 < parent_precedence else text

    def walk(self):
        yield self
        yield from self.operand.walk()


@dataclass(frozen=True)
class Ternary(Node):
    """``cond ? a : b``. FASTEXPR rarely needs it; the parser accepts it anyway."""

    condition: Node
    when_true: Node
    when_false: Node

    def render(self, parent_precedence: int = 0) -> str:
        return f"{self.condition.render(1)} ? {self.when_true.render()} : {self.when_false.render()}"

    def walk(self):
        yield self
        yield from self.condition.walk()
        yield from self.when_true.walk()
        yield from self.when_false.walk()


@dataclass(frozen=True)
class Annotation(Node):
    """A pragma: ``@name(k=v, ...)``. Metadata for tooling, never for the engine.

    Annotations compile away -- the simulator never sees them -- so they can carry
    intent ("this leg is the carrier"), derivation requests ("ablate this leg") and
    provenance without changing what is measured.
    """

    name: str
    args: tuple = ()
    kwargs: tuple = ()

    def render(self, parent_precedence: int = 0) -> str:
        parts = [value.render() for value in self.args]
        parts += [f"{key}={value.render()}" for key, value in self.kwargs]
        return f"@{self.name}({', '.join(parts)})"

    def walk(self):
        yield self


@dataclass(frozen=True)
class Program(Node):
    """``assignments`` precede ``signal``; ``signal`` may be None if it is missing."""

    assignments: tuple = ()  # ((name, Node), ...)
    signal: object = None
    annotations: tuple = ()  # (Annotation, ...)

    def render(self, parent_precedence: int = 0) -> str:
        """The expression the simulator sees: annotations are compile-time only."""
        chunks = [f"{name} = {value.render()}" for name, value in self.assignments]
        if self.signal is not None:
            chunks.append(self.signal.render())
        return ";\n".join(chunks)

    def render_source(self) -> str:
        """Everything, annotations included -- what a human wrote."""
        chunks = [note.render() for note in self.annotations]
        body = self.render()
        if body:
            chunks.append(body)
        return "\n".join(chunks)

    def walk(self):
        yield self
        for _name, value in self.assignments:
            yield from value.walk()
        if self.signal is not None:
            yield from self.signal.walk()


# ------------------------------------------------------------------------ scanner

_TOKEN = re.compile(
    r"""
    (?P<space>\s+)
  | (?P<number>\d+\.\d*(?:[eE][+-]?\d+)?|\.\d+(?:[eE][+-]?\d+)?|\d+(?:[eE][+-]?\d+)?)
  | (?P<string>"[^"]*"|'[^']*')
  | (?P<ident>[A-Za-z_][A-Za-z0-9_]*)
  | (?P<op><=|>=|==|!=|&&|\|\||[-+*/^<>!(),;=?:@])
    """,
    re.VERBOSE,
)


@dataclass(frozen=True)
class _Token:
    kind: str
    text: str
    start: int


def _tokenize(expression: str):
    tokens, position = [], 0
    while position < len(expression):
        match = _TOKEN.match(expression, position)
        if not match:
            raise ParseError(f"unexpected character {expression[position]!r}",
                             expression, position)
        kind = match.lastgroup
        if kind != "space":
            tokens.append(_Token(kind, match.group(), position))
        position = match.end()
    tokens.append(_Token("eof", "", len(expression)))
    return tokens


def _strip_comments(expression: str) -> str:
    """Blank out comments while preserving offsets.

    The registry contains expressions carrying a leading ``//`` note, a ``/* */``
    hypothesis block, or a ``# day1`` header -- all real, all unparseable without
    this. Replacement with spaces (not deletion) keeps every offset in error
    messages pointing at the original text.
    """
    out = list(expression)
    index, quote, length = 0, None, len(expression)
    while index < length:
        char = expression[index]
        if quote:
            if char == quote and expression[index - 1] != "\\":
                quote = None
            index += 1
            continue
        if char in "\"'":
            quote = char
            index += 1
            continue
        if expression.startswith("//", index) or char == "#":
            end = expression.find("\n", index)
            end = length if end < 0 else end
            for position in range(index, end):
                out[position] = " "
            index = end
            continue
        if expression.startswith("/*", index):
            end = expression.find("*/", index + 2)
            end = length if end < 0 else end + 2
            for position in range(index, end):
                if out[position] != "\n":
                    out[position] = " "
            index = end
            continue
        index += 1
    return "".join(out)


class _Parser:
    def __init__(self, expression: str):
        self.expression = _strip_comments(expression)
        self.tokens = _tokenize(self.expression)
        self.index = 0

    # -- token helpers ----------------------------------------------------
    @property
    def token(self):
        return self.tokens[self.index]

    def advance(self):
        token = self.tokens[self.index]
        self.index += 1
        return token

    def accept(self, text):
        if self.token.text == text:
            return self.advance()
        return None

    def expect(self, text):
        if self.token.text != text:
            raise ParseError(f"expected {text!r} but found {self.token.text or 'end'!r}",
                             self.expression, self.token.start)
        return self.advance()

    # -- grammar ----------------------------------------------------------
    def _parse_arg_list(self):
        """Parse parenthesized positional and keyword arguments through ')'."""
        args, kwargs = [], []
        if self.token.text != ")":
            while True:
                if (self.token.kind == "ident"
                        and self.tokens[self.index + 1].text == "="):
                    key = self.advance().text
                    self.expect("=")
                    kwargs.append((key, self.expression_node()))
                else:
                    args.append(self.expression_node())
                if not self.accept(","):
                    break
        self.expect(")")
        return tuple(args), tuple(kwargs)

    def annotation(self):
        self.expect("@")
        if self.token.kind != "ident":
            raise ParseError("expected an annotation name after '@'",
                             self.expression, self.token.start)
        name = self.advance().text
        args, kwargs = self._parse_arg_list() if self.accept("(") else ((), ())
        return Annotation(name, args, kwargs)

    def program(self):
        assignments, signal, annotations = [], None, []
        while self.token.kind != "eof":
            if self.token.text == ";":
                self.advance()
                continue
            if self.token.text == "@":
                annotations.append(self.annotation())
                continue
            if (self.token.kind == "ident"
                    and self.tokens[self.index + 1].text == "="):
                name = self.advance().text
                self.expect("=")
                assignments.append((name, self.expression_node()))
            else:
                signal = self.expression_node()
            if self.token.text == ";":
                self.advance()
                continue
            if self.token.kind != "eof":
                raise ParseError(f"unexpected {self.token.text!r} after a complete statement", self.expression, self.token.start)
            break
        if not assignments and signal is None and not annotations:
            raise ParseError("empty expression", self.expression, 0)
        return Program(tuple(assignments), signal, tuple(annotations))

    def expression_node(self):
        return self.ternary()

    def ternary(self):
        condition = self.logical_or()
        if self.accept("?"):
            when_true = self.expression_node()
            self.expect(":")
            when_false = self.expression_node()
            return Ternary(condition, when_true, when_false)
        return condition

    def _binary(self, operators, next_level):
        left = next_level()
        while self.token.text in operators:
            op = self.advance().text
            left = BinOp(op, left, next_level())
        return left

    def logical_or(self):
        return self._binary({"||"}, self.logical_and)

    def logical_and(self):
        return self._binary({"&&"}, self.comparison)

    def comparison(self):
        return self._binary({"==", "!=", "<", ">", "<=", ">="}, self.additive)

    def additive(self):
        return self._binary({"+", "-"}, self.multiplicative)

    def multiplicative(self):
        return self._binary({"*", "/"}, self.unary)

    def unary(self):
        if self.token.text in {"-", "!"}:
            op = self.advance().text
            return UnaryOp(op, self.unary())
        return self.power()

    def power(self):
        base = self.atom()
        if self.accept("^"):
            return BinOp("^", base, self.unary())
        return base

    def atom(self):
        token = self.token
        if token.kind == "number":
            self.advance()
            return Number(token.text)
        if token.kind == "string":
            self.advance()
            return String(token.text)
        if token.text == "(":
            self.advance()
            inner = self.expression_node()
            self.expect(")")
            return inner
        if token.kind == "ident":
            self.advance()
            if self.accept("("):
                args, kwargs = self._parse_arg_list()
                return Call(token.text, args, kwargs)
            return Field(token.text)
        raise ParseError(f"unexpected {(token.text or 'end of input')!r}",
                         self.expression, token.start)


# --------------------------------------------------------------------- analyses


def parse(expression: str) -> Program:
    """Parse a FASTEXPR string into a :class:`Program`."""
    return _Parser(expression).program()


parse_program = parse


def _bound_names(program: Program):
    return {name for name, _value in program.assignments}


def field_names(program: Program):
    """Field identifiers used by the signal, excluding locals and literals."""
    locals_ = _bound_names(program)
    seen, ordered = set(), []
    for node in program.walk():
        if isinstance(node, Field) and node.name not in locals_ and not is_named_literal(node.name):
            if node.name not in seen:
                seen.add(node.name)
                ordered.append(node.name)
    return ordered


def operator_names(program: Program):
    """Operator names in first-use order."""
    ordered, seen = [], set()
    for node in program.walk():
        if isinstance(node, Call):
            if node.name not in seen:
                seen.add(node.name)
                ordered.append(node.name)
    return ordered


def skeleton(program: Program, keep_literals: bool = False) -> str:
    """Structure key: fields become ``F``, literals ``L`` unless kept.

    Two alphas with the same skeleton differ only in *which* fields they read and
    which constants they use -- i.e. the same bet expressed with different inputs.
    This is the cheap structural stand-in for a correlation matrix.
    """
    def walk(node) -> str:
        if isinstance(node, Number):
            return node.text if keep_literals else "L"
        if isinstance(node, String):
            return node.text if keep_literals else "L"
        if isinstance(node, Field):
            return "F"
        if isinstance(node, Call):
            parts = [walk(arg) for arg in node.args]
            parts += [f"{key}={walk(value)}" for key, value in node.kwargs]
            return f"{node.name}({','.join(parts)})"
        if isinstance(node, BinOp):
            return f"({walk(node.left)}{node.op}{walk(node.right)})"
        if isinstance(node, UnaryOp):
            return f"({node.op}{walk(node.operand)})"
        if isinstance(node, Ternary):
            return f"({walk(node.condition)}?{walk(node.when_true)}:{walk(node.when_false)})"
        if isinstance(node, Program):
            heads = [walk(value) for _name, value in node.assignments]
            heads.append(walk(node.signal) if node.signal is not None else "-")
            return "|".join(heads)
        return "?"

    return walk(program)


# ---------------------------------------------------------------- transforms


def map_children(node, fn):
    """Apply ``fn`` to each direct child expression of ``node`` and rebuild it.

    Reconstructs :class:`Call`, :class:`BinOp`, :class:`UnaryOp`, and
    :class:`Ternary` nodes by passing their immediate child nodes to ``fn``.
    Leaf nodes and any other node types are returned unchanged.
    """
    if isinstance(node, Call):
        return Call(node.name,
                    tuple(fn(arg) for arg in node.args),
                    tuple((key, fn(value)) for key, value in node.kwargs))
    if isinstance(node, BinOp):
        return BinOp(node.op, fn(node.left), fn(node.right))
    if isinstance(node, UnaryOp):
        return UnaryOp(node.op, fn(node.operand))
    if isinstance(node, Ternary):
        return Ternary(fn(node.condition), fn(node.when_true), fn(node.when_false))
    return node


def rewrite_node(node, transform):
    """Rewrite an expression node top-down using ``transform``.

    Calls ``transform(node)`` first; if it returns a non-``None`` replacement,
    that value is returned without recursing into its children. Otherwise,
    recursively rewrites direct children via :func:`map_children`.
    """
    def _walk(current):
        replaced = transform(current)
        if replaced is not None:
            return replaced
        return map_children(current, _walk)

    return _walk(node)


def additive_terms(node, sign: float = 1.0, *, allow_signed_factors: bool = True):
    """Flatten a sum into ``[(signed_weight, body), ...]`` pairs.

    Splits ``+``, ``-``, and unary ``-`` recursively, and pulls a scalar numeric
    factor out of a ``*`` product. When ``allow_signed_factors`` is true,
    product factors are evaluated with :func:`numeric_value`; when false, only
    bare :class:`Number` factors are extracted.
    """
    if isinstance(node, BinOp) and node.op == "+":
        return (additive_terms(node.left, sign, allow_signed_factors=allow_signed_factors)
                + additive_terms(node.right, sign, allow_signed_factors=allow_signed_factors))
    if isinstance(node, BinOp) and node.op == "-":
        return (additive_terms(node.left, sign, allow_signed_factors=allow_signed_factors)
                + additive_terms(node.right, -sign, allow_signed_factors=allow_signed_factors))
    if isinstance(node, UnaryOp) and node.op == "-":
        return additive_terms(node.operand, -sign, allow_signed_factors=allow_signed_factors)
    if isinstance(node, BinOp) and node.op == "*":
        for factor, body in ((node.left, node.right), (node.right, node.left)):
            if allow_signed_factors:
                value = numeric_value(factor)
            elif isinstance(factor, Number):
                try:
                    value = float(factor.text)
                except ValueError:
                    value = None
            else:
                value = None
            if value is not None:
                return [(sign * value, body)]
    return [(sign, node)]


def substitute(program: Program, name: str, replacement: Node) -> Program:
    """Inline a local variable so a subexpression can be grafted anywhere."""
    def transform(node):
        if isinstance(node, Field) and node.name == name:
            return replacement
        return None

    assignments = tuple((key, rewrite_node(value, transform))
                        for key, value in program.assignments if key != name)
    signal = rewrite_node(program.signal, transform) if program.signal is not None else None
    return Program(assignments, signal)


def map_fields(program: Program, mapping: dict) -> Program:
    """Rename fields, which is how a leg moves between data families."""
    def transform(node):
        if isinstance(node, Field) and node.name in mapping:
            return Field(mapping[node.name])
        return None

    assignments = tuple((key, rewrite_node(value, transform))
                        for key, value in program.assignments)
    signal = rewrite_node(program.signal, transform) if program.signal is not None else None
    return Program(assignments, signal)


def _normalise_numbers(node):
    """Rewrite every numeric literal to one spelling, so 0.50 and 0.5 agree.

    Only the literal text changes; no arithmetic is folded. Folding (``2*3`` to ``6``)
    would make two genuinely different constructions hash alike, and the number is
    cheap to keep.
    """
    def transform(current):
        if isinstance(current, Number):
            try:
                value = float(current.text)
            except ValueError:
                return current
            return Number(f"{value:.12g}")
        if isinstance(current, Program):
            return Program(tuple((key, rewrite_node(value, transform))
                                 for key, value in current.assignments),
                           rewrite_node(current.signal, transform) if current.signal is not None else None,
                           current.annotations)
        return None

    return rewrite_node(node, transform)


def canonical(expression: str, *, strict=False) -> str:
    """A form that is equal for expressions that mean the same thing.

    Identity by string is wrong in a way that matters for dedupe: ``rank(close)``,
    ``((rank(close)))`` and a version with a comment in front are three strings and one
    expression. Canonicalising goes through the tree, so redundant parentheses,
    whitespace, comments and literal spelling all collapse.

    Deliberately *not* applied: algebraic equivalence. ``a + b`` and ``b + a`` stay
    different, because deciding equality up to arithmetic is a different problem and a
    wrong answer there merges two real experiments.
    """
    try:
        program = parse(expression)
    except ParseError:
        if strict:
            raise
        return " ".join((expression or "").split())
    return _normalise_numbers(program).render()


# ------------------------------------------------------------------ raw scanners


_BRACKET_PAIRS = {"(": ")", "[": "]", "{": "}"}


def _bracket_sets(brackets: str) -> tuple[str, str]:
    """Return ``(openers, closers)`` strings for the requested bracket kinds."""
    openers: list[str] = []
    closers: list[str] = []
    for ch in brackets:
        if ch in _BRACKET_PAIRS:
            if ch not in openers:
                openers.append(ch)
            closer = _BRACKET_PAIRS[ch]
            if closer not in closers:
                closers.append(closer)
    return "".join(openers), "".join(closers)


def find_matching_paren(text: str, open_index: int, *, brackets: str = "()") -> int | None:
    """Return the index of the closing bracket matching ``text[open_index]``.

    Respects single- and double-quoted string literals so brackets inside strings
    are ignored. Returns ``None`` if ``open_index`` is out of bounds, does not
    point at an opener in ``brackets``, or has no matching closer.
    """
    openers, closers = _bracket_sets(brackets)
    if open_index < 0 or open_index >= len(text) or text[open_index] not in openers:
        return None
    depth = 0
    quote: str | None = None
    for index in range(open_index, len(text)):
        char = text[index]
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            continue
        if char in openers:
            depth += 1
        elif char in closers:
            depth -= 1
            if depth == 0:
                return index
    return None


def split_top_level_spans(
    text: str,
    delimiter: str,
    *,
    start: int = 0,
    stop: int | None = None,
    brackets: str = "()",
) -> list[tuple[int, int]]:
    """Split ``text[start:stop]`` on single-char ``delimiter`` at bracket depth 0.

    Respects single- and double-quoted string literals and tracks bracket nesting
    for every bracket kind named in ``brackets``. Negative depth is clamped to 0.
    Returns ``[(seg_start, seg_end), ...]`` offsets into ``text``.
    """
    if len(delimiter) != 1:
        raise ValueError("delimiter must be a single character")
    end = len(text) if stop is None else min(stop, len(text))
    if start >= end:
        return []
    openers, closers = _bracket_sets(brackets)
    spans: list[tuple[int, int]] = []
    seg_start = start
    depth = 0
    quote: str | None = None
    for index in range(start, end):
        char = text[index]
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            continue
        if char in openers:
            depth += 1
        elif char in closers:
            depth = max(0, depth - 1)
        elif char == delimiter and depth == 0:
            spans.append((seg_start, index))
            seg_start = index + 1
    spans.append((seg_start, end))
    return spans


def call_argument_spans(
    text: str,
    open_index: int,
    *,
    brackets: str = "([",
    include_unclosed_tail: bool = False,
) -> tuple[list[tuple[int, int]], int | None]:
    """Return ``(arg_spans, close_index)`` for a call whose ``(`` is at ``open_index``.

    Splits top-level arguments on ``,`` while tracking nested brackets from
    ``brackets`` and skipping single- and double-quoted strings. Returns
    ``(spans, close_index)`` once the matching ``)`` is found; if unclosed,
    returns ``(spans, None)`` (appending the trailing unclosed span only when
    ``include_unclosed_tail`` is true).
    """
    if open_index < 0 or open_index >= len(text) or text[open_index] != "(":
        return [], None
    openers, closers = _bracket_sets(brackets)
    if "(" not in openers:
        openers += "("
        closers += ")"
    depth = 0
    start = open_index + 1
    spans: list[tuple[int, int]] = []
    quote: str | None = None
    for position in range(start, len(text)):
        char = text[position]
        if quote is not None:
            if char == quote:
                quote = None
            continue
        if char in "\"'":
            quote = char
            continue
        if char in openers:
            depth += 1
        elif char in closers:
            if char == ")" and depth == 0:
                spans.append((start, position))
                return spans, position
            depth -= 1
        elif char == "," and depth == 0:
            spans.append((start, position))
            start = position + 1
    if include_unclosed_tail:
        spans.append((start, len(text)))
    return spans, None
