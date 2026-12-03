"""A parser for R model formulae and R expressions, with R-faithful deparsing.

Formulae are written as strings using R syntax, e.g.
``"y ~ s(x0, k = 20, bs = 'cr') + te(x1, x2) + fac + offset(log(n))"``.
Python-friendly spellings are also accepted inside formulae: ``True``/
``False``/``None`` for ``TRUE``/``FALSE``/``NULL``, ``[5, 5]`` for ``c(5, 5)``
and ``**`` for ``^``.

The AST is made of small immutable dataclasses. :func:`deparse` reproduces R's
``deparse()`` spacing rules, because term labels and coefficient names (e.g.
``"I(x^2)"``, ``"log(x)"``, ``"x:fac"``) are derived from it.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

__all__ = [
    "Node", "Num", "Str", "Name", "Const", "Arg", "Call", "BinOp", "UnaryOp", "Paren",
    "Index", "parse", "parse_formula", "deparse", "FormulaSyntaxError",
]


class FormulaSyntaxError(ValueError):
    pass


# --------------------------------------------------------------------------- AST


class Node:
    __slots__ = ()


@dataclass(frozen=True)
class Num(Node):
    value: float
    is_int: bool = False  # R integer literal such as 5L


@dataclass(frozen=True)
class Str(Node):
    value: str


@dataclass(frozen=True)
class Name(Node):
    id: str


@dataclass(frozen=True)
class Const(Node):
    kind: str  # TRUE FALSE NULL NA Inf NaN


@dataclass(frozen=True)
class Arg:
    name: str | None
    value: Node


@dataclass(frozen=True)
class Call(Node):
    fn: Node
    args: tuple[Arg, ...] = field(default_factory=tuple)

    @property
    def fname(self) -> str | None:
        if isinstance(self.fn, Name):
            return self.fn.id
        if isinstance(self.fn, BinOp) and self.fn.op in ("::", ":::") and isinstance(self.fn.right, Name):
            return self.fn.right.id
        return None


@dataclass(frozen=True)
class BinOp(Node):
    op: str
    left: Node
    right: Node


@dataclass(frozen=True)
class UnaryOp(Node):
    op: str
    operand: Node


@dataclass(frozen=True)
class Paren(Node):
    expr: Node


@dataclass(frozen=True)
class Index(Node):
    obj: Node
    args: tuple[Arg, ...]
    double: bool = False


# ----------------------------------------------------------------------- tokens

_TOKEN_RE = re.compile(
    r"""
    (?P<ws>[ \t\r\n]+)
  | (?P<comment>\#[^\n]*)
  | (?P<num>0[xX][0-9a-fA-F]+L?|(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?L?)
  | (?P<str>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')
  | (?P<bt>`[^`]*`)
  | (?P<name>(?:[A-Za-z]|\.(?![0-9]))[A-Za-z0-9._]*|\.)
  | (?P<special>%[^%]*%)
  | (?P<op>:::|::|\[\[|\]\]|<=|>=|==|!=|&&|\|\||\*\*|<-|\|>|[~+\-*/^:$@()\[\],=<>!&|?{};])
    """,
    re.VERBOSE,
)

_KEYWORDS = {
    "TRUE": "TRUE", "FALSE": "FALSE", "NULL": "NULL", "NA": "NA", "Inf": "Inf", "NaN": "NaN",
    "True": "TRUE", "False": "FALSE", "None": "NULL",
    "NA_integer_": "NA", "NA_real_": "NA", "NA_character_": "NA",
}


@dataclass
class _Tok:
    kind: str
    text: str
    pos: int


def _unescape(s: str) -> str:
    body = s[1:-1]
    out = []
    i = 0
    esc = {"n": "\n", "t": "\t", "r": "\r", "0": "\0", "\\": "\\", '"': '"', "'": "'", "`": "`"}
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            out.append(esc.get(body[i + 1], body[i + 1]))
            i += 2
        else:
            out.append(c)
            i += 1
    return "".join(out)


def _tokenize(src: str) -> list[_Tok]:
    toks: list[_Tok] = []
    pos = 0
    while pos < len(src):
        m = _TOKEN_RE.match(src, pos)
        if m is None:
            raise FormulaSyntaxError(f"unexpected character {src[pos]!r} at position {pos} in {src!r}")
        kind = m.lastgroup
        text = m.group(kind)
        if kind not in ("ws", "comment"):
            if kind == "bt":
                toks.append(_Tok("name", text[1:-1], pos))
            elif kind == "special":
                toks.append(_Tok("op", text, pos))
            else:
                toks.append(_Tok(kind, text, pos))
        pos = m.end()
    toks.append(_Tok("eof", "", len(src)))
    return toks


# ----------------------------------------------------------------------- parser

# binding powers (larger binds tighter); following R's ?Syntax
_BINARY = {
    "?": (5, "left"),
    "=": (7, "right"),
    "<-": (8, "right"),
    "~": (10, "left"),
    "||": (20, "left"), "|": (20, "left"),
    "&&": (30, "left"), "&": (30, "left"),
    "==": (50, "left"), "!=": (50, "left"), "<": (50, "left"), ">": (50, "left"),
    "<=": (50, "left"), ">=": (50, "left"),
    "+": (60, "left"), "-": (60, "left"),
    "*": (70, "left"), "/": (70, "left"),
    "%%": (80, "left"), "|>": (80, "left"),
    ":": (90, "left"),
    "^": (110, "right"),
    "$": (120, "left"), "@": (120, "left"),
    "::": (140, "left"), ":::": (140, "left"),
}
_PREFIX_BP = {"-": 100, "+": 100, "!": 40, "~": 10, "?": 5}
_POSTFIX_BP = 130  # calls and indexing


class _Parser:
    def __init__(self, src: str):
        self.src = src
        self.toks = _tokenize(src)
        self.i = 0

    def peek(self) -> _Tok:
        return self.toks[self.i]

    def next(self) -> _Tok:
        t = self.toks[self.i]
        self.i += 1
        return t

    def expect(self, text: str) -> _Tok:
        t = self.next()
        if t.text != text:
            raise FormulaSyntaxError(f"expected {text!r} at position {t.pos} in {self.src!r}, got {t.text!r}")
        return t

    def error(self, t: _Tok):
        what = "end of input" if t.kind == "eof" else repr(t.text)
        raise FormulaSyntaxError(f"unexpected {what} at position {t.pos} in {self.src!r}")

    def binop_info(self, t: _Tok):
        if t.kind != "op":
            return None
        op = t.text
        if op == "**":
            op = "^"
        if op.startswith("%") and op.endswith("%") and len(op) >= 2:
            return op, 80, "left"
        if op in _BINARY:
            bp, assoc = _BINARY[op]
            return op, bp, assoc
        return None

    def parse_expr(self, rbp: int = 0) -> Node:
        left = self.nud()
        while True:
            t = self.peek()
            if t.kind == "op" and t.text in ("(", "[", "[["):
                if _POSTFIX_BP <= rbp:
                    break
                left = self.postfix(left)
                continue
            info = self.binop_info(t)
            if info is None:
                break
            op, bp, assoc = info
            if bp <= rbp:
                break
            self.next()
            right = self.parse_expr(bp - 1 if assoc == "right" else bp)
            left = BinOp(op, left, right)
        return left

    def nud(self) -> Node:
        t = self.next()
        if t.kind == "num":
            txt = t.text
            is_int = txt.endswith("L")
            if is_int:
                txt = txt[:-1]
            val = float(int(txt, 16)) if txt.lower().startswith("0x") else float(txt)
            return Num(val, is_int)
        if t.kind == "str":
            return Str(_unescape(t.text))
        if t.kind == "name":
            if t.text in _KEYWORDS:
                return Const(_KEYWORDS[t.text])
            return Name(t.text)
        if t.kind == "op":
            if t.text == "(":
                e = self.parse_expr(0)
                self.expect(")")
                return Paren(e)
            if t.text == "[":  # Python list literal -> c(...)
                args = self.arglist("]")
                return Call(Name("c"), args)
            if t.text in _PREFIX_BP:
                operand = self.parse_expr(_PREFIX_BP[t.text])
                return UnaryOp(t.text, operand)
        self.error(t)

    def arglist(self, closer: str) -> tuple[Arg, ...]:
        args: list[Arg] = []
        if self.peek().text == closer:
            self.next()
            return ()
        while True:
            t = self.peek()
            name = None
            if t.kind in ("name", "str") and self.toks[self.i + 1].text == "=" and self.toks[self.i + 1].kind == "op":
                name = t.text if t.kind == "name" else _unescape(t.text)
                self.next()
                self.next()
            if self.peek().text in (",", closer) and name is not None:
                val: Node = Const("MISSING")
            else:
                val = self.parse_expr(7)  # above '=' so that a=b is not parsed as assignment
            args.append(Arg(name, val))
            t = self.next()
            if t.text == closer:
                break
            if t.text != ",":
                self.error(t)
        return tuple(args)

    def postfix(self, left: Node) -> Node:
        t = self.next()
        if t.text == "(":
            return Call(left, self.arglist(")"))
        if t.text == "[[":
            args = self.arglist("]")
            self.expect("]")
            return Index(left, args, True)
        return Index(left, self.arglist("]"), False)


def parse(src: str) -> Node:
    """Parse an R expression (or formula) into an AST."""
    p = _Parser(src)
    e = p.parse_expr(0)
    if p.peek().kind != "eof":
        p.error(p.peek())
    return e


def parse_formula(src) -> tuple[Node | None, Node]:
    """Parse ``"lhs ~ rhs"`` (or ``"~ rhs"``) into ``(lhs, rhs)``."""
    if isinstance(src, Node):
        e = src
    else:
        e = parse(str(src))
    while isinstance(e, Paren):
        e = e.expr
    if isinstance(e, BinOp) and e.op == "~":
        return e.left, e.right
    if isinstance(e, UnaryOp) and e.op == "~":
        return None, e.operand
    raise FormulaSyntaxError(f"not a formula (no '~'): {src!r}")


# ---------------------------------------------------------------------- deparse

_SYNTACTIC = re.compile(r"^((?:[A-Za-z]|\.(?![0-9]))[A-Za-z0-9._]*|\.)$")
_RESERVED = {
    "if", "else", "repeat", "while", "function", "for", "next", "break", "TRUE", "FALSE",
    "NULL", "Inf", "NaN", "NA", "NA_integer_", "NA_real_", "NA_character_", "in",
}
_SPACED = {"+", "-", "*", "/", "==", "!=", "<", ">", "<=", ">=", "&", "&&", "|", "||",
           "~", "<-", "=", "|>", "?"}


def format_r_number(x: float, digits: int = 15) -> str:
    """Format a double as R's deparse/as.character do (15 significant digits,
    fixed or scientific notation, whichever is narrower; ties favour fixed)."""
    if math.isnan(x):
        return "NaN"
    if math.isinf(x):
        return "Inf" if x > 0 else "-Inf"
    if x == 0:
        return "0"
    # minimal number of significant digits (<= digits) that represents x to 'digits' precision
    s = f"{x:.{digits - 1}e}"
    mant, exp = s.split("e")
    e10 = int(exp)
    mant = mant.rstrip("0").rstrip(".")
    nsig = len(mant.replace("-", "").replace(".", ""))
    # scientific representation
    if "." in mant:
        sci = f"{mant}e{'+' if e10 >= 0 else '-'}{abs(e10):02d}"
    else:
        sci = f"{mant}e{'+' if e10 >= 0 else '-'}{abs(e10):02d}"
    # fixed representation with the same significant digits
    ndec = max(0, nsig - 1 - e10)
    fixed = f"{x:.{ndec}f}"
    if len(fixed) <= len(sci):
        return fixed
    return sci


def _deparse_name(s: str) -> str:
    if _SYNTACTIC.match(s) and s not in _RESERVED:
        return s
    return "`" + s.replace("`", "\\`") + "`"


def _deparse_str(s: str) -> str:
    out = s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\t", "\\t")
    return '"' + out + '"'


def deparse(node: Node) -> str:
    """R ``deparse()`` of an AST (single line, ``width.cutoff = 500``)."""
    if isinstance(node, Num):
        if node.is_int:
            return f"{int(node.value)}L"
        return format_r_number(node.value)
    if isinstance(node, Str):
        return _deparse_str(node.value)
    if isinstance(node, Name):
        return _deparse_name(node.id)
    if isinstance(node, Const):
        return "" if node.kind == "MISSING" else node.kind
    if isinstance(node, Paren):
        return "(" + deparse(node.expr) + ")"
    if isinstance(node, UnaryOp):
        return node.op + deparse(node.operand)
    if isinstance(node, BinOp):
        op = node.op
        if op in _SPACED or (op.startswith("%") and op.endswith("%")):
            return f"{deparse(node.left)} {op} {deparse(node.right)}"
        return f"{deparse(node.left)}{op}{deparse(node.right)}"
    if isinstance(node, Call):
        fn = deparse(node.fn)
        return fn + "(" + _deparse_args(node.args) + ")"
    if isinstance(node, Index):
        o, c = ("[[", "]]") if node.double else ("[", "]")
        return deparse(node.obj) + o + _deparse_args(node.args) + c
    raise TypeError(f"cannot deparse {node!r}")


def _deparse_args(args: tuple[Arg, ...]) -> str:
    parts = []
    for a in args:
        v = deparse(a.value)
        parts.append(f"{_deparse_name(a.name)} = {v}" if a.name is not None else v)
    return ", ".join(parts)


def call_args(call: Call) -> tuple[list[Node], dict[str, Node]]:
    """Split a call's arguments into positional and named lists."""
    pos: list[Node] = []
    named: dict[str, Node] = {}
    for a in call.args:
        if a.name is None:
            pos.append(a.value)
        else:
            named[a.name] = a.value
    return pos, named
