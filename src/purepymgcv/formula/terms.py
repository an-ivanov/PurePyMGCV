"""Model formula term expansion, a port of R's ``terms.formula`` (``model.c``).

The right hand side of a formula is expanded into a list of terms. Each term is
the set of *variables* (distinct non-operator sub-expressions such as ``x``,
``log(z)`` or ``s(x0, k = 5)``) it involves. The R rules are followed exactly:

* ``a + b`` union, ``a:b`` interactions, ``a*b = a + b + a:b``,
  ``a/b = a + b %in% a``, ``a %in% b``, ``(a+b)^k`` products up to order k,
  ``a - b`` term deletion, ``0``/``1``/``-1`` for the intercept;
* variables are numbered in order of first appearance (response first);
* terms are stably sorted by order (number of variables);
* labels join the variables of a term with ``:`` in variable order;
* any term involving an ``offset()`` variable is removed and recorded.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .parser import (
    BinOp,
    Call,
    Const,
    FormulaSyntaxError,
    Name,
    Node,
    Num,
    Paren,
    UnaryOp,
    deparse,
    parse_formula,
)

__all__ = ["TermsInfo", "terms_formula"]


@dataclass
class TermsInfo:
    response: Node | None
    variables: list[Node] = field(default_factory=list)  # response first (if any)
    var_labels: list[str] = field(default_factory=list)
    terms: list[frozenset[int]] = field(default_factory=list)
    term_labels: list[str] = field(default_factory=list)
    intercept: bool = True
    offset: list[int] = field(default_factory=list)  # variable indices of offset() terms
    specials: dict[str, list[int]] = field(default_factory=dict)

    @property
    def has_response(self) -> bool:
        return self.response is not None

    @property
    def order(self) -> list[int]:
        return [len(t) for t in self.terms]

    def term_vars(self, i: int) -> list[str]:
        """Labels of the variables of term i, in variable order."""
        return [self.var_labels[j] for j in sorted(self.terms[i])]


class _Encoder:
    def __init__(self, data_names=None):
        self.var_nodes: list[Node] = []
        self.var_labels: list[str] = []
        self.intercept = True
        self.parity = True
        self.data_names = data_names
        self.response_label: str | None = None

    def install(self, node: Node) -> int:
        lab = deparse(node)
        try:
            return self.var_labels.index(lab)
        except ValueError:
            self.var_nodes.append(node)
            self.var_labels.append(lab)
            return len(self.var_labels) - 1

    @staticmethod
    def trim(terms: list[frozenset]) -> list[frozenset]:
        out: list[frozenset] = []
        seen = set()
        for t in terms:
            if len(t) == 0 or t in seen:
                continue
            seen.add(t)
            out.append(t)
        return out

    def encode(self, node: Node) -> list[frozenset]:
        if isinstance(node, Paren):
            return self.encode(node.expr)
        if isinstance(node, Num):
            if node.value == 1:
                self.intercept = self.parity
                return []
            if node.value == 0:
                self.intercept = not self.parity
                return []
            raise FormulaSyntaxError(f"invalid model formula: numeric term {deparse(node)}")
        if isinstance(node, Const):
            raise FormulaSyntaxError(f"invalid model formula term {deparse(node)}")
        if isinstance(node, Name):
            if node.id == "." and self.data_names is not None:
                out = []
                for nm in self.data_names:
                    if nm == self.response_label:
                        continue
                    out.append(frozenset([self.install(Name(nm))]))
                return self.trim(out)
            return [frozenset([self.install(node)])]
        if isinstance(node, UnaryOp):
            if node.op == "-":
                self.parity = not self.parity
                self.encode(node.operand)
                self.parity = not self.parity
                return []
            if node.op == "+":
                return self.encode(node.operand)
            raise FormulaSyntaxError(f"invalid model formula operator {node.op!r}")
        if isinstance(node, BinOp):
            op = node.op
            if op == "+":
                return self.trim(self.encode(node.left) + self.encode(node.right))
            if op == ":":
                left = self.encode(node.left)
                right = self.encode(node.right)
                return self.trim([a | b for a in left for b in right])
            if op == "*":
                left = self.encode(node.left)
                right = self.encode(node.right)
                return self.trim(left + right + [a | b for a in left for b in right])
            if op == "%in%":
                left = self.encode(node.left)
                right = self.encode(node.right)
                allr = frozenset().union(*right) if right else frozenset()
                return self.trim([t | allr for t in left])
            if op == "/":
                left = self.encode(node.left)
                right = self.encode(node.right)
                alll = frozenset().union(*left) if left else frozenset()
                return self.trim(left + [alll | t for t in right])
            if op == "^":
                pw = node.right
                while isinstance(pw, Paren):
                    pw = pw.expr
                if not isinstance(pw, Num) or pw.value < 2 or pw.value != int(pw.value):
                    raise FormulaSyntaxError("invalid power in formula")
                left = self.encode(node.left)
                right = left
                term = left
                for _ in range(1, int(pw.value)):
                    term = [a | b for a in left for b in right]
                    right = self.trim(term)
                return self.trim(term)
            if op == "-":
                left = self.encode(node.left)
                self.parity = not self.parity
                right = self.encode(node.right)
                self.parity = not self.parity
                rset = set(right)
                return [t for t in left if t not in rset]
            # any other operator (e.g. arithmetic outside I()) is an error in R
            raise FormulaSyntaxError(
                f"invalid model formula: operator {op!r} in {deparse(node)} (use I() for arithmetic)")
        if isinstance(node, Call):
            return [frozenset([self.install(node)])]
        raise FormulaSyntaxError(f"invalid model formula term {deparse(node)}")


def terms_formula(formula, specials=(), data_names=None) -> TermsInfo:
    """R ``terms.formula(formula, specials)`` for a formula string or AST."""
    lhs, rhs = parse_formula(formula)
    enc = _Encoder(data_names)
    if lhs is not None:
        enc.install(lhs)
        enc.response_label = deparse(lhs)
    terms = enc.encode(rhs)
    resp_bit = 0 if lhs is not None else None
    if resp_bit is not None:
        terms = [t for t in terms if resp_bit not in t]
    # offsets
    off_vars = [i for i, lab in enumerate(enc.var_labels)
                if (resp_bit is None or i != resp_bit) and lab.startswith("offset(")]
    if off_vars:
        offset_set = set(off_vars)
        terms = [t for t in terms if not (t & offset_set)]
    # stable sort by order
    terms = sorted(terms, key=len)
    labels = [":".join(enc.var_labels[j] for j in sorted(t)) for t in terms]
    spec = {}
    for sp in specials:
        idx = [i for i, nd in enumerate(enc.var_nodes)
               if isinstance(nd, Call) and nd.fname == sp and (resp_bit is None or i != resp_bit)]
        spec[sp] = idx
    return TermsInfo(
        response=lhs, variables=enc.var_nodes, var_labels=enc.var_labels, terms=terms,
        term_labels=labels, intercept=enc.intercept, offset=off_vars, specials=spec,
    )
