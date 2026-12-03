"""Parametric model matrices, a port of R's ``model.matrix`` (``modelmatrix`` in
``model.c``) with R's contrasts (``contr.treatment``, ``contr.sum``,
``contr.helmert``, ``contr.poly``, ``contr.SAS``).

R's marginality rule decides, per factor in a term, between contrast coding
and full indicator coding (``TermCode``): a factor is contrast coded if the
term with that factor removed is empty or is contained in a preceding term.
Without an intercept the first factor of the first term containing a factor
gets indicator coding. Columns of interaction terms vary fastest in the first
variable. Column names follow R (``(Intercept)``, ``x``, ``facb``,
``x:facb``, ``poly(x, 2)1``, ``fac.L``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .evaluate import Factor, as_factor
from .terms import TermsInfo

__all__ = ["DesignSpec", "model_matrix", "contrast_matrix"]


# ------------------------------------------------------------------- contrasts


def contr_treatment(levels, base: int = 1):
    n = len(levels)
    C = np.eye(n)
    keep = [i for i in range(n) if i != base - 1]
    return C[:, keep], [levels[i] for i in keep]


def contr_sas(levels):
    return contr_treatment(levels, base=len(levels))


def contr_sum(levels):
    n = len(levels)
    C = np.zeros((n, n - 1))
    C[: n - 1, :] = np.eye(n - 1)
    C[n - 1, :] = -1.0
    return C, None


def contr_helmert(levels):
    n = len(levels)
    C = np.zeros((n, n - 1))
    for j in range(n - 1):
        C[: j + 1, j] = -1.0
        C[j + 1, j] = j + 1.0
    return C, None


def contr_poly(levels, scores=None):
    from ..linalg.linpack import LinpackQR

    n = len(levels)
    if scores is None:
        scores = np.arange(1, n + 1, dtype=float)
    y = scores - np.mean(scores)
    X = np.column_stack([y ** d for d in range(n)])
    qr = LinpackQR(X)
    z = np.zeros_like(qr.qr)
    d = np.arange(min(z.shape))
    z[d, d] = qr.qr[d, d]
    raw = qr.qy(z)
    Z = raw / np.sqrt(np.sum(raw * raw, axis=0))
    names = [f"^{i}" for i in range(n)]
    for i, nm in enumerate([".L", ".Q", ".C"][: min(3, n - 1)]):
        names[i + 1] = nm
    return Z[:, 1:], names[1:]


_CONTRASTS = {
    "contr.treatment": contr_treatment, "contr.sum": contr_sum, "contr.helmert": contr_helmert,
    "contr.poly": contr_poly, "contr.SAS": contr_sas,
}


def contrast_matrix(f: Factor, spec=None):
    """Contrast matrix and column names for factor ``f``.

    ``spec`` may be a contrast name, a callable ``f(levels) -> (C, names)`` or
    a matrix; default is ``contr.treatment`` (unordered) / ``contr.poly`` (ordered).
    """
    if spec is None:
        spec = f.contrasts
    if spec is None:
        spec = "contr.poly" if f.ordered else "contr.treatment"
    if f.nlevels < 2:
        raise ValueError("contrasts can be applied only to factors with 2 or more levels")
    if isinstance(spec, str):
        if spec not in _CONTRASTS:
            raise ValueError(f"unknown contrast {spec!r}")
        return _CONTRASTS[spec](f.levels)
    if callable(spec):
        return spec(f.levels)
    C = np.asarray(spec, dtype=float)
    return C, None


# ------------------------------------------------------------------ term codes


def term_codes(terms: list[frozenset], intercept: bool, is_factor) -> list[dict[int, int]]:
    """R ``TermCode``: for each term, map factor variable -> 1 (contrasts) or 2 (dummies)."""
    out = []
    for k, t in enumerate(terms):
        codes = {}
        for v in sorted(t):
            if not is_factor(v):
                continue
            rest = t - {v}
            if not rest:
                codes[v] = 1
                continue
            code = 2
            for prev in terms[:k]:
                if rest <= prev:
                    code = 1
                    break
            codes[v] = code
        out.append(codes)
    if not intercept:
        done = False
        for k, t in enumerate(terms):
            for v in sorted(t):
                if is_factor(v) and v in out[k]:
                    out[k][v] = 2
                    done = True
                    break
            if done:
                break
    return out


# ---------------------------------------------------------------- model matrix


@dataclass
class DesignSpec:
    """State needed to rebuild a parametric model matrix on new data."""

    terms: TermsInfo
    kinds: dict = field(default_factory=dict)  # label -> numeric|matrix|factor|logical
    ncols: dict = field(default_factory=dict)  # label -> number of columns (matrices)
    colnames_var: dict = field(default_factory=dict)  # label -> column suffixes (matrices)
    xlevels: dict = field(default_factory=dict)  # label -> levels (factors)
    ordered: dict = field(default_factory=dict)
    contrasts: dict = field(default_factory=dict)  # label -> (C, names)
    contrast_specs: dict = field(default_factory=dict)  # label -> user contrast spec
    codes: list = field(default_factory=list)
    colnames: list = field(default_factory=list)
    assign: np.ndarray | None = None

    @property
    def ncol(self) -> int:
        return len(self.colnames)


def _classify(v):
    if isinstance(v, Factor):
        return "factor"
    v = np.asarray(v)
    if v.dtype.kind == "b":
        return "logical"
    if v.ndim == 2:
        return "matrix"
    return "numeric"


def _var_columns(spec: DesignSpec, lab: str, v, code: int, n: int):
    kind = spec.kinds[lab]
    if kind in ("factor", "logical"):
        if kind == "logical":
            f = Factor(np.asarray(v, dtype=np.int32), ["FALSE", "TRUE"])
        else:
            f = v if v.levels == spec.xlevels[lab] else v.recode(spec.xlevels[lab])
        codes = f.codes
        nl = len(spec.xlevels[lab])
        if code == 1:
            C, cnames = spec.contrasts[lab]
            if cnames is None:
                cnames = [str(i + 1) for i in range(C.shape[1])]
            ok = codes >= 0
            M = np.full((n, C.shape[1]), np.nan)
            M[ok] = C[codes[ok]]
            return M, [lab + c for c in cnames]
        M = np.zeros((n, nl))
        ok = codes >= 0
        M[np.flatnonzero(ok), codes[ok]] = 1.0
        M[~ok] = np.nan
        return M, [lab + lv for lv in spec.xlevels[lab]]
    if kind == "matrix":
        M = np.asarray(v, dtype=np.float64)
        return M, [lab + c for c in spec.colnames_var[lab]]
    return np.asarray(v, dtype=np.float64).reshape(-1, 1), [lab]


def model_matrix(terms: TermsInfo, frame, spec: DesignSpec | None = None, contrasts=None,
                 n: int | None = None):
    """Build the parametric model matrix for ``terms`` from model frame ``frame``.

    With ``spec=None`` the encoding is learned from the data (fitting) and a
    :class:`DesignSpec` is returned alongside; otherwise ``spec`` is re-used
    (prediction). Returns ``(X, spec)`` with X Fortran ordered.
    """
    var_labels = terms.var_labels
    fit = spec is None
    if n is None:
        n = frame.n
    if fit:
        spec = DesignSpec(terms=terms)
        contrasts = contrasts or {}
        used = sorted(set().union(*terms.terms)) if terms.terms else []
        for j in used:
            lab = var_labels[j]
            v = frame[lab]
            kind = _classify(v)
            spec.kinds[lab] = kind
            if kind == "factor":
                spec.xlevels[lab] = list(v.levels)
                spec.ordered[lab] = v.ordered
            elif kind == "logical":
                spec.xlevels[lab] = ["FALSE", "TRUE"]
                spec.ordered[lab] = False
            elif kind == "matrix":
                spec.ncols[lab] = v.shape[1]
                cn = getattr(v, "colnames", None)
                spec.colnames_var[lab] = list(cn) if cn is not None else \
                    [str(i + 1) for i in range(v.shape[1])]
        spec.codes = term_codes(terms.terms, terms.intercept,
                                lambda j: spec.kinds.get(var_labels[j]) in ("factor", "logical"))
        for codes in spec.codes:
            for j, code in codes.items():
                lab = var_labels[j]
                if code == 1 and lab not in spec.contrasts:
                    f = Factor(np.zeros(0, np.int32), spec.xlevels[lab], spec.ordered[lab])
                    cs = contrasts.get(lab)
                    spec.contrast_specs[lab] = cs
                    spec.contrasts[lab] = contrast_matrix(f, cs)
    cols = []
    names = []
    assign = []
    if terms.intercept:
        cols.append(np.ones((n, 1)))
        names.append("(Intercept)")
        assign.append(0)
    for k, t in enumerate(terms.terms):
        tcols = np.ones((n, 1))
        tnames = [""]
        for j in sorted(t):
            lab = var_labels[j]
            v = frame[lab]
            code = spec.codes[k].get(j, 0)
            M, mn = _var_columns(spec, lab, v, code, n)
            # previous columns vary fastest
            tcols = (tcols[:, :, None] * M[:, None, :]).reshape(n, -1, order="F")
            tnames = [(a + ":" + b) if a else b for b in mn for a in tnames]
        cols.append(tcols)
        names.extend(tnames)
        assign.extend([k + 1] * tcols.shape[1])
    X = np.asfortranarray(np.hstack(cols)) if cols else np.zeros((n, 0), order="F")
    if fit:
        spec.colnames = names
        spec.assign = np.asarray(assign, dtype=np.int64)
    return X, spec


def factor_from_value(v, levels):
    """Coerce new data for a factor variable to the training levels."""
    return as_factor(v, levels=levels)
