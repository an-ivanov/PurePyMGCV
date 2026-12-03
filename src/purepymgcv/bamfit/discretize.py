"""Covariate discretization for ``bam(..., discrete=TRUE)``.

Ports of mgcv 1.9-5 ``compress.df``, ``check.term``, ``discrete.mf``,
``tero``, ``terms2tensor`` and ``tens2matrix`` (``bam.r``) together with the
ordered ``uniquecombs`` (``smooth.r``) they rely on.

Each smooth marginal (or jointly discretized group of covariates) is reduced
to at most ``m`` unique values (default 1000 for one covariate, 100 per
covariate for two, 25 for more) by rounding to an even grid when there are
too many unique values. The unique values are shuffled with R's RNG seeded at
8547 (mgcv ``temp.seed(8547)``) and an n-vector of indices records which unique
value each observation uses, so the model matrix never has to be formed.
Reproducing R's random stream exactly (:mod:`purepymgcv._rrng`) makes the
discretized design, and hence the bases set up on it, identical to mgcv's.

Indices are 0-based throughout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .._rrng import RRandom
from ..formula.evaluate import Factor, r_seq_len_out

__all__ = [
    "DiscreteFrame", "compress_df", "check_term", "discrete_mf", "tero", "terms2tensor",
    "tens2matrix", "r_as_character", "uniquecombs_ordered", "spec_margin_terms",
]


# ------------------------------------------------------------ R formatting


def _r_num_str(v: float) -> str:
    """R ``as.character`` for one double: 15 significant digits, fixed or
    scientific notation, whichever is narrower (fixed wins ties)."""
    if v != v:
        return "NA"
    if math.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    if v == 0:
        return "0"
    s = f"{v:.14e}"
    mant, ex = s.split("e")
    e = int(ex)
    neg = 1 if mant[0] == "-" else 0
    digits = mant.lstrip("-").replace(".", "").rstrip("0")
    nsig = max(1, len(digits))
    if e >= 0:
        rgt = max(0, nsig - e - 1)
        wf = neg + e + 1 + (rgt + 1 if rgt > 0 else 0)
    else:
        rgt = nsig - e - 1
        wf = neg + 2 + rgt
    ws = neg + (nsig + 1 if nsig > 1 else 1) + (4 if abs(e) < 100 else 5)
    if wf <= ws:
        return f"{v:.{rgt}f}"
    return f"{v:.{nsig - 1}e}"


def r_as_character(x) -> list[str]:
    """R ``as.character`` for a double vector."""
    return [_r_num_str(float(v)) for v in np.asarray(x, dtype=np.float64).ravel()]


# -------------------------------------------------------------- uniquecombs


def _as_num(v) -> np.ndarray:
    """uniquecombs' numeric coding: factor -> 1-based codes, logical -> 0/1."""
    if isinstance(v, Factor):
        out = v.codes.astype(np.float64) + 1.0
        out[v.codes < 0] = np.nan
        return out
    a = np.asarray(v)
    if a.dtype.kind == "b":
        return a.astype(np.float64)
    return np.asarray(a, dtype=np.float64)


def _from_num(template, num: np.ndarray):
    """Inverse of :func:`_as_num` (restores factors and logicals)."""
    if isinstance(template, Factor):
        codes = np.where(np.isnan(num), -1, num - 1).astype(np.int32)
        return Factor(codes, template.levels, template.ordered, template.contrasts)
    if np.asarray(template).dtype.kind == "b":
        return num != 0
    return num


def uniquecombs_ordered(cols: list[np.ndarray]):
    """mgcv ``uniquecombs(x, ordered=TRUE)`` for numerically coded columns.

    Returns ``(unique_columns, index)`` where ``index[i]`` (0-based) is the
    unique row of observation i. One column: unique values in increasing
    order. Several columns: rows are identified, and ordered (C locale), by
    their text representation ``paste0(x1, "*", x2, ...)`` exactly as in R; the
    first occurrence in data order supplies a row's values.
    """
    if len(cols) == 1:
        xu, inv = np.unique(cols[0], return_inverse=True)
        return [xu], inv.ravel().astype(np.int64)
    A = np.column_stack(cols)
    ur, first, inv = np.unique(A, axis=0, return_index=True, return_inverse=True)
    inv = inv.ravel()
    txt = ["*".join(_r_num_str(float(v)) for v in row) for row in ur]
    rep: dict[str, int] = {}
    for i, t in enumerate(txt):
        j = rep.get(t)
        if j is None or first[i] < first[j]:
            rep[t] = i
    utxt = sorted(rep)  # C collation: byte order (all characters are ASCII)
    pos = {t: j for j, t in enumerate(utxt)}
    to_sorted = np.fromiter((pos[t] for t in txt), dtype=np.int64, count=len(txt))
    rows = np.fromiter((rep[t] for t in utxt), dtype=np.int64, count=len(utxt))
    return [ur[rows, j].copy() for j in range(A.shape[1])], to_sorted[inv]


def _n_unique_rows(cols: list[np.ndarray]) -> int:
    if len(cols) == 1:
        return int(np.unique(cols[0]).shape[0])
    return int(np.unique(np.column_stack(cols), axis=0).shape[0])


def _round_grid(x: np.ndarray, m: int):
    """compress.df rounding of x to ``seq(min(x), max(x), length=m)``.
    Returns (rounded values, grid, 0-based grid index)."""
    lo = float(np.min(x))
    hi = float(np.max(x))
    grid = r_seq_len_out(lo, hi, m)
    dx = grid[1] - grid[0]
    kx = np.rint((x - lo) / dx).astype(np.int64)
    return grid[kx], grid, kx


def _unique1(x: np.ndarray, lim: int, m: int, rounding: bool):
    """One covariate ``uniquecombs(ordered=TRUE)`` with compress.df rounding.

    Hash based (O(n)) counting of unique values, sorting only the unique
    values. Returns ``([unique], index)``, or ``(None, ([unique], index,
    rounded_x))`` when the values were rounded to the grid.
    """
    import pandas as pd

    x0 = x + 0.0  # -0 -> 0 (R's unique treats them as equal)
    # more than lim unique values in a prefix => rounding is certain (cheap exact shortcut)
    many = rounding and x0.shape[0] > 4 * lim and pd.unique(x0[: 4 * lim]).shape[0] > lim
    u = None if many else pd.unique(x0)
    if many or (rounding and u.shape[0] > lim):
        xr, grid, kx = _round_grid(x, m)
        if grid.shape[0] > 1 and np.all(np.diff(grid) > 0):
            present = np.zeros(grid.shape[0], dtype=bool)
            present[kx] = True
            rank = np.cumsum(present) - 1
            return None, ([grid[present]], rank[kx], xr)
        xs, inv = np.unique(xr, return_inverse=True)
        return None, ([xs], inv.ravel().astype(np.int64), xr)
    xs = np.sort(u)
    return [xs], np.searchsorted(xs, x0)


# ---------------------------------------------------------------- compress.df


def compress_df(cols: list, m=None, rng: RRandom | None = None):
    """Port of mgcv ``compress.df``: discretize the covariates in ``cols``
    jointly.

    ``cols`` is a list of equal length vectors (numeric, logical or
    :class:`Factor`). Returns ``(unique_cols, index, nu)``: the unique
    (shuffled) covariate values, the 0-based index of each observation's
    value and the number of unique values. Metric covariates are rounded to
    an even grid of ``m`` points when there are more than ``m^d`` (times the
    number of factor level combinations) unique rows.
    """
    d = len(cols)
    n = len(cols[0])
    if m is None:
        m = 1000 if d == 1 else (100 if d == 2 else 25)
    elif d > 1:
        m = int(np.rint(float(m) ** (1.0 / d))) + 1
    m = int(m)
    mf = mm = 1
    for v in cols:
        if isinstance(v, Factor):
            mf *= int(np.unique(v.codes).shape[0])
        else:
            mm *= m
    num = [_as_num(v) for v in cols]
    lim = mm * mf
    if d == 1 and isinstance(cols[0], Factor) and np.all(cols[0].codes >= 0):
        codes = cols[0].codes  # unique codes in level order, indexed by counting (O(n))
        present = np.bincount(codes, minlength=cols[0].nlevels) > 0
        rank = np.cumsum(present) - 1
        xu = [np.flatnonzero(present).astype(np.float64) + 1.0]
        kidx = rank[codes]
    elif d == 1:
        xu, kidx = _unique1(num[0], lim, m, rounding=not isinstance(cols[0], Factor))
        if xu is None:  # rounded: return values are needed only if all unique
            xu, kidx, num[0] = kidx
    else:
        if _n_unique_rows(num) > lim:
            # Text identification can only merge rows, but distinct doubles
            # with identical 15 digit representations are vanishingly rare:
            # rounding is decided on the numeric count (avoids formatting n rows).
            for i, v in enumerate(cols):
                if isinstance(v, Factor):
                    continue
                num[i] = _round_grid(num[i], m)[0]
        xu, kidx = uniquecombs_ordered(num)
    nu = int(xu[0].shape[0])
    if nu == n:  # all rows unique: return the (possibly rounded) data as is
        return [_from_num(v, x) for v, x in zip(cols, num, strict=True)], np.arange(n, dtype=np.int64), n
    rng = RRandom(8547) if rng is None else rng
    ii = rng.sample_index(nu, nu)  # shuffle to avoid induced dependence between covariates
    out = []
    for v, x in zip(cols, xu, strict=True):
        y = np.empty_like(x)
        y[ii] = x
        out.append(_from_num(v, y))
    return out, ii[kidx], nu


# ---------------------------------------------------------------- check.term


def check_term(term: list[str], rec: dict) -> int:
    """Port of mgcv ``check.term``: index of an existing discretization that
    can be re-used for ``term`` (0 if none)."""
    vn = rec["vnames"]
    ii = [i for i, nm in enumerate(vn) if nm in term]
    if ii:
        i0 = min(ii)
        if len(term) == rec["d"][i0]:
            have = {vn[i] for i in ii}
            if any(t not in have for t in term):
                raise ValueError("bam can not discretize with this nesting structure")
            return rec["ki"][i0]
        raise ValueError("bam can not discretize with this nesting structure")
    return 0


# ---------------------------------------------------------------- discrete.mf


def spec_margin_terms(spec) -> list[list[str]] | None:
    """Covariate groups discretized jointly for a smooth spec (one per
    marginal) or ``None`` for a non tensor smooth (all covariates jointly)."""
    margin = getattr(spec, "margin", None)
    if margin is not None:
        return [list(mg.term) for mg in margin]
    mt = spec.extra.get("discrete_margins") if hasattr(spec, "extra") else None
    if mt is not None:
        return [list(t) for t in mt]
    return None


@dataclass
class DiscreteFrame:
    """Result of :func:`discrete_mf` (mgcv's ``dk`` list).

    ``mf`` maps every input column to its discretized values padded to
    ``maxr`` rows (the first ``nr[name]`` rows are the unique values); ``k`` is
    the n x nk (0-based, int32, column-major) index matrix whose last column
    is the intercept's; ``ks[name] = (start, stop)`` gives the columns of
    ``k`` for a variable.
    """

    mf: dict
    k: np.ndarray
    ks: dict
    nr: dict
    maxr: int
    order: list = field(default_factory=list)  # variables in order of discretization


def _sample_values(rng: RRandom, x, size: int):
    """R ``sample(x, size, replace=TRUE)`` for a vector x (with R's
    length-one numeric quirk)."""
    if isinstance(x, Factor):
        return x.take(rng.sample_index(len(x), size, True))
    a = np.asarray(x)
    if a.shape[0] == 1 and a.dtype.kind in "fiu" and np.isfinite(a[0]) and a[0] >= 1:
        return (rng.sample_index(int(a[0]), size, True) + 1).astype(a.dtype)
    return a[rng.sample_index(a.shape[0], size, True)]


def _concat(a, b):
    if isinstance(a, Factor):
        return Factor(np.concatenate([a.codes, b.codes]), a.levels, a.ordered, a.contrasts)
    return np.concatenate([np.asarray(a), np.asarray(b)], axis=0)


def _take_rows(v, idx):
    if isinstance(v, Factor):
        return v.take(idx)
    out = np.asarray(v)[idx]
    cn = getattr(v, "colnames", None)
    if cn is not None:
        try:
            out.colnames = cn
        except AttributeError:
            pass
    return out


def discrete_mf(specs, columns: dict, names_pmf, m=None, full: bool = True) -> DiscreteFrame:
    """Port of mgcv ``discrete.mf``.

    ``specs`` are the smooth specifications (after :func:`tero` and the
    tensor marking done by ``bam``), ``columns`` the model frame columns by
    name (including ``"(weights)"`` etc.), ``names_pmf`` the column names of the
    parametric model frame, ``m`` the discretization size(s) (None for the
    default). Only ``full=True`` (as used by ``bam`` and ``predict.bamd``) is
    supported.
    """
    if not full:
        raise NotImplementedError("discrete_mf(full=False) is not supported")
    rng = RRandom(8547)
    first = next(iter(columns.values()))
    n = len(first)
    names_pmf = [nm for nm in names_pmf if nm in columns]
    nk_max = len(names_pmf) + 1
    for spec in specs:
        nk_max += (spec.by != "NA") + len(spec.term)
    k = np.empty((n, nk_max), dtype=np.int32, order="F")
    nkc = 0  # k columns used
    ks: dict = {}
    nr: dict = {}
    mf0: dict = {}
    rec = {"vnames": [], "ki": [], "d": []}
    ik = 0
    m_vec = None if m is None else np.atleast_1d(np.asarray(m, dtype=float))
    for ii, spec in enumerate(specs):
        mt = spec_margin_terms(spec)
        nmarg = 1 if mt is None else len(mt)
        maxj = nmarg if spec.by == "NA" else nmarg + 1
        mi = None if m_vec is None else (m_vec[0] if m_vec.shape[0] == 1 else m_vec[ii])
        j = 0
        for jj in range(maxj):
            if jj == 0 and maxj != nmarg:
                termi = [spec.by]
            else:
                termi = list(spec.term) if mt is None else list(mt[j])
                j += 1
            if check_term(termi, rec):
                continue  # re-use an earlier discretization
            for t in termi:
                if t not in columns:
                    raise ValueError(f"variable {t} not found for discretization")
                if not isinstance(columns[t], Factor) and np.ndim(columns[t]) > 1:
                    raise NotImplementedError("discrete=TRUE with matrix arguments to smooths "
                                              "(summation convention) is not supported")
            ucols, kidx, nu = compress_df([columns[t] for t in termi], mi, rng)
            k[:, nkc] = kidx
            for t, u in zip(termi, ucols, strict=True):
                ks[t] = (nkc, nkc + 1)
                nr[t] = nu
                mf0[t] = u
            nkc += 1
            ik += 1
            rec["vnames"].extend(termi)
            rec["ki"].extend([ik] * len(termi))
            rec["d"].extend([len(termi)] * len(termi))
    maxr = max(nr.values()) if nr else 0
    mi = None if m_vec is None else float(np.max(m_vec))
    for nm in names_pmf:
        if nm in rec["vnames"]:
            continue  # re-use previous discretization
        v = columns[nm]
        if not isinstance(v, Factor) and np.ndim(v) == 2:
            a = np.asarray(v, dtype=np.float64)
            ucols, kidx, nu = compress_df([a[:, j] for j in range(a.shape[1])], mi, rng)
            u = np.column_stack([np.asarray(c, dtype=np.float64) for c in ucols])
            if u.shape[1] == 1:
                u = u[:, 0]
            cn = getattr(v, "colnames", None)
            if cn is not None and u.ndim == 2:
                u = u.view(type(v)) if type(v) is not np.ndarray else u
                try:
                    u.colnames = cn
                except AttributeError:
                    pass
        else:
            ucols, kidx, nu = compress_df([v], mi, rng)
            u = ucols[0]
        mf0[nm] = u
        k[:, nkc] = kidx
        ks[nm] = (nkc, nkc + 1)
        nr[nm] = nu
        nkc += 1
        maxr = max(maxr, nu)
    for nm, u in mf0.items():  # pad every discretized column to maxr rows
        if not isinstance(u, Factor) and np.ndim(u) == 2:
            me, nc = u.shape
            flat = np.asarray(u).ravel(order="F")
            draw = flat[rng.sample_index(flat.shape[0], (maxr - me) * nc, True)]
            pad = draw.reshape((maxr - me, nc), order="F")
            up = np.vstack([np.asarray(u), pad])
            cn = getattr(u, "colnames", None)
            if cn is not None:
                try:
                    up = up.view(type(u))
                    up.colnames = cn
                except (AttributeError, TypeError):
                    pass
            mf0[nm] = up
        else:
            me = len(u)
            if me < maxr:
                mf0[nm] = _concat(u, _sample_values(rng, u, maxr - me))
    rows = rng.sample_index(n, maxr, True)
    mf = {}
    for nm, v in columns.items():
        mf[nm] = mf0[nm] if nm in mf0 else _take_rows(v, rows)
    k[:, nkc] = 0  # intercept index column
    ks["(Intercept)"] = (nkc, nkc + 1)
    nr["(Intercept)"] = 1
    nkc += 1
    return DiscreteFrame(mf=mf, k=k[:, :nkc], ks=ks, nr=nr, maxr=maxr, order=list(mf0))


# ---------------------------------------------------------------------- tero


def tero(spec):
    """Port of mgcv ``tero``: re-order te/ti margins so the largest is last.

    As in mgcv, ``fx`` is not re-ordered (mgcv refers to a non existent
    ``fix`` component) while ``mc`` is.
    """
    ns = len(spec.margin)
    maxd = 0
    maxi = 0
    for i in range(ns):
        if spec.margin[i].bs_dim >= maxd:
            maxi = i
            maxd = spec.margin[i].bs_dim
    if maxi < ns - 1:
        ind = list(range(ns))
        ind[maxi] = ns - 1
        ind[ns - 1] = maxi
        spec.margin = [spec.margin[i] for i in ind]
        if spec.mc is not None:
            spec.mc = [spec.mc[i] for i in ind]
        spec.term = [t for mg in spec.margin for t in mg.term]
        spec.label = spec.label[:3] + ",".join(spec.term) + ")"
    return spec


# --------------------------------------------------------------- terms2tensor


@dataclass
class TermTensor:
    X: list  # marginal model matrices
    ts: list  # first marginal of each term (0-based)
    dt: list  # number of marginals of each term
    xname: list  # covariate of each marginal ("(Intercept)" for the intercept)
    term_labels: list
    p: list  # coefficients per term


def terms2tensor(design, frame, nr=None, drop_intercept: bool = False) -> TermTensor | None:
    """Port of mgcv ``terms2tensor`` for the parametric part of a model.

    ``design`` is the :class:`~purepymgcv.formula.design.DesignSpec` of the
    fitted parametric model matrix (so contrasts and factor levels match the
    fit); ``frame`` maps variable labels to values. When ``nr`` (unique row
    counts by variable) is given only the first ``nr[var]`` rows of each
    marginal are formed. Marginals of an interaction are listed in reverse
    variable order so that the row tensor product (first marginal varying
    slowest) reproduces the model matrix column order.
    """
    from ..formula.design import _var_columns

    terms = design.terms
    intercept = bool(terms.intercept)
    nt = len(terms.terms) + int(intercept) - int(bool(drop_intercept))
    if nt <= 0:
        return None
    out = TermTensor(X=[], ts=[], dt=[], xname=[], term_labels=[], p=[])

    def rows(lab):
        v = frame[lab]
        if nr is None:
            return v, len(v)
        r = int(nr[lab])
        return (v.take(np.arange(r)) if isinstance(v, Factor) else np.asarray(v)[:r]), r

    if intercept and not drop_intercept:
        if nr is None:
            r = frame.n if hasattr(frame, "n") else len(next(iter(frame.values())))
        else:
            r = int(nr.get("(Intercept)", 1))
        out.ts.append(0)
        out.dt.append(1)
        out.X.append(np.ones((r, 1)))
        out.xname.append("(Intercept)")
        out.term_labels.append("(Intercept)")
        out.p.append(1)
    for i, t in enumerate(terms.terms):
        out.ts.append(len(out.X))
        out.dt.append(len(t))
        out.term_labels.append(terms.term_labels[i])
        p = 1
        for j in sorted(t, reverse=True):
            lab = terms.var_labels[j]
            v, r = rows(lab)
            code = design.codes[i].get(j, 0)
            M, _ = _var_columns(design, lab, v, code, r)
            out.X.append(np.asfortranarray(M))
            out.xname.append(lab)
            p *= M.shape[1]
        out.p.append(p)
    return out


def tens2matrix(X, ts, dt) -> np.ndarray:
    """Port of mgcv ``tens2matrix``: full model matrix from a
    :func:`terms2tensor` decomposition (testing only)."""
    from ..linalg.kron import tensor_prod_model_matrix

    cols = []
    for t0, d in zip(ts, dt, strict=True):
        cols.append(X[t0] if d == 1 else tensor_prod_model_matrix(X[t0:t0 + d]))
    return np.hstack(cols)
