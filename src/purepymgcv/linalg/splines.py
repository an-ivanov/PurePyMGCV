"""B-spline design matrices: a port of R's ``splines::splineDesign`` /
``spline.des`` (R ``splines.c``: ``set_cursor``, ``basis_funcs``,
``evaluate``, ``spline_basis``) and mgcv's cyclic ``cSplineDes``
(``smooth.r``).

The non-zero basis functions (or their derivatives) at each x are computed
by de Boor's recursion in a Numba kernel; the R-level handling of
``outer.ok`` (temporarily repeating boundary knots) is reproduced exactly.
"""

from __future__ import annotations

import numpy as np
from numba import njit

__all__ = ["spline_design", "spline_des", "c_spline_des"]


@njit(cache=True, nogil=True)
def _set_cursor(knots, order, x):
    nk = knots.shape[0]
    curs = -1
    boundary = False
    for i in range(nk):
        if knots[i] >= x:
            curs = i
        if knots[i] > x:
            break
    if curs > nk - order:
        last_legit = nk - order
        if x == knots[last_legit]:
            boundary = True
            curs = last_legit
    return curs, boundary


@njit(cache=True, nogil=True)
def _diff_table(knots, curs, x, ndiff, rdel, ldel):
    for i in range(ndiff):
        rdel[i] = knots[curs + i] - x
        ldel[i] = x - knots[curs - (i + 1)]


@njit(cache=True, nogil=True)
def _basis_funcs(knots, curs, ordm1, x, b, rdel, ldel):
    _diff_table(knots, curs, x, ordm1, rdel, ldel)
    b[0] = 1.0
    for j in range(1, ordm1 + 1):
        saved = 0.0
        for r in range(j):
            den = rdel[r] + ldel[j - 1 - r]
            if den != 0:
                term = b[r] / den
                b[r] = saved + rdel[r] * term
                saved = ldel[j - 1 - r] * term
            else:
                if r != 0 or rdel[r] != 0.0:
                    b[r] = saved
                saved = 0.0
        b[j] = saved


@njit(cache=True, nogil=True)
def _evaluate(knots, curs, boundary, ordm1, x, nder, a, rdel, ldel):
    ti = curs
    outer = ordm1
    if boundary and nder == ordm1:
        return 0.0
    while nder > 0:
        nder -= 1
        lpt = ti - outer
        for inner in range(outer):
            a[inner] = outer * (a[inner + 1] - a[inner]) / (knots[lpt + inner + outer] - knots[lpt + inner])
        outer -= 1
    _diff_table(knots, curs, x, outer, rdel, ldel)
    while outer > 0:
        outer -= 1
        # apt = a, lpt = ldel + outer, rpt = rdel, inner = outer + 1
        for inner in range(outer + 1):
            a[inner] = (a[inner + 1] * ldel[outer - inner] + a[inner] * rdel[inner]) / (
                rdel[inner] + ldel[outer - inner])
    return a[0]


@njit(cache=True, nogil=True)
def _spline_basis(knots, ord_, x, derivs):
    nk = knots.shape[0]
    nx = x.shape[0]
    nd = derivs.shape[0]
    ordm1 = ord_ - 1
    vals = np.empty((nx, ord_))
    offsets = np.empty(nx, dtype=np.int64)
    rdel = np.empty(max(ordm1, 1))
    ldel = np.empty(max(ordm1, 1))
    a = np.empty(ord_ + 1)
    for i in range(nx):
        curs, boundary = _set_cursor(knots, ord_, x[i])
        io = curs - ord_
        offsets[i] = io
        if io < 0 or io > nk:
            for j in range(ord_):
                vals[i, j] = np.nan
        elif derivs[i % nd] > 0:
            d = derivs[i % nd]
            for ii in range(ord_):
                for j in range(ord_):
                    a[j] = 0.0
                a[ii] = 1.0
                vals[i, ii] = _evaluate(knots, curs, boundary, ordm1, x[i], d, a, rdel, ldel)
        else:
            _basis_funcs(knots, curs, ordm1, x[i], vals[i], rdel, ldel)
    return vals, offsets


def spline_design(knots, x, ord: int = 4, derivs=0, outer_ok: bool = False) -> np.ndarray:
    """R ``splines::splineDesign(knots, x, ord, derivs, outer.ok)`` (dense)."""
    knots = np.sort(np.asarray(knots, dtype=np.float64).ravel())
    nk = knots.shape[0]
    if nk <= 0:
        raise ValueError("must have at least 'ord' knots")
    x = np.asarray(x, dtype=np.float64).ravel()
    nx = x.shape[0]
    derivs = np.atleast_1d(np.asarray(derivs, dtype=np.int64))
    if derivs.shape[0] > nx:
        raise ValueError("length of 'derivs' is larger than length of 'x'")
    if derivs.shape[0] < 1:
        raise ValueError("empty 'derivs'")
    ord = int(ord)
    if ord > nk or ord < 1:
        raise ValueError("'ord' must be positive integer, at most the number of knots")
    if not outer_ok and nk < 2 * ord - 1:
        raise ValueError(f"need at least 2*ord -1 (={2 * ord - 1}) knots")
    if np.any(derivs >= ord):
        raise ValueError(f"derivs = {int(derivs.max())} >= ord = {ord}, but should be in {{0,..,ord-1}}")
    degree = ord - 1
    need_outer = bool(np.any((x < knots[ord - 1]) | (knots[nk - degree - 1] < x)))
    x_out = False
    in_x = None
    xx = x
    kk = knots
    if need_outer:
        if not outer_ok:
            raise ValueError(f"the 'x' data must be in the range {knots[ord - 1]:g} to "
                             f"{knots[nk - degree - 1]:g} unless you set 'outer.ok = TRUE'")
        in_x = (knots[0] <= x) & (x <= knots[nk - 1])
        x_out = not bool(np.all(in_x))
        if x_out:
            xx = x[in_x]
        dkn = np.diff(knots)[::-1]
        pos = np.flatnonzero(dkn > 0)
        first = int(pos[0]) + 1 if pos.size else 0  # R match(TRUE, dkn > 0)
        nrep = max(0, ord - first) if pos.size else 0
        idx = np.concatenate([np.zeros(degree, dtype=np.int64), np.arange(nk),
                              np.full(nrep, nk - 1, dtype=np.int64)])
        kk = knots[idx]
    # R passes 'derivs' unchanged to C (recycled by index), even when x was subset
    vals, offsets = _spline_basis(kk, ord, xx, derivs)
    ncoef = nk - ord
    design = np.zeros((nx, ncoef))
    rows = np.flatnonzero(in_x) if (need_outer and x_out) else np.arange(nx)
    jj = offsets[:, None] + np.arange(1, ord + 1)[None, :]  # 1-based as in R
    if need_outer:
        jj = jj - degree
        ok = (jj >= 1) & (jj <= ncoef)
        rr = np.broadcast_to(rows[:, None], jj.shape)
        design[rr[ok], jj[ok] - 1] = vals[ok]
    else:
        design[np.broadcast_to(rows[:, None], jj.shape), jj - 1] = vals
    return design


def spline_des(knots, x, ord: int = 4, derivs=None, outer_ok: bool = False) -> np.ndarray:
    """R ``splines::spline.des(...)$design``."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if derivs is None:
        derivs = np.zeros(x.shape[0], dtype=np.int64)
    return spline_design(knots, x, ord, derivs, outer_ok=outer_ok)


def c_spline_des(x, knots, ord: int = 4, derivs=0) -> np.ndarray:
    """mgcv ``cSplineDes``: cyclic B-spline design matrix."""
    knots = np.sort(np.asarray(knots, dtype=np.float64).ravel())
    x = np.array(x, dtype=np.float64, copy=True).ravel()
    nk = knots.shape[0]
    if ord < 2:
        raise ValueError("order too low")
    if nk < ord:
        raise ValueError("too few knots")
    k1 = knots[0]
    if x.min() < k1 or x.max() > knots[nk - 1]:
        raise ValueError("x out of range")
    xc = knots[nk - ord]
    knots2 = np.concatenate([k1 - (knots[nk - 1] - knots[nk - ord: nk - 1]), knots])
    ind = x > xc
    X1 = spline_design(knots2, x, ord, derivs, outer_ok=True)
    x[ind] = x[ind] - knots2.max() + k1
    if ind.any():
        X2 = spline_design(knots2, x[ind], ord, derivs, outer_ok=True)
        X1[ind, :] = X1[ind, :] + X2
    return X1
