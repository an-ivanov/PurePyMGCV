"""Cubic regression splines: ``bs="cr"``, ``"cs"`` (shrinkage) and ``"cc"``
(cyclic). Ports of mgcv ``mgcv.c`` (``crspl``, ``getFS``) and ``smooth.r``
(``smooth.construct.cr/cs/cc.smooth.spec``, ``place.knots``, ``cwrap``,
``Predict.matrix.cr/cyclic.smooth``). See Wood (2017, section 5.3.1).
"""

from __future__ import annotations

import warnings

import numba
import numpy as np
import scipy.linalg as sla
import scipy.linalg.lapack as lp
from numba import njit, prange

from .._threads import parallel_launch
from ..formula.evaluate import r_quantile7, r_seq_len_out
from ..linalg.lapack import r_eigen
from .registry import Smooth, register_smooth


def getFS(xk: np.ndarray):
    """``getFS``: penalty S and F (F' maps knot values to second derivatives)."""
    n = xk.shape[0]
    h = np.diff(xk)
    n2 = n - 2
    D = np.zeros((n2, n), order="F")
    for i in range(n2):
        D[i, i] = 1 / h[i]
        D[i, i + 2] = 1 / h[i + 1]
        D[i, i + 1] = -D[i, i] - D[i, i + 2]
    ldB = (h[:n2] + h[1 : n2 + 1]) / 3
    sdB = h[1:n2] / 6
    _, _, D, info = lp.dptsv(ldB, sdB, D, overwrite_d=1, overwrite_e=1, overwrite_b=1)
    if info != 0:
        raise np.linalg.LinAlgError("dptsv failed in getFS")
    F = np.zeros((n, n))
    F[:, 1 : n - 1] = D.T
    S = np.zeros((n, n))
    a = 1 / h[0]
    S[0, :] = D[0, :] * a
    if n > 3:
        a = -1 / h[0] - 1 / h[1]
        b = 1 / h[1]
        S[1, :] = D[0, :] * a + D[1, :] * b
        for j in range(2, n2):
            a = 1 / h[j - 1]
            c = 1 / h[j]
            b = -a - c
            S[j, :] = D[j - 2, :] * a + D[j - 1, :] * b + D[j, :] * c
        j = n2
        a = 1 / h[j - 1]
        b = -1 / h[j - 1] - 1 / h[j]
        S[n2, :] = D[n2 - 2, :] * a + D[n2 - 1, :] * b
    else:
        a = -1 / h[0] - 1 / h[1]
        S[1, :] = D[0, :] * a
    j = n2
    a = 1 / h[j]
    S[n - 1, :] = D[n2 - 1, :] * a
    return S, F


@njit(cache=True, nogil=True)
def _crspl_rows(x, xk, F, X, r0, r1):
    """Rows r0..r1-1 of the ``crspl`` model matrix given F (X zeroed on entry)."""
    nk = xk.shape[0]
    kmax = xk[nk - 1]
    kmin = xk[0]
    for i in range(r0, r1):
        xi = x[i]
        if xi < kmin:
            h = xk[1] - kmin
            xik = xi - kmin
            cjm = -xik * h / 3
            cjp = -xik * h / 6
            for k in range(nk):
                X[i, k] = cjm * F[k, 0] + cjp * F[k, 1]
            X[i, 0] += 1 - xik / h
            X[i, 1] += xik / h
        elif xi > kmax:
            j = nk - 1
            h = kmax - xk[j - 1]
            xik = xi - kmax
            cjm = xik * h / 6
            cjp = xik * h / 3
            for k in range(nk):
                X[i, k] = cjm * F[k, j - 1] + cjp * F[k, j]
            X[i, nk - 2] += -xik / h
            X[i, nk - 1] += 1 + xik / h
        else:
            # find j with xk[j] < xi <= xk[j+1] (j=0 if xi == xk[0])
            j = 0
            jup = nk - 1
            while jup - j > 1:
                jmid = (jup + j) >> 1
                if xi > xk[jmid]:
                    j = jmid
                else:
                    jup = jmid
            xj = xk[j]
            xj1 = xk[j + 1]
            h = xj1 - xj
            ajm = xj1 - xi
            ajp = xi - xj
            cjm = (ajm * (ajm * ajm / h - h)) / 6
            cjp = (ajp * (ajp * ajp / h - h)) / 6
            ajm /= h
            ajp /= h
            for k in range(nk):
                X[i, k] = cjm * F[k, j] + cjp * F[k, j + 1]
            X[i, j] += ajm
            X[i, j + 1] += ajp


@njit(cache=True, nogil=True, parallel=True)
def _crspl_par(x, xk, F, X, nchunk):
    n = x.shape[0]
    for c in prange(nchunk):
        _crspl_rows(x, xk, F, X, c * n // nchunk, (c + 1) * n // nchunk)


def crspl_X(x: np.ndarray, xk: np.ndarray, F: np.ndarray) -> np.ndarray:
    """Model matrix part of ``crspl`` given F: in parallel chunks of rows when
    :func:`purepymgcv._threads.parallel_launch` allows (more than one Numba thread),
    else serially; the rows are the same either way."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    n = x.shape[0]
    X = np.zeros((n, xk.shape[0]))
    if n >= 2048:
        with parallel_launch() as par:
            if par:
                _crspl_par(x, xk, F, X, min(4 * numba.get_num_threads(), n // 512))
                return X
    _crspl_rows(x, xk, F, X, 0, n)
    return X


@register_smooth("cr")
class CRSmooth(Smooth):
    """Cubic regression spline (``cr.smooth``)."""

    shrink = None
    noterp = True

    @classmethod
    def construct(cls, spec, data, knots):
        obj = cls(spec)
        if len(obj.term) != 1:
            raise ValueError("Basis only handles 1D smooths")
        x = np.asarray(data[obj.term[0]], dtype=np.float64)
        k = None if knots is None else knots.get(obj.term[0])
        if obj.bs_dim < 0:
            obj.bs_dim = 10
        if obj.bs_dim < 3:
            obj.bs_dim = 3
            warnings.warn("basis dimension, k, increased to minimum possible\n")
        xu = np.unique(x)
        nk = obj.bs_dim
        if xu.shape[0] < nk:
            raise ValueError(f"{obj.term[0]} has insufficient unique values to support {nk} "
                             "knots: reduce k.")
        if k is None:
            k = r_quantile7(xu, r_seq_len_out(0.0, 1.0, nk))
        k = np.asarray(k, dtype=np.float64)
        if k.shape[0] != nk:
            raise ValueError("number of supplied knots != k for a cr smooth")
        S, F = getFS(k)
        obj.X = crspl_X(x, k, F)
        obj.S = []
        if not obj.fixed:
            S = (S + S.T) / 2
            if cls.shrink is not None:
                vals, vecs = r_eigen(S)
                vals[nk - 2] = vals[nk - 3] * cls.shrink
                vals[nk - 1] = vals[nk - 2] * cls.shrink
                S = vecs @ (vals[:, None] * vecs.T)
            obj.S = [S]
        if cls.shrink is None:
            obj.rank = [nk - 2]
            obj.null_space_dim = 2
        else:
            obj.rank = [nk]
            obj.null_space_dim = 0
        obj.df = obj.bs_dim
        obj.xp = k
        obj.F = F
        return obj

    def predict_matrix(self, data):
        x = np.asarray(data[self.term[0]], dtype=np.float64)
        if x.shape[0] < 1:
            raise ValueError("no data to predict at")
        return crspl_X(x, self.xp, self.F)


@register_smooth("cs")
class CSSmooth(CRSmooth):
    """Cubic regression spline with shrinkage (``cs.smooth``)."""

    shrink = 0.1


def place_knots(x, nk: int) -> np.ndarray:
    """mgcv ``place.knots``: nk knots evenly through the sorted unique x."""
    x = np.unique(np.asarray(x, dtype=np.float64))
    n = x.shape[0]
    if nk > n:
        raise ValueError("more knots than unique data values is not allowed")
    if nk < 2:
        raise ValueError("too few knots")
    if nk == 2:
        return np.array([x[0], x[-1]])
    delta = (n - 1) / (nk - 1)
    i = np.arange(1, nk - 1)
    lbi = np.floor(delta * i).astype(np.int64) + 1
    frac = delta * i + 1 - lbi
    knot = np.empty(nk)
    knot[0] = x[0]
    knot[-1] = x[-1]
    knot[1:-1] = x[lbi - 1] * (1 - frac) + x[lbi] * frac
    return knot


def cwrap(x0: float, x1: float, x: np.ndarray) -> np.ndarray:
    """mgcv ``cwrap``: map x onto [x0, x1] periodically."""
    x = np.array(x, dtype=np.float64, copy=True)
    h = x1 - x0
    if x.max() > x1:
        ind = x > x1
        x[ind] = x0 + np.mod(x[ind] - x1, h)
    if x.min() < x0:
        ind = x < x0
        x[ind] = x1 - np.mod(x0 - x[ind], h)
    return x


def _getBD(x):
    n = x.shape[0]
    h = x[1:] - x[:-1]
    n = n - 1
    B = np.zeros((n, n))
    D = np.zeros((n, n))
    B[0, 0] = (h[n - 1] + h[0]) / 3
    B[0, 1] = h[0] / 6
    B[0, n - 1] = h[n - 1] / 6
    D[0, 0] = -(1 / h[0] + 1 / h[n - 1])
    D[0, 1] = 1 / h[0]
    D[0, n - 1] = 1 / h[n - 1]
    for i in range(1, n - 1):
        B[i, i - 1] = h[i - 1] / 6
        B[i, i] = (h[i - 1] + h[i]) / 3
        B[i, i + 1] = h[i] / 6
        D[i, i - 1] = 1 / h[i - 1]
        D[i, i] = -(1 / h[i - 1] + 1 / h[i])
        D[i, i + 1] = 1 / h[i]
    B[n - 1, n - 2] = h[n - 2] / 6
    B[n - 1, n - 1] = (h[n - 2] + h[n - 1]) / 3
    B[n - 1, 0] = h[n - 1] / 6
    D[n - 1, n - 2] = 1 / h[n - 2]
    D[n - 1, n - 1] = -(1 / h[n - 2] + 1 / h[n - 1])
    D[n - 1, 0] = 1 / h[n - 1]
    return B, D


def _cyclic_pred(x, knots, BD):
    n = knots.shape[0]
    h = knots[1:] - knots[:-1]
    if x.max() > knots.max() or x.min() < knots.min():
        x = cwrap(knots.min(), knots.max(), x)
    # R: for (i in n:2) j[x<=knots[i]] <- i, i.e. the smallest 1-based i >= 2 with x <= knots[i]
    j = np.maximum(np.searchsorted(knots, x, side="left") + 1, 2)
    j1 = j - 1
    hj = j - 1
    j = np.where(j == n, 1, j)
    I = np.eye(n - 1)
    kj1 = knots[j1]          # knots[j1+1] in R (1-based)
    kj1m = knots[j1 - 1]     # knots[j1] in R
    hh = h[hj - 1]
    a = kj1 - x
    b = x - kj1m
    X = (BD[j1 - 1] * (a ** 3)[:, None] / (6 * hh)[:, None]
         + BD[j - 1] * (b ** 3)[:, None] / (6 * hh)[:, None]
         - BD[j1 - 1] * (hh * a / 6)[:, None]
         - BD[j - 1] * (hh * b / 6)[:, None]
         + I[j1 - 1] * (a / hh)[:, None]
         + I[j - 1] * (b / hh)[:, None])
    return X


@register_smooth("cc")
class CCSmooth(Smooth):
    """Cyclic cubic regression spline (``cyclic.smooth``)."""

    noterp = True

    @classmethod
    def construct(cls, spec, data, knots):
        obj = cls(spec)
        if len(obj.term) != 1:
            raise ValueError("Basis only handles 1D smooths")
        x = np.asarray(data[obj.term[0]], dtype=np.float64)
        if obj.bs_dim < 0:
            obj.bs_dim = 10
        if obj.bs_dim < 4:
            obj.bs_dim = 4
            warnings.warn("basis dimension, k, increased to minimum possible\n")
        nk = obj.bs_dim
        k = None if knots is None else knots.get(obj.term[0])
        if k is None:
            k = place_knots(x, nk)
        k = np.asarray(k, dtype=np.float64)
        if k.shape[0] == 2:
            k = place_knots(np.concatenate([k, x]), nk)
        if k.shape[0] != nk:
            raise ValueError("number of supplied knots != k for a cc smooth")
        B, D = _getBD(k)
        BD = sla.solve(B, D)
        obj.S = []
        if not obj.fixed:
            S = D.T @ BD
            obj.S = [(S + S.T) / 2]
        obj.BD = BD
        obj.xp = k
        obj.X = obj.predict_matrix(data)
        obj.rank = [obj.X.shape[1] - 1]
        obj.df = obj.bs_dim - 1
        obj.null_space_dim = 1
        return obj

    def predict_matrix(self, data):
        x = np.asarray(data[self.term[0]], dtype=np.float64)
        if x.shape[0] < 1:
            raise ValueError("no data to predict at")
        return _cyclic_pred(x, self.xp, self.BD)
