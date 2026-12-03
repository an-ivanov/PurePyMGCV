"""B-splines with derivative based penalties (``bs="bs"``).

Ports mgcv ``smooth.construct.bs.smooth.spec`` and
``Predict.matrix.Bspline.smooth`` (``smooth.r``): penalties are the integrals
of squared derivatives, computed exactly by mapping each knot interval to
[-1, 1] and using a banded Cholesky factor (``bandchol``, LAPACK ``dpbtrf``)
of the integration weight matrix (Wood, 2017, "P-splines with derivative
based penalties and tensor product smoothing of unevenly distributed data").
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg.lapack as lp

from ..formula.evaluate import r_seq_len_out
from ..linalg.splines import spline_des
from .pspline import _is_na, _pspline_predict, null_space_basis
from .registry import Smooth, register_smooth

__all__ = ["BSpline", "sdiag", "bandchol"]


def sdiag(A, k: int = 0) -> np.ndarray:
    """mgcv ``sdiag``: k-th super (k>0) or sub (k<0) diagonal of A."""
    A = np.asarray(A)
    n, p = A.shape
    if k > p - 1 or -k > n - 1:
        return np.zeros(0)
    if k >= 0:
        i = np.arange(n)
        j = np.arange(k, p)
    else:
        i = np.arange(-k, n)
        j = np.arange(p)
    L = min(len(i), len(j))
    return A[i[:L], j[:L]]


def bandchol(B: np.ndarray) -> np.ndarray:
    """mgcv ``bandchol`` for band storage B (k x n, leading diagonal first).

    Returns the diagonals of the Cholesky factor in the same storage, or
    raises if not positive definite.
    """
    ab = np.array(B, dtype=np.float64, order="F", copy=True)
    c, info = lp.dpbtrf(ab, lower=1)
    if info < 0:
        raise ValueError("something wrong with inputs to LAPACK routine")
    if info > 0:
        raise np.linalg.LinAlgError("band matrix not positive definite")
    return c


def _bs_m(p_order):
    if p_order is None:
        po = [None]
    else:
        po = list(np.atleast_1d(np.asarray(p_order, dtype=object)))
    if len(po) == 1:
        v = po[0]
        m = [v, None if _is_na(v) else max(0, int(v) - 1)]
    else:
        m = po
    m = [None if _is_na(v) else v for v in m]
    if m[0] is None:
        if m[1] is None:
            m = [3, 2]
        else:
            m[0] = int(m[1]) + 1
    if m[1] is None:
        m[1] = max(0, int(m[0]) - 1)
    return [int(v) for v in m]


@register_smooth("bs")
class BSpline(Smooth):
    """B-spline with derivative penalties (``Bspline.smooth``)."""

    @classmethod
    def construct(cls, spec, data, knots):
        obj = cls(spec)
        m = _bs_m(obj.p_order)
        obj.m = obj.p_order = m
        if obj.bs_dim < 0:
            obj.bs_dim = max(10, m[0])
        nk = obj.bs_dim - m[0] + 1
        if nk <= 0:
            raise ValueError("basis dimension too small for b-spline order")
        if len(obj.term) != 1:
            raise ValueError("Basis only handles 1D smooths")
        x = np.asarray(data[obj.term[0]], dtype=np.float64)
        k = None if knots is None else knots.get(obj.term[0])
        if k is None:
            xl, xu = float(x.min()), float(x.max())
        elif len(k) == 2:
            xl, xu = float(np.min(k)), float(np.max(k))
            if xl > x.min() or xu < x.max():
                raise ValueError("knot range does not include data")
        if k is not None and len(k) == 4 and len(k) < nk + 2 * m[0]:
            k = np.sort(np.asarray(k, dtype=np.float64))
            dx = (k[3] - k[0]) / (nk - 1)
            ko = (k[0] - dx * m[0], k[3] + dx * m[0])
            k = np.concatenate([r_seq_len_out(ko[0], k[0], m[0] + 1),
                                r_seq_len_out(k[1], k[2], max(0, nk - 2)) if nk - 2 > 0 else np.zeros(0),
                                r_seq_len_out(k[3], ko[1], m[0] + 1)])
        elif k is None or len(k) == 2:
            xr = xu - xl
            xl = xl - xr * 0.001
            xu = xu + xr * 0.001
            dx = (xu - xl) / (nk - 1)
            k = r_seq_len_out(xl - dx * m[0], xu + dx * m[0], nk + 2 * m[0])
        else:
            k = np.asarray(k, dtype=np.float64)
            if len(k) != nk + 2 * m[0]:
                raise ValueError(f"there should be {nk + 2 * m[0]} supplied knots")
        obj.X = spline_des(k, x, m[0] + 1, np.zeros(x.shape[0], dtype=np.int64))
        if np.sum(np.sum(obj.X, axis=0) == 0) > 0:
            warnings.warn("there is *no* information about some basis coefficients")
        if np.unique(x).shape[0] < obj.bs_dim:
            warnings.warn("basis dimension is larger than number of unique covariates")
        obj.knots = np.asarray(k)
        k0 = obj.knots[m[0]: m[0] + nk]  # interior knots
        obj.D = []
        obj.S = []
        m2 = m[1:]
        if len(set(m2)) < len(m2):
            raise ValueError("multiple penalties of the same order is silly")
        for mi in m2:
            pord = m[0] - mi
            if pord < 0:
                raise ValueError("requested non-existent derivative in B-spline penalty")
            h = np.diff(k0)
            if pord == 0:
                k1 = (k0[1:nk] + k0[: nk - 1]) / 2
            else:
                h1 = np.repeat(h / pord, pord)
                k1 = np.cumsum(np.concatenate([[k0[0]], h1]))
            D = _pspline_predict(obj.term[0], obj.knots, m[0] - 1, mi, {obj.term[0]: k1})
            if pord == 0:
                Dm = np.sqrt(h)[:, None] * D
            else:
                s = r_seq_len_out(-1.0, 1.0, pord + 1)
                V = s[:, None] ** np.arange(pord + 1)[None, :]
                P = np.linalg.solve(V, np.eye(pord + 1))
                ij = np.arange(1, pord + 2)[:, None] + np.arange(1, pord + 2)[None, :]
                H = (1 + (-1.0) ** (ij - 2)) / (ij - 1)
                W1 = P.T @ H @ P
                h = h / 2
                nh = h.shape[0]
                ld0 = np.tile(sdiag(W1), nh) * np.repeat(h, pord + 1)
                i1 = np.concatenate([np.tile(np.arange(1, pord + 1), nh)
                                     + np.repeat(np.arange(nh) * (pord + 1), pord), [ld0.shape[0]]])
                ld = ld0[i1 - 1].copy()
                i0 = np.arange(1, nh) * pord + 1
                i2 = np.arange(1, nh) * (pord + 1)
                ld[i0 - 1] = ld[i0 - 1] + ld0[i2 - 1]
                B = np.zeros((pord + 1, ld.shape[0]))
                B[0, :] = ld
                for kk in range(1, pord + 1):
                    diwk = sdiag(W1, kk)
                    ind = np.arange(ld.shape[0] - kk)
                    v = np.repeat(h, pord) * np.tile(np.concatenate([diwk, np.zeros(kk - 1)]), nh)
                    B[kk, ind] = v[ind]
                B = bandchol(B)
                D1 = B[0, :][:, None] * D
                for kk in range(1, pord + 1):
                    ind = np.arange(D.shape[0] - kk)
                    D1[ind, :] = D1[ind, :] + B[kk, ind][:, None] * D[ind + kk, :]
                Dm = D1
            obj.D.append(Dm)
            obj.S.append(Dm.T @ Dm)
        obj.rank = [obj.bs_dim - v for v in m2]
        obj.null_space_dim = min(m2)
        obj.N = null_space_basis(obj.bs_dim, obj.null_space_dim)
        obj.deriv = 0
        obj.mono = 0
        return obj

    def predict_matrix(self, data):
        return _pspline_predict(self.term[0], self.knots, self.m[0] - 1, getattr(self, "deriv", 0) or 0, data)
