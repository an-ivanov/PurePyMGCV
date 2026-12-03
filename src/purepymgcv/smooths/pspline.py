"""P-splines (``bs="ps"``) and cyclic P-splines (``bs="cp"``).

Ports mgcv ``smooth.construct.ps.smooth.spec``,
``Predict.matrix.pspline.smooth``, ``smooth.construct.cp.smooth.spec`` and
``Predict.matrix.cpspline.smooth`` (``smooth.r``): B-spline bases on evenly
spaced knots with discrete difference penalties (Eilers and Marx, 1996),
including mgcv's linear extrapolation beyond the knot range.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..formula.evaluate import r_mean, r_seq_len_out
from ..linalg.linpack import LinpackQR
from ..linalg.splines import c_spline_des, spline_des
from .cubic import cwrap
from .registry import Smooth, register_smooth

__all__ = ["PSpline", "CPSpline", "r_poly", "null_space_basis"]


def _is_na(v) -> bool:
    return v is None or (isinstance(v, float) and np.isnan(v))


def _m_vector(p_order, default=2):
    """``if (length(p.order)==1) rep(p.order,2) else p.order; m[is.na(m)] <- 2``."""
    if p_order is None:
        m = [None, None]
    else:
        m = list(np.atleast_1d(np.asarray(p_order, dtype=object)))
        if len(m) == 1:
            m = [m[0], m[0]]
    return [default if _is_na(v) else int(v) for v in m]


def r_poly(x, degree: int) -> np.ndarray:
    """R ``stats::poly(x, degree)`` (orthogonal polynomials, columns 1..degree)."""
    x = np.asarray(x, dtype=np.float64)
    xbar = r_mean(x)
    xc = x - xbar
    X = np.column_stack([xc ** d for d in range(degree + 1)])
    qr = LinpackQR(X)
    z = np.zeros_like(qr.qr)
    d = np.arange(min(z.shape))
    z[d, d] = qr.qr[d, d]
    Z = qr.qy(z)
    norm2 = np.sum(Z * Z, axis=0)
    return (Z / np.sqrt(norm2))[:, 1:]


def null_space_basis(p: int, nsd: int):
    """mgcv's orthogonal basis ``N`` for a difference-penalty null space."""
    if nsd <= 0:
        return None
    if nsd == 1:
        return np.ones((p, 1))
    return np.column_stack([np.full(p, 1 / np.sqrt(p)), r_poly(np.arange(1, p + 1, dtype=float), nsd - 1)])


def _difference_matrix(p: int, order: int) -> np.ndarray:
    Id = np.eye(p)
    return np.diff(Id, n=order, axis=0) if order > 0 else Id


@register_smooth("ps")
class PSpline(Smooth):
    """P-spline (``pspline.smooth``)."""

    @classmethod
    def construct(cls, spec, data, knots):
        obj = cls(spec)
        m = _m_vector(obj.p_order)
        obj.p_order = m
        if obj.bs_dim < 0:
            obj.bs_dim = max(10, m[0] + 1)
        nk = obj.bs_dim - m[0]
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
        if k is None or len(k) == 2:
            xr = xu - xl
            xl = xl - xr * 0.001
            xu = xu + xr * 0.001
            dx = (xu - xl) / (nk - 1)
            k = r_seq_len_out(xl - dx * (m[0] + 1), xu + dx * (m[0] + 1), nk + 2 * m[0] + 2)
        else:
            k = np.asarray(k, dtype=np.float64)
            if len(k) != nk + 2 * m[0] + 2:
                raise ValueError(f"there should be {nk + 2 * m[0] + 2} supplied knots")
        obj.deriv = 0
        obj.X = spline_des(k, x, m[0] + 2, np.zeros(x.shape[0], dtype=np.int64))
        if np.sum(np.sum(obj.X, axis=0) == 0) > 0:
            warnings.warn("there is *no* information about some basis coefficients")
        if np.unique(x).shape[0] < obj.bs_dim:
            warnings.warn("basis dimension is larger than number of unique covariates")
        obj.mono = 0
        obj.D = _difference_matrix(obj.bs_dim, m[1])
        obj.S = [obj.D.T @ obj.D]
        obj.rank = [obj.bs_dim - m[1]]
        obj.null_space_dim = m[1]
        obj.knots = np.asarray(k)
        obj.m = m
        obj.N = null_space_basis(obj.bs_dim, obj.null_space_dim)
        return obj

    def predict_matrix(self, data):
        return _pspline_predict(self.term[0], self.knots, self.m[0], getattr(self, "deriv", 0) or 0, data)


def _pspline_predict(term, knots, m1, deriv, data):
    """``Predict.matrix.pspline.smooth`` (with linear extrapolation)."""
    m = m1 + 1
    ll = knots[m]
    ul = knots[len(knots) - m - 1]
    m = m + 1
    x = np.asarray(data[term], dtype=np.float64)
    n = x.shape[0]
    ind = (x <= ul) & (x >= ll)
    if np.sum(ind) == n:
        return spline_des(knots, x, m, np.full(n, deriv, dtype=np.int64))
    D = spline_des(knots, np.array([ll, ll, ul, ul]), m, np.array([0, 1, 0, 1]))
    X = np.zeros((n, D.shape[1]))
    nin = int(np.sum(ind))
    if nin > 0:
        X[ind, :] = spline_des(knots, x[ind], m, np.full(nin, deriv, dtype=np.int64))
    if deriv < 2:
        ind = x < ll
        if ind.any():
            if deriv == 0:
                X[ind, :] = np.column_stack([np.ones(ind.sum()), x[ind] - ll]) @ D[0:2, :]
            else:
                X[ind, :] = D[1, :]
        ind = x > ul
        if ind.any():
            if deriv == 0:
                X[ind, :] = np.column_stack([np.ones(ind.sum()), x[ind] - ul]) @ D[2:4, :]
            else:
                X[ind, :] = D[3, :]
    return X


@register_smooth("cp")
class CPSpline(Smooth):
    """Cyclic P-spline (``cpspline.smooth``)."""

    @classmethod
    def construct(cls, spec, data, knots):
        obj = cls(spec)
        m = _m_vector(obj.p_order)
        obj.p_order = m
        if obj.bs_dim < 0:
            obj.bs_dim = max(10, m[0])
        nk = obj.bs_dim + 1
        if nk <= m[0]:
            raise ValueError("basis dimension too small for b-spline order")
        if len(obj.term) != 1:
            raise ValueError("Basis only handles 1D smooths")
        x = np.asarray(data[obj.term[0]], dtype=np.float64)
        k = None if knots is None else knots.get(obj.term[0])
        if k is None:
            x0, x1 = float(x.min()), float(x.max())
        elif len(k) == 2:
            x0, x1 = float(np.min(k)), float(np.max(k))
            if x0 > x.min() or x1 < x.max():
                raise ValueError("knot range does not include data")
        if k is None or len(k) == 2:
            k = r_seq_len_out(x0, x1, nk)
        else:
            k = np.asarray(k, dtype=np.float64)
            if len(k) != nk:
                raise ValueError(f"there should be {nk} supplied knots")
        obj.X = c_spline_des(x, k, ord=m[0] + 2)
        if np.sum(np.sum(obj.X, axis=0) == 0) > 0:
            warnings.warn("knot range is so wide that there is *no* information about some basis coefficients")
        p_ord = m[1]
        np_ = obj.X.shape[1]
        if p_ord > np_ - 1:
            raise ValueError("penalty order too high for basis dimension")
        De = np.eye(np_ + p_ord)
        if p_ord > 0:
            De = np.diff(De, n=p_ord, axis=0)
            D = De[:, p_ord:].copy()
            D[:, np_ - p_ord:] += De[:, :p_ord]
        else:
            D = De
        obj.S = [D.T @ D]
        obj.rank = [np_ - 1]
        obj.null_space_dim = 1
        obj.knots = np.asarray(k)
        obj.m = m
        return obj

    def predict_matrix(self, data):
        x = np.asarray(data[self.term[0]], dtype=np.float64)
        k0, k1 = float(self.knots.min()), float(self.knots.max())
        if x.min() < k0 or x.max() > k1:
            x = cwrap(k0, k1, x)
        return c_spline_des(x, self.knots, self.m[0] + 2)
