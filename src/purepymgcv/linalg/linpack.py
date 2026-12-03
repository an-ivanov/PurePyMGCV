"""R's default QR decomposition: LINPACK ``dqrdc2`` with ``dqrsl`` for applying Q.

R's ``qr()`` uses LINPACK ``dqrdc2`` (limited column pivoting: columns whose
norm falls below ``tol`` times their original norm are moved to the end) unless
``LAPACK=TRUE``. mgcv relies on it for absorbing identifiability constraints
(``smoothCon``), building ``contr.poly``/``poly`` bases and ``get.null.coef``,
so its Householder convention is reproduced exactly here. Source: R
``src/appl/dqrdc2.f`` and ``dqrsl.f`` (GPL-2 | GPL-3, R Core Team).
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _nrm2(x: np.ndarray) -> float:
    # scaled sum of squares, as in reference BLAS dnrm2 (overflow safe)
    n = x.shape[0]
    if n < 1:
        return 0.0
    if n == 1:
        return abs(x[0])
    scale = 0.0
    ssq = 1.0
    for i in range(n):
        if x[i] != 0.0:
            absxi = abs(x[i])
            if scale < absxi:
                ssq = 1.0 + ssq * (scale / absxi) ** 2
                scale = absxi
            else:
                ssq += (absxi / scale) ** 2
    return scale * math.sqrt(ssq)


@njit(cache=True, nogil=True)
def _dot(x: np.ndarray, y: np.ndarray) -> float:
    s = 0.0
    for i in range(x.shape[0]):
        s += x[i] * y[i]
    return s


@njit(cache=True, nogil=True)
def dqrdc2(x: np.ndarray, tol: float):
    """In-place LINPACK dqrdc2 on Fortran-ordered ``x`` (n x p).

    Returns ``(rank, qraux, pivot)`` with 0-based pivot; ``x`` then holds the
    compact QR as in R's ``qr()$qr``.
    """
    n, p = x.shape
    qraux = np.zeros(p)
    work = np.zeros((p, 2))
    jpvt = np.arange(p)
    for j in range(p):
        qraux[j] = _nrm2(x[:, j])
        work[j, 0] = qraux[j]
        work[j, 1] = qraux[j]
        if work[j, 1] == 0.0:
            work[j, 1] = 1.0
    lup = min(n, p)
    k = p + 1  # 1-based count as in the Fortran
    tmpcol = np.empty(n)
    for l in range(lup):
        # cycle negligible columns to the end
        while not (l + 1 >= k or qraux[l] >= work[l, 1] * tol):
            for i in range(n):
                tmpcol[i] = x[i, l]
            for j in range(l + 1, p):
                for i in range(n):
                    x[i, j - 1] = x[i, j]
            for i in range(n):
                x[i, p - 1] = tmpcol[i]
            i0 = jpvt[l]
            t = qraux[l]
            tt = work[l, 0]
            ttt = work[l, 1]
            for j in range(l + 1, p):
                jpvt[j - 1] = jpvt[j]
                qraux[j - 1] = qraux[j]
                work[j - 1, 0] = work[j, 0]
                work[j - 1, 1] = work[j, 1]
            jpvt[p - 1] = i0
            qraux[p - 1] = t
            work[p - 1, 0] = tt
            work[p - 1, 1] = ttt
            k -= 1
        if l == n - 1:
            continue
        nrmxl = _nrm2(x[l:, l])
        if nrmxl == 0.0:
            continue
        if x[l, l] != 0.0:
            nrmxl = math.copysign(nrmxl, x[l, l])
        sc = 1.0 / nrmxl
        for i in range(l, n):
            x[i, l] *= sc
        x[l, l] = 1.0 + x[l, l]
        for j in range(l + 1, p):
            t = -_dot(x[l:, l], x[l:, j]) / x[l, l]
            for i in range(l, n):
                x[i, j] += t * x[i, l]
            if qraux[j] != 0.0:
                tt = 1.0 - (abs(x[l, j]) / qraux[j]) ** 2
                tt = max(tt, 0.0)
                t = tt
                if abs(t) < 1e-6:
                    qraux[j] = _nrm2(x[l + 1 :, j])
                    work[j, 0] = qraux[j]
                else:
                    qraux[j] = qraux[j] * math.sqrt(t)
        qraux[l] = x[l, l]
        x[l, l] = -nrmxl
    rank = min(k - 1, n)
    return rank, qraux, jpvt


@njit(cache=True, nogil=True)
def _dqrsl_apply(qr: np.ndarray, qraux: np.ndarray, k: int, y: np.ndarray, transpose: bool):
    """Apply Q (transpose=False) or Q' (transpose=True) to columns of y in place."""
    n = qr.shape[0]
    ju = min(k, n - 1)
    ny = y.shape[1]
    if ju == 0:
        return
    for c in range(ny):
        if transpose:
            rng = range(ju)
        else:
            rng = range(ju - 1, -1, -1)
        for j in rng:
            if qraux[j] == 0.0:
                continue
            u0 = qraux[j]
            s = u0 * y[j, c]
            for i in range(j + 1, n):
                s += qr[i, j] * y[i, c]
            t = -s / u0
            y[j, c] += t * u0
            for i in range(j + 1, n):
                y[i, c] += t * qr[i, j]


def dqrdc2_blas(x, tol: float):
    """dqrdc2 using the BLAS kernels R's qr() calls (dnrm2/dscal/ddot/daxpy) via
    SciPy, so the factorization is bit-identical to R with the same BLAS.

    Bit exactness matters where results feed eigen-decompositions whose
    eigenvector signs are not continuous in tiny perturbations (e.g.
    ``nat.param`` for factor smooths). Returns ``(qr, qraux, rank, pivot)``.
    """
    import scipy.linalg.blas as B

    x = np.array(x, dtype=np.float64, order="F", ndmin=2, copy=True)
    n, p = x.shape
    qraux = np.array([B.dnrm2(x[:, j]) for j in range(p)]) if p else np.zeros(0)
    work = np.column_stack([qraux, qraux]).copy() if p else np.zeros((0, 2))
    if p:
        work[work[:, 1] == 0, 1] = 1.0
    jpvt = np.arange(p)
    k = p + 1
    for l in range(min(n, p)):
        while not (l + 1 >= k or qraux[l] >= work[l, 1] * tol):
            cols = list(range(l)) + list(range(l + 1, p)) + [l]
            x[:, l:] = x[:, cols[l:]]
            jpvt[l:] = jpvt[cols[l:]]
            qraux[l:] = qraux[cols[l:]]
            work[l:] = work[cols[l:]]
            k -= 1
        if l == n - 1:
            continue
        nrmxl = B.dnrm2(x[l:, l])
        if nrmxl == 0.0:
            continue
        if x[l, l] != 0.0:
            nrmxl = float(math.copysign(nrmxl, x[l, l]))
        x[l:, l] = B.dscal(1.0 / nrmxl, x[l:, l])
        x[l, l] = 1.0 + x[l, l]
        for j in range(l + 1, p):
            t = -B.ddot(x[l:, l], x[l:, j]) / x[l, l]
            x[l:, j] = B.daxpy(x[l:, l], x[l:, j], a=t)
            if qraux[j] != 0.0:
                tt = max(1.0 - (abs(x[l, j]) / qraux[j]) ** 2, 0.0)
                if abs(tt) < 1e-6:
                    qraux[j] = B.dnrm2(x[l + 1:, j])
                    work[j, 0] = qraux[j]
                else:
                    qraux[j] = qraux[j] * math.sqrt(tt)
        qraux[l] = x[l, l]
        x[l, l] = -nrmxl
    rank = min(k - 1, n)
    return x, qraux, rank, jpvt


def _apply_blas(qr, qraux, k, Y, transpose):
    """dqrsl Q or Q' application with BLAS ddot/daxpy per column (as R)."""
    import scipy.linalg.blas as B

    n = qr.shape[0]
    ju = min(k, n - 1)
    order = range(ju) if transpose else range(ju - 1, -1, -1)
    for c in range(Y.shape[1]):
        y = Y[:, c]
        for j in order:
            if qraux[j] == 0.0:
                continue
            u = qr[j:, j].copy()
            u[0] = qraux[j]
            t = -B.ddot(u, y[j:]) / u[0]
            y[j:] = B.daxpy(u, y[j:], a=t)
    return Y


def _apply_vec(qr, qraux, k, Y, transpose):
    """Vectorized (over columns) Householder application, for many columns."""
    n = qr.shape[0]
    ju = min(k, n - 1)
    order = range(ju) if transpose else range(ju - 1, -1, -1)
    for j in order:
        if qraux[j] == 0.0:
            continue
        u = qr[j:, j].copy()
        u[0] = qraux[j]
        t = -(u @ Y[j:, :]) / u[0]
        Y[j:, :] += np.outer(u, t)
    return Y


_BLAS_EXACT_MAX_COLS = 64


class LinpackQR:
    """An R ``qr()`` object (``LAPACK=FALSE``): ``qr``, ``qraux``, ``rank``, ``pivot``."""

    __slots__ = ("qr", "qraux", "rank", "pivot")

    def __init__(self, x, tol: float = 1e-7):
        a, qraux, rank, pivot = dqrdc2_blas(x, float(tol))
        self.qr = a
        self.qraux = qraux
        self.rank = int(rank)
        self.pivot = pivot

    def _apply(self, yy, transpose):
        if yy.shape[1] <= _BLAS_EXACT_MAX_COLS:
            return _apply_blas(self.qr, self.qraux, self.rank, yy, transpose)
        return _apply_vec(self.qr, self.qraux, self.rank, yy, transpose)

    @property
    def shape(self):
        return self.qr.shape

    def qty(self, y) -> np.ndarray:
        """R ``qr.qty(qr, y)``."""
        yy = np.array(y, dtype=np.float64, order="F", copy=True)
        vec = yy.ndim == 1
        if vec:
            yy = yy.reshape(-1, 1, order="F")
        if yy.shape[0] != self.qr.shape[0]:
            raise ValueError("'qr' and 'y' must have the same number of rows")
        yy = self._apply(yy, True)
        return yy[:, 0] if vec else yy

    def qy(self, y) -> np.ndarray:
        """R ``qr.qy(qr, y)``."""
        yy = np.array(y, dtype=np.float64, order="F", copy=True)
        vec = yy.ndim == 1
        if vec:
            yy = yy.reshape(-1, 1, order="F")
        if yy.shape[0] != self.qr.shape[0]:
            raise ValueError("'qr' and 'y' must have the same number of rows")
        yy = self._apply(yy, False)
        return yy[:, 0] if vec else yy

    def R(self) -> np.ndarray:
        """R ``qr.R(qr)`` (min(n,p) x p, columns in pivoted order)."""
        m = min(self.qr.shape)
        return np.triu(self.qr[:m, :])

    def coef(self, y) -> np.ndarray:
        """R ``qr.coef(qr, y)`` with NA (nan) for aliased coefficients."""
        y = np.asarray(y, dtype=np.float64)
        vec = y.ndim == 1
        qty = self.qty(y)
        if vec:
            qty = qty[:, None]
        p = self.qr.shape[1]
        r = self.rank
        out = np.full((p, qty.shape[1]), np.nan)
        if r > 0:
            from scipy.linalg import solve_triangular

            b = solve_triangular(self.qr[:r, :r], qty[:r], lower=False)
            out[self.pivot[:r]] = b
        return out[:, 0] if vec else out
