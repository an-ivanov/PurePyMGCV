"""Lanczos eigen-solver, a port of mgcv ``mat.c::Rlanczos`` (single-threaded).

Used by the thin plate regression spline constructor (``tprs.c``) to find the
eigenvectors of the radial basis matrix with the largest magnitude
eigenvalues. The deterministic "quick and dirty" LCG start vector and the
convergence test are reproduced exactly so the truncated basis (including
eigenvector signs) matches mgcv.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.linalg.blas as _blas
from numba import njit

from .lapack import tridiag_eig


@njit(cache=True, nogil=True)
def _start_vector(n: int) -> np.ndarray:
    b = np.empty(n)
    jran = 1
    ia, ic, im = 106, 1283, 6075
    bt = 0.0
    for i in range(n):
        jran = (jran * ia + ic) % im
        xx = jran / im - 0.5
        b[i] = xx
        bt += b[i] * b[i]
    bt = math.sqrt(bt)
    for i in range(n):
        b[i] /= bt
    return b


@njit(cache=True, nogil=True)
def _seqdot(x: np.ndarray, y: np.ndarray) -> float:
    s = 0.0
    for i in range(x.shape[0]):
        s += x[i] * y[i]
    return s


@njit(cache=True, nogil=True)
def _ritz(Q: np.ndarray, v: np.ndarray, cols: np.ndarray, j: int) -> np.ndarray:
    n = Q.shape[0]
    U = np.zeros((n, cols.shape[0]))
    for kk in range(cols.shape[0]):
        k = cols[kk]
        for l in range(j):
            xx = v[l, k]
            for i in range(n):
                U[i, kk] += Q[i, l] * xx
    return U


def rlanczos(A: np.ndarray, m: int, lm: int = -1, tol: float = np.finfo(float).eps ** 0.7):
    """Port of ``Rlanczos``.

    Returns ``(U, D)``: eigenvectors (columns) and eigenvalues. If ``lm < 0``
    the ``m`` largest magnitude eigenvalues are returned (the first ``pi``
    largest positive then ``ni`` most negative, as mgcv orders them);
    otherwise the ``m`` largest and ``lm`` smallest.
    """
    A = np.asarray(A, dtype=np.float64, order="F")
    n = A.shape[0]
    biggest = lm < 0
    if biggest:
        lm = 0
    f_check = (m + lm) // 2
    if f_check < 10:
        f_check = 10
    kk = int(math.floor(n / 10))
    if kk < 1:
        kk = 1
    if kk < f_check:
        f_check = kk

    Q = np.zeros((n, n + 1), order="F")
    Q[:, 0] = _start_vector(n)
    a = np.zeros(n)
    b = np.zeros(n)
    err = np.full(n, 1e300)
    d = v = None
    eps_stop = tol
    j = 0
    while j < n:
        qj = Q[:, j]
        z = _blas.dsymv(1.0, A, qj, lower=0)
        xx = _seqdot(qj, z)
        a[j] = xx
        if j == 0:
            z -= xx * qj
        else:
            yy = b[j - 1]
            z -= xx * qj + yy * Q[:, j - 1]
            for _rep in range(2):  # full re-orthogonalisation, done twice
                for i in range(j + 1):
                    c = -_blas.ddot(z, Q[:, i])
                    z = _blas.daxpy(Q[:, i], z, a=c)
        b[j] = math.sqrt(_seqdot(z, z))
        if j < n - 1:
            Q[:, j + 1] = z / b[j]
        if ((j >= m + lm) and (j % f_check == 0)) or (j == n - 1):
            d, v = tridiag_eig(a[: j + 1], b[:j], descending=True)
            normTj = abs(d[0])
            if abs(d[j]) > normTj:
                normTj = abs(d[j])
            err[: j + 1] = np.abs(b[j] * v[j, : j + 1])
            if j >= m + lm:
                max_err = normTj * eps_stop
                if biggest:
                    pi = ni = 0
                    converged = True
                    while pi + ni < m:
                        if abs(d[pi]) >= abs(d[j - ni]):
                            if err[pi] > max_err:
                                converged = False
                                break
                            pi += 1
                        else:
                            if err[ni] > max_err:  # (sic) as in mgcv
                                converged = False
                                break
                            ni += 1
                    if converged:
                        m = pi
                        lm = ni
                        j += 1
                        break
                else:
                    ok = True
                    for i in range(m):
                        if err[i] > max_err:
                            ok = False
                    for i in range(j, j - lm, -1):
                        if err[i] > max_err:
                            ok = False
                    if ok:
                        j += 1
                        break
        j += 1
    if j > n:
        j = n
    cols = list(range(m)) + [j - (lm + m - k) for k in range(m, lm + m)]
    cols = np.asarray(cols, dtype=np.int64)
    D = d[cols].copy()
    U = _ritz(Q, np.ascontiguousarray(v), cols, j)
    return np.asfortranarray(U), D
