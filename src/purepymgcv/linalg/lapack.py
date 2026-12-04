"""Thin in-place wrappers over SciPy's LAPACK, mirroring mgcv's ``mat.c`` helpers
and the R base routines mgcv calls (``chol(pivot=TRUE)``, ``eigen``, ``mroot``).

Ports: mgcv ``mat.c`` (``mgcv_qr``, ``mgcv_qrqy``, ``getRpqr``, ``mgcv_chol``,
``mroot``, ``mgcv_symeig``, ``mgcv_svd_full``), ``gdi.c`` (``pivoter``),
mgcv ``mgcv.r`` (``mroot``, ``Rrank``) and R's ``La_chol``/``La_rs``.

All matrices handled here are float64. Functions taking ``overwrite=True`` may
destroy their input to avoid a copy (it must then be Fortran-contiguous).
"""

from __future__ import annotations

import numpy as np
import scipy.linalg.lapack as _lp
from numba import njit

_EPS = np.finfo(float).eps


def _f(a, overwrite: bool):
    if overwrite and a.dtype == np.float64 and a.flags.f_contiguous:
        return a
    return np.array(a, dtype=np.float64, order="F", copy=True)


# --------------------------------------------------------------------------- QR


def pqr(x, overwrite: bool = False):
    """Pivoted QR (LAPACK dgeqp3) as ``mgcv_qr``: returns ``(qr, tau, pivot)``.

    ``pivot`` is 0-based: column ``j`` of the factorised matrix is column
    ``pivot[j]`` of ``x``. The upper triangle of ``qr`` holds R.
    """
    a = _f(x, overwrite)
    n, p = a.shape
    if p == 0:
        return a, np.zeros(0), np.zeros(0, dtype=np.int64)
    lwork = max(3 * (p + 1), 1)
    # workspace query: LAPACK returns before touching a, so no copy is needed for it
    _, _, _, work, info = _lp.dgeqp3(a, lwork=-1, overwrite_a=1)
    lwork = max(int(work[0]), lwork)
    qr, jpvt, tau, _, info = _lp.dgeqp3(a, lwork=lwork, overwrite_a=1)
    if info != 0:
        raise np.linalg.LinAlgError(f"dgeqp3 failed (info={info})")
    return qr, tau, jpvt.astype(np.int64) - 1


def pqr_fixed(x, jpvt):
    """dgeqp3 given an input ``jpvt``, as ``mgcv_qr`` is when its pivot array still holds
    an earlier call's pivots (gdiPK's final QR): columns with ``jpvt[j] != 0`` are moved
    to the front (by dgeqp3's swaps) and factorized without pivoting, then the remaining
    (free) columns are factorized with pivoting. Returns ``(qr, tau, pivot)`` as
    :func:`pqr` (``pivot`` 0-based)."""
    a = np.array(x, dtype=np.float64, order="F", copy=True)
    m, n = a.shape
    jp = np.asarray(jpvt)[:n]
    perm = np.arange(n)
    nfxd = 0
    for j in range(n):  # move the fixed columns up front, swapping as dgeqp3 does
        if jp[j] != 0:
            if j != nfxd:
                a[:, [j, nfxd]] = a[:, [nfxd, j]]
                perm[[j, nfxd]] = perm[[nfxd, j]]
            nfxd += 1
    na = min(m, nfxd)
    tau = np.zeros(min(m, n))
    if na > 0:  # factorize the fixed columns (dgeqrf) and update the rest (dormqr)
        qf, tf, _, info = _lp.dgeqrf(a[:, :na], lwork=max(64 * na, 1))
        if info != 0:
            raise np.linalg.LinAlgError(f"dgeqrf failed (info={info})")
        a[:, :na] = qf
        tau[:na] = tf
        if na < n:
            a[:, na:] = qr_qy(qf, tf, a[:, na:], transpose=True)
    if na < min(m, n):  # pivoted QR of the free columns' trailing block
        qs, ts, ps = pqr(a[na:, na:])
        a[:na, na:] = a[:na, na:][:, ps]
        a[na:, na:] = qs
        tau[na:] = ts
        perm[na:] = perm[na:][ps]
    return a, tau, perm


def qr_qy(qr, tau, b, transpose: bool = False, k: int | None = None):
    """Apply Q (or Q') from the left to ``b``, as ``mgcv_qrqy`` (dormqr).

    ``b`` must have ``qr.shape[0]`` rows. Returns a new array.
    """
    bb = np.array(b, dtype=np.float64, order="F", copy=True)
    vec = bb.ndim == 1
    if vec:
        bb = bb.reshape(-1, 1, order="F")
    kk = len(tau) if k is None else k
    if kk == 0 or bb.shape[1] == 0:
        return bb[:, 0] if vec else bb
    trans = "T" if transpose else "N"
    a = qr[:, :kk] if qr.shape[1] > kk else qr
    work, info = _lp.dormqr("L", trans, a, tau[:kk], bb, lwork=-1, overwrite_c=1)[1:]  # query
    lwork = max(int(work[0]), bb.shape[1], 1)
    cq, _, info = _lp.dormqr("L", trans, a, tau[:kk], bb, lwork=lwork, overwrite_c=1)
    if info != 0:
        raise np.linalg.LinAlgError(f"dormqr failed (info={info})")
    return cq[:, 0] if vec else cq


def qr_R(qr, rows: int | None = None):
    """``getRpqr``: the (rows x p) upper triangular R factor."""
    p = qr.shape[1]
    r = p if rows is None else rows
    R = np.zeros((r, p), order="F")
    m = min(r, qr.shape[0], p)
    R[:m, :] = np.triu(qr[:m, :])
    return R


def pivoter(x, pivot, col: bool = True, reverse: bool = False):
    """``pivoter`` from gdi.c: (un)pivot rows or columns according to ``pivot``."""
    x = np.asarray(x)
    out = np.empty_like(x)
    if col:
        if reverse:
            out[..., pivot] = x
        else:
            out[...] = x[..., pivot] if x.ndim == 1 else x[:, pivot]
    else:
        if reverse:
            out[pivot] = x
        else:
            out[...] = x[pivot]
    return out


# --------------------------------------------------------------------- Cholesky


def pchol(A, tol: float = -1.0, overwrite: bool = False):
    """Pivoted Cholesky (LAPACK dpstrf, upper) as R's ``chol(A, pivot=TRUE, tol)``.

    Returns ``(R, pivot, rank)`` with 0-based pivot and the strictly lower
    triangle zeroed (as R's La_chol). As in R, the trailing
    (n-rank) x (n-rank) block is *not* zeroed.
    """
    a = _f(A, overwrite)
    n = a.shape[0]
    if n == 0:
        return a, np.zeros(0, dtype=np.int64), 0
    # R zeroes the lower triangle before the call
    a[np.tril_indices(n, -1)] = 0.0
    c, piv, rank, info = _lp.dpstrf(a, tol=tol, lower=0, overwrite_a=1)
    if info < 0:
        raise np.linalg.LinAlgError(f"dpstrf argument {-info} invalid")
    c[np.tril_indices(n, -1)] = 0.0
    return c, piv.astype(np.int64) - 1, int(rank)


def chol(A, overwrite: bool = False):
    """Plain Cholesky (dpotrf upper). Raises LinAlgError if not positive definite."""
    a = _f(A, overwrite)
    c, info = _lp.dpotrf(a, lower=0, clean=1, overwrite_a=1)
    if info != 0:
        raise np.linalg.LinAlgError(f"matrix not positive definite (dpotrf info={info})")
    return c


def mroot_c(A, rank: int = 0):
    """mgcv C ``mroot``: minimum rank square root B with B'B = A (rank x n).

    Uses dpstrf with tol=-1 (``mgcv_chol``); if ``rank<=0`` the estimated rank
    is used. Returns ``(B, rank)``.
    """
    R, piv, erank = pchol(A, tol=-1.0)
    if rank <= 0:
        rank = erank
    n = R.shape[0]
    B = np.zeros((n, n), order="F")
    B[:, piv] = R  # undo pivoting of columns
    return np.asfortranarray(B[:rank, :]), rank


def mroot(A, rank: int | None = None, method: str = "chol"):
    """R-level mgcv ``mroot``: returns L (n x rank) with L L' = A."""
    A = np.asarray(A, dtype=np.float64)
    if rank is None:
        rank = 0
    if not np.allclose(A, A.T, rtol=1.5e-8, atol=0.0):
        # R uses all.equal (mean relative difference < 1.5e-8)
        d = np.mean(np.abs(A - A.T)) / max(np.mean(np.abs(A)), 1e-300)
        if d > 1.5e-8:
            raise ValueError("Supplied matrix not symmetric")
    if method == "svd":
        vals, vecs = r_eigen(A)
        if rank < 1:
            rank = int(np.sum(vals > vals.max() * _EPS))
        if rank == 0:
            raise ValueError("Something wrong - matrix probably not +ve semi definite")
        return vecs[:, :rank] * np.sqrt(vals[:rank])
    if method == "chol":
        R, piv, r = pchol(A, tol=0.0)
        p = R.shape[1]
        if r < p:
            R[r:, r:] = 0.0
        if rank < 1:
            rank = r
        L = np.empty_like(R)
        L[:, piv] = R
        return np.asfortranarray(L[:rank, :].T)
    raise ValueError("method not recognised.")


# ------------------------------------------------------------------------ eigen


def symeig(A, descending: bool = False, vectors: bool = True, overwrite: bool = False):
    """Symmetric eigen-decomposition via dsyevr (uplo='L', range='A', abstol=0).

    Matches ``mgcv_symeig`` (use_dsyevd=0) and R's ``eigen(symmetric=TRUE)``
    (which is ``descending=True``). Returns ``(values, vectors)``.
    """
    a = _f(A, overwrite)
    n = a.shape[0]
    if n == 0:
        return np.zeros(0), np.zeros((0, 0))
    w, z, m, isuppz, info = _lp.dsyevr(a, compute_v=int(vectors), range="A", lower=1,
                                       abstol=0.0, overwrite_a=1)
    if info != 0:
        raise np.linalg.LinAlgError(f"dsyevr failed (info={info})")
    w = w[:n]
    if descending:
        w = w[::-1].copy()
        if vectors:
            z = np.asfortranarray(z[:, ::-1])
    return w, (z if vectors else None)


def r_eigen(A):
    """R ``eigen(A, symmetric=TRUE)``: values in decreasing order with vectors."""
    return symeig(A, descending=True)


def tridiag_eig(d, e, descending: bool = False):
    """Eigen-decomposition of symmetric tridiagonal matrix (``mgcv_trisymeig``).

    Uses dstevd (divide and conquer; calls dstedc with compz='I', as mgcv).
    """
    d = np.array(d, dtype=np.float64, copy=True)
    e = np.array(e, dtype=np.float64, copy=True)
    n = d.shape[0]
    if n == 1:
        return d, np.ones((1, 1), order="F")
    w, z, info = _lp.dstevd(d, e, compute_v=1, overwrite_d=1, overwrite_e=1)
    if info != 0:
        raise np.linalg.LinAlgError(f"dstevd failed (info={info})")
    if descending:
        w = w[::-1].copy()
        z = np.asfortranarray(z[:, ::-1])
    return w, z


# -------------------------------------------------------------------------- SVD


def svd(x, overwrite: bool = False):
    """Thin SVD via dgesdd (as ``mgcv_svd_full`` and R ``La.svd``): ``(u, d, vt)``."""
    a = _f(x, overwrite)
    r, c = a.shape
    u, s, vt, info = _lp.dgesdd(a, compute_uv=1, full_matrices=0, overwrite_a=1)
    if info != 0:
        raise np.linalg.LinAlgError(f"dgesdd failed (info={info})")
    return u, s, vt


# ------------------------------------------------------------------------- misc


@njit(cache=True, nogil=True)
def R_cond(R: np.ndarray, c: int) -> float:
    """gdi.c ``R_cond``: condition number estimate of the leading c x c block of
    upper triangular R (Cline, Moler, Stewart and Wilkinson, 1979)."""
    pp = np.zeros(c)
    pm = np.zeros(c)
    y = np.zeros(c)
    p = np.zeros(c)
    y_inf = 0.0
    R_inf = 0.0
    for k in range(c - 1, -1, -1):
        yp = (1.0 - p[k]) / R[k, k]
        ym = (-1.0 - p[k]) / R[k, k]
        pp_norm = 0.0
        for i in range(k):
            pp[i] = p[i] + R[i, k] * yp
            pp_norm += abs(pp[i])
        pm_norm = 0.0
        for i in range(k):
            pm[i] = p[i] + R[i, k] * ym
            pm_norm += abs(pm[i])
        if abs(yp) + pp_norm >= abs(ym) + pm_norm:
            y[k] = yp
            for i in range(k):
                p[i] = pp[i]
        else:
            y[k] = ym
            for i in range(k):
                p[i] = pm[i]
        kappa = abs(y[k])
        if kappa > y_inf:
            y_inf = kappa
    for i in range(c):
        kappa = 0.0
        for j in range(i, c):
            kappa += abs(R[i, j])
        if kappa > R_inf:
            R_inf = kappa
    return R_inf * y_inf


def Rrank(R, tol: float = _EPS**0.9) -> int:
    """mgcv ``Rrank``: rank of (pivoted) upper triangular R, reducing the rank
    until the condition number estimate of the leading block is acceptable."""
    R = np.asarray(R, dtype=np.float64)
    rank = min(R.shape)
    while rank > 0:
        if R_cond(R, rank) * tol < 1:
            break
        rank -= 1
    return rank
