"""Thin plate regression splines (``bs="tp"``) and their shrinkage version
(``bs="ts"``). Port of mgcv ``tprs.c`` (``tprs_setup``, ``construct_tprs``,
``predict_tprs``, ``tpsE``, ``tpsT``, ``eta_const``) and the R constructors in
``smooth.r`` (Wood, 2003, JRSSB 65:95-114).

The truncated eigen basis of the radial basis matrix E is found with the
ported Lanczos routine so that the basis matches mgcv's, including signs.
Prediction matrix rows are computed by a parallel Numba kernel.
"""

from __future__ import annotations

import math
import warnings

import numba
import numpy as np
from numba import njit, prange

from .._rrng import RRandom
from .._threads import parallel_kernel, parallel_launch
from ..formula.evaluate import r_mean
from ..linalg.lanczos import rlanczos
from ..linalg.lapack import r_eigen
from ..linalg.unique import uniquecombs
from .registry import Smooth, register_smooth


def null_space_dimension(d: int, m: int) -> int:
    """mgcv ``null.space.dimension`` (also resets m when 2m <= d)."""
    if 2 * m < d + 1:
        m = 1
        while 2 * m < d + 2:
            m += 1
    M = 1
    for i in range(d):
        M *= d + m - 1 - i
    for i in range(2, d + 1):
        M //= i
    return M


def default_m(d: int, m: int) -> int:
    if 2 * m <= d:
        m = 0
        while 2 * m < d + 2:
            m += 1
    return m


@njit(cache=True, nogil=True)
def eta_const(m: int, d: int) -> float:
    pi = math.asin(1.0) * 2
    Ghalf = math.sqrt(pi)
    d2 = d // 2
    m2 = 2 * m
    if d % 2 == 0:
        f = -1.0 if (m + 1 + d2) % 2 else 1.0
        for _ in range(m2 - 1):
            f /= 2
        for _ in range(d2):
            f /= pi
        for i in range(2, m):
            f /= i
        for i in range(2, m - d2 + 1):
            f /= i
    else:
        f = Ghalf
        k = m - (d - 1) // 2
        for i in range(k):
            f /= -0.5 - i
        for _ in range(m):
            f /= 4
        for _ in range(d2):
            f /= pi
        f /= Ghalf
        for i in range(2, m):
            f /= i
    return f


@njit(cache=True, nogil=True, inline="always")
def fast_eta(m: int, d: int, r: float, f: float) -> float:
    # r is the squared distance
    d2 = d // 2
    if r <= 0.0:
        return 0.0
    if d % 2 == 0:
        f *= math.log(r) * 0.5
        for _ in range(m - d2):
            f *= r
    else:
        for _ in range(m - d2 - 1):
            f *= r
        f *= math.sqrt(r)
    return f


@njit(cache=True, nogil=True)
def tps_poly_powers(M: int, m: int, d: int) -> np.ndarray:
    """``gen_tps_poly_powers``: powers of the null space polynomials (M x d)."""
    pin = np.zeros((M, d), dtype=np.int64)
    index = np.zeros(d, dtype=np.int64)
    for i in range(M):
        for j in range(d):
            pin[i, j] = index[j]
        s = 0
        for j in range(d):
            s += index[j]
        if s < m - 1:
            index[0] += 1
        else:
            s -= index[0]
            index[0] = 0
            for j in range(1, d):
                index[j] += 1
                s += 1
                if s == m:
                    s -= index[j]
                    index[j] = 0
                else:
                    break
    return pin


@parallel_kernel
def tpsE(Xu: np.ndarray, m: int, d: int) -> np.ndarray:
    n = Xu.shape[0]
    E = np.zeros((n, n))
    eta0 = eta_const(m, d)
    for i in prange(n):
        for j in range(i):
            r = 0.0
            for k in range(d):
                x = Xu[i, k] - Xu[j, k]
                r += x * x
            v = fast_eta(m, d, r, eta0)
            E[i, j] = v
            E[j, i] = v
    return E


@njit(cache=True, nogil=True)
def tpsT(Xu: np.ndarray, pin: np.ndarray) -> np.ndarray:
    n, d = Xu.shape
    M = pin.shape[0]
    T = np.empty((n, M))
    for i in range(n):
        for j in range(M):
            x = 1.0
            for k in range(d):
                for _ in range(pin[j, k]):
                    x *= Xu[i, k]
            T[i, j] = x
    return T


_TPS_ROWS = 128  # rows per block in tps_predict


@njit(cache=True, nogil=True)
def _tps_rows(x, i0, nr, Xu, pin, m, eta0, Eb):
    """Basis b(x_i) of rows i0..i0+nr-1 into the columns of Eb[:, :nr]: Eb[j, r] =
    eta(|x_i - Xu_j|) for the nu knots, then the M null space polynomials."""
    d = x.shape[1]
    nu = Xu.shape[0]
    M = pin.shape[0]
    if d == 1 and m <= 2:
        # fast_eta for d = 1 is eta0 r^(m-1) sqrt(r) with r = z^2. sqrt(fl(z^2)) == |z| in
        # binary floating point (barring under/overflow), so this matches fast_eta exactly
        # and the loop over rows vectorizes (no square root, no branch).
        for j in range(nu):
            u = Xu[j, 0]
            if m == 2:
                for r in range(nr):
                    z = u - x[i0 + r, 0]
                    Eb[j, r] = (eta0 * (z * z)) * abs(z)
            else:
                for r in range(nr):
                    Eb[j, r] = eta0 * abs(u - x[i0 + r, 0])
    else:
        for r in range(nr):
            i = i0 + r
            for j in range(nu):
                dist2 = 0.0
                for dd in range(d):
                    z = Xu[j, dd] - x[i, dd]
                    dist2 += z * z
                Eb[j, r] = fast_eta(m, d, dist2, eta0)
    for l in range(M):
        for r in range(nr):
            v = 1.0
            for dd in range(d):
                for _ in range(pin[l, dd]):
                    v *= x[i0 + r, dd]
            Eb[nu + l, r] = v


@njit(cache=True, nogil=True)
def _tmatmult_tn(T: np.ndarray, U: np.ndarray) -> np.ndarray:
    """matrix.c ``matmult(C, A, B, 1, 0)``: C = A'B with sequential accumulation."""
    n, M = T.shape
    k = U.shape[1]
    C = np.zeros((M, k))
    for i in range(M):
        for j in range(k):
            s = 0.0
            for r in range(n):
                s += T[r, i] * U[r, j]
            C[i, j] = s
    return C


@njit(cache=True, nogil=True)
def _tps_predict_rows(x, Xu, UZT, pin, m, eta0, r0, r1, B, X):
    """Rows r0..r1-1 of :func:`tps_predict` (UZT = UZ'), in blocks of B rows."""
    nu = Xu.shape[0]
    p = nu + pin.shape[0]
    k = UZT.shape[0]
    Eb = np.empty((p, B))
    Xb = np.empty((k, B))
    for i0 in range(r0, r1, B):
        nr = min(B, r1 - i0)
        _tps_rows(x, i0, nr, Xu, pin, m, eta0, Eb)
        for q in range(k):
            for r in range(nr):
                Xb[q, r] = 0.0
        for j in range(p):
            for q in range(k):
                u = UZT[q, j]
                for r in range(nr):
                    Xb[q, r] += Eb[j, r] * u
        for r in range(nr):
            for q in range(k):
                X[i0 + r, q] = Xb[q, r]


@njit(cache=True, nogil=True, parallel=True)
def _tps_predict_par(x, Xu, UZT, pin, m, eta0, nchunk, B, X):
    n = x.shape[0]
    for c in prange(nchunk):
        _tps_predict_rows(x, Xu, UZT, pin, m, eta0, c * n // nchunk, (c + 1) * n // nchunk, B, X)


def tps_predict(x: np.ndarray, Xu: np.ndarray, UZ: np.ndarray, pin: np.ndarray, m: int,
                eta0: float) -> np.ndarray:
    """``predict_tprs``: X[i, :] = UZ' b(x_i), where b(x_i) holds the radial basis
    values at the nu knots and the M null space polynomials, without forming the
    n x (nu + M) matrix of basis values.

    Rows are taken in blocks of up to ``_TPS_ROWS``: the basis values of a block are
    computed together and the innermost loop of the product runs over the block's rows,
    so it vectorizes, while every X[i, c] is still the sum over j of b_j(x_i) UZ[j, c]
    in the order j = 0, 1, ... . A row's result therefore does not depend on the
    blocking or the number of threads. Chunks of rows run in parallel when
    :func:`purepymgcv._threads.parallel_launch` allows (more than one Numba thread)."""
    x = np.ascontiguousarray(x, dtype=np.float64)
    n = x.shape[0]
    X = np.empty((n, UZ.shape[1]))
    if n == 0:
        return X
    UZT = np.ascontiguousarray(UZ.T, dtype=np.float64)
    Xu = np.ascontiguousarray(Xu, dtype=np.float64)
    pin = np.ascontiguousarray(pin, dtype=np.int64)
    B = min(_TPS_ROWS, n)
    if n > B:
        with parallel_launch() as par:
            if par:
                nchunk = min(4 * numba.get_num_threads(), -(-n // B))
                _tps_predict_par(x, Xu, UZT, pin, m, eta0, nchunk, B, X)
                return X
    _tps_predict_rows(x, Xu, UZT, pin, m, eta0, 0, n, B, X)  # no threading layer
    return X


@njit(cache=True, nogil=True)
def qt_householder(A: np.ndarray) -> np.ndarray:
    """matrix.c ``QT`` (fullQ=0): A (r x c, r<=c) Q = [0, T]; returns the
    Householder vectors as rows (H_i = I - u_i u_i'). A is modified in place."""
    r, c = A.shape
    Q = np.zeros((r, c))
    for i in range(r):
        m = 0.0
        for j in range(c - i):
            x = abs(A[i, j])
            if x > m:
                m = x
        if m != 0.0:
            for j in range(c - i):
                A[i, j] /= m
        lsq = 0.0
        for j in range(c - i):
            lsq += A[i, j] * A[i, j]
        lsq = math.sqrt(lsq)
        if A[i, c - i - 1] < 0.0:
            lsq = -lsq
        A[i, c - i - 1] += lsq
        if lsq != 0.0:
            g = 1.0 / (lsq * A[i, c - i - 1])
        else:
            g = 0.0
        lsq *= m
        for j in range(i + 1, r):
            x = 0.0
            for k in range(c - i):
                x += A[i, k] * A[j, k]
            x *= g
            for k in range(c - i):
                A[j, k] += -x * A[i, k]
        g = math.sqrt(g)
        for j in range(c - i):
            Q[i, j] = A[i, j] * g
        A[i, c - i - 1] = -lsq
        for j in range(c - i - 1):
            A[i, j] = 0.0
    return Q


@njit(cache=True, nogil=True)
def hq_mult(C: np.ndarray, U: np.ndarray, pre: bool, trans: bool) -> None:
    """matrix.c ``HQmult`` in place: CQ, CQ', QC or Q'C with Q = H_0 H_1 ... ."""
    nr, nc = C.shape
    nh = U.shape[0]
    if pre:
        CuV = np.empty(nc)
        for kk in range(nh):
            k = kk if trans else nh - 1 - kk
            for i in range(nc):
                s = 0.0
                for j in range(nr):
                    s += C[j, i] * U[k, j]
                CuV[i] = s
            for i in range(nr):
                for j in range(nc):
                    C[i, j] -= CuV[j] * U[k, i]
    else:
        CuV = np.empty(nr)
        for kk in range(nh):
            k = nh - 1 - kk if trans else kk
            for i in range(nr):
                s = 0.0
                for j in range(nc):
                    s += C[i, j] * U[k, j]
                CuV[i] = s
            for i in range(nr):
                for j in range(nc):
                    C[i, j] -= CuV[i] * U[k, j]


@njit(cache=True, nogil=True)
def _rescale(X, UZ, S):
    n, k = X.shape
    for i in range(k):
        w = 0.0
        for j in range(n):
            w += X[j, i] * X[j, i]
        w = math.sqrt(w / n)
        for j in range(n):
            X[j, i] /= w
        for j in range(UZ.shape[0]):
            UZ[j, i] /= w
        for j in range(S.shape[0]):
            S[i, j] /= w
        for j in range(S.shape[0]):
            S[j, i] /= w


def _lex_unique(P: np.ndarray):
    """Xd_strip: lexicographically sorted unique rows and the index of each row."""
    n, d = P.shape
    order = np.lexsort(tuple(P[:, j] for j in range(d - 1, -1, -1)))
    Ps = P[order]
    if n > 1:
        new = np.empty(n, dtype=bool)
        new[0] = True
        new[1:] = np.any(Ps[1:] != Ps[:-1], axis=1)
    else:
        new = np.ones(n, dtype=bool)
    uidx = np.cumsum(new) - 1
    Xu = Ps[new]
    yx = np.empty(n, dtype=np.int64)
    yx[order] = uidx
    return np.ascontiguousarray(Xu), yx


def tprs_setup(x: np.ndarray, knt: np.ndarray | None, m: int, k: int):
    """Port of ``tprs_setup`` (constant=1). x is n x d (already centred).

    Returns ``(X, S, UZ, Xu)``.
    """
    n, d = x.shape
    n_knots = 0 if knt is None else knt.shape[0]
    src = x if n_knots < k else knt
    Xu, yxindex = _lex_unique(src)
    nu = Xu.shape[0]
    if nu < k:
        raise ValueError("A term has fewer unique covariate combinations than specified "
                         "maximum degrees of freedom")
    m = default_m(d, m)
    E = tpsE(Xu, m, d)
    M = null_space_dimension(d, m)
    pin = tps_poly_powers(M, m, d)
    T = tpsT(Xu, pin)
    if k < M + 1:
        k = M + 1
        if nu < k:
            raise ValueError("A term has fewer unique covariate combinations than specified "
                             "maximum degrees of freedom")
    pure_knot = nu == k
    if pure_knot:
        TU = np.ascontiguousarray(T.T)
        Z = qt_householder(TU)
        Q = np.eye(nu)
        hq_mult(Q, Z, False, False)
        UZ = np.zeros((nu + M, k))
        UZ[:nu, : k - M] = Q[:, : k - M]
        UZ[nu:, k - M:] = np.eye(M)
        v = None
    else:
        U, v = rlanczos(E, k, -1, np.finfo(float).eps ** 0.7)
        U = np.ascontiguousarray(U)
        TU = _tmatmult_tn(np.ascontiguousarray(T), U)  # matmult(TU, T, U, 1, 0), sequential
        Z = qt_householder(TU)
        UQ = U.copy()
        hq_mult(UQ, Z, False, False)
        UZ = np.zeros((nu + M, k))
        UZ[:nu, : k - M] = UQ[:, : k - M]
        UZ[nu:, k - M:] = np.eye(M)
    if n_knots < k and not pure_knot:
        X1 = U * v
        hq_mult(X1, Z, False, False)
        X1[:, k - M:] = T
        X = np.ascontiguousarray(X1[yxindex])
    else:
        # R forms X one data row at a time (tprs.c); tps_predict does the same in blocks of
        # rows, never holding the n x (knots + M) basis matrix, and gives the same rows as
        # predict_matrix does for the same data.
        X = tps_predict(x, Xu, UZ, pin, m, eta_const(m, d))
    if pure_knot:
        S = E.copy()
    else:
        S = np.diag(v)
    hq_mult(S, Z, False, False)
    hq_mult(S, Z, True, True)
    S[:, k - M:] = 0.0
    S[k - M:, :] = 0.0
    _rescale(X, UZ, S)
    return X, S, UZ, Xu


@register_smooth("tp")
class TPRSmooth(Smooth):
    """Thin plate regression spline (``tprs.smooth``)."""

    shrink = None

    @classmethod
    def construct(cls, spec, data, knots):
        obj = cls(spec)
        xt = spec.xt if isinstance(spec.xt, dict) else {}
        max_knots = int(xt.get("max.knots", xt.get("max_knots", 2000)))
        seed = int(xt.get("seed", 1))
        cols = []
        shift = np.zeros(obj.dim)
        n = None
        for i, t in enumerate(obj.term):
            xx = np.asarray(data[t], dtype=np.float64)
            shift[i] = r_mean(xx)
            xx = xx - shift[i]
            if n is None:
                n = xx.shape[0]
            elif n != xx.shape[0]:
                raise ValueError("arguments of smooth not same dimension")
            cols.append(xx)
        x = np.column_stack(cols)
        knt = None
        nk = 0
        if knots is not None and all(t in knots and knots[t] is not None for t in obj.term):
            kc = [np.asarray(knots[t], dtype=np.float64) - shift[i] for i, t in enumerate(obj.term)]
            if len({len(c) for c in kc}) > 1:
                raise ValueError("components of knots relating to a single smooth must be of same length")
            knt = np.column_stack(kc)
            nk = knt.shape[0]
        if nk > n:
            nk = 0
            knt = None
            warnings.warn("more knots than data in a tp term: knots ignored.")
        if nk == 0 and n > max_knots:
            xu = uniquecombs(x, ordered=True)[0]
            nu = xu.shape[0]
            if nu > max_knots:
                ind = RRandom(seed).sample_index(nu, max_knots)
                knt = np.ascontiguousarray(xu[ind])
                nk = max_knots
        p_order = obj.p_order
        if p_order is None:
            p_order = [0]
        p_order = [0 if (v is None or (isinstance(v, float) and np.isnan(v))) else int(v)
                   for v in np.atleast_1d(p_order)]
        obj.p_order = p_order
        M = null_space_dimension(obj.dim, p_order[0])
        obj.drop_null = M if (len(p_order) > 1 and p_order[1] == 0) else 0
        def_k = (8, 27, 100)
        dd = min(obj.dim, len(def_k))
        if obj.bs_dim < 0:
            obj.bs_dim = M + def_k[dd - 1]
        k = obj.bs_dim
        if k < M + 1:
            k = M + 1
            obj.bs_dim = k
            warnings.warn("basis dimension, k, increased to minimum possible\n")
        X, S, UZ, Xu = tprs_setup(x, knt if nk > 0 else None, p_order[0], k)
        obj.X = X
        obj.S = []
        if not obj.fixed:
            S = (S + S.T) / 2
            if cls.shrink is not None:
                vals, vecs = r_eigen(S)
                vals[k - M:] = vals[k - M - 1] * cls.shrink
                S = vecs @ (vals[:, None] * vecs.T)
            obj.S = [S]
        obj.UZ = UZ
        obj.Xu = Xu
        obj.df = obj.bs_dim
        obj.shift = shift
        if cls.shrink is not None:
            M = 0
        obj.rank = [k - M]
        obj.null_space_dim = M
        if obj.drop_null > 0:
            ind = slice(0, k - M)
            obj.S[0] = obj.S[0][ind, ind]
            obj.X = obj.X[:, ind]
            obj.cmX = obj.X.mean(axis=0)
            obj.X = obj.X - obj.cmX
            obj.null_space_dim = 0
            obj.df -= M
            obj.bs_dim -= M
            obj.C = np.zeros((0, obj.X.shape[1]))
        return obj

    def predict_matrix(self, data):
        cols = []
        n = None
        for i, t in enumerate(self.term):
            xx = np.asarray(data[t], dtype=np.float64) - self.shift[i]
            if n is None:
                n = xx.shape[0]
            elif xx.shape[0] != n:
                raise ValueError("arguments of smooth not same dimension")
            cols.append(xx)
        if n is None or n < 1:
            raise ValueError("no data to predict at")
        x = np.ascontiguousarray(np.column_stack(cols))
        d = self.dim
        m = default_m(d, self.p_order[0])
        M = null_space_dimension(d, self.p_order[0])
        pin = tps_poly_powers(M, m, d)
        X = tps_predict(x, self.Xu, self.UZ, pin, m, eta_const(m, d))
        if self.drop_null > 0:
            X = X[:, : self.bs_dim]
            X = X - self.cmX
        return X


@register_smooth("ts")
class TSSmooth(TPRSmooth):
    """Thin plate regression spline with shrinkage (``ts.smooth``)."""

    shrink = 1e-1
