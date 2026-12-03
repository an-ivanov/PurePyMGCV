"""Cross products of discretized-covariate model matrices.

Port of mgcv 1.9-5 ``discrete.c`` (``Xbd``, ``XWyd``, ``XWXd0``/``XWXd1`` with
``XWXijs``, ``diagXVXt``, ``Zb``, ``Ztb``, ``tensorXj``, ``tensorXb``,
``tensorXty2``, ``singleXty``, ``indReduce``) and ``misc.c::rwMatrix``, with the
R wrappers ``XWXd``, ``XWyd``, ``Xbd``, ``diagXVXd``, ``ijXVXd`` and
``workXVXd`` (``misc.r``). See Wood, Li, Shaddick and Augustin (2017, JASA) and
Li and Wood (2020, Statistics and Computing).

The model matrix X is never formed. It is stored as

* ``Xd``: list of ``nx`` compressed marginal matrices (m_j x p_j, unique rows);
* ``k``: n x nk integer index matrix, ``k[i, c]`` is the row of a marginal
  used by observation i (0-based);
* ``ks``: nx x 2 array, marginal j uses index columns ``ks[j,0]:ks[j,1]``
  (several columns = summation convention, the term is summed over them);
* ``ts``, ``dt``: term t uses marginals ``ts[t] : ts[t]+dt[t]``; dt > 1 is a
  row-wise Kronecker (tensor) product, first marginal varying slowest;
* ``qc``, ``v``: per term identifiability constraint, ``qc>0`` a Householder
  vector ``v[t]`` (Z = (I - v v')[:, 1:]), ``qc<0`` a Kronecker product of
  sum-to-zero contrasts described by ``v[t] = [M, m_1..m_M, n_constraints]``,
  ``qc=0`` none (only tensor terms carry constraints);
* ``drop``: coefficients removed from the full coefficient vector;
* ``lpip``: optional list giving, per term, the indices of its coefficients
  in the full (pre-drop) coefficient vector (default: terms in order).

All indices are 0-based. Kernels are Numba compiled (``cache=True``,
``nogil=True``, no fastmath); row loops run in parallel with ``prange`` (or as
the same blocks serially: ``_threads.parallel_kernel``) and the X'WX sub-blocks
are scheduled on a thread pool, most expensive first.
Not ported: the sparse-marginal (``dgCMatrix``) code path, ``XVXd`` (NCV)
and the multi-threaded ``XWXd`` work estimation details that only affect
scheduling.
"""

from __future__ import annotations

import math
import threading
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field

import numba
import numpy as np
from numba import njit, prange

from .._threads import _blas_limit, parallel_kernel, worker_pool

__all__ = [
    "DiscreteDesign", "xbd", "xwyd", "xwxd", "diagxvxd", "ijxvxd", "ar1_weights",
    "rw_matrix", "discrete_dense",
]

# --------------------------------------------------------------------- threads


@contextmanager
def _threads(nthreads: int):
    """Temporarily set Numba's thread count (and limit BLAS to one thread when >1)."""
    nthreads = int(max(1, nthreads))
    nmax = numba.config.NUMBA_NUM_THREADS
    old = numba.get_num_threads()
    numba.set_num_threads(min(nthreads, nmax))
    try:
        with _blas_limit(1) if nthreads > 1 else nullcontext():
            yield min(nthreads, nmax)
    finally:
        numba.set_num_threads(old)


_CHUNK = 4096  # rows per inner pass (keeps the per-pass work vectors in cache)


def _nblock(n: int, nthreads: int) -> int:
    """Number of row blocks: one per thread when serial, several per thread otherwise."""
    if nthreads <= 1:
        return 1
    return int(max(1, min(4 * nthreads, (n + 1023) // 1024)))


# ------------------------------------------------------------------- packing


class _Layout:
    """Flat Numba friendly packing of the discrete structure."""

    def __init__(self, X, k, ks, ts, dt, v, qc):
        nx = len(X)
        self.nx = nx
        Xs = [np.asarray(x, dtype=np.float64) for x in X]
        for x in Xs:
            if x.ndim != 2:
                raise ValueError("each marginal model matrix must be 2-D")
        self.m = np.array([x.shape[0] for x in Xs], dtype=np.int64)
        self.p = np.array([x.shape[1] for x in Xs], dtype=np.int64)
        self.off = np.zeros(nx + 1, dtype=np.int64)
        self.off[1:] = np.cumsum(self.m * self.p)
        self.Xf = np.empty(int(self.off[-1]))
        for j, x in enumerate(Xs):
            self.Xf[self.off[j]:self.off[j + 1]] = x.ravel(order="F")
        k = np.asarray(k)
        if k.ndim == 1:
            k = k.reshape(-1, 1)
        if k.dtype not in (np.int32, np.int64):
            k = k.astype(np.int32)
        self.k = k
        self.n = k.shape[0]
        self.ks = np.asarray(ks, dtype=np.int64).reshape(nx, 2)
        self.ts = np.asarray(ts, dtype=np.int64).ravel()
        self.dt = np.asarray(dt, dtype=np.int64).ravel()
        nt = self.ts.shape[0]
        self.nt = nt
        qc = np.zeros(nt, dtype=np.int64) if qc is None else np.asarray(qc, dtype=np.int64).ravel()
        self.qc = np.where(self.dt > 1, qc, 0)
        pt = np.ones(nt, dtype=np.int64)
        pd = np.zeros(nt, dtype=np.int64)
        for t in range(nt):
            for j in range(self.dt[t]):
                pt[t] *= self.p[self.ts[t] + j]
            pd[t] = self.p[self.ts[t] + self.dt[t] - 1]
        self.pt = pt
        self.pd = pd
        vparts = []
        voff = np.zeros(nt + 1, dtype=np.int64)
        pc = pt.copy()
        for t in range(nt):
            if self.qc[t] == 0:
                voff[t + 1] = voff[t]
                continue
            vt = np.asarray(v[t], dtype=np.float64).ravel()
            if self.qc[t] > 0:
                if vt.shape[0] != pt[t]:
                    raise ValueError(f"constraint vector for term {t} has wrong length")
                pc[t] = pt[t] - 1
            else:
                M = int(round(vt[0]))
                pc[t] = pt[t] - int(round(vt[M + 1]))
            vparts.append(vt)
            voff[t + 1] = voff[t] + vt.shape[0]
        self.vf = np.concatenate(vparts) if vparts else np.zeros(1)
        self.voff = voff
        self.pc = pc
        self.tps = np.zeros(nt + 1, dtype=np.int64)
        self.tps[1:] = np.cumsum(pc)
        self.tpsu = np.zeros(nt + 1, dtype=np.int64)
        self.tpsu[1:] = np.cumsum(pt)
        self.nidx = self.ks[self.ts, 1] - self.ks[self.ts, 0]

    def marginal(self, j):
        return self.Xf[self.off[j]:self.off[j + 1]].reshape(int(self.p[j]), int(self.m[j])).T

    def term_coef_index(self, lpip):
        """Coefficient indices (full, pre-drop vector) of each term."""
        if lpip is not None:
            return [np.asarray(ix, dtype=np.int64) for ix in lpip]
        return [np.arange(self.tps[t], self.tps[t + 1]) for t in range(self.nt)]


# ------------------------------------------------------------- constraints


@njit(cache=True, nogil=True)
def _zb(b0, v, qc, p):
    """b1 = Z b0 (``Zb``): map constrained to unconstrained coefficients."""
    b1 = np.empty(p)
    if qc > 0:
        b1[0] = 0.0
        x = 0.0
        for i in range(1, p):
            b1[i] = b0[i - 1]
            x += b1[i] * v[i]
        for i in range(p):
            b1[i] -= v[i] * x
    elif qc < 0:
        M = int(round(v[0]))
        pp = p
        k0 = 1
        for i in range(M):
            mk = int(round(v[i + 1]))
            k0 *= mk - 1
            pp //= mk
        k0 *= pp
        wa = np.empty(p)
        wb = np.empty(p)
        src = b0
        use_a = False  # next output buffer: wb first (C: w1 = w + p)
        for k in range(M + 1):
            final = k == M
            if not final:
                mk = int(round(v[k + 1])) - 1
            else:
                mk = pp
            if final:
                dst = b1
            elif use_a:
                dst = wa
            else:
                dst = wb
            p0m = k0 // mk
            q = 0
            for i in range(p0m):
                x = 0.0
                for j in range(mk):
                    z = src[j * p0m + i]
                    x += z
                    dst[q] = z
                    q += 1
                if not final:
                    dst[q] = -x
                    q += 1
            if not final:
                k0 += p0m
            src = dst
            use_a = not use_a
    else:
        for i in range(p):
            b1[i] = b0[i]
    return b1


@njit(cache=True, nogil=True)
def _ztb(b0, v, qc, p):
    """Z'b0 (``Ztb``) for a length p vector b0; returns the constrained vector."""
    if qc > 0:
        x = 0.0
        for i in range(p):
            x += b0[i] * v[i]
        out = np.empty(p - 1)
        for i in range(1, p):
            out[i - 1] = b0[i] - v[i] * x
        return out
    if qc < 0:
        w0 = np.empty(p)
        w1 = np.empty(p)
        for i in range(p):
            w0[i] = b0[i]
        M = int(round(v[0]))
        pp = p
        for i in range(M):
            pp //= int(round(v[i + 1]))
        k1 = p
        for k in range(M + 1):
            if k < M:
                mk = int(round(v[k + 1]))
                mk1 = mk - 1
            else:
                mk = pp
                mk1 = pp
            p1m = k1 // mk
            q = 0
            for i in range(p1m):
                z = w0[i + (mk - 1) * p1m] if k < M else 0.0
                for j in range(mk1):
                    w1[q] = w0[i + j * p1m] - z
                    q += 1
            if k < M:
                k1 -= p1m
            tmp = w0
            w0 = w1
            w1 = tmp
        return w0[:k1].copy()
    return b0[:p].copy()


# --------------------------------------------------------------- row kernels


@njit(cache=True, nogil=True)
def _term_contrib(out, r0, r1, add, t, wcol, base, Xf, off, m, p, k, ks, ts, dt, dv, acc, c):
    """out[0:r1-r0] (= or +=) contribution of term t at rows r0..r1-1 given its
    work array (``singleXb``/``tensorXb`` arithmetic, column-wise over rows)."""
    nb = r1 - r0
    j0 = ts[t]
    nd = dt[t]
    if nd == 1:
        a = ks[j0, 0]
        b = ks[j0, 1]
        for ii in range(nb):
            i = r0 + ii
            x = wcol[base + k[i, a]]
            for col in range(a + 1, b):
                x += wcol[base + k[i, col]]
            if add:
                out[ii] += x
            else:
                out[ii] = x
        return
    last = j0 + nd - 1
    md = m[last]
    pb = 1
    for j in range(nd - 1):
        pb *= p[j0 + j]
    nidx = ks[j0, 1] - ks[j0, 0]
    for ii in range(nb):
        acc[ii] = 0.0
    for q in range(nidx):
        kdcol = ks[last, 0] + q
        for j in range(nd - 1):
            c[j] = 0
        kk = 0
        for l in range(pb):
            for jj in range(kk, nd - 1):
                mj = j0 + jj
                col = ks[mj, 0] + q
                mbase = off[mj] + c[jj] * m[mj]
                if jj == 0:
                    for ii in range(nb):
                        dv[0, ii] = Xf[mbase + k[r0 + ii, col]]
                else:
                    for ii in range(nb):
                        dv[jj, ii] = dv[jj - 1, ii] * Xf[mbase + k[r0 + ii, col]]
            cb = base + l * md
            for ii in range(nb):
                acc[ii] += wcol[cb + k[r0 + ii, kdcol]] * dv[nd - 2, ii]
            kk = nd - 2
            c[kk] += 1
            while c[kk] == p[j0 + kk]:
                c[kk] = 0
                if kk > 0:
                    kk -= 1
                    c[kk] += 1
                else:
                    break
    for ii in range(nb):
        if add:
            out[ii] += acc[ii]
        else:
            out[ii] = acc[ii]


@parallel_kernel
def _xb_kernel(f, wf, woff, sel, Xf, off, m, p, k, ks, ts, dt, maxdt, nblock, chunk):
    """f[:, col] = X_sel beta_col with per-term work arrays in wf[:, col]."""
    n = k.shape[0]
    bc = wf.shape[1]
    nsel = sel.shape[0]
    bs = (n + nblock - 1) // nblock
    for b in prange(nblock):
        r0b = b * bs
        r1b = min(n, r0b + bs)
        dv = np.empty((maxdt, chunk))
        acc = np.empty(chunk)
        c = np.zeros(maxdt + 1, dtype=np.int64)
        for col in range(bc):
            wcol = wf[:, col]
            fcol = f[:, col]
            r0 = r0b
            while r0 < r1b:
                r1 = min(r1b, r0 + chunk)
                for s in range(nsel):
                    _term_contrib(fcol[r0:r1], r0, r1, s > 0, sel[s], wcol, woff[s], Xf, off, m, p,
                                  k, ks, ts, dt, dv, acc, c)
                r0 = r1


@njit(cache=True, nogil=True)
def _make_work(beta_sel, bstart, sel, woff, Xf, off, m, p, ts, dt, qc, voff, vf, pt, wf, col):
    """Precompute per-term work arrays for X beta (``singleXb``/``tensorXb``)."""
    nsel = sel.shape[0]
    for s in range(nsel):
        t = sel[s]
        j0 = ts[t]
        nd = dt[t]
        base = woff[s]
        b0 = bstart[s]
        if nd == 1:
            mj = m[j0]
            pj = p[j0]
            for a in range(mj):
                acc = 0.0
                for cc in range(pj):
                    acc += Xf[off[j0] + cc * mj + a] * beta_sel[b0 + cc]
                wf[base + a, col] = acc
        else:
            ptt = pt[t]
            if qc[t] != 0:
                ncon = ptt - 1 if qc[t] > 0 else ptt - int(round(vf[voff[t] + int(round(vf[voff[t]])) + 1]))
                bfull = _zb(beta_sel[b0:b0 + ncon], vf[voff[t]:voff[t + 1]], qc[t], ptt)
            else:
                bfull = beta_sel[b0:b0 + ptt]
            last = j0 + nd - 1
            md = m[last]
            pd = p[last]
            pb = ptt // pd
            for l in range(pb):
                for a in range(md):
                    acc = 0.0
                    for qq in range(pd):
                        acc += Xf[off[last] + qq * md + a] * bfull[l * pd + qq]
                    wf[base + l * md + a, col] = acc


def _work_sizes(L: _Layout, sel):
    woff = np.zeros(len(sel) + 1, dtype=np.int64)
    maxpb = 1
    for s, t in enumerate(sel):
        j0 = L.ts[t]
        nd = L.dt[t]
        if nd == 1:
            size = L.m[j0]
        else:
            last = j0 + nd - 1
            pb = L.pt[t] // L.pd[t]
            maxpb = max(maxpb, pb)
            size = L.m[last] * pb
        woff[s + 1] = woff[s] + size
    return woff, int(maxpb)


# ---------------------------------------------------------------------- Xbd


def xbd(X, beta, k, ks, ts, dt, v, qc, drop=None, lt=None, nthreads=1, lpip=None,
        _layout=None):
    """Port of mgcv ``Xbd``: X beta for a discretized model matrix.

    ``beta`` is the (post-drop) coefficient vector, or a matrix whose columns
    are coefficient vectors. ``lt`` optionally selects terms (0-based).
    Returns an n-vector (or n x ncol(beta) matrix).
    """
    L = _layout if _layout is not None else _Layout(X, k, ks, ts, dt, v, qc)
    beta = np.asarray(beta, dtype=np.float64)
    vec = beta.ndim == 1
    B = beta.reshape(-1, 1) if vec else beta
    tci = L.term_coef_index(lpip)
    full_p = int(L.tps[-1]) if lpip is None else int(max(ix.max() + 1 for ix in tci if ix.size))
    if drop is not None and len(drop):
        drop = np.asarray(drop, dtype=np.int64)
        Bf = np.zeros((B.shape[0] + drop.shape[0], B.shape[1]))
        keep = np.setdiff1d(np.arange(Bf.shape[0]), drop)
        Bf[keep] = B
        B = Bf
    elif B.shape[0] != full_p:
        raise ValueError(f"beta has {B.shape[0]} rows, expected {full_p}")
    sel = np.arange(L.nt, dtype=np.int64) if lt is None else np.asarray(lt, dtype=np.int64).ravel()
    coef_rows = np.concatenate([tci[t] for t in sel]) if len(sel) else np.zeros(0, np.int64)
    Bsel = np.ascontiguousarray(B[coef_rows])
    bstart = np.zeros(len(sel) + 1, dtype=np.int64)
    for s, t in enumerate(sel):
        bstart[s + 1] = bstart[s] + L.pc[t]
    woff, maxpb = _work_sizes(L, sel)
    wf = np.zeros((int(woff[-1]), B.shape[1]), order="F")
    for col in range(B.shape[1]):
        _make_work(Bsel[:, col].copy(), bstart, sel, woff, L.Xf, L.off, L.m, L.p, L.ts, L.dt,
                   L.qc, L.voff, L.vf, L.pt, wf, col)
    f = np.empty((L.n, B.shape[1]), order="F")
    maxdt = int(L.dt.max()) if L.nt else 1
    with _threads(nthreads) as nt:
        nblock = _nblock(L.n, nt)
        _xb_kernel(f, wf, woff, sel, L.Xf, L.off, L.m, L.p, L.k, L.ks, L.ts, L.dt, maxdt, nblock,
                   _CHUNK)
    return f[:, 0] if vec else f


# --------------------------------------------------------------------- XWyd


@njit(cache=True, nogil=True)
def _rw_matrix(stop, row, w, X, trans):
    """``rwMatrix``: recombine rows of X (n x p) in place."""
    n, pp = X.shape
    X1 = np.zeros((n, pp))
    start = 0
    for i in range(n):
        end = stop[i] + 1
        for j in range(start, end):
            weight = w[j]
            if trans:
                for c in range(pp):
                    X1[row[j], c] += weight * X[i, c]
            else:
                for c in range(pp):
                    X1[i, c] += weight * X[row[j], c]
        start = end
    for i in range(n):
        for c in range(pp):
            X[i, c] = X1[i, c]


def rw_matrix(stop, row, w, X, trans=False):
    """mgcv ``rwMatrix`` (0-based ``stop``/``row``): returns the recombined copy of X."""
    Xa = np.array(X, dtype=np.float64, copy=True)
    vec = Xa.ndim == 1
    if vec:
        Xa = Xa.reshape(-1, 1)
    _rw_matrix(np.asarray(stop, dtype=np.int64), np.asarray(row, dtype=np.int64),
               np.asarray(w, dtype=np.float64), Xa, bool(trans))
    return Xa[:, 0] if vec else Xa


@parallel_kernel
def _acc_single(y, k, a, b, mj, nblock):
    n = k.shape[0]
    bs = (n + nblock - 1) // nblock
    T = np.zeros((nblock, mj))
    for blk in prange(nblock):
        r0 = blk * bs
        r1 = min(n, r0 + bs)
        for col in range(a, b):
            for i in range(r0, r1):
                T[blk, k[i, col]] += y[i]
    out = np.zeros(mj)
    for blk in range(nblock):
        for j in range(mj):
            out[j] += T[blk, j]
    return out


@parallel_kernel
def _acc_singles(y, k, cols, moff, mtot, nblock):
    """:func:`_acc_single` for several terms with one index column each, in one pass
    over the rows: term t accumulates into out[moff[t]:moff[t+1]] from column cols[t].
    Each element gets the same terms in the same order as from _acc_single."""
    n = k.shape[0]
    nt = cols.shape[0]
    bs = (n + nblock - 1) // nblock
    T = np.zeros((nblock, mtot))
    for blk in prange(nblock):
        r0 = blk * bs
        r1 = min(n, r0 + bs)
        for i in range(r0, r1):
            yi = y[i]
            for t in range(nt):
                T[blk, moff[t] + k[i, cols[t]]] += yi
    out = np.zeros(mtot)
    for blk in range(nblock):
        for j in range(mtot):
            out[j] += T[blk, j]
    return out


@parallel_kernel
def _acc_tensor(y, Xf, off, m, p, k, ks, j0, nd, nblock, chunk):
    """Accumulation of ``tensorXty2``: T[a, l] = sum_i [kd_i = a] y_i prod_j M_j[k_ij, c_j(l)]
    (md x pb), summed over index sets; y is folded in at the first marginal as in C."""
    n = k.shape[0]
    last = j0 + nd - 1
    md = m[last]
    pb = 1
    for j in range(nd - 1):
        pb *= p[j0 + j]
    nidx = ks[j0, 1] - ks[j0, 0]
    bs = (n + nblock - 1) // nblock
    T = np.zeros((nblock, pb, md))
    for blk in prange(nblock):
        r0b = blk * bs
        r1b = min(n, r0b + bs)
        dv = np.empty((nd, chunk))
        c = np.zeros(nd + 1, dtype=np.int64)
        for q in range(nidx):
            kdcol = ks[last, 0] + q
            r0 = r0b
            while r0 < r1b:
                r1 = min(r1b, r0 + chunk)
                nb = r1 - r0
                for j in range(nd - 1):
                    c[j] = 0
                kk = 0
                for l in range(pb):
                    for jj in range(kk, nd - 1):
                        mj = j0 + jj
                        col = ks[mj, 0] + q
                        mbase = off[mj] + c[jj] * m[mj]
                        if jj == 0:
                            for ii in range(nb):
                                dv[0, ii] = Xf[mbase + k[r0 + ii, col]] * y[r0 + ii]
                        else:
                            for ii in range(nb):
                                dv[jj, ii] = dv[jj - 1, ii] * Xf[mbase + k[r0 + ii, col]]
                    for ii in range(nb):
                        T[blk, l, k[r0 + ii, kdcol]] += dv[nd - 2, ii]
                    kk = nd - 2
                    c[kk] += 1
                    while c[kk] == p[j0 + kk]:
                        c[kk] = 0
                        if kk > 0:
                            kk -= 1
                            c[kk] += 1
                        else:
                            break
                r0 = r1
    out = np.zeros((md, pb))
    for blk in range(nblock):
        for l in range(pb):
            for a in range(md):
                out[a, l] += T[blk, l, a]
    return out


def xwyd(X, w, y, k, ks, ts, dt, v, qc, drop=None, ar_stop=None, ar_row=None, ar_w=None,
         lt=None, alt=True, nthreads=1, lpip=None, _layout=None):
    """Port of mgcv ``XWyd``: X'Wy (W diagonal, or the AR1 form when ``ar_stop``
    is given). ``y`` may be a matrix (one X'Wy per column)."""
    L = _layout if _layout is not None else _Layout(X, k, ks, ts, dt, v, qc)
    w = np.asarray(w, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    vec = y.ndim == 1
    Y = y.reshape(-1, 1) if vec else y
    if ar_stop is not None and np.ndim(ar_stop) > 0 and np.asarray(ar_stop).size and np.asarray(ar_stop)[0] >= 0:
        rw = np.sqrt(w)
        Wy = rw[:, None] * Y
        Wy = rw_matrix(ar_stop, ar_row, ar_w, Wy, trans=False)
        Wy = rw_matrix(ar_stop, ar_row, ar_w, Wy, trans=True)
        Wy = rw[:, None] * Wy
    else:
        Wy = w[:, None] * Y
    tci = L.term_coef_index(lpip)
    sel = np.arange(L.nt, dtype=np.int64) if lt is None else np.asarray(lt, dtype=np.int64).ravel()
    out = []
    with _threads(nthreads) as nt:
        nblock = _nblock(L.n, nt)
        # single-index, non-tensor terms share one pass over the rows (_acc_singles)
        one = [int(t) for t in sel if L.dt[t] == 1 and L.nidx[t] == 1]
        moff = np.zeros(len(one) + 1, dtype=np.int64)
        for i, t in enumerate(one):
            moff[i + 1] = moff[i] + L.m[L.ts[t]]
        cols = np.array([L.ks[L.ts[t], 0] for t in one], dtype=np.int64)
        for col in range(Wy.shape[1]):
            yc = np.ascontiguousarray(Wy[:, col])
            acc = _acc_singles(yc, L.k, cols, moff, int(moff[-1]), nblock) if len(one) > 1 else None
            parts = []
            for t in sel:
                j0 = L.ts[t]
                nd = L.dt[t]
                if nd == 1:
                    if acc is not None and L.nidx[t] == 1:
                        i = one.index(int(t))
                        temp = acc[moff[i]:moff[i + 1]]
                    else:
                        temp = _acc_single(yc, L.k, L.ks[j0, 0], L.ks[j0, 1], L.m[j0], nblock)
                    parts.append(L.marginal(j0).T @ temp)
                else:
                    T = _acc_tensor(yc, L.Xf, L.off, L.m, L.p, L.k, L.ks, j0, nd, nblock, _CHUNK)
                    last = j0 + nd - 1
                    Xy0 = (L.marginal(last).T @ T).ravel(order="F")
                    if L.qc[t] != 0:
                        Xy0 = _ztb(Xy0, L.vf[L.voff[t]:L.voff[t + 1]], L.qc[t], L.pt[t])
                    parts.append(Xy0)
            out.append(np.concatenate(parts) if parts else np.zeros(0))
    XWy = np.column_stack(out) if out else np.zeros((0, Y.shape[1]))
    if drop is not None and len(drop):
        drop = np.asarray(drop, dtype=np.int64)
        if lt is not None:
            lpi = np.concatenate([tci[t] for t in sel])
            drop = np.flatnonzero(np.isin(lpi, drop))
        XWy = np.delete(XWy, drop, axis=0)
    return XWy[:, 0] if vec else XWy


# --------------------------------------------------------------------- XWXd


@njit(cache=True, nogil=True)
def _tensor_col(dX, s, r, j0, nd1, Xf, off, m, p, k, ks):
    """``tensorXj``: dX[i] *= column r of the row tensor product of marginals
    j0..j0+nd1-1 (index set s)."""
    n = k.shape[0]
    q = 1
    for i in range(nd1):
        q *= p[j0 + i]
    jp = r
    for i in range(nd1):
        mj = j0 + i
        q //= p[mj]
        l = jp // q
        jp = jp % q
        base = off[mj] + m[mj] * l
        col = ks[mj, 0] + s
        for ii in range(n):
            dX[ii] *= Xf[base + k[ii, col]]


@njit(cache=True, nogil=True)
def _hash_reduce(Ki, Kj, wd, ws, wl, tri, mjm):
    """``indReduce`` accumulation: unique (Ki,Kj) pairs with summed weights."""
    n = Ki.shape[0]
    ne = 3 * n if tri else n
    size = 1
    while size < 2 * ne:
        size *= 2
    mask = size - 1
    keys = np.full(size, -1, dtype=np.int64)
    vals = np.zeros(size)
    nent = 3 if tri else 1
    for l in range(n):
        for t in range(nent):
            if t == 0:
                a = Ki[l]
                b = Kj[l]
                wv = wd[l]
            elif t == 1:
                if l >= n - 1:
                    continue
                a = Ki[l]
                b = Kj[l + 1]
                wv = ws[l]
            else:
                if l >= n - 1:
                    continue
                a = Ki[l + 1]
                b = Kj[l]
                wv = wl[l]
            key = np.int64(a) * mjm + b
            h = (key * np.int64(-7046029254386353131)) & mask
            while True:
                kv = keys[h]
                if kv == key:
                    vals[h] += wv
                    break
                if kv == -1:
                    keys[h] = key
                    vals[h] = wv
                    break
                h = (h + 1) & mask
    cnt = 0
    for h in range(size):
        if keys[h] != -1:
            cnt += 1
    ka = np.empty(cnt, dtype=np.int64)
    kb = np.empty(cnt, dtype=np.int64)
    wo = np.empty(cnt)
    c = 0
    for h in range(size):
        if keys[h] != -1:
            ka[c] = keys[h] // mjm
            kb[c] = keys[h] % mjm
            wo[c] = vals[h]
            c += 1
    return ka, kb, wo


@njit(cache=True, nogil=True, inline="always")
def _g(a, i, flag):
    """a[i] for tensor terms, exactly 1.0 otherwise (avoids streaming unit vectors)."""
    return a[i] if flag else 1.0


@njit(cache=True, nogil=True)
def _weight_sums(k, cols, w, wbs, starts):
    """Weight sums of several single-index terms in one pass over the rows:
    wbs[starts[t] + k[l, cols[t]]] += w[l] in row order, exactly the accumulation done by
    the diagonal block of ``_xwx_block`` (which reads all the rows once per term)."""
    n = k.shape[0]
    nt = cols.shape[0]
    for l in range(n):
        wv = w[l]
        for t in range(nt):
            wbs[starts[t] + k[l, cols[t]]] += wv


@njit(cache=True, nogil=True)
def _xwx_block(out, row0, col0, ti, tj, r, c, Xf, off, m, p, k, ks, ts, dt, w, ws, wl, tri, wbs,
               wboff):
    """Port of ``XWXijs``: sub-block (r, c) of X_ti' W X_tj into out[row0.., col0..].

    ``wbs[wboff[t]:]`` holds the weight sums of term t from :func:`_weight_sums` where
    ``wboff[t] >= 0``: the diagonal block of t and the block of t with a one-row (intercept)
    marginal use them instead of a pass over the rows (same values)."""
    n = k.shape[0]
    si = ks[ts[ti], 1] - ks[ts[ti], 0]
    im = ts[ti] + dt[ti] - 1
    mim = m[im]
    pim = p[im]
    Xi_all = Xf[off[im]:off[im + 1]].reshape((pim, mim)).T
    if dt[ti] == 1 and dt[tj] == 1 and m[ts[ti]] == n and m[ts[tj]] == n:
        jm = ts[tj]
        mjm = m[jm]
        pjm = p[jm]
        sj = ks[ts[tj], 1] - ks[ts[tj], 0]
        for ii in range(pim):
            for jj in range(pjm):
                out[row0 + ii, col0 + jj] = 0.0
        for s in range(si):
            for t in range(sj):
                ci = ks[im, 0] + s
                cj = ks[jm, 0] + t
                for ii in range(pim):
                    xi0 = off[im] + mim * ii
                    jstart = ii if ti == tj else 0
                    for jj in range(jstart, pjm):
                        xj0 = off[jm] + mjm * jj
                        if tri:
                            x = Xf[xi0 + k[0, ci]] * (Xf[xj0 + k[0, cj]] * w[0] + Xf[xj0 + k[1, cj]] * ws[0])
                            for l in range(1, n - 1):
                                x += Xf[xi0 + k[l, ci]] * (wl[l - 1] * Xf[xj0 + k[l - 1, cj]]
                                                           + w[l] * Xf[xj0 + k[l, cj]]
                                                           + ws[l] * Xf[xj0 + k[l + 1, cj]])
                            l = n - 1
                            x += Xf[xi0 + k[l, ci]] * (wl[l - 1] * Xf[xj0 + k[l - 1, cj]]
                                                       + w[l] * Xf[xj0 + k[l, cj]])
                        else:
                            x = 0.0
                            for l in range(n):
                                x += w[l] * Xf[xi0 + k[l, ci]] * Xf[xj0 + k[l, cj]]
                        val = out[row0 + ii, col0 + jj] + x
                        out[row0 + ii, col0 + jj] = val
                        if ti == tj:
                            out[row0 + jj, col0 + ii] = val
        return
    if (not tri) and ti == tj and si == 1:
        tens = dt[ti] > 1
        kcol = ks[im, 0]
        if tens:
            dXi = np.ones(n)
            dXj = dXi
            _tensor_col(dXi, 0, r, ts[ti], dt[ti] - 1, Xf, off, m, p, k, ks)
            if r != c:
                dXj = np.ones(n)
                _tensor_col(dXj, 0, c, ts[ti], dt[ti] - 1, Xf, off, m, p, k, ks)
            wb = np.zeros(mim)
            for l in range(n):
                wb[k[l, kcol]] += dXi[l] * dXj[l] * w[l]
        elif wboff[ti] >= 0:
            wb = wbs[wboff[ti]:wboff[ti] + mim].copy()
        else:
            wb = np.zeros(mim)
            for l in range(n):
                wb[k[l, kcol]] += w[l]
        for ii in range(pim):
            xi0 = off[im] + mim * ii
            jstart = ii if r == c else 0
            for jj in range(jstart, pim):
                xj0 = off[im] + mim * jj
                x = 0.0
                for q in range(mim):
                    x += wb[q] * Xf[xj0 + q] * Xf[xi0 + q]
                out[row0 + r * pim + ii, col0 + c * pim + jj] = x
                out[row0 + c * pim + jj, col0 + r * pim + ii] = x
                if r == c:
                    out[row0 + r * pim + jj, col0 + c * pim + ii] = x
                    out[row0 + c * pim + ii, col0 + r * pim + jj] = x
        return
    # general case
    sj = ks[ts[tj], 1] - ks[ts[tj], 0]
    jm = ts[tj] + dt[tj] - 1
    mjm = m[jm]
    pjm = p[jm]
    Xj_all = Xf[off[jm]:off[jm + 1]].reshape((pjm, mjm)).T
    tensi = dt[ti] > 1
    tensj = dt[tj] > 1
    acc_w = n > mjm * mim
    if acc_w:
        rfac = not (pim * mim * mjm + pim * pjm * mjm > mim * mjm * pjm + pim * pjm * mim)
    else:
        ii = 1
        if tensi:
            ii = 2
        if tensj:
            ii += 1
        alpha = ii * 3 + 3 if tri else ii + 1
        rfac = not (alpha * si * sj * n * pim + mjm * pim * pjm < alpha * si * sj * n * pjm + mim * pim * pjm)
        if mim == n:
            rfac = False
        elif mjm == n:
            rfac = True
    Xi_c = np.ascontiguousarray(Xi_all)  # row-major m x p copies of the marginals
    Xj_c = np.ascontiguousarray(Xj_all)
    W = np.zeros((mim, mjm)) if acc_w else np.zeros((1, 1))
    w_ready = False  # W is (a row or column of) a term's weight sums when the other has m = 1
    if acc_w and (not tri) and (not tensi) and (not tensj) and si == 1 and sj == 1:
        if mim == 1 and wboff[tj] >= 0:
            W[0, :] = wbs[wboff[tj]:wboff[tj] + mjm]
            w_ready = True
        elif mjm == 1 and wboff[ti] >= 0:
            W[:, 0] = wbs[wboff[ti]:wboff[ti] + mim]
            w_ready = True
    Cm = np.zeros((mim, pjm)) if (rfac and not acc_w) else np.zeros((1, 1))
    Dm = np.zeros((mjm, pim)) if ((not rfac) and not acc_w) else np.zeros((1, 1))
    dXi = np.ones(n if tensi else 1)
    dXj = np.ones(n if tensj else 1)
    for s in range(si):
        if tensi:
            dXi[:] = 1.0
            _tensor_col(dXi, s, r, ts[ti], dt[ti] - 1, Xf, off, m, p, k, ks)
        Kicol = ks[im, 0] + s
        for t in range(sj):
            if tensj:
                dXj[:] = 1.0
                _tensor_col(dXj, t, c, ts[tj], dt[tj] - 1, Xf, off, m, p, k, ks)
            Kjcol = ks[jm, 0] + t
            if acc_w:
                if w_ready:
                    pass
                elif tri:
                    for l in range(n - 1):
                        W[k[l, Kicol], k[l + 1, Kjcol]] += ws[l] * _g(dXi, l, tensi) * _g(dXj, l + 1, tensj)
                        W[k[l + 1, Kicol], k[l, Kjcol]] += wl[l] * _g(dXi, l + 1, tensi) * _g(dXj, l, tensj)
                        W[k[l, Kicol], k[l, Kjcol]] += w[l] * _g(dXi, l, tensi) * _g(dXj, l, tensj)
                    l = n - 1
                    W[k[l, Kicol], k[l, Kjcol]] += w[l] * _g(dXi, l, tensi) * _g(dXj, l, tensj)
                else:
                    for l in range(n):
                        W[k[l, Kicol], k[l, Kjcol]] += w[l] * _g(dXi, l, tensi) * _g(dXj, l, tensj)
            else:
                big = (rfac and pjm > 15) or ((not rfac) and pim > 15)
                if big:
                    Ki = np.empty(n, dtype=np.int64)
                    Kj = np.empty(n, dtype=np.int64)
                    for l in range(n):
                        Ki[l] = k[l, Kicol]
                        Kj[l] = k[l, Kjcol]
                    wi = np.empty(n)
                    for l in range(n):
                        wi[l] = w[l] * _g(dXi, l, tensi) * _g(dXj, l, tensj)
                    if tri:
                        wsi = np.empty(n)
                        wli = np.empty(n)
                        for l in range(n - 1):
                            wsi[l] = ws[l] * _g(dXi, l, tensi) * _g(dXj, l + 1, tensj)
                            wli[l] = wl[l] * _g(dXi, l + 1, tensi) * _g(dXj, l, tensj)
                    else:
                        wsi = wi
                        wli = wi
                    ka, kb, wo = _hash_reduce(Ki, Kj, wi, wsi, wli, tri, mjm)
                    # loops over (pair, column) rather than mgcv's (column, pair): each
                    # element of Cm/Dm gets the same terms in the same order
                    if rfac:
                        for e in range(ka.shape[0]):
                            a = ka[e]
                            b = kb[e]
                            we = wo[e]
                            for q in range(pjm):
                                Cm[a, q] += Xj_c[b, q] * we
                    else:
                        for e in range(ka.shape[0]):
                            a = ka[e]
                            b = kb[e]
                            we = wo[e]
                            for q in range(pim):
                                Dm[b, q] += Xi_c[a, q] * we
                elif rfac:
                    # mgcv loops over the columns q of X_j and, for each, over the n rows; here
                    # the row loop is outside, so each row (indices, weights) is read once and
                    # updates a contiguous row of Cm. Each element of Cm gets the same terms
                    # (same expressions) in the same order, so the result is unchanged.
                    if tri:
                        for l in range(n - 1):
                            a0 = k[l, Kicol]
                            a1 = k[l + 1, Kicol]
                            b0 = k[l, Kjcol]
                            b1 = k[l + 1, Kjcol]
                            gi0 = _g(dXi, l, tensi)
                            s1 = ws[l] * _g(dXj, l + 1, tensj)
                            s0 = w[l] * _g(dXj, l, tensj)
                            wt = wl[l] * _g(dXi, l + 1, tensi) * _g(dXj, l, tensj)
                            for q in range(pjm):
                                Cm[a0, q] += gi0 * (s1 * Xj_c[b1, q] + s0 * Xj_c[b0, q])
                                Cm[a1, q] += wt * Xj_c[b0, q]
                        l = n - 1
                        a0 = k[l, Kicol]
                        b0 = k[l, Kjcol]
                        wt = w[l] * _g(dXi, l, tensi) * _g(dXj, l, tensj)
                        for q in range(pjm):
                            Cm[a0, q] += wt * Xj_c[b0, q]
                    else:
                        for l in range(n):
                            a0 = k[l, Kicol]
                            b0 = k[l, Kjcol]
                            wt = w[l] * _g(dXi, l, tensi) * _g(dXj, l, tensj)
                            for q in range(pjm):
                                Cm[a0, q] += wt * Xj_c[b0, q]
                else:
                    # as above, with the roles of the two terms swapped
                    if tri:
                        for l in range(n - 1):
                            a0 = k[l, Kicol]
                            a1 = k[l + 1, Kicol]
                            b0 = k[l, Kjcol]
                            b1 = k[l + 1, Kjcol]
                            gj0 = _g(dXj, l, tensj)
                            s1 = _g(dXi, l + 1, tensi) * wl[l]
                            s0 = _g(dXi, l, tensi) * w[l]
                            wt = ws[l] * _g(dXi, l, tensi) * _g(dXj, l + 1, tensj)
                            for q in range(pim):
                                Dm[b0, q] += gj0 * (s1 * Xi_c[a1, q] + s0 * Xi_c[a0, q])
                                Dm[b1, q] += wt * Xi_c[a0, q]
                        l = n - 1
                        a0 = k[l, Kicol]
                        b0 = k[l, Kjcol]
                        wt = _g(dXj, l, tensj) * _g(dXi, l, tensi) * w[l]
                        for q in range(pim):
                            Dm[b0, q] += wt * Xi_c[a0, q]
                    else:
                        for l in range(n):
                            a0 = k[l, Kicol]
                            b0 = k[l, Kjcol]
                            wt = w[l] * _g(dXi, l, tensi) * _g(dXj, l, tensj)
                            for q in range(pim):
                                Dm[b0, q] += wt * Xi_c[a0, q]
    if acc_w:
        if rfac:
            Cm = W @ Xj_c
        else:
            Dm = W.T.copy() @ Xi_c
    if rfac:
        blk = Xi_c.T.copy() @ Cm
    else:
        blk = Dm.T.copy() @ Xj_c
    for a in range(pim):
        for b in range(pjm):
            out[row0 + r * pim + a, col0 + c * pjm + b] = blk[a, b]


def _ar_tri(w, ar_w):
    """Tri-diagonal AR weight matrix diagonals as in ``XWXd0``."""
    n = w.shape[0]
    rw = np.sqrt(w)
    ar_w = np.asarray(ar_w, dtype=np.float64)
    A = ar_w[1:2 * n - 1:2]  # sub diagonal of the root
    Bd = ar_w[0:2 * n - 2:2]  # leading diagonal of the root
    sup = A * ar_w[2:2 * n:2] * rw[1:] * rw[:-1]
    d = np.empty(n)
    d[:-1] = rw[:-1] * ((A * A + Bd * Bd) * rw[:-1])
    a = ar_w[2 * n - 2]
    d[-1] = rw[-1] * ((rw[-1] * a) * a)
    return d, sup.copy(), sup.copy()


def xwxd(X, w, k, ks, ts, dt, v, qc, nthreads=1, drop=None, ar_stop=None, ar_row=None,
         ar_w=None, lt=None, rt=None, lpip=None, _layout=None):
    """Port of mgcv ``XWXd``: X'WX (W diagonal, or tri-diagonal AR1 form).

    ``lt``/``rt`` select row/column terms (0-based); if only one is given it is
    used for both. ``drop`` removes coefficients (0-based, full vector).
    """
    L = _layout if _layout is not None else _Layout(X, k, ks, ts, dt, v, qc)
    w = np.ascontiguousarray(w, dtype=np.float64)
    tri = ar_stop is not None and np.asarray(ar_stop).size > 0 and np.asarray(ar_stop).ravel()[0] >= 0
    if tri:
        wd, ws, wl = _ar_tri(w, ar_w)
    else:
        wd = w
        ws = wl = np.zeros(1)
    if lt is None and rt is None:
        rs = cs = np.arange(L.nt, dtype=np.int64)
        symmetric = True
    elif rt is None or lt is None:
        rs = cs = np.asarray(lt if rt is None else rt, dtype=np.int64).ravel()
        symmetric = True
    else:
        rs = np.asarray(lt, dtype=np.int64).ravel()
        cs = np.asarray(rt, dtype=np.int64).ravel()
        symmetric = False
    tpsur = {}
    tpsr = {}
    i = kk = 0
    for r in rs:
        tpsr[int(r)] = kk
        tpsur[int(r)] = i
        kk += L.pc[r]
        i += L.pt[r]
    ptot, nxwx = kk, i
    tpsuc = {}
    tpsc = {}
    i = kk = 0
    for c in cs:
        tpsc[int(c)] = kk
        tpsuc[int(c)] = i
        kk += L.pc[c]
        i += L.pt[c]
    ctot, nxwc = kk, i
    raw = np.zeros((nxwx, nxwc))
    blocks = []
    for ri, r in enumerate(rs):
        for ci in range(ri if symmetric else 0, len(cs)):
            c = cs[ci]
            si = L.nidx[r]
            rt_ = L.pt[r] // L.pd[r]
            ct_ = L.pt[c] // L.pd[c]
            if symmetric and r == c and si == 1 and not tri:
                subs = [(a, b) for a in range(rt_) for b in range(a, rt_)]
            else:
                subs = [(a, b) for a in range(rt_) for b in range(ct_)]
            mr = L.m[L.ts[r] + L.dt[r] - 1]
            mc = L.m[L.ts[c] + L.dt[c] - 1]
            if mr * mc < L.n:
                cost = mr * mc * min(L.pd[c], L.pd[r])
            else:
                cost = L.n * min(L.pd[c], L.pd[r])
            for a, b in subs:
                blocks.append((cost, int(r), int(c), a, b))
    blocks.sort(key=lambda x: -x[0])
    # Weight sums shared by blocks (see _xwx_block): those of every single-index, non-tensor
    # term whose diagonal block is needed, or that meets a one-row (intercept) marginal,
    # are accumulated in one pass over the rows rather than one pass per block.
    def _mm(t):
        return int(L.m[L.ts[t] + L.dt[t] - 1])

    def _simple(t):
        return L.nidx[t] == 1 and L.dt[t] == 1 and _mm(t) != L.n

    def wb_term(bl):
        """The term whose weight sums block bl uses, or -1."""
        _, r, c, _, _ = bl
        if tri or not (_simple(r) and _simple(c)):
            return -1
        if r == c:
            return r
        if L.n > _mm(r) * _mm(c):
            if _mm(r) == 1:
                return c
            if _mm(c) == 1:
                return r
        return -1

    wb_terms = sorted({wb_term(bl) for bl in blocks} - {-1})
    no_wb = np.full(L.nt, -1, dtype=np.int64)
    wboff = no_wb.copy()
    tot = 0
    for t in wb_terms:
        wboff[t] = tot
        tot += _mm(t)
    wbs = np.zeros(max(tot, 1))
    deferred = [bl for bl in blocks if wb_term(bl) >= 0]
    rest = [bl for bl in blocks if wb_term(bl) < 0]

    def prepass():
        if wb_terms:
            _weight_sums(L.k, np.array([L.ks[L.ts[t], 0] for t in wb_terms], dtype=np.int64), wd,
                         wbs, wboff[wb_terms])

    def run(bl, use_wb=False):
        _, r, c, a, b = bl
        _xwx_block(raw, tpsur[r], tpsuc[c], r, c, a, b, L.Xf, L.off, L.m, L.p, L.k, L.ks, L.ts,
                   L.dt, wd, ws, wl, tri, wbs, wboff if use_wb else no_wb)

    with _threads(nthreads) as nt:
        if nt > 1 and len(rest) + len(deferred) > 1:
            with worker_pool(nt) as ex:
                futures = [ex.submit(prepass)] + [ex.submit(run, bl) for bl in rest]
                for fut in futures:
                    fut.result()
                list(ex.map(lambda bl: run(bl, True), deferred))
        else:
            prepass()
            for bl in rest:
                run(bl)
            for bl in deferred:
                run(bl, True)
    res = np.zeros((ptot, ctot))
    for ri, r in enumerate(rs):
        for ci in range(ri if symmetric else 0, len(cs)):
            c = cs[ci]
            B = raw[tpsur[r]:tpsur[r] + L.pt[r], tpsuc[c]:tpsuc[c] + L.pt[c]]
            if L.dt[r] > 1 and L.qc[r] != 0:
                vr = L.vf[L.voff[r]:L.voff[r + 1]]
                B = np.column_stack([_ztb(np.ascontiguousarray(B[:, j]), vr, L.qc[r], L.pt[r])
                                     for j in range(B.shape[1])])
            if L.dt[c] > 1 and L.qc[c] != 0:
                vc = L.vf[L.voff[c]:L.voff[c + 1]]
                B = np.vstack([_ztb(np.ascontiguousarray(B[j, :]), vc, L.qc[c], L.pt[c])
                               for j in range(B.shape[0])])
            res[tpsr[r]:tpsr[r] + L.pc[r], tpsc[c]:tpsc[c] + L.pc[c]] = B
    if symmetric:
        iu = np.triu_indices(ptot, 1)
        res[(iu[1], iu[0])] = res[iu]
    if drop is not None and len(drop):
        drop = np.asarray(drop, dtype=np.int64)
        tci = L.term_coef_index(lpip)
        if lt is None and rt is None:
            res = np.delete(np.delete(res, drop, axis=0), drop, axis=1)
        else:
            lpi = np.concatenate([tci[t] for t in rs])
            rpi = np.concatenate([tci[t] for t in cs])
            # NOTE: mgcv's R wrapper drops only columns here (rows indexed by lpi);
            # we drop the intended rows and columns.
            res = np.delete(np.delete(res, np.flatnonzero(np.isin(lpi, drop)), axis=0),
                            np.flatnonzero(np.isin(rpi, drop)), axis=1)
    return res


# ----------------------------------------------------------------- diagXVXd


@parallel_kernel
def _xvx_kernel(out, k1, k2, lsel, lwf, lwoff, rterm, rwf, rwoff, Xf, off, m, p, ks, ts, dt,
                maxdt, nblock, chunk):
    """out[i] = sum_kk (X_l V)[i,kk] * X_r[i,kk] (``diagXVXt``): rows of X_l from k1,
    rows of X_r from k2."""
    n = k1.shape[0]
    cv = rterm.shape[0]
    nl = lsel.shape[0]
    bs = (n + nblock - 1) // nblock
    for b in prange(nblock):
        r0b = b * bs
        r1b = min(n, r0b + bs)
        dv = np.empty((maxdt, chunk))
        acc = np.empty(chunk)
        xv = np.empty(chunk)
        xi = np.empty(chunk)
        dsum = np.empty(chunk)
        c = np.zeros(maxdt + 1, dtype=np.int64)
        r0 = r0b
        while r0 < r1b:
            r1 = min(r1b, r0 + chunk)
            nb = r1 - r0
            for ii in range(nb):
                dsum[ii] = 0.0
            for kk in range(cv):
                wcol = lwf[:, kk]
                for s in range(nl):
                    _term_contrib(xv, r0, r1, s > 0, lsel[s], wcol, lwoff[s], Xf, off, m, p, k1,
                                  ks, ts, dt, dv, acc, c)
                _term_contrib(xi, r0, r1, False, rterm[kk], rwf, rwoff[kk], Xf, off, m, p, k2, ks,
                              ts, dt, dv, acc, c)
                for ii in range(nb):
                    dsum[ii] += xi[ii] * xv[ii]
            for ii in range(nb):
                out[r0 + ii] = dsum[ii]
            r0 = r1


def _workxvxd(X, V, k, k1, ks, ts, dt, v, qc, drop=None, nthreads=1, lt=None, rt=None,
              lpip=None, _layout=None):
    L = _layout if _layout is not None else _Layout(X, k, ks, ts, dt, v, qc)
    k2 = L.k if k1 is None else np.asarray(k1)
    if k2.ndim == 1:
        k2 = k2.reshape(-1, 1)
    if k2.dtype not in (np.int32, np.int64):
        k2 = k2.astype(np.int32)
    if lt is None and rt is None:
        lsel = rsel = np.arange(L.nt, dtype=np.int64)
    else:
        if rt is None:
            rt = lt
        elif lt is None:
            lt = rt
        lsel = np.asarray(lt, dtype=np.int64).ravel()
        rsel = np.asarray(rt, dtype=np.int64).ravel()
    V = np.asarray(V, dtype=np.float64)
    tci = L.term_coef_index(lpip)
    if drop is not None and len(drop):
        drop = np.asarray(drop, dtype=np.int64)
        pv = V.shape[1] + drop.shape[0]
        V0 = np.zeros((pv, pv))
        keep = np.setdiff1d(np.arange(pv), drop)
        V0[np.ix_(keep, keep)] = V
        V = V0
    lpi = np.concatenate([tci[t] for t in lsel])
    rpi = np.concatenate([tci[t] for t in rsel])
    Vs = np.asarray(V[np.ix_(lpi, rpi)], order="F")
    cv = Vs.shape[1]
    # left works: X_l V[:, kk]
    bstart = np.zeros(len(lsel) + 1, dtype=np.int64)
    for s, t in enumerate(lsel):
        bstart[s + 1] = bstart[s] + L.pc[t]
    lwoff, maxpb_l = _work_sizes(L, lsel)
    lwf = np.zeros((int(lwoff[-1]), cv), order="F")
    for kk in range(cv):
        _make_work(np.ascontiguousarray(Vs[:, kk]), bstart, lsel, lwoff, L.Xf, L.off, L.m, L.p,
                   L.ts, L.dt, L.qc, L.voff, L.vf, L.pt, lwf, kk)
    # right works: column kk of X_r (a unit vector through the owning term)
    rterm = np.empty(cv, dtype=np.int64)
    sizes = []
    pos = 0
    maxpb = maxpb_l
    for t in rsel:
        for _ in range(L.pc[t]):
            rterm[pos] = t
            j0 = L.ts[t]
            if L.dt[t] == 1:
                sizes.append(L.m[j0])
            else:
                pb = L.pt[t] // L.pd[t]
                maxpb = max(maxpb, pb)
                sizes.append(L.m[j0 + L.dt[t] - 1] * pb)
            pos += 1
    rwoff = np.zeros(cv + 1, dtype=np.int64)
    rwoff[1:] = np.cumsum(sizes) if sizes else []
    rwf = np.zeros((int(rwoff[-1]), 1), order="F")
    pos = 0
    for t in rsel:
        for j in range(L.pc[t]):
            e = np.zeros(L.pc[t])
            e[j] = 1.0
            _make_work(e, np.array([0, L.pc[t]], dtype=np.int64), np.array([t], dtype=np.int64),
                       np.array([rwoff[pos], rwoff[pos + 1]], dtype=np.int64), L.Xf, L.off, L.m, L.p,
                       L.ts, L.dt, L.qc, L.voff, L.vf, L.pt, rwf, 0)
            pos += 1
    out = np.empty(L.n)
    maxdt = int(L.dt.max()) if L.nt else 1
    with _threads(nthreads) as nt:
        nblock = _nblock(L.n, nt)
        _xvx_kernel(out, L.k, k2, lsel, lwf, lwoff, rterm, rwf[:, 0].copy(), rwoff, L.Xf, L.off,
                    L.m, L.p, L.ks, L.ts, L.dt, maxdt, nblock, _CHUNK)
    return out


def diagxvxd(X, V, k, ks, ts, dt, v, qc, drop=None, nthreads=1, lt=None, rt=None, lpip=None,
             _layout=None):
    """Port of mgcv ``diagXVXd``: diag(X_lt V X_rt') without forming X."""
    return _workxvxd(X, V, k, None, ks, ts, dt, v, qc, drop, nthreads, lt, rt, lpip, _layout)


def ijxvxd(i, j, X, V, k, ks, ts, dt, v, qc, drop=None, nthreads=1, lt=None, rt=None,
           lpip=None):
    """Port of mgcv ``ijXVXd``: elements (X V X')[i, j] for index vectors i, j (0-based)."""
    k = np.asarray(k)
    if k.ndim == 1:
        k = k.reshape(-1, 1)
    ki = np.ascontiguousarray(k[np.asarray(i)])
    kj = np.ascontiguousarray(k[np.asarray(j)])
    return _workxvxd(X, V, ki, kj, ks, ts, dt, v, qc, drop, nthreads, lt, rt, lpip)


# ------------------------------------------------------------------ helpers


def ar1_weights(n: int, rho: float, ar_start=None):
    """AR1 re-weighting structures as built in mgcv ``bgam.fitd``/``bam.fit``.

    Returns 0-based ``(ar_stop, ar_row, ar_w)``. ``ar_start`` is an optional
    boolean array marking the first observation of each independent section.
    """
    ld = 1 / math.sqrt(1 - rho ** 2)
    sd = -rho * ld
    ar_row = np.concatenate([[0], np.repeat(np.arange(n), 2)[1:2 * n - 1]])
    ar_w = np.concatenate([[1.0], np.tile([sd, ld], n - 1)])
    ar_stop = np.concatenate([[0], np.arange(1, n) * 2])
    if ar_start is not None:
        ii = np.flatnonzero(np.asarray(ar_start, dtype=bool))  # 0-based
        ii = ii[ii > 0]
        ar_w[ii * 2 - 1] = 0.0  # zero sub diagonal (R: ii*2-2, 1-based)
        ar_w[ii * 2] = 1.0  # leading diagonal 1 (R: ii*2-1)
    return ar_stop.astype(np.int64), ar_row.astype(np.int64), ar_w


def discrete_dense(X, k, ks, ts, dt, v, qc, drop=None, lt=None):
    """Explicit model matrix (testing/small problems only)."""
    L = _Layout(X, k, ks, ts, dt, v, qc)
    sel = range(L.nt) if lt is None else lt
    cols = []
    for t in sel:
        j0 = L.ts[t]
        nd = L.dt[t]
        Xt = np.zeros((L.n, L.pt[t]))
        for q in range(L.nidx[t]):
            M = None
            for j in range(nd):
                mj = j0 + j
                Mj = L.marginal(mj)[L.k[:, L.ks[mj, 0] + q], :]
                M = Mj if M is None else (M[:, :, None] * Mj[:, None, :]).reshape(L.n, -1)
            Xt += M
        if L.qc[t] != 0:
            vr = L.vf[L.voff[t]:L.voff[t + 1]]
            Xt = np.vstack([_ztb(np.ascontiguousarray(Xt[i, :]), vr, L.qc[t], L.pt[t])
                            for i in range(L.n)])
        cols.append(Xt)
    Xf = np.hstack(cols) if cols else np.zeros((L.n, 0))
    if drop is not None and len(drop) and lt is None:
        Xf = np.delete(Xf, np.asarray(drop), axis=1)
    return Xf


@dataclass
class DiscreteDesign:
    """Convenience container for a discretized model matrix (bam's G$Xd etc.)."""

    Xd: list
    kd: np.ndarray
    ks: np.ndarray
    ts: np.ndarray
    dt: np.ndarray
    v: list
    qc: np.ndarray
    drop: np.ndarray | None = None
    lpip: list | None = None
    _layout: _Layout | None = field(default=None, repr=False)

    def layout(self) -> _Layout:
        if self._layout is None:
            self._layout = _Layout(self.Xd, self.kd, self.ks, self.ts, self.dt, self.v, self.qc)
        return self._layout

    @property
    def n(self) -> int:
        return int(self.layout().n)

    @property
    def p(self) -> int:
        nd = 0 if self.drop is None else len(self.drop)
        L = self.layout()
        full = int(L.tps[-1]) if self.lpip is None else int(sum(len(x) for x in self.lpip))
        return full - nd

    def xbd(self, beta, lt=None, nthreads=1):
        return xbd(self.Xd, beta, self.kd, self.ks, self.ts, self.dt, self.v, self.qc, self.drop,
                   lt, nthreads, self.lpip, _layout=self.layout())

    def xwyd(self, w, y, lt=None, ar=None, nthreads=1):
        a = (None, None, None) if ar is None else ar
        return xwyd(self.Xd, w, y, self.kd, self.ks, self.ts, self.dt, self.v, self.qc, self.drop,
                    a[0], a[1], a[2], lt, True, nthreads, self.lpip, _layout=self.layout())

    def xwxd(self, w, lt=None, rt=None, ar=None, nthreads=1):
        a = (None, None, None) if ar is None else ar
        return xwxd(self.Xd, w, self.kd, self.ks, self.ts, self.dt, self.v, self.qc, nthreads,
                    self.drop, a[0], a[1], a[2], lt, rt, self.lpip, _layout=self.layout())

    def diagxvxd(self, V, lt=None, rt=None, nthreads=1):
        return diagxvxd(self.Xd, V, self.kd, self.ks, self.ts, self.dt, self.v, self.qc,
                        self.drop, nthreads, lt, rt, self.lpip, _layout=self.layout())

    def dense(self):
        return discrete_dense(self.Xd, self.kd, self.ks, self.ts, self.dt, self.v, self.qc,
                              self.drop)


_ = threading
