"""Big additive models: ports of mgcv ``bam``, ``mini.mf``, ``bam.fit``,
``bgam.fit``, ``qr_update``, ``chol2qr``, ``rwMatrix`` and ``regular.Sb``
(``bam.r``, ``misc.c``) for the non-discretized fitting route.

Memory: the model matrix is never formed for the full data. Rows are
processed in blocks of ``chunk_size``; only the p x p R factor of the
(weighted) model matrix and Q'z are accumulated (or X'WX and X'Wz with
``use_chol=True``). Smooth bases are set up on a representative subsample
(``mini.mf``) drawn with R's RNG (seed 66), exactly as mgcv does.
"""

from __future__ import annotations

import copy
import math
import warnings

import numpy as np

from .._rrng import RRandom
from ..control import GamControl, gam_control
from ..families.extended import as_response
from ..families.glm import get_family
from ..formula.design import model_matrix
from ..formula.evaluate import Factor
from ..formula.frame import ModelFrame, model_frame
from ..formula.gamformula import interpret_gam
from ..linalg.lapack import pchol, pqr, qr_qy, qr_R
from ..smooths.smoothcon import predict_mat

__all__ = ["bam", "mini_mf", "qr_update"]

_EPS = np.finfo(float).eps


# ----------------------------------------------------------------- helpers


def _frame_columns(mf: ModelFrame):
    """Columns of R's model frame in order (variables, then (weights), (offset), (AR.start))."""
    cols = [(k, v) for k, v in mf.vars.items()]
    if mf.weights is not None:
        cols.append(("(weights)", mf.weights))
    if mf.offset is not None:
        cols.append(("(offset)", mf.offset))
    if "(AR.start)" in mf.extras:
        cols.append(("(AR.start)", mf.extras["(AR.start)"]))
    return cols


def subframe(mf: ModelFrame, idx) -> ModelFrame:
    idx = np.asarray(idx)
    vals = {k: (v.take(idx) if isinstance(v, Factor) else v[idx]) for k, v in mf.vars.items()}
    return ModelFrame(vars=vals, nodes=mf.nodes, n=idx.shape[0],
                      weights=None if mf.weights is None else mf.weights[idx],
                      offset=None if mf.offset is None else mf.offset[idx], state=mf.state,
                      extras={k: v[idx] for k, v in mf.extras.items()})


def mini_mf(mf: ModelFrame, chunk_size: int) -> ModelFrame:
    """Port of mgcv ``mini.mf``: a representative subset for basis setup."""
    cols = _frame_columns(mf)
    mn = 0
    for _, v in cols:
        mn += v.nlevels if isinstance(v, Factor) else 2
    if chunk_size < mn:
        chunk_size = mn
    n = mf.n
    if n <= chunk_size:
        return mf
    rng = RRandom(66)
    ind = rng.sample_index(n, chunk_size)
    rows = ind.copy()
    perm = rng.sample_index(n, n)
    k = 0
    for _, v in cols:
        if isinstance(v, Factor):
            codes = v.codes[perm]
            for lv in range(v.nlevels):
                hit = np.flatnonzero(codes == lv)
                if hit.size:
                    rows[k] = perm[hit[0]]
                    k += 1
        else:
            a = np.asarray(v)
            if a.dtype.kind == "b" or a.dtype.kind not in "fiu":
                continue
            if a.ndim == 2:
                j_min = int(np.flatnonzero(np.any(a == a.min(), axis=1))[0])
                j_max = int(np.flatnonzero(np.any(a == a.max(), axis=1))[0])
            else:
                j_min = int(np.flatnonzero(a == a.min())[0])
                j_max = int(np.flatnonzero(a == a.max())[0])
            rows[k] = j_min
            k += 1
            rows[k] = j_max
            k += 1
    return subframe(mf, rows)


def lpmatrix(G, mf: ModelFrame, env=None) -> np.ndarray:
    """Model matrix for the rows of ``mf`` given the setup ``G`` (predict lpmatrix)."""
    n = mf.n
    p = len(G.term_names)
    X = np.zeros((n, p), order="F")
    if G.nsdf > 0:
        Xp, _ = model_matrix(G.pterms, mf, spec=G.design, n=n)
        X[:, : G.nsdf] = Xp
    for sm in G.smooth:
        X[:, sm.first_para - 1: sm.last_para] = predict_mat(sm, mf, env=env)
    return X


def qr_update(Xn, yn, R=None, f=None, y_norm2=0.0, use_chol=False):
    """Port of mgcv ``qr_update``: update (R, f=Q'y) when rows are appended."""
    p = Xn.shape[1]
    y_norm2 = y_norm2 + float(yn @ yn)
    if use_chol:
        if R is None:
            return Xn.T @ Xn, Xn.T @ yn, y_norm2
        return R + Xn.T @ Xn, f + Xn.T @ yn, y_norm2
    if R is not None:
        Xn = np.vstack([R, Xn])
        yn = np.concatenate([f, yn])
    qr, tau, piv = pqr(np.asfortranarray(Xn), overwrite=True)
    m = min(p, Xn.shape[0])
    fn = qr_qy(qr, tau, yn, transpose=True)[:m]
    Rp = qr_R(qr, rows=m)
    Rn = np.empty_like(Rp)
    Rn[:, piv] = Rp
    return Rn, fn, y_norm2


def chol2qr(XX, Xy):
    """Port of mgcv ``chol2qr``: R and f from X'X and X'y."""
    R, piv, rank = pchol(XX, tol=-1.0)
    p = Xy.shape[0]
    if rank < p:
        R[rank:, :] = 0
    from scipy.linalg import solve_triangular

    f = np.zeros(p)
    f[:rank] = solve_triangular(R[:rank, :rank], Xy[piv[:rank]], lower=False, trans="T")
    ipiv = np.empty_like(piv)
    ipiv[piv] = np.arange(p)
    return R[np.ix_(ipiv, ipiv)], f[ipiv]


def _ar1_rows(N, rho, ar_start=None, first_block=True):
    """AR1 'whitening' of a block: returns function applying rwMatrix."""
    ld = 1 / math.sqrt(1 - rho * rho)
    sd = -rho * ld

    def apply(A):
        B = np.empty_like(A)
        B[0] = A[0]
        B[1:] = ld * A[1:] + sd * A[:-1] if A.ndim == 1 else ld * A[1:] + sd * A[:-1]
        if ar_start is not None:
            ii = np.flatnonzero(ar_start)
            ii = ii[ii > 0]
            B[ii] = A[ii]
        return B if first_block else B[1:]

    return apply


def regular_Sb(S, off, sp, beta):
    a = np.zeros_like(beta)
    for i, Si in enumerate(S):
        ind = slice(off[i] - 1, off[i] - 1 + Si.shape[1])
        a[ind] += sp[i] * (Si @ beta[ind])
    return a


def _blocks(n, chunk_size, rho=0.0):
    nb = n // chunk_size
    if n % chunk_size:
        nb += 1
    start = np.arange(nb) * chunk_size
    end = start + chunk_size
    end[-1] = n
    if rho == 0:
        pass
    else:
        start = start - 1
        start[0] = 0
    return list(zip(start, end, strict=True))


def _cache_blocks(n: int, p: int, cache_mb: float):
    """Dict for model matrix blocks if the whole n x p model matrix fits in ``cache_mb``
    MiB, else None (blocks are then streamed, as in mgcv)."""
    return {} if n * p * 8 <= cache_mb * 2 ** 20 else None


def _cached_linear_predictors(Xcache, coef, offset, n):
    """X beta + offset from cached model matrix blocks, keyed (start, end) (an AR1
    block also holds the last row of the previous block). For blocks of ``chunk_size``
    rows this is the arithmetic of ``predict_gam(..., block_size=chunk_size)`` without
    forming X again."""
    eta = np.empty(n)
    done = 0
    for (s, e), X in sorted(Xcache.items(), key=lambda kv: kv[0]):
        a = max(s, done)
        eta[a:e] = (X if a == s else X[a - s:]) @ coef + offset[a:e]
        done = e
    return eta


def _parallel_nodes(n, p, chunk_size, nthreads):
    """Number of threads for mgcv's parallel accumulation (``cluster`` in mgcv): as
    many as ``nthreads`` while each keeps at least p rows (and the last at least one);
    1 when the data fit in one block."""
    T = int(nthreads)
    if n <= chunk_size:
        return 1
    while T > 1 and (n / T < p or n - -(-n // T) * (T - 1) < 1):
        T -= 1
    return max(T, 1)


def _thread_blocks(n, chunk_size, T, rho=0.0):
    """Row blocks (global (start, end) pairs) of each of T threads, as mgcv splits the
    data between cluster nodes in ``bam.fit``/``bgam.fit``: node i takes
    ceiling(n / T) rows (the last node the rest), cut into blocks of chunk_size rows;
    with rho != 0 a node after the first also takes the last row of its predecessor
    and its blocks overlap by one row (the AR1 transform needs the previous row)."""
    per = -(-n // T)
    counts = [per] * (T - 1) + [n - per * (T - 1)]
    out = []
    n1 = 0
    for i in range(T):
        n0 = n1
        n1 = n0 + counts[i]
        cnt = counts[i]
        if i > 0 and rho != 0:
            n0 -= 1
            cnt += 1
        nb, stub = divmod(cnt, chunk_size)
        if nb > 0:
            starts = [b * chunk_size for b in range(nb)]
            ends = [a + chunk_size for a in starts]
            if stub > 0:
                starts.append(ends[-1])
                ends.append(cnt)
            if rho != 0:
                starts = starts[:1] + [a - 1 for a in starts[1:]]
        else:
            starts, ends = [0], [cnt]
        out.append([(n0 + a, n0 + b) for a, b in zip(starts, ends, strict=True)])
    return out


def _worker_pool(T):
    """Threads for the parallel accumulation, each running Numba kernels and BLAS on one
    thread so T blocks are processed at once without oversubscription. LAPACK and the
    Numba kernels release the GIL."""
    from .._threads import worker_pool

    return worker_pool(T, numba_threads=1)


def _combine_qr(parts, use_chol):
    """Combine per-thread (R, f, y_norm2, ...) as mgcv does for cluster results: stack
    the R factors and f (or add X'X and X'y with ``use_chol``) in thread order, then
    take the QR of the stack. Returns (R, f, y_norm2)."""
    R, f, y_norm2 = parts[0][:3]
    if len(parts) == 1:
        return R, f, y_norm2
    for part in parts[1:]:
        y_norm2 = y_norm2 + part[2]
    if use_chol:
        for part in parts[1:]:
            R = R + part[0]
            f = f + part[1]
        return R, f, y_norm2
    R, f, _ = qr_update(np.vstack([part[0] for part in parts]),
                        np.concatenate([part[1] for part in parts]))
    return R, f, y_norm2


# ------------------------------------------------------------------- fitting


def _fit_compressed(G, R, f, rss_extra, n, method, scale, gamma, control, in_out=None):
    """Fit the working model given R and f (common to bam.fit and bgam.fit)."""
    if method == "GCV.Cp":
        from ..fitting.magic import magic, magic_post_proc

        fit = magic(f, R, G.sp, G.S, G.off, L=G.L, lsp0=G.lsp0, rank=G.rank, H=G.H,
                    C=np.zeros((0, R.shape[1])), gamma=gamma, scale=scale, gcv=scale <= 0,
                    extra_rss=rss_extra, n_score=n)
        post = magic_post_proc(R, fit, np.ones(f.shape[0]))
        return dict(coefficients=fit["b"], edf=post["edf"], edf1=post["edf1"], full_sp=fit["sp_full"],
                    gcv_ubre=fit["score"], hat=post["hat"], mgcv_conv=fit["gcv_info"],
                    optimizer="magic", rank=fit["gcv_info"]["rank"], Ve=post["Ve"], Vp=post["Vb"],
                    sig2=fit["scale"], scale=fit["scale"], sp=fit["sp"], edf2=None, Vc=None)
    if method == "fREML":
        return _fit_freml(G, R, f, rss_extra, n, scale, gamma, control, in_out)
    from ..families.glm import gaussian
    from ..fitting.estimate import estimate_gam

    G1 = type(G)(G)
    G1.y = f
    G1.w = np.ones(f.shape[0])
    G1.X = R
    G1.n = f.shape[0]
    G1.offset = np.zeros(f.shape[0])
    G1.dev_extra = rss_extra
    G1.pearson_extra = rss_extra
    G1.n_true = n
    G1.family = gaussian()
    G1.am = True
    G1.conv_tol = control.mgcv_tol
    G1.max_half = control.mgcv_half
    obj = estimate_gam(G1, method, ("outer", "newton"), gam_control(nthreads=control.nthreads),
                       None, scale, gamma)
    return dict(coefficients=obj["coefficients"], edf=obj["edf"], edf1=obj.get("edf1"),
                edf2=obj.get("edf2"), gcv_ubre=obj["gcv_ubre"], hat=obj.get("hat"),
                Ve=obj["Ve"], Vp=obj["Vp"], Vc=obj.get("Vc"), sig2=obj["sig2"], scale=obj["scale"],
                sp=obj["sp"], full_sp=None, rank=obj["rank"], outer_info=obj.get("outer_info"),
                optimizer=("outer", "newton"), reml_scale=obj.get("reml_scale"),
                ml_pen=obj.get("ml_pen"))


def _fit_freml(G, R, f, rss_extra, n, scale, gamma, control, in_out, log_phi=None, phi_fixed=None,
               cov=True, Sl=None):
    from ..fitting import fast_reml as fr
    from ..fitting.magic import initial_sp

    if Sl is None:
        Sl = fr.sl_setup(G)
    um = fr.sl_Xprep(Sl, R)
    lam0 = initial_sp(R, G.S, G.off) if in_out is None else np.asarray(in_out["sp"], dtype=float)
    lsp0 = np.log(lam0)
    if phi_fixed is None:
        phi_fixed = scale > 0
    if log_phi is None:
        if scale <= 0:
            log_phi = math.log(np.var(np.asarray(G.y, dtype=float), ddof=1) * 0.05) if in_out is None \
                else math.log(in_out["scale"])
        else:
            log_phi = math.log(scale)
    fit = fr.fast_REML_fit(um["Sl"], um["X"], f, rho=lsp0, L=G.L, rho_0=G.lsp0, log_phi=log_phi,
                           phi_fixed=phi_fixed, rss_extra=rss_extra, nobs=n, Mp=um["Mp"],
                           gamma=gamma)
    res = fr.sl_postproc(Sl, fit, um["undrop"], R, cov=cov, scale=scale, L=G.L)
    out = dict(coefficients=res["beta"], edf=res.get("edf"), edf1=res.get("edf1"),
               edf2=res.get("edf2"), db_drho=fit.get("d1b"), gcv_ubre=fit["reml"],
               hat=res.get("hat"), mgcv_conv=dict(iter=fit.get("iter"), message=fit.get("conv")),
               rank=um["X"].shape[1], Ve=res.get("Ve"), Vp=res.get("Vp"), Vc=res.get("Vc"),
               V_sp=res.get("V_sp"), outer_info=fit.get("outer_info"), optimizer=("perf", "newton"),
               Sl=Sl, ml_pen=fit.get("reml_pen"), fit=fit, um=um)
    rho = np.asarray(fit["rho"], dtype=float)
    rho_full = np.asarray(fit["rho_full"], dtype=float)
    if not phi_fixed:
        out["sig2"] = out["scale"] = math.exp(rho[-1])
        out["sp"] = np.exp(rho[:-1])
        out["full_sp"] = np.exp(rho_full[:-1])
    else:
        out["sig2"] = out["scale"] = math.exp(log_phi)
        out["sp"] = np.exp(rho)
        out["full_sp"] = np.exp(rho_full)
    return out


def _qr_blocks(G, mf, env, blocks, first, rho, ar_start, y_all, w_all, off_all, use_chol,
               Xcache):
    """mgcv ``ar.qr_up``: the weighted (and AR1 transformed) QR, or X'X with
    ``use_chol``, accumulated over ``blocks``. ``first``: the blocks start at the first
    row of the data. Returns (R, f, y_norm2, yX_last)."""
    n = mf.n
    R = f = None
    y_norm2 = 0.0
    yX_last = None
    for bi, (s, e) in enumerate(blocks):
        ind = np.arange(s, e)
        sub = subframe(mf, ind)
        w = np.sqrt(w_all[ind])
        X = lpmatrix(G, sub, env)
        if Xcache is not None:
            Xcache[(int(s), int(e))] = X
        X = w[:, None] * X
        y = w * (y_all[ind] - off_all[ind])
        if rho != 0:
            if e == n:
                yX_last = np.concatenate([[y[-1]], X[-1]])
            tr = _ar1_rows(len(ind), rho, None if ar_start is None else ar_start[ind],
                           first and bi == 0)
            X = tr(X)
            y = tr(y)
        R, f, y_norm2 = qr_update(X, y, R, f, y_norm2, use_chol=use_chol)
        del X
    return R, f, y_norm2, yX_last


def bam_fit(G, mf, chunk_size, scale, gamma, method, rho=0.0, use_chol=False, in_out=None,
            control=None, env=None, cache_mb=512.0, nthreads=1):
    """Port of mgcv ``bam.fit`` (Gaussian identity, chunked QR).

    With ``nthreads > 1`` the rows are split between threads, each accumulating the QR
    of its own blocks, and the R factors are then combined, as mgcv does with a
    ``cluster`` of nthreads nodes (results then differ from ``nthreads=1`` in the last
    digits). Unlike mgcv, the model matrix blocks are kept (``obj["Xcache"]``) when the
    whole model matrix fits in ``cache_mb`` MiB, so that the linear predictor need not
    form them again (``cache_mb=0`` streams them as mgcv does)."""
    n = mf.n
    ar_start = mf.extras.get("(AR.start)")
    y_all = np.asarray(G.y, dtype=float)
    w_all = G.w
    off_all = G.offset
    Xcache = _cache_blocks(n, len(G.term_names), cache_mb)
    T = _parallel_nodes(n, len(G.term_names), chunk_size, nthreads)
    args = (rho, ar_start, y_all, w_all, off_all, use_chol, Xcache)
    if T == 1:
        blocks = _blocks(n, chunk_size, rho) if n > chunk_size else [(0, n)]
        R, f, y_norm2, yX_last = _qr_blocks(G, mf, env, blocks, True, *args)
    else:
        from .._threads import blas_threads

        tb = _thread_blocks(n, chunk_size, T, rho)
        with blas_threads(1), _worker_pool(T) as pool:
            parts = list(pool.map(lambda i: _qr_blocks(G, mf, env, tb[i], i == 0, *args),
                                  range(T)))
        R, f, y_norm2 = _combine_qr(parts, use_chol)
        yX_last = parts[-1][3]
    if use_chol:
        R, f = chol2qr(R, f)
    rss_extra = y_norm2 - float(f @ f)
    obj = _fit_compressed(G, R, f, rss_extra, n, method, scale, gamma, control, in_out)
    if rho != 0 and method != "GCV.Cp":
        ld = 1 / math.sqrt(1 - rho * rho)
        df = 1 if ar_start is None else int(np.sum(ar_start))
        obj["gcv_ubre"] = obj["gcv_ubre"] - (n - df) * math.log(ld)
    if method == "fREML":
        obj["ml_pen"] = None  # mgcv's bam.fit does not attach ml.pen for fREML
    obj["R"] = R
    obj["qrx"] = dict(R=R, f=f, y_norm2=y_norm2)
    obj["yX_last"] = yX_last
    obj["iter"] = 1
    obj["y"] = y_all
    obj["prior_weights"] = w_all
    obj["Xcache"] = Xcache
    return obj


def _irls_blocks(G, mf, env, blocks, family, y, weights, offset, eta, wt, coef, use_chol,
                 Xcache, theta=None):
    """mgcv ``qr_up``: one IRLS step's working weights and the QR (or X'WX with
    ``use_chol``) of the weighted model matrix, accumulated over ``blocks``. Writes the
    blocks' rows of ``eta`` and ``wt``. Returns (R, f, y_norm2, dev). ``theta``: the
    extended family's theta (Fisher weights from the deviance derivatives)."""
    efam = theta is not None
    if efam:
        from ..fitting.pirls4 import dDeta
    dev = 0.0
    R = f = None
    y_norm2 = 0.0
    for s, e in blocks:
        ind = np.arange(s, e)
        key = (int(s), int(e))
        if Xcache is not None and key in Xcache:
            X = Xcache[key]
        else:
            X = lpmatrix(G, subframe(mf, ind), env)
            if Xcache is not None:
                Xcache[key] = X
        if coef is None:
            eta1 = eta[ind]
        else:
            eta1 = X @ coef + offset[ind]
            eta[ind] = eta1
        mu1 = family.linkinv(eta1)
        yb = y[ind]
        wb = weights[ind]
        if efam:  # mgcv: no handling of infinities or of the wz case yet
            with np.errstate(divide="ignore", invalid="ignore"):
                dd = dDeta(yb, mu1, wb, theta, family, 0)
                w = np.array(np.broadcast_to(dd["EDeta2"] * 0.5, yb.shape), dtype=np.float64)
                z = (eta1 - offset[ind]) - dd["Deta_EDeta2"]
            good = np.isfinite(z) & np.isfinite(w)
            dev += float(np.sum(family.dev_resids(yb, mu1, wb, theta)))
        else:
            mev = family.mu_eta(eta1)
            good = (wb > 0) & (mev != 0)
            z = (eta1 - offset[ind]) + (yb - mu1) / mev
            w = (wb * mev ** 2) / family.variance(mu1)
            dev += float(np.sum(family.dev_resids(yb, mu1, wb)))
        w[~good] = 0
        wt[ind] = w
        sw = np.sqrt(w[good])
        R, f, y_norm2 = qr_update(sw[:, None] * X[good], sw * z[good], R, f, y_norm2,
                                  use_chol=use_chol)
        del X
    return R, f, y_norm2, dev


def bgam_fit(G, mf, chunk_size, scale, gamma, method, coef=None, control=None, use_chol=False,
             in_out=None, env=None, cache_mb=512.0, nthreads=1):
    """Port of mgcv ``bgam.fit``: performance iteration with chunked accumulation.

    With ``nthreads > 1`` each iteration splits the rows between threads, each
    accumulating the QR of its own blocks, and combines the R factors, as mgcv does
    with a ``cluster`` of nthreads nodes (results then differ from ``nthreads=1`` in the
    last digits). Unlike mgcv, model matrix blocks are cached across iterations when
    the whole model matrix fits in ``cache_mb`` MiB (``cache_mb=0`` streams as mgcv does).
    """
    pool = None
    T = _parallel_nodes(mf.n, len(G.term_names), chunk_size, nthreads)
    if T > 1:
        pool = _worker_pool(T)
    try:
        return _bgam_fit(G, mf, chunk_size, scale, gamma, method, coef, control, use_chol, in_out,
                         env, cache_mb, T, pool)
    finally:
        if pool is not None:
            pool.shutdown()


def _efam_preinitialize(family, y, scale):
    """The start of mgcv's ``bgam.fit``/``bgam.fitd`` for an extended family: its
    ``preinitialize`` (which may set theta and modify y) and the scale to use: 1 unless
    the family has a scale parameter (tw), which is then estimated if ``scale < 0``.
    Returns (y, scale)."""
    pini = family.preinitialize(y) if family.preinitialize is not None else None
    if pini:
        if pini.get("Theta") is not None:
            family.put_theta(pini["Theta"])
        if pini.get("y") is not None:
            y = pini["y"]
    if family.ext_scale is None:
        scale = 1.0
    elif family.ext_scale >= 0:
        scale = family.ext_scale
    return y, scale


def _efam_theta_step(family, theta, y, mu, weights, scale, it, scale_now):
    """mgcv's theta (and log scale) update between bam() iterations (``estimate.theta``),
    stored in the family. ``scale_now``: the current scale estimate, used when the scale
    is not estimated with theta. Returns (theta, log_phi), log_phi None unless the scale
    was estimated with theta.

    Deliberate deviation: for a family with a scale parameter whose theta is fixed
    (``tw(theta=p)``, family.n_theta = 0) mgcv 1.9-5 takes the scale from
    ``theta[n.theta+1]``, theta's first element, so phi = (p - a)/(b - p) rather than the
    estimated scale (appended last by ``estimate.theta``). We take the last element; with
    theta estimated (n.theta = length(theta)) the two agree."""
    from ..families.extended import estimate_theta

    new_log_phi = None
    if family.n_theta > 0 or (scale < 0 and it < 100):
        scale1 = scale if (scale < 0 and it < 100) else scale_now
        theta = estimate_theta(theta, family, y, mu, scale=scale1, wt=weights, tol=1e-7)
    if family.ext_scale is not None and scale < 0 and it < 100:
        k = theta.shape[0] - 1
        new_log_phi = float(theta[k])
        theta = theta[:k]
    family.put_theta(theta)
    return theta, new_log_phi


def _efam_postproc(obj, family, y, weights, fitted, eta, offset, intercept, theta):
    """The end of mgcv's ``bgam.fit``/``bgam.fitd`` for an extended family: the family's
    label and (null) deviance from its ``postproc``."""
    posr = family.postproc(y, weights, fitted, eta, offset, intercept) or {}
    if posr.get("family") is not None:
        family.family = posr["family"]
    if posr.get("deviance") is not None:
        obj["deviance"] = posr["deviance"]
    if posr.get("null_deviance") is not None:
        obj["null_deviance"] = posr["null_deviance"]
    if obj.get("null_deviance") is None:
        wm = float(np.sum(weights * y) / np.sum(weights))
        obj["null_deviance"] = float(np.sum(family.dev_resids(y, np.full(y.shape[0], wm), weights,
                                                              theta)))


def _bgam_fit(G, mf, chunk_size, scale, gamma, method, coef, control, use_chol, in_out, env,
              cache_mb, T, pool):
    family = G.family
    efam = family.is_extended
    y = G.y
    log_phi = None
    if efam:  # theta is estimated between iterations (estimate.theta)
        y, scale = _efam_preinitialize(family, y, scale)
        if scale < 0:
            log_phi = math.log(np.var(np.asarray(y, dtype=float), ddof=1) * 0.1)  # initial guess
    ini = family.initialize(y, G.w)
    y = ini.y
    weights = ini.weights
    nobs = mf.n
    offset = G.offset
    eta = family.linkfun(ini.mustart)
    mu = family.linkinv(eta)
    if not (family.validmu(mu) and family.valideta(eta)):
        raise ValueError("cannot find valid starting values: please specify some")
    dev = float(np.sum(family.dev_resids(y, mu, weights))) * 2
    conv = False
    if T == 1:
        blocks = _blocks(nobs, chunk_size) if nobs > chunk_size else [(0, nobs)]
    else:
        from .._threads import blas_threads

        tblocks = _thread_blocks(nobs, chunk_size, T)
    Xcache = _cache_blocks(nobs, len(G.term_names), cache_mb)
    Sl = None
    if method == "fREML":
        from ..fitting import fast_reml as fr

        Sl = fr.sl_setup(G)
    theta = theta0 = family.get_theta() if efam else None
    phi_fixed = scale > 0
    if phi_fixed:
        log_phi = math.log(scale)
    obj = None
    coef0 = pcoef0 = eta0 = None
    dev0 = None
    start = None
    wt = np.zeros(nobs)
    iter_ = 0

    def dev_at(eta_, th):
        return float(np.sum(family.dev_resids(y, family.linkinv(eta_), weights, th)))

    for iter_ in range(1, control.maxit + 1):
        devold = dev
        kk = 0
        while True:
            args = (family, y, weights, offset, eta, wt, coef, use_chol, Xcache, theta)
            if T == 1:
                R, f, y_norm2, dev = _irls_blocks(G, mf, env, blocks, *args)
            else:
                with blas_threads(1):
                    parts = list(pool.map(lambda bl, a=args: _irls_blocks(G, mf, env, bl, *a),
                                          tblocks))
                R, f, y_norm2 = _combine_qr(parts, use_chol)
                dev = parts[0][3]
                for part in parts[1:]:
                    dev = dev + part[3]
            if use_chol:
                R, f = chol2qr(R, f)
            rss_extra = y_norm2 - float(f @ f)
            if not np.isfinite(dev):
                raise FloatingPointError("Non-finite deviance")
            if iter_ > 2 and abs(dev - devold) / (0.1 + abs(dev)) < control.epsilon:
                conv = True
                coef = start
                break
            if kk > 0:
                break
            if iter_ > 2:
                if efam:  # the deviance depends on theta, which has changed since the step
                    dev0 = dev_at(eta0, theta0)
                    dev1 = dev_at(eta, theta0)
                else:
                    dev1 = dev
                if method == "fREML":
                    # Deliberate deviation: mgcv 1.9-5 uses fit$beta, which is in fast
                    # REML's stabilizing reparameterization (fit$rp: a rotation for blocks
                    # with several penalties, e.g. te), with the penalties of um$Sl, which
                    # are not rotated. We map the coefficients back first, as Sl.postproc
                    # does, so the check compares the actual penalized deviances.
                    pcoef = fr.sl_repara(obj["fit"]["rp"], obj["fit"]["beta"], inverse=True)
                    Sb0 = fr.sl_Sb(obj["um"]["Sl"], np.log(obj["full_sp"]), pcoef0)
                    Sb = fr.sl_Sb(obj["um"]["Sl"], np.log(obj["full_sp"]), pcoef)
                else:
                    pcoef = coef
                    fsp = obj["full_sp"] if obj.get("full_sp") is not None else obj["sp"]
                    Sb0 = regular_Sb(G.S, G.off, fsp, pcoef0)
                    Sb = regular_Sb(G.S, G.off, fsp, pcoef)
                while dev0 + float(pcoef0 @ Sb0) < dev1 + float(pcoef @ Sb) and kk < 6:
                    coef = (coef0 + coef) / 2
                    pcoef = (pcoef0 + pcoef) / 2
                    eta = (eta0 + eta) / 2
                    Sb = (Sb0 + Sb) / 2
                    if efam:
                        dev = dev_at(eta, theta)
                        dev1 = dev_at(eta, theta0)
                    else:
                        dev = float(np.sum(family.dev_resids(y, family.linkinv(eta), weights)))
                        dev1 = dev
                    kk += 1
            if kk == 0:
                break
        if conv:
            break
        if iter_ > 1:
            coef0 = coef
            if efam:
                theta0 = theta  # theta used for determining the step
            pcoef0 = (fr.sl_repara(obj["fit"]["rp"], obj["fit"]["beta"], inverse=True)
                      if method == "fREML" else coef)
            eta0 = eta.copy()
            dev0 = dev
        if efam and iter_ > 1:
            theta, lp = _efam_theta_step(family, theta, y, family.linkinv(eta), weights, scale,
                                         iter_, obj["scale"] if obj is not None else None)
            if lp is not None:  # better than the current scale estimate: used from now on
                obj["scale"] = math.exp(lp)
                phi_fixed = True
                log_phi = lp
        if method == "fREML":
            if scale > 0:
                lp = math.log(scale)
            elif iter_ > 1:
                lp = math.log(obj["scale"])
            elif in_out is not None:
                lp = math.log(in_out["scale"])
            elif coef is None or y_norm2 == 0:
                lp = math.log(np.var(np.asarray(y, dtype=float), ddof=1) * 0.05)
            else:
                lp = math.log(y_norm2 / nobs)
            log_phi = lp
            obj = _fit_freml(G, R, f, rss_extra, nobs, scale, gamma, control, in_out, log_phi=lp,
                             phi_fixed=phi_fixed, cov=False, Sl=Sl)
        else:
            sc = scale if (method == "GCV.Cp" or not phi_fixed) else math.exp(log_phi)
            obj = _fit_compressed(G, R, f, rss_extra, nobs, method, sc, gamma, control, in_out)
        coef = np.asarray(obj["coefficients"])
        start = coef
        if np.any(~np.isfinite(coef)):
            conv = False
            warnings.warn(f"non-finite coefficients at iteration {iter_}")
            break
    if method == "fREML":
        from ..fitting import fast_reml as fr

        res = fr.sl_postproc(Sl, obj["fit"], obj["um"]["undrop"], R, cov=True, scale=scale, L=G.L)
        for k in ("edf", "edf1", "edf2", "hat", "Vp", "Ve", "Vc", "V_sp"):
            obj[k] = res.get(k)
    if efam:
        _efam_postproc(obj, family, y, weights, family.linkinv(eta), eta, offset, G.intercept,
                       theta)
    if not conv:
        warnings.warn("algorithm did not converge")
    obj["R"] = R
    obj["iter"] = iter_
    obj["wt"] = wt
    obj["y"] = y
    obj["prior_weights"] = weights
    obj["Xcache"] = Xcache
    return obj


# ----------------------------------------------------------------- the API


class BAM:  # marker mixin; the model object is a GAM instance with bam specifics
    pass


def bam(formula, family="gaussian", data=None, weights=None, subset=None, na_action="omit",
        offset=None, method="fREML", control=None, select=False, scale=0.0, gamma=1.0, knots=None,
        sp=None, min_sp=None, paraPen=None, chunk_size=10000, rho=0.0, AR_start=None, discrete=None,
        nthreads=1, use_chol=False, samfrac=1.0, coef=None, drop_unused_levels=True, G=None, fit=True,
        drop_intercept=None, in_out=None, env=None, cache_mb=512.0):
    """Generalized additive models for very large datasets (port of mgcv ``bam``).

    ``nthreads`` (mgcv default 1) is the number of threads the parallel Numba kernels
    use and the number of BLAS threads in the fitting stage; model setup always uses
    one BLAS thread, so bases do not depend on the machine's core count (see
    ``_threads``). ``predict()`` on the result uses all cores unless given ``nthreads``.
    """
    from .._threads import blas_threads, numba_threads
    from ..api import _caller_env

    if env is None:
        env = _caller_env()
    with blas_threads(1), numba_threads(nthreads):
        return _bam(formula, family, data, weights, subset, na_action, offset, method, control,
                    select, scale, gamma, knots, sp, min_sp, paraPen, chunk_size, rho, AR_start,
                    discrete, nthreads, use_chol, samfrac, coef, drop_unused_levels, G, fit,
                    drop_intercept, in_out, env, cache_mb)


def _bam(formula, family="gaussian", data=None, weights=None, subset=None, na_action="omit",
         offset=None, method="fREML", control=None, select=False, scale=0.0, gamma=1.0, knots=None,
         sp=None, min_sp=None, paraPen=None, chunk_size=10000, rho=0.0, AR_start=None, discrete=None,
         nthreads=1, use_chol=False, samfrac=1.0, coef=None, drop_unused_levels=True, G=None, fit=True,
         drop_intercept=None, in_out=None, env=None, cache_mb=512.0):
    from .._options import get_option
    from .._threads import thread_count
    from ..api import _caller_env
    from ..fitting.setup import gam_setup
    from ..inference.model import GAM

    if env is None:
        env = _caller_env()
    if control is None:
        control = gam_control(nthreads=nthreads)
    elif isinstance(control, dict):
        control = gam_control(**control)
    elif not isinstance(control, GamControl):
        raise TypeError("control must be a dict or GamControl")
    if discrete is None:
        discrete = get_option("bam_discrete", False)
    family = get_family(family)
    if family.is_extended:  # fitting updates theta (and the label) in the family: fit a copy
        family = copy.deepcopy(family)
    am = family.family == "gaussian" and family.link == "identity"
    if scale == 0:
        # Deliberate deviation: mgcv 1.9-5 uses -1 (estimated) for every family other than
        # poisson and binomial, so its bam() fits of extended families whose scale is known
        # (all but tw) report scale.estimated: t and F tests, logLik 1 higher with one more
        # df. Their fits use scale 1 either way; gam() treats the scale as known, as we do.
        known = family.family in ("poisson", "binomial") or (
            family.is_extended and family.ext_scale is None)
        scale = 1.0 if known else -1.0
    if method not in ("fREML", "GACV.Cp", "GCV.Cp", "REML", "ML", "P-REML", "P-ML", "NCV"):
        raise ValueError("un-supported smoothness selection method")
    discretize = bool(discrete) if isinstance(discrete, (bool, np.bool_)) else discrete is not None
    if discretize:
        if method not in ("fREML", "NCV"):
            discretize = False
            warnings.warn("discretization only available with fREML or NCV")
    if method == "NCV":
        raise NotImplementedError("NCV is not supported yet")
    if method in ("fREML", "NCV") and min_sp is not None:
        min_sp = None
        warnings.warn("min.sp not supported with fast REML and NCV computation, and ignored.")
    gp = interpret_gam(formula, env=env)
    if discretize and len(gp.smooth_specs) == 0:
        warnings.warn("no smooths, ignoring `discrete=TRUE'")
        discretize = False
    if discretize:
        from .discrete_fit import bam_discrete

        return bam_discrete(gp, formula, family, data, weights, subset, na_action, offset, method,
                            control, select, scale, gamma, knots, sp, rho, AR_start, discrete, nthreads,
                            coef, drop_unused_levels, drop_intercept, in_out, env)
    mf = model_frame(gp.model_frame_variables, data, env=env, weights=weights, offset=offset,
                     subset=subset, na_action=na_action, drop_unused_levels=drop_unused_levels,
                     extras={"(AR.start)": AR_start} if AR_start is not None else None)
    if mf.n < 2:
        raise ValueError("Not enough (non-NA) data to do anything meaningful")
    if rho != 0 and AR_start is not None:
        ar = mf.extras["(AR.start)"]
        if np.asarray(ar).dtype.kind != "b":
            raise ValueError("AR.start must be logical")
    mf0 = mini_mf(mf, chunk_size)
    while True:
        G = gam_setup(gp, mf0, knots=knots, sp=sp, min_sp=min_sp, absorb_cons=True, sparse_cons=-1,
                      select=select, idLinksBases=True, scale_penalty=control.scalePenalty,
                      paraPen=paraPen, drop_intercept=bool(drop_intercept), apply_by=True,
                      mod_con=2, env=env)
        if G.X.shape[1] >= chunk_size:
            chunk_size = 4 * G.X.shape[1]
            warnings.warn(f"chunk.size < number of coefficients. Reset to {chunk_size}")
            if chunk_size >= mf.n:
                mf0 = mf
                continue
        break
    if ((G.L is not None and G.L.shape[1] < 1) or len(G.sp) == 0) and method == "fREML":
        method = "REML"
    G.family = family
    G.am = am
    n = mf.n
    G.w = np.ones(n) if mf.weights is None else mf.weights
    G.y = mf[gp.response_label]
    if isinstance(G.y, np.ndarray) and G.y.ndim == 2 and G.y.shape[1] == 1:
        G.y = G.y[:, 0]
    off = None
    for j in gp.pterms.offset:
        v = np.asarray(mf[gp.pterms.var_labels[j]], dtype=float)
        off = v.copy() if off is None else off + v
    if mf.offset is not None:
        off = mf.offset.copy() if off is None else off + mf.offset
    G.offset = np.zeros(n) if off is None else off
    G.min_edf = G.nsdf + sum(s.null_space_dim for s in G.smooth)
    G.conv_tol = control.mgcv_tol
    G.max_half = control.mgcv_half
    if not fit:
        G.mf = mf
        return G
    from .._threads import fit_threads

    with fit_threads(nthreads):
        if am:
            obj = bam_fit(G, mf, chunk_size, scale, gamma, method, rho=rho, use_chol=use_chol,
                          in_out=in_out, control=control, env=env, cache_mb=cache_mb,
                          nthreads=thread_count(nthreads))
        else:
            if rho != 0:
                warnings.warn("AR1 parameter rho unused with generalized model")
            if 0 < samfrac < 1:
                raise NotImplementedError("samfrac < 1 is not supported yet")
            obj = bgam_fit(G, mf, chunk_size, scale, gamma, method, coef=coef, control=control,
                           use_chol=use_chol, in_out=in_out, env=env, cache_mb=cache_mb,
                           nthreads=thread_count(nthreads))
    scale_est = scale < 0
    sig2 = obj["sig2"]
    coefs = np.asarray(obj["coefficients"])
    meth = ("GCV" if scale <= 0 else "UBRE") if method == "GCV.Cp" else method
    model = GAM(coefficients=coefs, coef_names=list(G.term_names), Vp=obj["Vp"], Ve=obj["Ve"],
                Vc=obj.get("Vc"), edf=np.asarray(obj["edf"]), edf1=obj.get("edf1"),
                edf2=obj.get("edf2"), sp=np.asarray(obj["sp"]), sp_names=list(G.sp_names),
                full_sp=obj.get("full_sp"), full_sp_names=list(G.lsp_names), scale=sig2, sig2=sig2,
                scale_estimated=scale_est, gcv_ubre=obj["gcv_ubre"], method=meth,
                optimizer=obj.get("optimizer"), outer_info=obj.get("outer_info"),
                mgcv_conv=obj.get("mgcv_conv"), iter=obj.get("iter"), converged=True,
                prior_weights=obj["prior_weights"], y=as_response(obj["y"]),
                family=family, formula=str(formula), smooth=G.smooth, nsdf=G.nsdf, pterms=G.pterms,
                assign=G.assign, design=G.design, xlevels=G.xlevels, contrasts=G.contrasts, cmX=G.cmX,
                offset=G.offset, model=mf, na_action=mf.na_action, R=obj["R"], hat=obj.get("hat"),
                boundary=False, control=control, min_edf=G.min_edf, n=n, frame_state=mf.state, env=env,
                V_sp=obj.get("V_sp"), L=G.L, lsp0=G.lsp0, S=G.S, off=G.off, split=gp, AR1_rho=rho,
                rank=obj.get("rank"), F=None, reml_scale=None, df_null=n, db_drho=obj.get("db_drho"),
                dw_drho=None, working_residuals=None, nthreads=thread_count(nthreads))
    from ..inference.predict import formula_offset, predict_gam

    Xcache = obj.pop("Xcache", None)
    if Xcache:  # mgcv calls predict.bam here, forming the model matrix a second time
        model.linear_predictors = _cached_linear_predictors(
            Xcache, coefs, formula_offset(G.pterms, mf, n), n)
    else:
        model.linear_predictors = predict_gam(model, None, block_size=chunk_size,
                                              nthreads=model.nthreads)
    del Xcache
    dr = model.R.shape
    if dr[0] < dr[1]:
        model.R = np.vstack([model.R, np.zeros((dr[1] - dr[0], dr[1]))])
    model.fitted_values = family.linkinv(model.linear_predictors)
    return bam_finish(model, obj, family, rho, mf.extras.get("(AR.start)"), gamma, n)


def bam_finish(model, obj, family, rho, ar_start, gamma, n):
    """The end of mgcv's ``bam()``, given the fitted values: residuals, deviance, AIC
    (and the REML score from it, when the fit attached its penalty part ``ml_pen``) and
    null deviance.

    Deliberate deviation: mgcv 1.9-5's bam() stores the deviance residuals as
    ``object$residuals``, so its ``residuals(b, "working")`` and partial residual plots
    use deviance residuals. We store working residuals there, as gam() does: (y - mu)
    g'(mu), and -Deta/Deta2 (mgcv's ``dDeta``) for extended families, as gam.fit4 does.
    The deviance and the AR1 standardized residuals use the deviance residuals, as in
    mgcv."""
    efam = family.is_extended
    yy = model.y
    fv = model.fitted_values
    pw = model.prior_weights
    model.weights = obj.get("wt") if obj.get("wt") is not None else pw
    if efam and hasattr(family, "residuals"):  # mgcv: residuals(object): the family's own
        rd = np.asarray(family.residuals(model, "deviance"), dtype=np.float64)
    else:
        rd = np.sqrt(family.dev_resids(yy, fv, pw)) * np.sign(yy - fv)
    model.residuals_dev = rd
    if efam:
        from ..fitting.pirls4 import dDeta

        model.working_residuals = -dDeta(yy, fv, pw, family.get_theta(), family, 0)["Deta_Deta2"]
    else:
        model.working_residuals = (yy - fv) / family.mu_eta(model.linear_predictors)
    if rho != 0:
        model.std_rsd = _ar_resid(rd, rho, ar_start)
    if efam and obj.get("deviance") is not None:  # from the family's postproc
        model.deviance = float(obj["deviance"])
    else:
        model.deviance = float(np.sum(rd ** 2))
    dev = model.sig2 * float(np.sum(pw)) if family.family != "gaussian" else model.deviance
    if rho != 0 and family.family == "gaussian":
        dev = float(np.sum(model.std_rsd ** 2))
    if efam:
        model.aic = family.aic(yy, fv, family.get_theta(), pw, dev)
    else:
        model.aic = family.aic(yy, np.ones(n), fv, pw, dev)
    if rho != 0:
        nstart = 0 if ar_start is None else int(np.sum(ar_start))
        model.aic -= 2 * (n - nstart) * math.log(1 / math.sqrt(1 - rho * rho))
    ml_pen = obj.get("ml_pen")
    if ml_pen is not None:
        model.gcv_ubre = model.aic / (2 * gamma) + ml_pen
    model.aic = model.aic + 2 * float(np.sum(model.edf))
    if model.edf2 is not None and np.sum(model.edf2) > np.sum(model.edf1):
        model.edf2 = model.edf1
    if obj.get("null_deviance") is not None:  # extended families: set by the fit
        model.null_deviance = float(obj["null_deviance"])
    else:
        wm = float(np.sum(pw * yy) / np.sum(pw))
        model.null_deviance = float(np.sum(family.dev_resids(yy, wm, pw)))
    return model


def _ar_resid(rsd, rho=0.0, AR_start=None):
    """mgcv ``AR.resid``: standardized residuals under AR1."""
    if rho == 0:
        return rsd
    ld = 1 / math.sqrt(1 - rho * rho)
    sd = -rho * ld
    out = rsd.copy()
    out[1:] = ld * rsd[1:] + sd * rsd[:-1]
    if AR_start is not None:
        ii = np.flatnonzero(AR_start)
        ii = ii[ii > 0]
        out[ii] = rsd[ii]
    return out


_ = (qr_R, pchol)
