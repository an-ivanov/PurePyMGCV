"""Multiple smoothing parameter GCV/UBRE optimization: port of mgcv ``magic``.

Ports mgcv ``magic.c`` (``fit_magic``, ``magic_gH``, ``magic``) and the R
level ``magic``, ``magic.post.proc``, ``initial.sp`` and ``single.sp``
(``mgcv.r``), plus R's ``uniroot`` (Brent zeroin, ``zeroin.c``) used by
``single.sp``.

The method is Newton's method backed up by steepest descent on the GCV or
UBRE score in log smoothing parameter space; at each trial the numerical rank
of the penalized least squares problem is determined by an SVD of the R
factor of X augmented with a square root of the total penalty (Wood, 2004,
JASA 99:673-686).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_triangular

from ..linalg.lapack import mroot, mroot_c, pqr, qr_qy, qr_R, r_eigen, svd, symeig
from ..linalg.linpack import LinpackQR

__all__ = ["magic", "magic_post_proc", "initial_sp", "single_sp", "r_uniroot"]

_EPS = np.finfo(float).eps


# ------------------------------------------------------------------ fit_magic


def _fit_magic(Rx, sp, Si, H, gamma, scale, gcv, rank_tol, yy, y0, n_score, norm_const):
    """``fit_magic``: fit for given log smoothing parameters and score it."""
    q = Rx.shape[1]
    St = np.zeros((q, q)) if H is None else np.array(H, dtype=float, copy=True)
    for k in range(len(Si)):
        St += Si[k] * math.exp(sp[k])
    if len(Si) > 0 or H is not None:
        B, _ = mroot_c(St, 0)
    else:
        B = np.zeros((0, q))
    U, d, Vt = svd(np.vstack([Rx, B]))
    rank = q
    xx = d[0] * rank_tol
    while rank > 0 and d[rank - 1] < xx:
        rank -= 1
    V = np.ascontiguousarray(Vt[:rank, :].T)
    U1 = np.ascontiguousarray(U[:q, :rank])
    y1 = U1.T @ y0[:q]
    yAy = float(y1 @ y1)
    bb = U1 @ y1
    yAAy = float(bb @ bb)
    norm = yy - 2 * yAy + yAAy
    if norm < 0.0:
        norm = 0.0
    trA = float(np.sum(U1 * U1))
    a = y1 / d[:rank]
    b = V @ a
    n = n_score
    xx = n - gamma * trA
    delta = xx
    if gcv:
        score = n * (norm + norm_const) / (xx * xx)
        scale = (norm + norm_const) / (n - trA)
    else:
        score = (norm + norm_const) / n - 2 * scale / n * xx + scale
    return dict(b=b, score=score, scale=scale, norm=norm, delta=delta, rank=rank, U1=U1, V=V,
                d=d[:rank].copy(), y1=y1)


# ------------------------------------------------------------------- magic_gH


def _magic_gH(fm, Sroots, sp, gcv, gamma, scale, n, norm_const):
    """``magic_gH``: gradient and Hessian of the score w.r.t. log(sp)."""
    U1, V, d, y1 = fm["U1"], fm["V"], fm["d"], fm["y1"]
    norm, delta = fm["norm"], fm["delta"]
    m = len(Sroots)
    U1U1 = U1.T @ U1
    Ms, Ks, My, Ky, yK = [], [], [], [], []
    for i in range(m):
        VS = (V.T @ Sroots[i]) / d[:, None]  # D^{-1} V' S_i^0.5
        Mt = VS.T @ U1U1
        Ki = VS @ Mt  # D^{-1}V'S_iVD^{-1}U_1'U_1
        Mi = VS @ VS.T  # D^{-1}V'S_iVD^{-1}
        Ms.append(Mi)
        Ks.append(Ki)
        My.append(Mi.T @ y1)
        yK.append(Ki.T @ y1)
        Ky.append(Ki @ y1)
    ddelta = np.zeros(m)
    d2delta = np.zeros((m, m))
    dnorm = np.zeros(m)
    d2norm = np.zeros((m, m))
    esp = np.exp(sp)
    for i in range(m):
        ddelta[i] = gamma * float(np.trace(Ks[i])) * esp[i]
        for j in range(i + 1):
            v = -gamma * 2 * math.exp(sp[i] + sp[j]) * float(np.sum(Ms[j] * Ks[i]))
            d2delta[i, j] = d2delta[j, i] = v
        d2delta[i, i] += ddelta[i]
        dnorm[i] = 2 * esp[i] * float(y1 @ (My[i] - Ky[i]))
        for j in range(i + 1):
            xx = float(np.sum(My[i] * Ky[j] + My[j] * Ky[i] - 2 * My[i] * My[j] + yK[i] * My[j]))
            d2norm[i, j] = d2norm[j, i] = xx * 2 * math.exp(sp[i] + sp[j])
        d2norm[i, i] += dnorm[i]
    if gcv:
        normc = norm + norm_const
        xx = n / (delta * delta)
        xx1 = xx * 2 * normc / delta
        x1 = -2 * xx / delta
        x2 = 3 * xx1 / delta
        grad = xx * dnorm - xx1 * ddelta
        hess = (x1 * (np.outer(dnorm, ddelta) + np.outer(ddelta, dnorm)) + xx * d2norm
                + x2 * np.outer(ddelta, ddelta) - xx1 * d2delta)
        hess = (hess + hess.T) / 2
    else:
        grad = (dnorm - 2 * scale * ddelta) / n
        hess = (d2norm - 2 * scale * d2delta) / n
    return grad, hess


# ---------------------------------------------------------------- magic (C)


def _magic_engine(y, X, sp0, def_sp, Sroots, H, L, lsp0, gamma, scale, gcv, max_half, rank_tol, tol,
                  norm_const, n_score):
    """The C ``magic`` routine. Returns a dict of outputs (unpivoted)."""
    n, q = X.shape
    m = len(Sroots)
    L_exists = L is not None
    mp = L.shape[1] if L_exists else m
    qr, tau, pivot = pqr(X)
    Sroots = [np.ascontiguousarray(S[pivot, :]) for S in Sroots]
    cS = [S.shape[1] for S in Sroots]
    if H is not None:
        H = np.array(H, dtype=float)[np.ix_(pivot, pivot)]
    y0 = qr_qy(qr, tau, y, transpose=True, k=q)
    yy = float(np.sum(y * y))
    Si = [S @ S.T for S in Sroots]
    sp0 = np.array(sp0, dtype=float, copy=True).ravel()[:mp]
    def_sp = np.array(def_sp, dtype=float, copy=True).ravel()
    autoinit = bool(np.any(sp0[:mp] <= 0.0)) if mp > 0 else False
    def_supplied = bool(np.all(def_sp[:mp] > 0.0)) if mp > 0 else True
    if L_exists and not def_supplied:
        raise ValueError("magic requires smoothing parameter starting values if L supplied")
    Rx = qr_R(qr, rows=q)
    if m > 0 and not def_supplied:
        Xms = float(np.sum(np.triu(Rx) ** 2)) / (n * q)
        for i in range(m):
            rSms = float(np.trace(Si[i])) / (q * cS[i])
            def_sp[i] = Xms / rSms
    if autoinit:
        sp0 = np.log(def_sp[:mp])
    else:
        sp0 = np.log(sp0)

    def make_sp(s0):
        if L_exists:
            return L @ s0 + lsp0
        return s0.copy()

    sp = make_sp(sp0)
    fit_call = 0

    def fit(spv, sc):
        nonlocal fit_call
        return _fit_magic(Rx, spv, Si, H, gamma, sc, gcv, rank_tol, yy, y0, n_score, norm_const)

    fm = fit(sp, scale)
    fit_call += 1
    if gcv:
        scale = fm["scale"]
    grad = np.zeros(mp)
    if mp > 0 and not autoinit:
        g1, _ = _magic_gH(fm, Sroots, sp, gcv, gamma, scale, n_score, norm_const)
        xx = 1e-4 * (1 + abs(fm["score"]))
        ok = True
        grad = L.T @ g1 if L_exists else g1
        for i in range(mp):
            if abs(grad[i]) < xx:
                sp0[i] = math.log(def_sp[i])
                ok = False
        sp = make_sp(sp0)
        if not ok:
            fm = fit(sp, scale)
            fit_call += 1
            if gcv:
                scale = fm["scale"]
    min_score = fm["score"]
    sd_step = np.zeros(mp)
    n_step = np.zeros(mp)
    use_sd = False
    if autoinit and not def_supplied:
        b = fm["b"]
        for k in range(m):
            dk = Sroots[k].T @ b
            xx = float(dk @ dk)
            sd_step[k] = math.log(scale * cS[k] / xx) - sp[k]
        use_sd = True
    iter_ = 0
    step_fail = False
    msg = 0.0
    d_score = 1e10
    try_ = 0
    if mp > 0:
        converged = False
        while not converged:
            iter_ += 1
            if iter_ > 400:
                raise RuntimeError("magic, the gcv/ubre optimizer, failed to converge after 400 iterations.")
            ok = iter_ > 1 or (autoinit and not def_supplied)
            try_ = 0
            step = sd_step if use_sd else n_step
            while ok:
                try_ += 1
                if try_ == 4 and not use_sd:
                    use_sd = True
                    step = sd_step
                nsp = sp0 + step
                sp = make_sp(nsp)
                fm = fit(sp, scale)
                fit_call += 1
                if gcv:
                    scale = fm["scale"]
                if fm["score"] < min_score:
                    ok = False
                    d_score = min_score - fm["score"]
                    min_score = fm["score"]
                    sp0 = nsp
                else:
                    step /= 2
                if try_ == max_half - 1 and ok:
                    step[:] = 0.0
                if try_ == max_half:
                    ok = False
            if iter_ > 3:
                converged = True
                if d_score > tol * (1 + min_score):
                    converged = False
                xx = math.sqrt(float(grad @ grad))
                if xx > tol ** (1 / 3.0) * (1 + abs(min_score)):
                    converged = False
                if try_ == max_half:
                    converged = True
                if converged:
                    msg = math.sqrt(xx * xx / mp)
                    if try_ == max_half:
                        step_fail = True
            sp = make_sp(sp0)
            g1, hess = _magic_gH(fm, Sroots, sp, gcv, gamma, scale, n_score, norm_const)
            if L_exists:
                grad = L.T @ g1
                u = L.T @ hess @ L
            else:
                grad = g1
                u = hess
            ev, U = symeig(u)  # ascending
            use_sd = bool(np.any(ev < 0.0))
            if not use_sd:
                sd_step = (U.T @ grad) / ev
                n_step = -(U @ sd_step)
                xx = float(np.max(np.abs(n_step)))
                if xx > 5.0:
                    n_step = n_step * (5.0 / xx)
            xx = float(np.max(np.abs(grad)))
            sd_step = -grad / xx
        # check smoothing parameter optima are not at +/- infinity
        for k in range(mp):
            ok = 5
            xx = 2.0
            sign = 1.0 if grad[k] < 0.0 else -1.0
            while ok:
                sp0[k] += sign * xx
                sp = make_sp(sp0)
                ok -= 1
                fm = fit(sp, scale)
                if gcv:
                    scale = fm["scale"]
                if fm["score"] < min_score:
                    min_score = fm["score"]
                else:
                    ok = 0
                    sp0[k] += -sign * xx
        sp = make_sp(sp0)
        fm = fit(sp, scale)
        if gcv:
            scale = fm["scale"]
    rank = fm["rank"]
    V = fm["V"] / fm["d"][None, :]
    rV = np.zeros((q, rank))
    rV[pivot, :] = V
    b = np.zeros(q)
    b[pivot] = fm["b"]
    Ru = np.zeros((q, q))
    Ru[:, pivot] = np.triu(Rx)
    return dict(b=b, sp=np.exp(sp0), score=fm["score"], scale=scale, rms_grad=msg, rank=rank,
                converged=not step_fail, hess_pos_def=not use_sd, iter=iter_, score_calls=fit_call,
                R=Ru, rV=rV)


# ----------------------------------------------------------------- R wrapper


def magic(y, X, sp, S, off, L=None, lsp0=None, rank=None, H=None, C=None, w=None, gamma=1.0,
          scale=1.0, gcv=True, ridge_parameter=None, control=None, extra_rss=0.0, n_score=None,
          nthreads=1):
    """Port of mgcv's R function ``magic``.

    ``S`` is a list of penalty matrices (non-zero blocks) and ``off`` the
    1-based index of the first coefficient each one penalizes. ``w`` is the
    square root weight vector (or a matrix square root). Returns a dict with
    ``b, scale, score, sp, sp_full, R, rV, gcv_info``.
    """
    ctrl = {"tol": 1e-6, "step_half": 25, "rank_tol": _EPS ** 0.5}
    if control:
        for k, v in dict(control).items():
            ctrl[k.replace(".", "_")] = v
    y = np.asarray(y, dtype=np.float64).ravel().copy()
    X = np.array(X, dtype=np.float64, ndmin=2, copy=True)
    if n_score is None:
        n_score = y.shape[0]
    n_p = len(S)
    n_b = X.shape[1]
    sp = np.atleast_1d(np.asarray(sp, dtype=np.float64)).copy()
    def_sp = initial_sp(X, S, off) if n_p else sp.copy()
    if L is not None:
        L = np.atleast_2d(np.asarray(L, dtype=np.float64))
        if L.shape[0] < L.shape[1]:
            raise ValueError("L must have at least as many rows as columns.")
        if L.shape[0] != n_p or L.shape[1] != len(sp):
            raise ValueError("L has inconsistent dimensions.")
        if lsp0 is None:
            lsp0 = np.zeros(L.shape[0])
        if L.shape[1]:
            def_sp = np.exp(LinpackQR(L).coef(np.log(def_sp) - lsp0))
    Sr = []
    for i in range(n_p):
        if rank is None:
            B = mroot(S[i], method="svd")
        else:
            B = mroot(S[i], rank=int(rank[i]), method="chol")
        Ri = np.zeros((n_b, B.shape[1]))
        Ri[off[i] - 1: off[i] - 1 + B.shape[0], :] = B
        Sr.append(Ri)
    ns_qr = None
    n_con = 0
    if C is not None and np.asarray(C).shape[0] > 0:
        C = np.atleast_2d(np.asarray(C, dtype=np.float64))
        n_con = C.shape[0]
        ns_qr = LinpackQR(C.T)
        X = np.ascontiguousarray(ns_qr.qty(X.T)[n_con:n_b, :].T)
        for i in range(n_p):
            Si = ns_qr.qty(Sr[i])[n_con:n_b, :]
            if Si.shape[1] > Si.shape[0]:
                Si = LinpackQR(Si.T).R().T
            Sr[i] = Si
        if H is not None:
            H = ns_qr.qty(np.asarray(H, dtype=np.float64))[n_con:n_b, :]
            H = ns_qr.qty(H.T)[n_con:n_b, :].T
        full_rank = n_b - n_con
    else:
        full_rank = n_b
    if w is not None:
        w = np.asarray(w, dtype=np.float64)
        if w.ndim == 2:
            if w.shape[0] != w.shape[1] or w.shape[1] != X.shape[0]:
                raise ValueError("dimensions of supplied w wrong.")
            y = w @ y
            X = w @ X
        else:
            if y.shape[0] != w.shape[0]:
                raise ValueError("w different length from y!")
            y = y * w
            X = w[:, None] * X
    rdef = X.shape[1] - X.shape[0]
    if rdef > 0:
        X = np.vstack([X, np.zeros((rdef, X.shape[1]))])
        y = np.concatenate([y, np.zeros(rdef)])
    q = X.shape[1]
    if ridge_parameter is not None and ridge_parameter > 0:
        H = np.diag(np.full(q, float(ridge_parameter))) if H is None else H + np.diag(
            np.full(q, float(ridge_parameter)))
    Lfull = np.eye(n_p) if L is None else L
    if lsp0 is None:
        lsp0 = np.zeros(Lfull.shape[0])
    lsp0 = np.asarray(lsp0, dtype=np.float64)
    out = _magic_engine(y, np.asfortranarray(X), sp, def_sp, Sr, H, L, lsp0, float(gamma),
                        float(scale), bool(gcv), int(ctrl["step_half"]), float(ctrl["rank_tol"]),
                        float(ctrl["tol"]), float(extra_rss), float(n_score))
    sp_out = out["sp"]
    with np.errstate(divide="ignore"):
        sp_full = np.exp(Lfull @ np.log(sp_out)) if Lfull.shape[1] else np.ones(Lfull.shape[0])
    res = dict(b=out["b"], scale=out["scale"], score=out["score"], sp=sp_out, sp_full=sp_full,
               R=out["R"], rV=out["rV"])
    res["gcv_info"] = dict(full_rank=full_rank, rank=out["rank"], fully_converged=out["converged"],
                           hess_pos_def=out["hess_pos_def"], iter=out["iter"],
                           score_calls=out["score_calls"], rms_grad=out["rms_grad"])
    if ns_qr is not None:
        b = np.concatenate([np.zeros(n_con), res["b"]])
        res["b"] = ns_qr.qy(b)
        bb = np.zeros((n_b, res["rV"].shape[1]))
        bb[n_con:n_b, :] = res["rV"]
        res["rV"] = ns_qr.qy(bb)
    return res


# ------------------------------------------------------------ post processing


def magic_post_proc(X, obj, w=None):
    """mgcv ``magic.post.proc``: Vb, Ve, hat, edf, edf1 and F from a magic fit.

    ``w`` here is the weight vector (not square roots), or a matrix.
    """
    X = np.asarray(X, dtype=np.float64)
    V = obj["rV"] @ obj["rV"].T
    if w is not None:
        w = np.asarray(w, dtype=np.float64)
        if w.ndim == 2:
            WX = X = w @ X
        else:
            WX = w[:, None] * X
    else:
        WX = X
    M = WX @ V
    XWX = obj["R"].T @ obj["R"]
    F = V @ XWX
    Ve = F
    edf1 = np.sum(Ve.T * Ve, axis=1)
    Ve = Ve @ V * obj["scale"]
    B = X * M
    hat = np.sum(B, axis=1)
    edf = np.sum(B, axis=0)
    Vb = V * obj["scale"]
    return dict(Ve=Ve, Vb=Vb, hat=hat, edf=edf, edf1=2 * edf - edf1, F=F)


# ------------------------------------------------------------- initial s.p.s


def _r_mean(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return float("nan")
    s = np.sum(x, dtype=np.longdouble) / x.size
    if np.isfinite(s):
        s = s + np.sum(x.astype(np.longdouble) - s) / x.size
    return float(s)


def initial_sp(X, S, off, expensive=False, XX=False):
    """mgcv ``initial.sp``: initial smoothing parameter guesses (1-based ``off``)."""
    n_p = len(S)
    if XX:
        expensive = False
    def_sp = np.zeros(n_p)
    if n_p:
        X = np.asarray(X, dtype=np.float64)
        ldxx = np.diag(X).copy() if XX else np.sum(X * X, axis=0)
        ldss = np.zeros_like(ldxx)
        p = X.shape[1]
        St = np.zeros((p, p)) if expensive else None
        pen = np.zeros(ldxx.shape[0], dtype=bool)
        for i in range(n_p):
            Si = np.asarray(S[i], dtype=np.float64)
            aS = np.abs(Si)
            maS = float(np.max(aS))
            rsS = np.mean(aS, axis=1)
            csS = np.mean(aS, axis=0)
            dS = np.diag(aS)
            thresh = _EPS ** 0.8 * maS
            ind = (rsS > thresh) & (csS > thresh) & (dS > thresh)
            ss = np.diag(Si)[ind]
            start = off[i] - 1
            finish = start + Si.shape[1]
            xx = ldxx[start:finish][ind]
            pen[start:finish] = pen[start:finish] | ind
            sizeXX = _r_mean(xx)
            sizeS = _r_mean(ss)
            if not sizeS > 0:
                raise ValueError(f"S[[{i + 1}]] matrix is not +ve definite.")
            def_sp[i] = sizeXX / sizeS
            ldss[start:finish] = ldss[start:finish] + def_sp[i] * np.diag(Si)
            if expensive:
                St[start:finish, start:finish] += def_sp[i] * Si
        if expensive:
            msp = single_sp(X, St)
            if msp > 0:
                def_sp = def_sp * msp
        else:
            ind = (ldss > 0) & pen & (ldxx > 0)
            ldxx = ldxx[ind]
            ldss = ldss[ind]
            while _r_mean(ldxx / (ldxx + ldss)) > 0.4:
                def_sp = def_sp * 10
                ldss = ldss * 10
            while _r_mean(ldxx / (ldxx + ldss)) < 0.4:
                def_sp = def_sp / 10
                ldss = ldss / 10
    return np.asarray(def_sp, dtype=np.float64)


def r_uniroot(f, lower, upper, tol=_EPS ** 0.25, maxiter=1000):
    """R ``uniroot`` (Brent's zeroin, ``R_zeroin2``); returns the root."""
    a, b = float(lower), float(upper)
    fa, fb = f(a), f(b)
    if fa * fb > 0:
        raise ValueError("f() values at end points not of opposite sign")
    c, fc = a, fa
    if fa == 0.0:
        return a
    if fb == 0.0:
        return b
    maxit = maxiter + 1
    while maxit:
        maxit -= 1
        prev_step = b - a
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb
        tol_act = 2 * _EPS * abs(b) + tol / 2
        new_step = (c - b) / 2
        if abs(new_step) <= tol_act or fb == 0.0:
            return b
        if abs(prev_step) >= tol_act and abs(fa) > abs(fb):
            cb = c - b
            if a == c:
                t1 = fb / fa
                p = cb * t1
                q = 1.0 - t1
            else:
                q = fa / fc
                t1 = fb / fc
                t2 = fb / fa
                p = t2 * (cb * q * (q - t1) - (b - a) * (t1 - 1.0))
                q = (q - 1.0) * (t1 - 1.0) * (t2 - 1.0)
            if p > 0:
                q = -q
            else:
                p = -p
            if p < (0.75 * cb * q - abs(tol_act * q) / 2) and p < abs(prev_step * q / 2):
                new_step = p / q
        if abs(new_step) < tol_act:
            new_step = tol_act if new_step > 0 else -tol_act
        a, fa = b, fb
        b += new_step
        fb = f(b)
        if (fb > 0 and fc > 0) or (fb < 0 and fc < 0):
            c, fc = a, fa
    return b


def single_sp(X, S, target=0.5, tol=_EPS * 100):
    """mgcv ``single.sp``: s.p. giving a target mean e.d.f. per penalized term."""
    R = LinpackQR(X).R()
    try:
        RS = solve_triangular(R, S, lower=False, trans="T")
        RSR = solve_triangular(R, RS.T, lower=False, trans="T")
    except (np.linalg.LinAlgError, ValueError):
        return -1.0
    if not (np.all(np.isfinite(RS)) and np.all(np.isfinite(RSR))):
        return -1.0
    RSR = (RSR + RSR.T) / 2
    d = r_eigen(RSR)[0]
    d = d[d > d.max() * tol]

    def ff(lam):
        return _r_mean(1 / (1 + math.exp(lam) * d)) - target

    lower = 0.0
    while ff(lower) <= 0:
        lower -= 1
    upper = lower
    while ff(upper) > 0:
        upper += 1
    return math.exp(r_uniroot(ff, lower, upper))
