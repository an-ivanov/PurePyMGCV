"""Discrete-covariate ``bam`` fitting and prediction.

Ports of the ``discretize`` branch of mgcv 1.9-5 ``bam`` (set up of the
compressed marginal model matrices ``Xd``, index matrix ``kd`` and term
structure ``ks``/``ts``/``dt``/``qc``/``v``/``drop``), ``bgam.fitd`` (the
Cholesky based fREML performance iteration, Wood et al. 2017) and
``predict.bamd`` (``bam.r``).

Memory: the n x p model matrix is never formed. Per observation only one
int32 index per discretized covariate is stored, and X'WX, X'Wy and X beta
are computed by the Numba kernels of :mod:`purepymgcv.bamfit.kernels`.

Deviation from mgcv: the per-term coefficient index (``lpip``) of terms
following a tensor smooth with side-constraint deletions accounts for the
deleted columns. mgcv 1.9-5 omits that shift, which makes its discrete fits
of e.g. ``s(x) + te(x,z) + s(w)`` inconsistent (fit and prediction disagree);
the results here are identical to mgcv whenever mgcv is self consistent.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import warnings

import numpy as np

from ..families.extended import as_response
from ..formula.evaluate import Factor
from ..formula.frame import ModelFrame, model_frame
from ..linalg.linpack import LinpackQR
from .discretize import discrete_mf, terms2tensor, tero
from .kernels import DiscreteDesign, ar1_weights, rw_matrix

__all__ = ["bam_discrete", "bgam_fitd", "predict_bamd", "build_discrete_design"]

_EPS = np.finfo(float).eps


# ------------------------------------------------------------------ helpers


def _rows(v, r: int):
    if isinstance(v, Factor):
        return v.take(np.arange(r))
    return np.asarray(v)[:r]


def _ncol_mm(v) -> int:
    """Number of columns of ``model.matrix(~ v - 1)`` for one variable."""
    if isinstance(v, Factor):
        return v.nlevels
    a = np.asarray(v)
    if a.dtype.kind == "b":
        return 2
    return a.shape[1] if a.ndim == 2 else 1


def _re_margin_order(terms, frame) -> list[str]:
    """Margin order of a multi-variable ``re`` smooth set up as a tensor
    (mgcv ``smooth.construct.re.smooth.spec``): the margin with most columns
    (the first such) is swapped with the last."""
    terms = list(terms)
    maxd = 0
    maxi = 0
    for i, t in enumerate(terms):
        d = _ncol_mm(frame[t])
        if d > maxd:
            maxi = i
            maxd = d
    ns = len(terms)
    if maxi < ns - 1:
        terms[maxi], terms[ns - 1] = terms[ns - 1], terms[maxi]
    return terms


def _smooth_kind(sm) -> str:
    name = type(sm).__name__
    if name == "TensorSmooth":
        return "tensor"
    if name == "FactorSmooth" and getattr(sm, "fterm", None) is not None and len(sm.term) > 1:
        return "fs"
    if name == "RandomEffect" and len(sm.term) > 1:
        return "re"
    return "single"


def _tensor_margins(sm, dk, env=None):
    """Discrete marginal matrices (first nr rows) of a tensor-like smooth, as
    a list of (covariate, matrix), or None for a non tensor smooth."""
    from ..smooths.random import _re_design
    from ..smooths.smoothcon import predict_mat

    kind = _smooth_kind(sm)
    if kind == "single":
        return None
    out = []
    if kind == "tensor":
        for i, mg in enumerate(sm.margin):
            termk = mg.term[0]
            r = int(dk.nr[termk])
            dat = {t: _rows(dk.mf[t], r) for t in mg.term}
            Xi = predict_mat(mg, dat, n=r, env=env) if sm.mc[i] else mg.predict_matrix(dat)
            if sm.XP[i] is not None:
                Xi = Xi @ sm.XP[i]
            out.append((termk, np.asfortranarray(Xi, dtype=np.float64)))
    elif kind == "fs":
        ft = sm.fterm
        r = int(dk.nr[ft])
        Xf, _ = _re_design([ft], {ft: _rows(dk.mf[ft], r)}, {ft: list(sm.flev)})
        Xf[~np.isfinite(Xf)] = 0.0
        out.append((ft, np.asfortranarray(Xf)))
        bterms = [t for t in sm.term if t != ft]
        if len(bterms) > 1:
            raise ValueError("fs smooth not suitable for discretisation with more than one "
                             "metric predictor")
        rb = int(dk.nr[bterms[0]])
        Xb = sm.base_smooth.predict_matrix({t: _rows(dk.mf[t], rb) for t in bterms}) @ sm.P
        out.append((bterms[0], np.asfortranarray(Xb, dtype=np.float64)))
    else:  # multi-variable random effect
        levels = getattr(sm, "levels", None) or {}
        for t in _re_margin_order(sm.term, dk.mf):
            r = int(dk.nr[t])
            Xt, _ = _re_design([t], {t: _rows(dk.mf[t], r)}, levels)
            Xt[~np.isfinite(Xt)] = 0.0
            out.append((t, np.asfortranarray(Xt)))
    return out


def _tensor_constraint(sm):
    """(qc, v) for a tensor term from its absorbed constraint (``qrc``)."""
    qrc = sm.qrc
    if isinstance(qrc, LinpackQR):
        q0 = float(np.asarray(qrc.qraux).ravel()[0])
        v = np.asarray(qrc.qr, dtype=np.float64)[:, 0] / math.sqrt(q0)
        v[0] = math.sqrt(q0)
        return 1, v
    if isinstance(qrc, tuple) and qrc and qrc[0] == "XZKr":
        mk = [int(x) for x in qrc[1]]
        return -1, np.array([len(mk)] + mk + [int(qrc[2])], dtype=np.float64)
    if qrc is None or (isinstance(qrc, str) and qrc == "no constraints"):
        return 0, np.zeros(0)
    warnings.warn("unknown tensor constraint type")
    return 0, np.zeros(0)


def _single_X(sm, dk, G=None, env=None):
    """Discrete model matrix of a non tensor smooth (by variable not applied)."""
    from ..smooths.smoothcon import predict_mat

    termk = sm.term[0]
    r = int(dk.nr[termk])
    if G is not None:  # fitting: matrices set up on the discretized frame
        if sm.by != "NA" and getattr(sm, "X0", None) is not None:
            X = sm.X0
            if sm.del_index is not None and len(sm.del_index):
                X = np.delete(X, np.asarray(sm.del_index), axis=1)
            return np.asfortranarray(X[:r], dtype=np.float64)
        return np.asfortranarray(G.X[:r, sm.first_para - 1: sm.last_para], dtype=np.float64)
    sm2 = copy.copy(sm)
    sm2.by = "NA"
    dat = {t: _rows(dk.mf[t], r) for t in sm.term}
    return np.asfortranarray(predict_mat(sm2, dat, n=r, env=env), dtype=np.float64)


def build_discrete_design(design, smooths, dk, drop_intercept=False, G=None, env=None):
    """Discrete model matrix structure (mgcv's ``G$Xd``, ``kd``, ``ks``, ``ts``,
    ``dt``, ``v``, ``qc``, ``drop`` and ``lpip``) for discretized data ``dk``.

    ``G`` (the setup on the discretized frame) is given when fitting, in
    which case non tensor smooths use its model matrix; for prediction all
    marginals are evaluated with the smooths' prediction methods.
    Returns ``(DiscreteDesign, term_labels)``.
    """
    Xd, ks_rows, ts, dt, qc, v, lpip, labels = [], [], [], [], [], [], [], []
    ptens = terms2tensor(design, dk.mf, dk.nr, drop_intercept=drop_intercept)
    coef_ind = 0
    if ptens is not None:
        kk = 0
        for i in range(len(ptens.ts)):
            ts.append(len(Xd))
            dt.append(ptens.dt[i])
            labels.append(ptens.term_labels[i])
            jj = 1
            for _ in range(ptens.dt[i]):
                xn = ptens.xname[kk]
                ks_rows.append(dk.ks[xn])
                Xd.append(ptens.X[kk])
                jj *= ptens.X[kk].shape[1]
                kk += 1
            lpip.append(np.arange(coef_ind, coef_ind + jj, dtype=np.int64))
            coef_ind += jj
            qc.append(0)
            v.append(np.zeros(0))
    drop: list[int] = []
    for sm in smooths:
        lp0 = sm.first_para - 1 + len(drop)  # start in the full (pre-drop) coefficient vector
        ts.append(len(Xd))
        labels.append(sm.label)
        npar = 1
        dti = 0
        if sm.by != "NA":
            termk = sm.by
            r = int(dk.nr[termk])
            byv = _rows(dk.mf[termk], r)
            if isinstance(byv, Factor):
                byv = (byv.as_strings() == sm.by_level).astype(np.float64)
            Xd.append(np.asarray(byv, dtype=np.float64).reshape(-1, 1, order="F"))
            ks_rows.append(dk.ks[termk])
            dti = 1
        margins = _tensor_margins(sm, dk, env)
        if margins is not None:
            for termk, Xm in margins:
                Xd.append(Xm)
                ks_rows.append(dk.ks[termk])
                npar *= Xm.shape[1]
            dti += len(margins)
            di = sm.del_index
            if di is not None and len(di):
                base = sm.first_para - 1 + len(drop)
                drop.extend([int(j) + base for j in np.asarray(di)])
            q, vv = _tensor_constraint(sm) if _smooth_kind(sm) == "tensor" else (0, np.zeros(0))
        else:
            termk = sm.term[0]
            Xs = _single_X(sm, dk, G, env)
            Xd.append(Xs)
            ks_rows.append(dk.ks[termk])
            npar *= Xs.shape[1]
            dti += 1
            q, vv = 0, np.zeros(0)
        qc.append(q)
        v.append(vv)
        dt.append(dti)
        ncon = 0 if q == 0 else (1 if q > 0 else int(vv[-1]))
        lpip.append(np.arange(lp0, lp0 + npar - ncon, dtype=np.int64))
    ks = np.array(ks_rows, dtype=np.int64).reshape(-1, 2)
    kd = dk.k[:, : int(ks[:, 1].max())] if ks.shape[0] else dk.k
    dd = DiscreteDesign(Xd=Xd, kd=kd, ks=ks, ts=np.array(ts, dtype=np.int64),
                        dt=np.array(dt, dtype=np.int64), v=v, qc=np.array(qc, dtype=np.int64),
                        drop=np.array(drop, dtype=np.int64) if drop else None, lpip=lpip)
    return dd, labels


# --------------------------------------------------------------- bgam.fitd


class _RowChunks:
    """Elementwise (family) functions of n-vectors evaluated on row chunks in parallel
    threads: numpy and the Numba family kernels release the GIL. Each element is computed
    exactly as by one call on the whole vectors, and sums are taken over the whole
    result, so the fit does not depend on the number of threads."""

    _MIN_ROWS = 65536  # per chunk

    def __init__(self, n: int, nthreads: int):
        self.n = n
        T = max(1, min(int(nthreads), n // self._MIN_ROWS))
        self.bounds = [(i * n // T, (i + 1) * n // T) for i in range(T)]
        self.pool = None
        if T > 1:
            from concurrent.futures import ThreadPoolExecutor

            self.pool = ThreadPoolExecutor(max_workers=T)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()

    def map(self, fn, *arrays, nout: int = 1):
        """fn(*arrays) (arrays of length n, or scalars) as float64 vectors."""
        if self.pool is None:
            return fn(*arrays)
        outs = [np.empty(self.n) for _ in range(nout)]

        def run(b):
            r = fn(*(a[b[0]:b[1]] if np.ndim(a) else a for a in arrays))
            if nout == 1:
                r = (r,)
            for o, v in zip(outs, r, strict=True):
                o[b[0]:b[1]] = v

        list(self.pool.map(run, self.bounds))
        return outs[0] if nout == 1 else tuple(outs)


def _working_zw(family, eta, offset, y, mu, weights):
    """IRLS working response and weights (bgam.fitd), with mu.eta of 0 set to 0.1."""
    mev = np.asarray(family.mu_eta(eta), dtype=np.float64).copy()
    good = mev != 0
    mev[~good] = 0.1
    z = (eta - offset) + (y - mu) / mev
    w = (weights * mev ** 2) / family.variance(mu)
    return z, w


def _pad(x, n: int):
    """x extended with zeros to length n (R extending a vector by assignment)."""
    return x if x.shape[0] >= n else np.concatenate([x, np.zeros(n - x.shape[0])])


def _efam_zw(family, theta, eta, offset, y, mu, weights, fisher: bool):
    """bgam.fitd's working response and weights for an extended family: full Newton
    weights, or Fisher weights with AR1 errors; non-finite values are zeroed."""
    from ..fitting.pirls4 import dDeta

    with np.errstate(divide="ignore", invalid="ignore"):
        d = dDeta(y, mu, weights, theta, family, 0)
        if fisher:
            w = d["EDeta2"] * 0.5
            z = (eta - offset) - d["Deta_EDeta2"]
        else:
            w = d["Deta2"] * 0.5
            z = (eta - offset) - d["Deta_Deta2"]
    w = np.array(np.broadcast_to(w, y.shape), dtype=np.float64)
    z = np.array(z, dtype=np.float64)
    good = np.isfinite(z) & np.isfinite(w)
    w[~good] = 0
    z[~good] = 0
    return z, w


def bgam_fitd(G, dd: DiscreteDesign, y, weights, offset, family, scale, gamma, control,
              nthreads=1, rho=0.0, ar_start=None, coef=None, in_out=None):
    """Port of mgcv ``bgam.fitd``: penalized IRLS with one Cholesky based
    fREML Newton step for the log smoothing parameters per iteration, X'WX and
    X'Wz formed from the discretized design. With ``nthreads > 1`` the family
    functions of the n-vectors are also evaluated in parallel (same results)."""
    rows = _RowChunks(int(np.asarray(y).shape[0]), nthreads)
    try:
        return _bgam_fitd(G, dd, y, weights, offset, family, scale, gamma, control, nthreads, rho,
                          ar_start, coef, in_out, rows)
    finally:
        rows.close()


def _bgam_fitd(G, dd, y, weights, offset, family, scale, gamma, control, nthreads, rho, ar_start,
               coef, in_out, rows):
    from ..fitting import fast_reml as fr
    from ..fitting.magic import initial_sp
    from ..linalg.lapack import pchol
    from .driver import _efam_postproc, _efam_preinitialize, _efam_theta_step

    nobs = int(np.asarray(y).shape[0])
    efam = family.is_extended
    log_phi = 0.0
    if efam:  # theta is estimated between iterations (estimate.theta)
        y, scale = _efam_preinitialize(family, y, scale)
        if scale < 0:
            log_phi = math.log(np.var(np.asarray(y, dtype=np.float64), ddof=1) * 0.1)  # initial guess
    ar = ar1_weights(nobs, rho, ar_start) if rho != 0 else None
    additive = family.family == "gaussian" and family.link == "identity"
    ini = family.initialize(y, weights)
    y = as_response(ini.y)  # keeps a censored response's censoring
    weights = np.asarray(ini.weights, dtype=np.float64)
    eta = np.asarray(family.linkfun(ini.mustart), dtype=np.float64)
    mu = family.linkinv(eta)
    if not (family.validmu(mu) and family.valideta(eta)):
        raise ValueError("cannot find valid starting values: please specify some")
    dev = float(np.sum(family.dev_resids(y, mu, weights))) * 2
    Sl = fr.sl_setup(G)
    rank = sum(int(blk.rank) for blk in Sl)
    p = G.X.shape[1]
    Mp = p - rank
    L = G.L
    lsp0_fix = np.asarray(G.lsp0, dtype=np.float64)
    nt = (int(nthreads), int(nthreads))
    Nstep = np.zeros(1)
    coef0 = eta0 = mu0 = b0 = None
    dev0 = 0.0
    theta = family.get_theta() if efam else None

    def dev_resids(y_, mu_, w_):  # the deviance residuals at the current theta
        return family.dev_resids(y_, mu_, w_, theta) if efam else family.dev_resids(y_, mu_, w_)

    if coef is not None:
        coef = np.asarray(coef, dtype=np.float64)
        coef0 = coef.copy()
        b0 = fr.sl_initial_repara(Sl, coef0, inverse=False, both_sides=False, cov=False)
        eta0 = dd.xbd(coef0, nthreads=nthreads) + offset
        mu0 = family.linkinv(eta0)
        dev0 = float(np.sum(dev_resids(y, mu0, weights)))
        dev = dev0 * 2
        eta = eta0
        mu = mu0
        c_iter = 1
    else:
        c_iter = 2
    phi_fixed = scale > 0
    if phi_fixed:
        log_phi = math.log(scale)
    n_sp = 0
    lsp0 = lsp = None
    prop = None
    crit = 0.0
    conv = False
    rSb = rSb0 = None
    bSb0 = 0.0
    XWX = f = XX = Xy = w = z = None
    y_norm2 = 0.0
    it = 0
    for it in range(1, control.maxit + 1):
        devold = dev
        dev = 0.0
        if it == 1 or not additive:
            if it > 1:
                eta = dd.xbd(coef, nthreads=nthreads) + offset
                lsp_full = lsp0_fix.copy()
                if n_sp > 0:
                    lsp_full = lsp_full + (lsp[:n_sp] if L is None else L @ lsp[:n_sp])
                rSb = fr.sl_rSb(Sl, lsp_full, prop["beta"])
                if it > c_iter:
                    rSb0 = fr.sl_rSb(Sl, lsp_full, b0)
                    bSb0 = float(np.sum(rSb0 ** 2))
                    dev0 = float(np.sum(rows.map(dev_resids, y, mu0, weights)))
            kk = 1
            while True:  # step control
                mu = rows.map(family.linkinv, eta)
                dev = float(np.sum(rows.map(dev_resids, y, mu, weights)))
                if it > c_iter:
                    bSb = float(np.sum(rSb ** 2))
                    if ((not np.isfinite(dev)) or dev0 + bSb0 < dev + bSb) and kk < 30:
                        coef = coef0 * 0.5 + coef / 2
                        rSb = rSb0 * 0.5 + rSb / 2
                        eta = eta0 * 0.5 + eta / 2
                        prop["beta"] = b0 * 0.5 + prop["beta"] / 2
                        kk += 1
                        continue
                break
            if it > 1:
                coef0 = coef
                eta0 = eta
                mu0 = mu
                b0 = prop["beta"]
                dev = dev + float(np.sum(rSb ** 2))
            else:
                crit = dev
            if efam:
                if it > 1:  # estimate theta (and the scale, early on)
                    theta, lp = _efam_theta_step(family, theta, y, mu, weights, scale, it,
                                                 math.exp(log_phi))
                    if lp is not None:  # better than the current scale estimate
                        phi_fixed = True  # signal not to re-estimate it
                        log_phi = lp
                        lsp0 = lsp0.copy()
                        lsp0[n_sp] = lp
                        Nstep = _pad(Nstep, n_sp + 1).copy()
                        Nstep[n_sp] = 0.0  # and no Newton step for it this time
                z, w = rows.map(lambda *a, th=theta: _efam_zw(family, th, *a, fisher=rho != 0), eta,
                                offset, y, mu, weights, nout=2)
            else:
                z, w = rows.map(lambda *a: _working_zw(family, *a), eta, offset, y, mu, weights,
                                nout=2)
            if ar is None:
                y_norm2 = float(np.sum(w * z ** 2))
            else:
                y_norm2 = float(np.sum(rw_matrix(ar[0], ar[1], ar[2], np.sqrt(w) * z) ** 2))
            XWX = dd.xwxd(w, ar=ar, nthreads=nthreads)
            f = dd.xwyd(w, z, ar=ar, nthreads=nthreads)
            XX = fr.sl_initial_repara(Sl, XWX, inverse=False, both_sides=True, cov=False)
            Xy = fr.sl_initial_repara(Sl, f, inverse=False, both_sides=True, cov=False)
        else:
            dev = y_norm2 - float(np.sum(coef * f))
        if not np.isfinite(dev):
            raise FloatingPointError("Non-finite deviance")
        if it > 2 and abs(dev - devold) / (0.1 + abs(dev)) < control.epsilon and (
                scale > 0 or abs(Nstep[n_sp]) < control.epsilon * (abs(log_phi) + 1)):
            conv = True
            break
        if it == 1:
            if in_out is None:
                lam0 = initial_sp(XWX, G.S, G.off, XX=True)
            else:
                lam0 = np.atleast_1d(np.asarray(in_out["sp"], dtype=np.float64))
            lsp0 = np.log(lam0)
            if L is not None:
                if L.shape[1] > 0:
                    lsp0 = np.linalg.lstsq(L, lsp0 - lsp0_fix, rcond=None)[0]
                else:
                    lsp0 = np.zeros(0)
            n_sp = lsp0.shape[0]
        if scale > 0:
            log_phi = math.log(scale)
        elif it == 1:
            if in_out is None:
                if coef is None or y_norm2 == 0:
                    lp = math.log(np.var(y, ddof=1) * 0.05)
                else:
                    lp = math.log(y_norm2 / nobs)
            else:
                lp = math.log(in_out["scale"])
            lsp0 = np.concatenate([lsp0, [lp]])
        while True:  # Newton step for the log smoothing parameters (and log scale)
            lsp = lsp0 + Nstep
            if scale <= 0:
                log_phi = float(lsp[n_sp])
            prop = fr.sl_fitChol(Sl, XX, Xy, rho=lsp[:n_sp], yy=y_norm2, L=L, rho0=lsp0_fix,
                                 log_phi=log_phi, phi_fixed=phi_fixed, nobs=nobs, Mp=Mp, nt=nt,
                                 tol=abs(crit) * _EPS ** 0.5, gamma=gamma)
            # a scalar 0 (nothing to do) or, with the scale fixed by estimate.theta, no
            # log scale step: mgcv recycles the 0 or appends Nstep[n.sp+1] <- 0
            step = _pad(np.atleast_1d(np.asarray(prop["step"], dtype=np.float64)), lsp.shape[0])
            if np.max(Nstep) == 0:
                Nstep = step
                lsp0 = lsp
                break
            grad = np.atleast_1d(np.asarray(prop["grad"], dtype=np.float64))
            if float(np.sum(grad * Nstep[: grad.shape[0]])) > dev * 1e-7:
                Nstep = Nstep / 2
            else:
                Nstep = step
                lsp0 = lsp
                break
        coef = fr.sl_initial_repara(Sl, prop["beta"], inverse=True, both_sides=False, cov=False)
        if np.any(~np.isfinite(coef)):
            conv = False
            warnings.warn(f"non-finite coefficients at iteration {it}")
            break
        crit = (dev / (math.exp(log_phi) * gamma) - prop["ldetS"] + prop["ldetXXS"]) / 2
    if not conv:
        warnings.warn("algorithm did not converge")
    eps10 = 10 * _EPS
    if family.family == "binomial" and (np.any(mu > 1 - eps10) or np.any(mu < eps10)):
        warnings.warn("fitted probabilities numerically 0 or 1 occurred")
    if family.family == "poisson" and np.any(mu < eps10):
        warnings.warn("fitted rates numerically 0 occurred")
    obj = dict(mgcv_conv=conv, rank=prop["rank"], scale_estimated=scale <= 0,
               optimizer=("perf", "chol"))
    scale = math.exp(log_phi)
    if efam:
        lsat = float(family.ls(y, weights, family.get_theta(), scale)["ls"])
    else:
        lsat = float(np.atleast_1d(family.ls(y, weights, nobs, scale))[0])
    crit = ((dev - 2 * lsat * scale) / (scale * gamma) - prop["ldetS"] + prop["ldetXXS"]) / 2
    if rho != 0:
        ld = 1 / math.sqrt(1 - rho * rho)
        df = 1 if ar_start is None else int(np.sum(ar_start))
        crit = crit - (nobs / gamma - df) * math.log(ld)
    db = np.asarray(prop["db"], dtype=np.float64)
    if db.ndim == 2 and db.shape[1] > 0:
        db = np.column_stack([fr.sl_initial_repara(Sl, db[:, i], inverse=True, both_sides=True,
                                                   cov=True) for i in range(db.shape[1])])
    obj["db_drho"] = db
    obj["gcv_ubre"] = float(crit)
    obj["coefficients"] = coef
    lp = dd.xbd(coef, nthreads=nthreads) + offset
    obj["linear_predictors"] = lp
    obj["fitted_values"] = family.linkinv(lp)
    if efam:
        _efam_postproc(obj, family, y, weights, obj["fitted_values"], lp, offset, G.intercept, theta)
    PP = fr.sl_initial_repara(Sl, prop["PP"], inverse=True, both_sides=True, cov=True)
    F = PP @ XWX
    edf = np.diag(F).copy()
    obj["edf"] = edf
    obj["edf1"] = 2 * edf - np.sum(F.T * F, axis=1)
    lsp_sp = lsp[:n_sp] if n_sp > 0 else np.zeros(0)
    obj["sp"] = np.exp(lsp_sp)
    obj["full_sp"] = obj["sp"] if L is None else np.exp(L @ lsp_sp + lsp0_fix)
    obj["sig2"] = obj["scale"] = scale
    Vp = PP * scale
    obj["Vp"] = Vp
    obj["Ve"] = F @ Vp
    if L is not None and db.ndim == 2 and db.shape[1] > 0:
        db = db @ L
    M = db.shape[1] if db.ndim == 2 else 0
    if M > 0:
        hess = np.atleast_2d(np.asarray(prop["hess"], dtype=np.float64))
        vals, vecs = np.linalg.eigh(hess)
        ind = vals <= 0
        vals = vals.copy()
        vals[ind] = 0
        vals[~ind] = 1 / np.sqrt(vals[~ind])
        rV = (vals[:, None] * vecs.T)[:, :M]
        V_sp = rV.T @ rV
        A = rV @ db.T
        Vc = A.T @ A
    else:
        Vc = 0.0
        V_sp = None
    Vc = Vp + Vc
    obj["edf2"] = np.sum(Vc * XWX, axis=1) / scale
    obj["Vc"] = Vc
    obj["V_sp"] = V_sp
    obj["outer_info"] = dict(grad=prop["grad"], hess=prop["hess"])
    obj["AR1_rho"] = rho
    R, piv, _ = pchol(XWX, tol=-1.0)
    Ru = np.empty_like(R)
    Ru[:, piv] = R
    obj["R"] = Ru
    obj["iter"] = it
    obj["wt"] = w
    obj["y"] = y
    obj["prior_weights"] = weights
    return obj


# -------------------------------------------------------------- bam driver


def _pmf_names(gp, mf: ModelFrame) -> list[str]:
    """Column names of mgcv's parametric model frame ``pmf`` (response,
    parametric variables, then (weights), (offset), (AR.start))."""
    out = []
    if gp.response_label is not None:
        out.append(gp.response_label)
    pt = gp.pterms
    for j, lab in enumerate(pt.var_labels):
        if pt.has_response and j == 0:
            continue
        if lab not in out:
            out.append(lab)
    if mf.weights is not None:
        out.append("(weights)")
    if mf.offset is not None:
        out.append("(offset)")
    if "(AR.start)" in mf.extras:
        out.append("(AR.start)")
    return out


def _discrete_specs(gp, mf):
    """mgcv ``bam`` spec preparation for discretization: re-order tensor
    margins (``tero``) and set up tensor-possible terms (``re``/``fs`` with
    several covariates) with one margin per covariate."""
    from ..smooths.spec import TensorSmoothSpec

    specs = []
    for s in gp.smooth_specs:
        s = s.copy()
        if isinstance(s, TensorSmoothSpec):
            s = tero(s)
        elif s.extra.get("tensor_possible") and s.dim > 1:
            s.extra["discrete_margins"] = [[t] for t in s.term]
            if s.bs == "re":
                order = _re_margin_order(s.term, mf)
                if order != list(s.term):
                    s.label = s.label[:2] + ",".join(order) + ")"
        specs.append(s)
    return specs


def bam_discrete(gp, formula, family, data, weights, subset, na_action, offset, method, control,
                 select, scale, gamma, knots, sp, rho, AR_start, discrete, nthreads, coef,
                 drop_unused_levels, drop_intercept, in_out, env):
    """``bam(..., discrete=TRUE)``: set up on the discretized data and fit
    with :func:`bgam_fitd`. Returns a :class:`~purepymgcv.inference.model.GAM`."""
    from .._threads import fit_threads
    from ..fitting.setup import gam_setup
    from ..inference.model import GAM
    from .driver import _frame_columns, bam_finish

    nthreads = int(np.atleast_1d(nthreads)[0]) if nthreads is not None else 1
    if not np.isfinite(nthreads) or nthreads < 1:
        nthreads = 1
    m = None if isinstance(discrete, (bool, np.bool_)) else discrete
    mf = model_frame(gp.model_frame_variables, data, env=env, weights=weights, offset=offset,
                     subset=subset, na_action=na_action, drop_unused_levels=drop_unused_levels,
                     extras={"(AR.start)": AR_start} if AR_start is not None else None)
    if mf.n < 2:
        raise ValueError("Not enough (non-NA) data to do anything meaningful")
    ar_start = mf.extras.get("(AR.start)")
    if rho != 0 and ar_start is not None and np.asarray(ar_start).dtype.kind != "b":
        raise ValueError("AR.start must be logical")
    specs = _discrete_specs(gp, mf)
    gpd = dataclasses.replace(gp, smooth_specs=specs)
    pmf_names = _pmf_names(gp, mf)
    cols = dict(_frame_columns(mf))
    dk = discrete_mf(specs, cols, pmf_names, m=m)
    pad = dk.mf
    mf0 = ModelFrame(vars={k: pad[k] for k in mf.vars}, nodes=mf.nodes, n=dk.maxr,
                     weights=pad.get("(weights)"), offset=pad.get("(offset)"), state=mf.state,
                     extras={k: pad[k] for k in mf.extras})
    # Basis setup runs with one BLAS thread (bam() sets it, see _threads): the tprs
    # Lanczos step uses BLAS dsymv, and with near-degenerate eigenvalues the basis
    # (and, for fs smooths, the fit) depends on its summation order.
    G = gam_setup(gpd, mf0, knots=knots, sp=sp, min_sp=None, absorb_cons=True, sparse_cons=0,
                  select=select, idLinksBases=False, scale_penalty=control.scalePenalty,
                  paraPen=None, drop_intercept=bool(drop_intercept), apply_by=False, mod_con=2,
                  env=env)
    for sm in G.smooth:  # mgcv restores the by-free model matrices (apply.by=FALSE)
        X0 = getattr(sm, "X0", None)
        if sm.by != "NA" and X0 is not None:
            if sm.del_index is not None and len(sm.del_index):
                X0 = np.delete(X0, np.asarray(sm.del_index), axis=1)
            G.cmX[sm.first_para - 1: sm.last_para] = X0.mean(axis=0)
    dd, term_labels = build_discrete_design(G.design, G.smooth, dk,
                                            drop_intercept=bool(drop_intercept), G=G, env=env)
    del dk
    if ((G.L is not None and G.L.shape[1] < 1) or len(G.sp) == 0) and method == "fREML":
        method = "REML"
    n = mf.n
    y = mf[gp.response_label]
    if isinstance(y, np.ndarray) and y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    w = np.ones(n) if mf.weights is None else mf.weights
    off = None
    for j in gp.pterms.offset:
        vv = np.asarray(mf[gp.pterms.var_labels[j]], dtype=np.float64)
        off = vv.copy() if off is None else off + vv
    if mf.offset is not None:
        off = mf.offset.copy() if off is None else off + mf.offset
    G.offset = np.zeros(n) if off is None else off
    G.min_edf = G.nsdf + sum(s.null_space_dim for s in G.smooth)
    G.family = family
    with fit_threads(nthreads):
        obj = bgam_fitd(G, dd, y, w, G.offset, family, scale, gamma, control, nthreads=nthreads,
                        rho=rho, ar_start=ar_start if rho != 0 else None, coef=coef,
                        in_out=in_out)
    G.X = None
    scale_est = scale < 0
    sig2 = obj["sig2"]
    coefs = np.asarray(obj["coefficients"])
    model = GAM(coefficients=coefs, coef_names=list(G.term_names), Vp=obj["Vp"], Ve=obj["Ve"],
                Vc=obj.get("Vc"), edf=np.asarray(obj["edf"]), edf1=obj.get("edf1"),
                edf2=obj.get("edf2"), sp=np.asarray(obj["sp"]), sp_names=list(G.sp_names),
                full_sp=obj.get("full_sp"), full_sp_names=list(G.lsp_names), scale=sig2, sig2=sig2,
                scale_estimated=scale_est, gcv_ubre=obj["gcv_ubre"], method=method,
                optimizer=obj.get("optimizer"), outer_info=obj.get("outer_info"),
                mgcv_conv=obj.get("mgcv_conv"), iter=obj.get("iter"), converged=True,
                prior_weights=obj["prior_weights"], y=as_response(obj["y"]),
                family=family, formula=str(formula), smooth=G.smooth, nsdf=G.nsdf, pterms=G.pterms,
                assign=G.assign, design=G.design, xlevels=G.xlevels, contrasts=G.contrasts, cmX=G.cmX,
                offset=G.offset, model=mf, na_action=mf.na_action, R=obj["R"], hat=None,
                boundary=False, control=control, min_edf=G.min_edf, n=n, frame_state=mf.state, env=env,
                V_sp=obj.get("V_sp"), L=G.L, lsp0=G.lsp0, S=G.S, off=G.off, split=gpd, AR1_rho=rho,
                rank=obj.get("rank"), F=None, reml_scale=None, df_null=n, db_drho=obj.get("db_drho"),
                dw_drho=None, working_residuals=None, discrete=True, nthreads=nthreads)
    model.dinfo = dict(specs=specs, gp=gpd, v=dd.v, ts=dd.ts, dt=dd.dt, qc=dd.qc, drop=dd.drop,
                       lpip=dd.lpip, term_labels=term_labels, pmf_names=pmf_names,
                       drop_intercept=bool(drop_intercept), para_discrete=True)
    model.linear_predictors = obj["linear_predictors"]
    model.fitted_values = obj["fitted_values"]
    return bam_finish(model, obj, family, rho, ar_start, gamma, n)


# ------------------------------------------------------------- predict.bamd


def predict_bamd(obj, newdata=None, type="link", se_fit=False, terms=None, exclude=None,
                 block_size=None, newdata_guaranteed=False, na_action="pass", unconditional=False,
                 iterms_type=None, nthreads=None):
    """Port of mgcv ``predict.bamd``: prediction from a discrete ``bam`` fit,
    discretizing the prediction covariates (default discretization) so that
    the prediction matrix is never formed (except for ``type="lpmatrix"``).

    As in mgcv, ``"iterms"`` is treated as ``"terms"``, the posterior
    covariance ``Vp`` is always used and new factor levels give zero effects.
    ``nthreads`` (default all cores) is the number of threads of the row kernels;
    every row is computed the same way whatever their number.
    """
    from ..inference.predict import PredictResult, _pred_frame
    from .driver import _frame_columns

    if unconditional:
        warnings.warn("Smoothness uncertainty corrected covariance not available")
    if type == "iterms":
        type = "terms"
        warnings.warn("iterms reset to terms")
    if type not in ("link", "terms", "response", "lpmatrix"):
        warnings.warn("Unknown type, reset to terms.")
        type = "terms"
    se = bool(se_fit)
    from .._threads import max_threads, thread_count

    nthreads = max_threads() if nthreads is None else thread_count(nthreads)
    dinfo = obj.dinfo
    if newdata is None:
        cols = dict(_frame_columns(obj.model))
        na = None
    else:
        na_act = "exclude" if na_action == "pass" else na_action
        pmf = _pred_frame(obj, newdata, na_act)
        cols = dict(pmf.vars)
        na = pmf.na_action
    n = len(next(iter(cols.values()))) if cols else 0
    pad = (lambda a: na.pad(a)) if (na is not None and na.kind == "exclude") else (lambda a: a)
    if n == 0:
        raise ValueError("no non-missing data to predict from")
    dk = discrete_mf(dinfo["specs"], cols, dinfo["pmf_names"], m=None)
    dd, labels = build_discrete_design(obj.design, obj.smooth, dk,
                                       drop_intercept=dinfo["drop_intercept"], G=None, env=obj.env)
    del dk
    pterms = obj.pterms
    offset = np.zeros(n)
    for j in pterms.offset:
        offset = offset + np.asarray(cols[pterms.var_labels[j]], dtype=np.float64)
    coef = obj.coefficients
    Vp = obj.Vp
    nt = len(labels)

    def sel(cand):
        out = []
        for t in cand:
            lab = labels[t]
            if terms is not None and lab not in terms:
                continue
            if exclude is not None and lab in exclude:
                continue
            out.append(t)
        return np.asarray(out, dtype=np.int64)

    if type == "terms":
        termi = [labels[t] != "(Intercept)" for t in range(nt)]
        if terms is not None:
            termi = [a and labels[t] in terms for t, a in enumerate(termi)]
        if exclude is not None:
            termi = [a and labels[t] not in exclude for t, a in enumerate(termi)]
        uterms = list(dict.fromkeys(labels[t] for t in range(nt) if termi[t]))
        fit = np.zeros((n, len(uterms)))
        sef = np.zeros((n, len(uterms))) if se else None
        for kq, lab in enumerate(uterms):
            lt = np.array([t for t in range(nt) if labels[t] == lab], dtype=np.int64)
            fit[:, kq] = dd.xbd(coef, lt=lt, nthreads=nthreads)
            if se:
                sef[:, kq] = np.sqrt(np.maximum(dd.diagxvxd(Vp, lt=lt, rt=lt, nthreads=nthreads), 0))
        res = PredictResult(fit=pad(fit), names=uterms)
        if se:
            res["se_fit"] = pad(sef)
        return res
    if type == "lpmatrix":
        lt = sel(range(nt))
        X = dd.xbd(np.eye(coef.shape[0]), lt=lt, nthreads=nthreads)
        return pad(np.asfortranarray(X))
    if type == "response" and hasattr(obj.family, "response_from_lp"):
        # the family's own response prediction (ocat class probabilities, ziP E(y)); as in
        # mgcv it is made from all the terms: terms and exclude are not applied
        lp = dd.xbd(coef, nthreads=nthreads) + offset
        sev = np.sqrt(np.maximum(0, dd.diagxvxd(Vp, nthreads=nthreads))) if se else None
        fit, sef = obj.family.response_from_lp(lp, sev)
        if se:
            return PredictResult(fit=pad(fit), se_fit=pad(sef))
        return pad(fit)
    lt = sel(range(nt))
    fit = dd.xbd(coef, lt=lt, nthreads=nthreads) + offset
    sef = None
    if se:
        sef = np.sqrt(np.maximum(dd.diagxvxd(Vp, lt=lt, rt=lt, nthreads=nthreads), 0))
    if type == "response":
        fam = obj.family
        if se:
            sef = sef * np.abs(fam.mu_eta(fit))
        fit = fam.linkinv(fit)
    if se:
        return PredictResult(fit=pad(fit), se_fit=pad(sef))
    return pad(fit)
