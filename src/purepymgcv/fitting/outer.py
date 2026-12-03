"""Outer smoothing parameter optimization: ports of mgcv ``newton`` and
``gam.outer`` (``gam.fit3.r``, ``mgcv.r``).

``newton`` maximizes the REML/ML score (or minimizes GCV/UBRE/GACV) over log
smoothing parameters using exact first and second derivatives from
``gam_fit3``. It perturbs an indefinite Hessian to positive definiteness,
excludes apparently converged directions, step halves with a quadratic model
error check and falls back to steepest descent when Newton fails.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..linalg.lapack import r_eigen
from .pirls import gam_fit3, gam_fit3_post_proc

__all__ = ["newton", "bfgs", "gam_outer", "r_kappa"]

_EPS = np.finfo(float).eps


def _score_names(scoreType):
    reml = scoreType in ("REML", "P-REML", "ML", "P-ML")
    sname = "REML" if reml else scoreType
    return reml, sname, sname + "1", sname + "2"


def newton(lsp, X, y, Eb, UrS, L, lsp0, offset, U1, Mp, family, weights, control, gamma, scale,
           conv_tol=1e-6, maxNstep=5, maxSstep=2, maxHalf=30, printWarn=False, scoreType="deviance",
           start=None, mustart=None, null_coef=None, pearson_extra=0.0, dev_extra=0.0, n_true=-1,
           edge_correct=False):
    """Port of mgcv ``newton``."""
    import copy

    control = copy.copy(control)
    if control.epsilon > conv_tol / 100:
        control.epsilon = conv_tol / 100
    reml, sname, sname1, sname2 = _score_names(scoreType)
    lsp = np.asarray(lsp, dtype=float).copy()
    if L is None:
        L = np.eye(lsp.shape[0])
    if lsp0 is None:
        lsp0 = np.zeros(L.shape[0])

    def fit(lspx, deriv, start_, mustart_):
        return gam_fit3(X, y, L @ lspx + lsp0, Eb, UrS, weights=weights, start=start_,
                        mustart=mustart_, offset=offset, U1=U1, Mp=Mp, family=family,
                        control=control, deriv=deriv, gamma=gamma, scale=scale, printWarn=False,
                        scoreType=scoreType, null_coef=null_coef, pearson_extra=pearson_extra,
                        dev_extra=dev_extra, n_true=n_true)

    initial_lsp = lsp.copy()
    b = fit(lsp, 2, start, mustart)
    mustart = b["fitted_values"]
    start = b["coefficients"]
    old_score = score = b[sname]
    grad = L.T @ b[sname1]
    hess = L.T @ b[sname2] @ L
    if reml:
        score_scale = abs(np.log(b["scale_est"])) + abs(score)
    else:
        score_scale = b["scale_est"] + abs(score)
    uconv_ind = np.abs(grad) > score_scale * conv_tol
    if not uconv_ind.any():
        uconv_ind[:] = True
    score_hist = []
    qerror_thresh = 0.8
    ii = 0
    score2 = np.nan
    i = 0
    for i in range(1, 201):
        uconv_ind1 = uconv_ind & (np.abs(grad) > np.max(np.abs(grad)) * 0.001)
        if not uconv_ind1.any():
            uconv_ind1 = uconv_ind
        if not uconv_ind.any():
            uconv_ind[np.abs(grad) == np.max(np.abs(grad))] = True
        hess1 = hess[np.ix_(uconv_ind, uconv_ind)]
        grad1 = grad[uconv_ind]
        d, U = r_eigen(hess1)
        indef = bool(np.sum(-d > abs(d[0]) * _EPS ** 0.5) > 0)
        if indef and d.shape[0] == 1:
            indef = bool(d[0] < -score_scale * _EPS ** 0.5)
        ind = d < 0
        pdef = not ind.any()
        d = d.copy()
        d[ind] = -d[ind]
        low_d = np.max(d) * _EPS ** 0.7
        ind = d < low_d
        if ind.any():
            pdef = False
        d[ind] = low_d
        ind = d != 0
        d[ind] = 1 / d[ind]
        Nstep = np.zeros_like(grad)
        Nstep[uconv_ind] = -(U @ (d * (U.T @ grad1)))
        Sstep = -grad / np.max(np.abs(grad))
        ms = np.max(np.abs(Nstep))
        if ms > maxNstep:
            Nstep = maxNstep * Nstep / ms
        sd_unused = True
        lsp1 = lsp + Nstep
        b = fit(lsp1, int(pdef) * 2, start, mustart)
        pred_change = float(grad @ Nstep + 0.5 * Nstep @ hess @ Nstep)
        score1 = b[sname]
        ii = 0
        score_change = score1 - score
        qerror = abs(pred_change - score_change) / (max(abs(pred_change), abs(score_change))
                                                    + score_scale * conv_tol)
        if np.isfinite(score1) and score_change < 0 and pdef and qerror < qerror_thresh:
            old_score = score
            mustart = b["fitted_values"]
            start = b["coefficients"]
            lsp = lsp1
            score = b[sname]
            grad = L.T @ b[sname1]
            hess = L.T @ b[sname2] @ L
        elif (not np.isfinite(score1)) or score1 >= score or qerror >= qerror_thresh:
            step = Nstep.copy()
            while ((not np.isfinite(score1)) or score1 >= score or qerror >= qerror_thresh) and ii < maxHalf:
                if ii == 3 and i < 10:
                    s_length = min(float(np.sqrt(np.sum(step ** 2))), maxSstep)
                    step = Sstep * s_length / float(np.sqrt(np.sum(Sstep ** 2)))
                    sd_unused = False
                else:
                    step = step / 2
                lsp1 = lsp + step
                b1 = fit(lsp1, 0, start, mustart)
                pred_change = float(grad @ step + 0.5 * step @ hess @ step)
                score1 = b1[sname]
                score_change = score1 - score
                if ii > min(4, maxHalf / 2):
                    qerror = qerror_thresh / 2
                else:
                    qerror = abs(pred_change - score_change) / (
                        max(abs(pred_change), abs(score_change)) + score_scale * conv_tol)
                if np.isfinite(score1) and score_change < 0 and qerror < qerror_thresh:
                    if pdef or not sd_unused:
                        b = fit(lsp1, 2, start, mustart)
                        mustart = b["fitted_values"]
                        start = b["coefficients"]
                        old_score = score
                        lsp = lsp1
                        score = b[sname]
                        grad = L.T @ b[sname1]
                        hess = L.T @ b[sname2] @ L
                    else:
                        b = b1
                        score2 = score1
                    score1 = score - abs(score) - 1
                if (not np.isfinite(score1)) or score1 >= score or qerror >= qerror_thresh:
                    ii += 1
            if (not pdef) and sd_unused and ii < maxHalf:
                score1 = score2
        if (not pdef) and sd_unused:
            step = Sstep * 2
            kk = 0
            score2 = np.nan
            lsp2 = None
            ok = True
            while ok:
                step = step / 2
                kk += 1
                lsp3 = lsp + step
                b1 = fit(lsp3, 0, start, mustart)
                pred_change = float(grad @ step + 0.5 * step @ hess @ step)
                score3 = b1[sname]
                score_change = score3 - score
                qerror = abs(pred_change - score_change) / (
                    max(abs(pred_change), abs(score_change)) + score_scale * conv_tol)
                if (not np.isfinite(score2)) or (np.isfinite(score3) and score3 <= score2
                                                 and qerror < qerror_thresh):
                    score2 = score3
                    lsp2 = lsp3
                if (np.isfinite(score2) and np.isfinite(score3) and score2 < score and score3 > score2) \
                        or kk == 40:
                    ok = False
            if np.isfinite(score2) and score2 < score1:
                lsp1 = lsp2
                score1 = score2
            b = fit(lsp1, 2, start, mustart)
            mustart = b["fitted_values"]
            start = b["coefficients"]
            old_score = score
            lsp = lsp1
            score = b[sname]
            grad = L.T @ b[sname1]
            hess = L.T @ b[sname2] @ L
        score_hist.append(score)
        converged = not indef
        if reml:
            score_scale = abs(np.log(b["scale_est"])) + abs(score)
        else:
            score_scale = abs(b["scale_est"]) + abs(score)
        grad2 = np.diag(hess)
        uconv_ind = (np.abs(grad) > score_scale * conv_tol * 0.1) | (np.abs(grad2) > score_scale * conv_tol * 0.1)
        if np.sum(np.abs(grad) > score_scale * conv_tol * 5):
            converged = False
        if abs(old_score - score) > score_scale * conv_tol:
            if converged:
                uconv_ind[:] = True
            converged = False
        if ii == maxHalf:
            converged = True
        if converged:
            break
    if ii == maxHalf:
        ct = "step failed"
        warnings.warn("Fitting terminated with step failure - check results carefully")
    elif i == 200:
        ct = "iteration limit reached"
        warnings.warn("Iteration limit reached without full convergence - check carefully")
    else:
        ct = "full convergence"
    if edge_correct and reml:
        raise NotImplementedError("edge.correct is not supported yet")
    for wmsg in b.get("warn") or []:
        warnings.warn(wmsg)
    _ = initial_lsp
    return dict(score=score, lsp=lsp, lsp_full=L @ lsp + lsp0, grad=grad, hess=hess, iter=i,
                conv=ct, score_hist=np.array(score_hist), object=b)


def _dtrco_rcond(T: np.ndarray) -> float:
    """LINPACK ``dtrco`` (upper triangular): reciprocal 1-norm condition estimate."""
    n = T.shape[0]
    if n == 0:
        return 0.0
    tnorm = 0.0
    for j in range(n):
        tnorm = max(tnorm, float(np.sum(np.abs(T[: j + 1, j]))))
    ek = 1.0
    z = np.zeros(n)
    for k in range(n):
        if z[k] != 0.0:
            ek = abs(ek) if -z[k] >= 0 else -abs(ek)
        if abs(ek - z[k]) > abs(T[k, k]):
            s = abs(T[k, k]) / abs(ek - z[k])
            z *= s
            ek = s * ek
        wk = ek - z[k]
        wkm = -ek - z[k]
        s = abs(wk)
        sm = abs(wkm)
        if T[k, k] != 0.0:
            wk = wk / T[k, k]
            wkm = wkm / T[k, k]
        else:
            wk = 1.0
            wkm = 1.0
        if k != n - 1:
            for j in range(k + 1, n):
                sm = sm + abs(z[j] + wkm * T[k, j])
                z[j] = z[j] + wk * T[k, j]
                s = s + abs(z[j])
            if s < sm:
                w = wkm - wk
                wk = wkm
                for j in range(k + 1, n):
                    z[j] = z[j] + w * T[k, j]
        z[k] = wk
    z *= 1.0 / float(np.sum(np.abs(z)))
    ynorm = 1.0
    for kk in range(n):
        k = n - 1 - kk
        if abs(z[k]) > abs(T[k, k]):
            s = abs(T[k, k]) / abs(z[k])
            z *= s
            ynorm = s * ynorm
        if T[k, k] != 0.0:
            z[k] = z[k] / T[k, k]
        else:
            z[k] = 1.0
        if kk < n - 1:
            w = -z[k]
            z[:k] += w * T[:k, k]
    s = 1.0 / float(np.sum(np.abs(z)))
    z *= s
    ynorm = s * ynorm
    return ynorm / tnorm if tnorm != 0.0 else 0.0


def r_kappa(B: np.ndarray) -> float:
    """R (>= 4.4) default ``kappa(B)``: LINPACK QR then ``dtrco`` estimate."""
    from ..linalg.linpack import LinpackQR

    B = np.asarray(B, dtype=float)
    if B.shape[0] < B.shape[1]:
        B = B.T
    R = np.triu(LinpackQR(B).R())
    rc = _dtrco_rcond(R)
    return 1.0 / rc if rc != 0.0 else np.inf


def bfgs(lsp, X, y, Eb, UrS, L, lsp0, offset, U1, Mp, family, weights, control, gamma, scale,
         conv_tol=1e-6, maxNstep=3, maxSstep=2, maxHalf=30, printWarn=False, scoreType="GCV",
         start=None, mustart=None, null_coef=None, pearson_extra=0.0, dev_extra=0.0, n_true=-1):
    """Port of mgcv ``bfgs``: quasi-Newton outer optimizer with Wolfe line search
    (Nocedal & Wright, 2006, algorithms 3.5 and 3.6) started from a finite
    difference Hessian. Returns the same fields as :func:`newton`, with ``hess``
    the inverse of the final BFGS inverse Hessian approximation."""
    import copy

    conv_tol0 = conv_tol
    control = copy.copy(control)
    if control.epsilon > conv_tol / 100:
        control.epsilon = conv_tol / 100
    reml, sname, sname1, _ = _score_names(scoreType)
    lsp = np.asarray(lsp, dtype=float).copy()
    if L is None:
        L = np.eye(lsp.shape[0])
    else:
        L = np.atleast_2d(np.asarray(L, dtype=float))
        if L.shape[0] < L.shape[1]:
            raise ValueError("L must have at least as many rows as columns.")
    if lsp0 is None:
        lsp0 = np.zeros(L.shape[0])
    if L.shape[0] != len(lsp0) or L.shape[1] != len(lsp):
        raise ValueError("L has inconsistent dimensions.")

    def fit(lspx, deriv, start_, mustart_):
        return gam_fit3(X, y, L @ lspx + lsp0, Eb, UrS, weights=weights, start=start_,
                        mustart=mustart_, offset=offset, U1=U1, Mp=Mp, family=family,
                        control=control, deriv=deriv, gamma=gamma, scale=scale, printWarn=False,
                        scoreType=scoreType, null_coef=null_coef, pearson_extra=pearson_extra,
                        dev_extra=dev_extra, n_true=n_true)

    c1, c2 = 1e-4, 0.9

    def dvkk(b):
        return np.diag(L0.T @ b["dVkk"] @ L0)

    def zoom(lo, hi):
        # Algorithm 3.6 of Nocedal & Wright; start values fixed at the initial point
        for _ in range(40):
            trial = {"alpha": (lo["alpha"] + hi["alpha"]) / 2}
            lspz = ilsp + step * trial["alpha"]
            b = fit(lspz, 0, initial["start"], initial["mustart"])
            trial["mustart"] = b["fitted_values"]
            trial["scale_est"] = b["scale_est"]
            trial["start"] = b["coefficients"]
            trial["score"] = b[sname]
            if (trial["score"] > initial["score"] + trial["alpha"] * c1 * initial["dscore"]
                    or trial["score"] >= lo["score"]):
                hi = trial
            else:
                b = fit(lspz, 1, initial["start"], initial["mustart"])
                trial["grad"] = L.T @ b[sname1]
                trial["dVkk"] = dvkk(b)
                trial["scale_est"] = b["scale_est"]
                trial["dscore"] = float(np.sum(step * trial["grad"]))
                if abs(trial["dscore"]) <= -c2 * initial["dscore"]:
                    return trial
                if trial["dscore"] * (hi["alpha"] - lo["alpha"]) >= 0:
                    hi = lo
                lo = trial
        return None

    initial_lsp = lsp.copy()
    ilsp = lsp.copy()
    b = fit(ilsp, 1, start, mustart)
    initial = {"alpha": 0.0, "mustart": b["fitted_values"], "start": b["coefficients"]}
    score = b[sname]
    grad = L.T @ b[sname1]
    nr_dvkk = b["dVkk"].shape[0] if b.get("dVkk") is not None else 0
    nind = L.shape[1] - (1 if nr_dvkk < L.shape[0] else 0)
    spind = np.arange(nind) if nind > 0 else np.zeros(0, dtype=int)
    rspind = np.arange(nr_dvkk)
    L0 = L[np.ix_(rspind, spind)]
    initial["dVkk"] = dvkk(b)
    initial["score"] = score
    initial["grad"] = grad
    initial["scale_est"] = b["scale_est"]
    if reml:
        score_scale = 1 + abs(initial["score"])
    else:
        score_scale = abs(initial["scale_est"]) + abs(initial["score"])
    start0 = b["coefficients"]
    mustart0 = b["fitted_values"]
    nlsp = lsp.shape[0]
    B = np.eye(len(initial["grad"]))
    feps = 1e-4
    for i in range(nlsp):
        ilsp = lsp.copy()
        ilsp[i] += feps
        bi = fit(ilsp, 1, start0, mustart0)
        grad1 = L.T @ bi[sname1]
        B[i, :] = (grad1 - grad) / feps
    B = (B + B.T) / 2
    ev, U = r_eigen(B)
    ev = np.abs(ev)
    thresh = np.max(ev) * 1e-4
    ev[ev < thresh] = thresh
    B = U @ (U.T / ev[:, None])
    ilsp = lsp.copy()
    max_step = 200
    score_hist = [initial["score"]]
    uconv_ind = np.ones(B.shape[1], dtype=bool)
    rolled_back = False
    trial = None
    converged = False
    i = 0
    step = np.zeros_like(grad)
    for i in range(1, max_step + 1):
        step = np.zeros_like(initial["grad"])
        step[uconv_ind] = -B[np.ix_(uconv_ind, uconv_ind)] @ initial["grad"][uconv_ind]
        if float(np.sum(step * initial["grad"])) >= 0:
            step = -np.diag(B) * initial["grad"]
            step[~uconv_ind] = 0.0
        ms = float(np.max(np.abs(step)))
        trial = {}
        if ms > maxNstep:
            trial["alpha"] = maxNstep / ms
            alpha_max = trial["alpha"] * 1.05
        else:
            trial["alpha"] = 1.0
            alpha_max = min(2.0, maxNstep / ms)
        initial["dscore"] = float(np.sum(step * initial["grad"]))
        prev = initial
        deriv = 1
        while True:
            lsp = ilsp + trial["alpha"] * step
            b = fit(lsp, deriv, prev["start"], prev["mustart"])
            trial["score"] = b[sname]
            if deriv > 0:
                trial["grad"] = L.T @ b[sname1]
                trial["dVkk"] = dvkk(b)
                trial["dscore"] = float(np.sum(trial["grad"] * step))
                deriv = 0
            else:
                trial["grad"] = None
                trial["dscore"] = None
            trial["mustart"] = b["fitted_values"]
            trial["start"] = b["coefficients"]
            trial["scale_est"] = b["scale_est"]
            if (trial["score"] > initial["score"] + c1 * trial["alpha"] * initial["dscore"]
                    or (deriv == 0 and trial["score"] >= prev["score"])):
                trial = zoom(prev, trial)
                break
            if trial["dscore"] is None:
                b = fit(lsp, 1, trial["start"], trial["mustart"])
                trial["grad"] = L.T @ b[sname1]
                trial["dscore"] = float(np.sum(trial["grad"] * step))
                trial["scale_est"] = b["scale_est"]
                trial["dVkk"] = dvkk(b)
            if abs(trial["dscore"]) <= -c2 * initial["dscore"]:
                break
            if trial["dscore"] >= 0:
                trial = zoom(trial, prev)
                break
            prev = trial
            if trial["alpha"] == alpha_max:
                break
            trial = {"alpha": min(prev["alpha"] * 1.3, alpha_max)}
        if trial is None:
            lsp = ilsp
            if rolled_back:
                break
            uconv_ind = np.abs(initial["grad"]) > score_scale * conv_tol * 0.1
            uconv_ind[spind] = uconv_ind[spind] | (np.abs(initial["dVkk"]) > score_scale * conv_tol * 0.1)
            if not np.any(~uconv_ind):
                break
            trial = initial
            converged = True
        else:
            yg = trial["grad"] - initial["grad"]
            step = step * trial["alpha"]
            rho = float(np.sum(yg * step))
            if rho > 0:
                if i == 1:
                    B = B * trial["alpha"]
                rho = 1 / rho
                B = B - rho * np.outer(step, yg @ B)
                B = B - rho * np.outer(B @ yg, step) + rho * np.outer(step, step)
            if i > 20:
                kap = r_kappa(B) * _EPS
                conv_tol = kap if kap > conv_tol0 else conv_tol0
            score_hist.append(trial["score"])
            ilsp = ilsp + step
            lsp = ilsp.copy()
            converged = True
            if reml:
                score_scale = 1 + abs(trial["score"])
            else:
                score_scale = abs(trial["scale_est"]) + abs(trial["score"])
            uconv_ind = np.abs(trial["grad"]) > score_scale * conv_tol
            if np.any(uconv_ind):
                converged = False
            uconv_ind = np.abs(trial["grad"]) > score_scale * conv_tol * 0.1
            uconv_ind[spind] = uconv_ind[spind] | (np.abs(trial["dVkk"]) > score_scale * conv_tol * 0.1)
            if abs(initial["score"] - trial["score"]) > score_scale * conv_tol:
                if not np.any(uconv_ind):
                    uconv_ind[:] = True
                converged = False
        if converged:
            if not np.any(~uconv_ind) or rolled_back:
                break
            rolled_back = True
            counter = 0
            uconv_ind0 = uconv_ind.copy()
            lsp = lsp.copy()
            while np.any(~uconv_ind0) and counter < 5:
                lsp[~uconv_ind0] = lsp[~uconv_ind0] * 0.8 + initial_lsp[~uconv_ind0] * 0.2
                b = fit(lsp, 1, trial["start"], trial["mustart"])
                trial["score"] = b[sname]
                trial["grad"] = L.T @ b[sname1]
                trial["dscore"] = float(np.sum(trial["grad"] * step))
                trial["scale_est"] = b["scale_est"]
                trial["dVkk"] = dvkk(b)
                counter += 1
                uconv_ind0 = np.abs(trial["grad"]) > score_scale * conv_tol * 20
                uconv_ind0[spind] = uconv_ind0[spind] | (np.abs(trial["dVkk"]) > score_scale * conv_tol * 20)
                uconv_ind0 = uconv_ind0 | uconv_ind
            uconv_ind = np.ones_like(uconv_ind)
            ilsp = lsp.copy()
        initial = dict(trial)
        initial["alpha"] = 0.0
    if trial is None:
        ct = "step failed"
        lsp = ilsp
        trial = initial
    elif i == max_step:
        ct = "iteration limit reached"
    else:
        ct = "full convergence"
    b = fit(lsp, 1, trial["start"], trial["mustart"])
    score = b[sname]
    grad = L.T @ b[sname1]
    b["dVkk"] = None
    ev, U = r_eigen(B)
    ind = ev > np.max(ev) * _EPS ** 0.9
    ev = ev.copy()
    ev[ind] = 1 / ev[ind]
    ev[~ind] = 0
    hess = U @ (ev[:, None] * U.T)
    for wmsg in b.get("warn") or []:
        warnings.warn(wmsg)
    return dict(score=score, lsp=lsp, lsp_full=L @ lsp + lsp0, grad=grad, hess=hess, iter=i,
                conv=ct, score_hist=np.array(score_hist), object=b)


def gam_outer(lsp, fscale, family, control, method, optimizer, criterion, scale, gamma, G,
              start=None):
    """Port of mgcv ``gam.outer`` (newton optimizer; no NCV/EFS yet)."""
    opt2 = optimizer[1] if len(optimizer) > 1 else "newton"
    if opt2 not in ("newton", "bfgs", "nlm", "optim"):
        raise ValueError("unknown outer optimization method.")
    lsp = np.asarray(lsp, dtype=float)
    if lsp.shape[0] == 0:
        opt2 = "no.sps"
    if optimizer[0] == "efs" and opt2 != "no.sps":
        raise NotImplementedError("the 'efs' optimizer is not supported yet")
    outer_info = None
    if opt2 in ("newton", "bfgs"):
        nt = control.newton
        if opt2 == "bfgs":
            bres = bfgs(lsp, G.X, G.y, G.Eb, G.UrS, G.L, G.lsp0, G.offset, G.U1, G.Mp, family, G.w,
                        control, gamma, scale, conv_tol=nt["conv_tol"], maxNstep=nt["maxNstep"],
                        maxSstep=nt["maxSstep"], maxHalf=nt["maxHalf"], printWarn=False,
                        scoreType=criterion, null_coef=G.null_coef, start=start,
                        pearson_extra=G.pearson_extra, dev_extra=G.dev_extra, n_true=G.n_true)
        else:
            bres = newton(lsp, G.X, G.y, G.Eb, G.UrS, G.L, G.lsp0, G.offset, G.U1, G.Mp, family,
                          G.w, control, gamma, scale, conv_tol=nt["conv_tol"],
                          maxNstep=nt["maxNstep"], maxSstep=nt["maxSstep"], maxHalf=nt["maxHalf"],
                          printWarn=False, scoreType=criterion, null_coef=G.null_coef, start=start,
                          pearson_extra=G.pearson_extra, dev_extra=G.dev_extra, n_true=G.n_true,
                          edge_correct=control.edge_correct)
        obj = bres["object"]
        obj["sp"] = np.exp(bres["lsp"])
        obj["gcv_ubre"] = bres["score"]
        outer_info = dict(conv=bres["conv"], iter=bres["iter"], grad=bres["grad"],
                          hess=bres["hess"], score_hist=bres["score_hist"])
    elif opt2 == "no.sps":
        L = G.L if G.L is not None else np.eye(0)
        lspf = (L @ lsp + G.lsp0) if G.L is not None else G.lsp0
        obj = gam_fit3(G.X, G.y, lspf, G.Eb, G.UrS, weights=G.w, start=start, offset=G.offset,
                       U1=G.U1, Mp=G.Mp, family=family, control=control, deriv=0, gamma=gamma,
                       scale=scale, printWarn=True, scoreType=criterion, null_coef=G.null_coef,
                       pearson_extra=G.pearson_extra, dev_extra=G.dev_extra, n_true=G.n_true)
        sname = _score_names(criterion)[1]
        obj["gcv_ubre"] = obj[sname]
        obj["sp"] = np.exp(lsp)
        for wmsg in obj.get("warn") or []:
            warnings.warn(wmsg)
    else:
        raise NotImplementedError(f"outer optimizer {opt2!r} not supported")
    obj["outer_info"] = outer_info
    if scale > 0:
        obj["scale_estimated"] = False
        obj["scale"] = scale
    else:
        obj["scale"] = obj["scale_est"]
        obj["scale_estimated"] = True
    obj["control"] = control
    obj["method"] = method
    mv = gam_fit3_post_proc(G.X, G.L, G.lsp0, G.S, G.off, obj, gamma,
                            outer_hess=None if outer_info is None else outer_info["hess"])
    obj.update(mv)
    obj["aic"] = obj["aic"] + 2 * float(np.sum(obj["edf"]))
    obj["nsdf"] = G.nsdf
    obj["sig2"] = obj["scale"]
    return obj
