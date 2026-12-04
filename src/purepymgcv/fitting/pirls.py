"""Penalized IRLS with derivatives of the smoothness selection criteria.

Ports mgcv ``gam.fit3``, ``gam.fit3.post.proc`` and ``Vb.corr``
(``gam.fit3.r``) plus ``dchol`` and ``vcorr`` (``mat.c``).

``gam_fit3`` fits the penalized GLM for given log smoothing parameters by
(full Newton or Fisher) penalized IRLS using the stable ``pls_fit1`` step,
then calls ``gdi1`` for the derivatives of the deviance, tr(A), the Pearson
statistic and log determinants, from which GCV/UBRE/GACV or (P-)REML/ML scores
and their gradient and Hessian w.r.t. the log smoothing parameters follow.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.linalg import solve_triangular

from ..linalg.lapack import chol, pqr, qr_R, r_eigen
from .gdi import gdi1, pls_fit1
from .reparam import gam_reparam

__all__ = ["gam_fit3", "gam_fit3_post_proc", "Fit3Result"]

_EPS = np.finfo(float).eps


class Fit3Result(dict):
    """Result of :func:`gam_fit3` (an mgcv-style list with attribute access)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


def _good_rows(x, good):
    """x[good] (mgcv's X[good, ]), without the n x p copy when every row is good. The
    callers do not modify the result."""
    return x if good.all() else x[good]


def gam_fit3(x, y, sp, Eb, UrS, weights=None, start=None, etastart=None, mustart=None,
             offset=None, U1=None, Mp=-1, family=None, control=None, intercept=True, deriv=2,
             gamma=1.0, scale=1.0, printWarn=True, scoreType="REML", null_coef=None,
             pearson_extra=0.0, dev_extra=0.0, n_true=-1):
    """Port of mgcv ``gam.fit3`` (exponential families; no NCV). Extended families are
    fitted by ``gam.fit4``, as in mgcv."""
    if family is not None and family.is_extended:
        from .pirls4 import gam_fit4

        return gam_fit4(x, y, sp, Eb, UrS, weights=weights, start=start, etastart=etastart,
                        mustart=mustart, offset=offset, U1=U1, Mp=Mp, family=family,
                        control=control, deriv=deriv, gamma=gamma, scale=scale,
                        scoreType=scoreType, null_coef=null_coef)
    if control is None:
        from ..control import gam_control

        control = gam_control()
    warn: list[str] = []
    fisher = family.link == family.canonical
    scale_known = scale > 0
    sp = np.asarray(sp, dtype=np.float64).ravel()
    if not scale_known and scoreType in ("REML", "ML", "EFS"):
        scale = math.exp(sp[-1])
        sp = sp[:-1]
    if deriv not in (0, 1, 2):
        raise ValueError("unsupported order of differentiation requested of gam.fit3")
    x = np.asarray(x, dtype=np.float64)
    nobs = y.shape[0] if np.ndim(y) == 1 else y.shape[0]
    nSp = sp.shape[0]
    deriv_sp = 0 if nSp == 0 else deriv
    rank_tol = _EPS * 100
    q = x.shape[1]
    if weights is None:
        weights = np.ones(nobs)
    if offset is None:
        offset = np.zeros(nobs)
    if null_coef is None:
        null_coef = np.zeros(q)
    if U1 is None:
        U1 = np.eye(q)
    if len(UrS):
        grderiv = 1 if scoreType == "EFS" else deriv * int(scoreType in ("REML", "ML", "P-REML", "P-ML"))
        rp = gam_reparam(UrS, sp, grderiv)
        T = np.eye(q)
        nq = rp["Qs"].shape[1]
        T[:nq, :nq] = rp["Qs"]
        T = U1 @ T
        null_coef = T.T @ null_coef
        if start is not None:
            start = T.T @ np.asarray(start, dtype=float)
        x = np.asfortranarray(x @ T)
        rS = [np.vstack([r, np.zeros((Mp, r.shape[1]))]) for r in rp["rS"]]
        Eb = Eb @ T
        Sr = np.hstack([rp["E"], np.zeros((rp["E"].shape[0], Mp))])
        St = np.zeros((q, q))
        St[: rp["S"].shape[0], : rp["S"].shape[1]] = rp["S"]
    else:
        grderiv = 0
        T = np.eye(q)
        St = np.zeros((q, q))
        Eb = np.zeros((0, q))
        Sr = np.zeros((0, q))
        rS = []
        rp = {"det": 0.0, "det1": np.zeros(0), "det2": np.zeros((0, 0)), "fixed_penalty": False}
    coef = np.zeros(q)
    if scoreType == "EFS":
        scoreType = "REML"
        deriv = 0
    conv = False
    n_true_eff = n_true if n_true > 0 else nobs
    nvars = q
    EMPTY = nvars == 0
    linkinv = family.linkinv
    dev_resids = family.dev_resids
    if mustart is None:
        ini = family.initialize(y, weights)
    else:
        mukeep = mustart
        ini = family.initialize(y, weights)
        ini.mustart = mukeep
    y = ini.y
    weights = ini.weights
    mustart = ini.mustart
    n_bin = ini.n
    strictly_additive = family.family == "gaussian" and family.link == "identity"
    D1 = D2 = P = P1 = P2 = trA = trA1 = trA2 = None
    GCV = GCV1 = GCV2 = GACV = GACV1 = GACV2 = UBRE = UBRE1 = UBRE2 = None
    REML = REML1 = REML2 = None
    REML_ml_pen = None
    iter_ = 0
    boundary = False
    reml_scale = np.nan
    db_drho = dw_drho = None
    dVkk = None
    rank_est = 0
    Kmat = None
    scale_est = None
    if EMPTY:
        eta = np.zeros(nobs) + offset
        mu = linkinv(eta)
        dev = float(np.sum(dev_resids(y, mu, weights)))
        w = weights * family.mu_eta(eta) ** 2 / family.variance(mu)
        residuals = (y - mu) / family.mu_eta(eta)
        good = np.ones(nobs, dtype=bool)
        boundary = conv = True
        coef = np.zeros(0)
        trA = 0.0
        GCV = nobs * dev / (nobs - gamma * trA) ** 2
        UBRE = dev / nobs - scale + 2 * gamma / nobs * trA
        scale_est = dev / (nobs - trA)
        rV = np.zeros((0, 0))
        wf = w
        z = None
    else:
        if etastart is not None:
            eta = np.asarray(etastart, dtype=float)
        elif start is not None:
            if len(start) != nvars:
                raise ValueError(f"Length of start should equal {nvars}")
            coefold = start
            eta = offset + x @ start
        else:
            eta = family.linkfun(mustart)
        mu = linkinv(eta)
        coefold = null_coef
        etaold = null_eta = x @ null_coef + offset
        old_pdev = float(np.sum(dev_resids(y, linkinv(null_eta), weights))) + float(null_coef @ St @ null_coef)
        ii = 0
        while not (family.validmu(mu) and family.valideta(eta)):
            ii += 1
            if ii > 20:
                raise ValueError("Can't find valid starting values: please specify some")
            if start is not None:
                start = start * 0.9 + coefold * 0.1
            eta = 0.9 * eta + 0.1 * etaold
            mu = linkinv(eta)
        for iter_ in range(1, control.maxit + 1):
            good = weights > 0
            var_val = family.variance(mu)
            varmu = var_val[good]
            if np.any(np.isnan(varmu)):
                raise ValueError("NAs in V(mu)")
            if np.any(varmu == 0):
                raise ValueError("0s in V(mu)")
            mu_eta_val = family.mu_eta(eta)
            if np.any(np.isnan(mu_eta_val[good])):
                raise ValueError("NAs in d(mu)/d(eta)")
            good = (weights > 0) & (mu_eta_val != 0)
            if not np.any(good):
                conv = False
                warn.append(f"gam.fit3 no observations informative at iteration {iter_}")
                break
            mevg = mu_eta_val[good]
            mug = mu[good]
            yg = y[good]
            weg = weights[good]
            var_mug = var_val[good]
            if fisher:
                z = (eta - offset)[good] + (yg - mug) / mevg
                w = (weg * mevg ** 2) / var_mug
            else:
                c = yg - mug
                alpha = 1 + c * (family.dvar(mug) / var_mug + family.d2link(mug) * mevg)
                alpha[alpha == 0] = _EPS
                z = (eta - offset)[good] + (yg - mug) / (mevg * alpha)
                w = weg * alpha * mevg ** 2 / var_mug
            xg = _good_rows(x, good)
            beta_new, eta_g, penalty, ok = pls_fit1(z, xg, w, w * z, Sr.copy(), Eb, rank_tol)
            if not fisher and not ok:
                z = (eta - offset)[good] + (yg - mug) / mevg
                w = (weg * mevg ** 2) / var_mug
                beta_new, eta_g, penalty, ok = pls_fit1(z, xg, w, w * z, Sr.copy(), Eb, rank_tol)
            start = beta_new
            eta = x @ start
            if np.any(~np.isfinite(start)):
                conv = False
                warn.append(f"gam.fit3 non-finite coefficients at iteration {iter_}")
                break
            eta = eta + offset
            mu = linkinv(eta)
            dev = float(np.sum(dev_resids(y, mu, weights)))
            boundary = False
            if not np.isfinite(dev):
                warn.append("gam.fit3 step size truncated due to divergence")
                ii = 1
                while not np.isfinite(dev):
                    if ii > control.maxit:
                        raise RuntimeError("inner loop 1; can't correct step size")
                    ii += 1
                    start = (start + coefold) / 2
                    eta = (eta + etaold) / 2
                    mu = linkinv(eta)
                    dev = float(np.sum(dev_resids(y, mu, weights)))
                boundary = True
                penalty = float(start @ St @ start)
            if not (family.valideta(eta) and family.validmu(mu)):
                warn.append("gam.fit3 step size truncated: out of bounds")
                ii = 1
                while not (family.valideta(eta) and family.validmu(mu)):
                    if ii > control.maxit:
                        raise RuntimeError("inner loop 2; can't correct step size")
                    ii += 1
                    start = (start + coefold) / 2
                    eta = (eta + etaold) / 2
                    mu = linkinv(eta)
                boundary = True
                penalty = float(start @ St @ start)
                dev = float(np.sum(dev_resids(y, mu, weights)))
            pdev = dev + penalty
            div_thresh = 10 * (0.1 + abs(old_pdev)) * _EPS ** 0.5
            if pdev - old_pdev > div_thresh:
                ii = 1
                if iter_ == 1:
                    etaold = null_eta
                    coefold = null_coef
                while pdev - old_pdev > div_thresh:
                    if ii > 100:
                        raise RuntimeError("inner loop 3; can't correct step size")
                    ii += 1
                    start = (start + coefold) / 2
                    eta = (eta + etaold) / 2
                    mu = linkinv(eta)
                    dev = float(np.sum(dev_resids(y, mu, weights)))
                    pdev = dev + float(start @ St @ start)
            if strictly_additive:
                conv = True
                coef = start
                break
            if abs(pdev - old_pdev) < control.epsilon * (abs(scale) + abs(pdev)):
                # x[good] (a C-ordered copy) rather than xg: keeps this product's BLAS
                # summation order, and so the convergence decision, unchanged
                grad = 2 * x[good].T @ (w * ((x @ start)[good] - z)) + 2 * St @ start
                if np.max(np.abs(grad)) > control.epsilon * (abs(pdev) + abs(scale)):
                    old_pdev = pdev
                    coef = coefold = start
                    etaold = eta
                else:
                    conv = True
                    coef = start
                    etaold = eta
                    break
            else:
                old_pdev = pdev
                coef = coefold = start
                etaold = eta
        wdr = dev_resids(y, mu, weights)
        dev = float(np.sum(wdr))
        good = weights > 0
        var_val = family.variance(mu)
        varmu = var_val[good]
        if np.any(np.isnan(varmu)):
            raise ValueError("NAs in V(mu)")
        if np.any(varmu == 0):
            raise ValueError("0s in V(mu)")
        mu_eta_val = family.mu_eta(eta)
        good = (weights > 0) & (mu_eta_val != 0)
        mevg = mu_eta_val[good]
        mug = mu[good]
        yg = y[good]
        weg = weights[good]
        var_mug = var_val[good]
        if fisher:
            z = (eta - offset)[good] + (yg - mug) / mevg
            w = (weg * mevg ** 2) / var_mug
            alpha = np.zeros(1)
            wf = np.zeros(1)
        else:
            c = yg - mug
            alpha = 1 + c * (family.dvar(mug) / var_mug + family.d2link(mug) * mevg)
            alpha[alpha == 0] = _EPS
            z = (eta - offset)[good] + (yg - mug) / (mevg * alpha)
            wf = weg * mevg ** 2 / var_mug
            w = wf * alpha
        g1 = 1 / mevg
        g2 = family.d2link(mug)
        g3 = family.d3link(mug)
        V = family.variance(mug)
        V1 = family.dvar(mug)
        V2 = family.d2var(mug)
        if fisher:
            g4 = np.zeros_like(mug)
            V3 = np.zeros_like(mug)
        else:
            g4 = family.d4link(mug)
            V3 = family.d3var(mug)
        g2 = g2 / g1
        g3 = g3 / g1
        g4 = g4 / g1
        V1 = V1 / V
        V2 = V2 / V
        V3 = V3 / V
        REMLi = 0
        remlInd = 1
        if scoreType in ("REML", "P-REML", "NCV"):
            REMLi = 1
            remlInd = 1
        elif scoreType in ("ML", "P-ML"):
            REMLi = -1
            remlInd = 0
        if REMLi == 0:
            rS_use = rS
        else:
            rS_use = rS  # (UrS columns = rS columns in the reparameterized space)
        if fisher:
            alpha_use = np.ones_like(z)
            wf_use = w
        else:
            alpha_use = alpha
            wf_use = wf
        oo = gdi1(_good_rows(x, good), Sr.copy(), Eb, rS_use, np.exp(sp), z, w, wf_use, alpha_use, mug, yg, weg,
                  g1, g2, g3, g4, V, V1, V2, V3, rank_tol, deriv_sp, REMLi, fisher, Mp)
        db_drho = oo["b1"] if deriv else None
        dw_drho = oo["w1"] if deriv else None
        rV = oo["rV"]
        Kmat = np.zeros((nobs, q))
        Kmat[good, :] = oo["K"]
        coef = oo["beta"]
        eta = x @ coef + offset
        mu = linkinv(eta)
        if not (family.validmu(mu) and family.valideta(eta)):
            coef = start
            eta = etaold
            mu = linkinv(eta)
        trA = oo["trA"]
        rank_est = oo["rank"]
        dVkk = oo["dVkk"]
        if control.scale_est in ("pearson", "fletcher", "Pearson", "Fletcher"):
            pearson = float(np.sum(weights * (y - mu) ** 2 / family.variance(mu)))
            scale_est = (pearson + dev_extra) / (n_true_eff - trA)
            if control.scale_est in ("fletcher", "Fletcher"):
                s_bar = max(-0.9, float(np.mean(family.dvar(mu) * (y - mu) / family.variance(mu))))
                if np.isfinite(s_bar):
                    scale_est = scale_est / (1 + s_bar)
        else:
            scale_est = (dev + dev_extra) / (n_true_eff - trA)
        if scoreType in ("REML", "ML"):
            ls = family.ls(y, weights, n_bin, scale) * n_true_eff / nobs
            Dp = dev + oo["bSb"] + dev_extra
            REML = (Dp / (2 * scale) - ls[0]) / gamma + oo["reml_penalty"] / 2 - rp["det"] / 2 \
                - remlInd * (Mp / 2 * (math.log(2 * math.pi * scale) - math.log(gamma)))
            REML_ml_pen = oo["bSb"] / (2 * scale * gamma) + oo["reml_penalty"] / 2 - rp["det"] / 2 \
                - remlInd * (Mp / 2 * (math.log(2 * math.pi * scale) - math.log(gamma)))
            if deriv:
                REML1 = oo["D1"] / (2 * scale * gamma) + oo["trA1"] / 2 - rp["det1"] / 2
                if deriv == 2:
                    REML2 = (oo["D2"] / (scale * gamma) + oo["trA2"] - rp["det2"]) / 2
                    if not np.all(np.isfinite(REML2)):
                        raise FloatingPointError(
                            "Non finite derivatives. Try decreasing fit tolerance! See `epsilon' in `gam.contol'")
            if not scale_known and deriv:
                dlr_dlphi = (-Dp / (2 * scale) - ls[1] * scale) / gamma - Mp / 2 * remlInd
                d2lr_d2lphi = (Dp / (2 * scale) - ls[2] * scale ** 2 - ls[1] * scale) / gamma
                d2lr_dspphi = -oo["D1"] / (2 * scale * gamma)
                REML1 = np.concatenate([REML1, [dlr_dlphi]])
                if deriv == 2:
                    REML2 = np.vstack([np.hstack([REML2, d2lr_dspphi[:, None]]),
                                       np.concatenate([d2lr_dspphi, [d2lr_d2lphi]])[None, :]])
            reml_scale = scale
        elif scoreType in ("P-REML", "P-ML"):
            reml_scale = phi = (oo["P0"] * (nobs - Mp) + pearson_extra) / (n_true_eff - Mp)
            P1x = oo["P1"] * (nobs - Mp) / (n_true_eff - Mp) if deriv else None
            P2x = oo["P2"] * (nobs - Mp) / (n_true_eff - Mp) if deriv == 2 else None
            ls = family.ls(y, weights, n_bin, phi) * n_true_eff / nobs
            Dp = dev + oo["bSb"] + dev_extra
            K = oo["reml_penalty"] / 2 - rp["det"] / 2
            REML = (Dp / (2 * phi) - ls[0]) + K - Mp / 2 * (math.log(2 * math.pi * phi)) * remlInd
            if deriv:
                phi1 = P1x
                Dp1 = oo["D1"]
                K1 = oo["trA1"] / 2 - rp["det1"] / 2
                REML1 = Dp1 / (2 * phi) - phi1 * (Dp / (2 * phi ** 2) + Mp / (2 * phi) * remlInd + ls[1]) + K1
                if deriv == 2:
                    phi2 = P2x
                    Dp2 = oo["D2"]
                    K2 = oo["trA2"] / 2 - rp["det2"] / 2
                    REML2 = (Dp2 / (2 * phi) - (np.outer(Dp1, phi1) + np.outer(phi1, Dp1)) / (2 * phi ** 2)
                             + (Dp / phi ** 3 - ls[2] + Mp / (2 * phi ** 2) * remlInd) * np.outer(phi1, phi1)
                             - (Dp / (2 * phi ** 2) + ls[1] + Mp / (2 * phi) * remlInd) * phi2 + K2)
        else:
            P = oo["P0"]
            delta = nobs - gamma * trA
            delta2 = delta * delta
            GCV = nobs * dev / delta2
            GACV = dev / nobs + P * 2 * gamma * trA / (delta * nobs)
            UBRE = dev / nobs - 2 * delta * scale / nobs + scale
            if deriv:
                trA1 = oo["trA1"]
                D1 = oo["D1"]
                P1 = oo["P1"]
                if not (np.all(np.isfinite(D1)) and np.all(np.isfinite(P1)) and np.all(np.isfinite(trA1))):
                    raise FloatingPointError(
                        "Non-finite derivatives. Try decreasing fit tolerance! See `epsilon' in `gam.contol'")
                delta3 = delta * delta2
                GCV1 = nobs * D1 / delta2 + 2 * nobs * dev * trA1 * gamma / delta3
                GACV1 = D1 / nobs + 2 * P / delta2 * trA1 + 2 * gamma * trA * P1 / (delta * nobs)
                UBRE1 = D1 / nobs + gamma * trA1 * 2 * scale / nobs
                if deriv == 2:
                    trA2 = oo["trA2"]
                    D2 = oo["D2"]
                    P2 = oo["P2"]
                    GCV2 = np.outer(trA1, D1)
                    GCV2 = ((GCV2 + GCV2.T) * gamma * 2 * nobs / delta3
                            + 6 * nobs * dev * np.outer(trA1, trA1) * gamma * gamma / (delta2 * delta2)
                            + nobs * D2 / delta2 + 2 * nobs * dev * gamma * trA2 / delta3)
                    GACV2 = (D2 / nobs + np.outer(trA1, trA1) * 4 * P / delta3
                             + 2 * P * trA2 / delta2 + 2 * np.outer(trA1, P1) / delta2
                             + 2 * np.outer(P1, trA1) * (1 / (delta * nobs) + trA / (nobs * delta2))
                             + 2 * trA * P2 / (delta * nobs))
                    GACV2 = (GACV2 + GACV2.T) * 0.5
                    UBRE2 = D2 / nobs + 2 * gamma * trA2 * scale / nobs
        if not conv:
            warn.append("gam.fit3 algorithm did not converge")
        if boundary:
            warn.append("gam.fit3 algorithm stopped at boundary value")
        eps = 10 * _EPS
        if printWarn and family.family == "binomial":
            if np.any(mu > 1 - eps) or np.any(mu < eps):
                warn.append("gam.fit3 fitted probabilities numerically 0 or 1 occurred")
        if printWarn and family.family == "poisson":
            if np.any(mu < eps):
                warn.append("gam.fit3 fitted rates numerically 0 occurred")
        residuals = np.full(nobs, np.nan)
        residuals[good] = z - (eta - offset)[good]
        coef = T @ coef
        rV = T @ rV
    wt = np.zeros(nobs)
    ww = np.zeros(nobs)
    if EMPTY:
        wt = w
        ww = w
    elif fisher:
        wt[good] = w
        ww = wt.copy()
    else:
        wt[good] = wf
        ww[good] = w
    if deriv and db_drho is not None:
        db_drho = T @ db_drho
        if dw_drho is not None and dw_drho.shape[0] != nobs:
            w1 = dw_drho
            dw_drho = np.zeros((nobs, w1.shape[1]))
            dw_drho[good, :] = w1
    sumw = float(np.sum(weights))
    wtdmu = float(np.sum(weights * y)) / sumw if intercept else linkinv(offset)
    nulldev = float(np.sum(dev_resids(y, wtdmu, weights)))
    n_ok = nobs - int(np.sum(weights == 0))
    nulldf = n_ok - int(bool(intercept))
    if scale_known:
        dev1 = scale * sumw
    elif family.family == "gaussian":
        dev1 = dev
    elif np.isnan(reml_scale):
        dev1 = scale_est * sumw
    else:
        dev1 = reml_scale * sumw
    aic_model = family.aic(y, n_bin, mu, weights, dev1)
    return Fit3Result(
        coefficients=coef, residuals=residuals, fitted_values=mu, family=family,
        linear_predictors=eta, deviance=dev, null_deviance=nulldev, iter=iter_, weights=wt,
        working_weights=ww, prior_weights=weights, z=z, df_null=nulldf, y=y, converged=conv,
        boundary=boundary, D1=D1, D2=D2, P=P, P1=P1, P2=P2, trA=trA, trA1=trA1, trA2=trA2,
        GCV=GCV, GCV1=GCV1, GCV2=GCV2, GACV=GACV, GACV1=GACV1, GACV2=GACV2, UBRE=UBRE,
        UBRE1=UBRE1, UBRE2=UBRE2, REML=REML, REML1=REML1, REML2=REML2, REML_ml_pen=REML_ml_pen,
        rV=rV, db_drho=db_drho,
        dw_drho=dw_drho, dVkk=dVkk, ldetS1=rp["det1"] if grderiv else 0, scale_est=scale_est,
        reml_scale=reml_scale, aic=aic_model, rank=rank_est, K=Kmat, warn=warn, n=n_bin,
    )


# ------------------------------------------------------------- post processing


def dchol(dA: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Derivative of the Cholesky factor R (R'R = A) given dA (``dchol``)."""
    p = R.shape[0]
    dR = np.zeros((p, p))
    for i in range(p):
        for j in range(i, p):
            x = float(R[:i, i] @ dR[:i, j] + R[:i, j] @ dR[:i, i])
            if j > i:
                dR[i, j] = (dA[i, j] - x - R[i, j] * dR[i, i]) / R[i, i]
            else:
                dR[i, j] = (dA[i, j] - x) * 0.5 / R[i, i]
    return dR


def vcorr(dR: list, Vr: np.ndarray, trans: bool = True) -> np.ndarray:
    """cov(sum_k op(dR_k) z r_k), z~N(0,I), r~N(0,Vr) (``vcorr``)."""
    M = len(dR)
    p = dR[0].shape[0]
    D = np.stack(dR)  # M x p x p
    if trans:
        D = np.transpose(D, (0, 2, 1))
    T = np.einsum("kl,kij->lij", Vr, D)
    Vb = np.einsum("lij,lmj->im", T, D)
    _ = (M, p)
    return (Vb + Vb.T) / 2


def vb_corr(X, L, lsp0, S, off, dw, w, rho, Vr, nth=0, scale_est=False):
    """Port of mgcv ``Vb.corr`` (with ``w=None``: X is the root Hessian)."""
    M = len(off)
    rho = np.asarray(rho, dtype=float)
    if scale_est:
        rho = rho[:-1]
        if L is not None:
            L = L[:-1, :-1]
        Vr = Vr[:-1, :-1]
    if lsp0 is None:
        lsp0 = np.zeros(len(rho) if L is None else L.shape[0])
    if L is None:
        lam = np.exp(rho + lsp0[: len(rho)])
    else:
        lam = np.exp(L @ rho + lsp0[: L.shape[0]])
    H = X.T @ X if w is None else X.T @ (w[:, None] * X)
    for i in range(M):
        ind = slice(off[i] - 1, off[i] - 1 + S[i].shape[1])
        H[ind, ind] += lam[i + nth] * S[i]
    try:
        R = chol(H)
    except np.linalg.LinAlgError:
        return 0
    dH = []
    for i in range(len(lam)):
        Hi = np.zeros_like(H) if w is None else X.T @ (dw[:, i][:, None] * X)
        if i >= nth:
            ind = slice(off[i - nth] - 1, off[i - nth] - 1 + S[i - nth].shape[1])
            Hi[ind, ind] += lam[i] * S[i - nth]
        dH.append(Hi)
    if L is not None:
        dH1 = dH
        dH = []
        for j in range(len(rho)):
            acc = None
            for i in range(L.shape[0]):
                if L[i, j] != 0.0:
                    acc = dH1[i] * L[i, j] if acc is None else acc + dH1[i] * L[i, j]
            dH.append(acc if acc is not None else np.zeros_like(H))
    if len(dH) == 0:
        return 0
    dR = [dchol(dHi, R) for dHi in dH]
    out = []
    for dRi in dR:
        # -R^{-1} dR R^{-1}
        a = solve_triangular(R, dRi, lower=False)
        b = solve_triangular(R, a.T, lower=False, trans="T")
        out.append(-b.T)
    return vcorr(out, Vr, False)


def gam_fit3_post_proc(X, L, lsp0, S, off, obj, gamma, outer_hess=None):
    """Port of mgcv ``gam.fit3.post.proc``: Vp, Ve, edf, edf1, edf2, Vc, hat, F, R."""
    scale = obj["scale_est"] if obj["scale_estimated"] else obj["scale"]
    rV = obj["rV"]
    Vb = rV @ rV.T * scale
    PKt = rV @ obj["K"].T
    sw = np.sqrt(obj["weights"])
    F = PKt @ (sw[:, None] * X)
    edf = np.diag(F).copy()
    edf1 = 2 * edf - np.sum(F.T * F, axis=1)
    Ve = F @ Vb
    hat = np.sum(obj["K"] * obj["K"], axis=1)
    WX = sw[:, None] * X
    qr, tau, piv = pqr(WX)
    Rp = qr_R(qr, rows=min(WX.shape))
    R = np.empty_like(Rp)
    R[:, piv] = Rp
    V_sp = edf2 = Vc = None
    if not np.isnan(obj.get("reml_scale", np.nan)) and obj.get("db_drho") is not None and outer_hess is not None:
        db_drho = obj["db_drho"]
        dw_drho = obj["dw_drho"]
        lsp = np.log(obj["sp"])
        M = db_drho.shape[1]
        if L is not None:
            db_drho = db_drho @ L[:M, :]
            M = db_drho.shape[1]
        hess = outer_hess
        vals, vecs = r_eigen(hess)
        d = vals.copy()
        ind = d <= 0
        d[ind] = 0
        d[~ind] = 1 / np.sqrt(d[~ind])
        rVs = (d[:, None] * vecs.T)[:, :M]
        Vc = (rVs @ db_drho.T).T @ (rVs @ db_drho.T)
        d = vals.copy()
        d[ind] = 0
        d = 1 / np.sqrt(d + 1 / 10)
        Vr = (d[:, None] * vecs.T).T @ (d[:, None] * vecs.T)
        nth = getattr(obj["family"], "n_theta", 0) if obj["family"].is_extended else 0
        drop_scale = obj["scale_estimated"] and obj["method"] not in ("P-REML", "P-ML")
        Vc2 = vb_corr(R, L, lsp0, S, off, dw_drho, None, lsp, Vr, nth, drop_scale)
        Vc2 = scale * Vc2
        Vc = Vb + Vc + Vc2
        edf2 = np.sum(Vc * (R.T @ R), axis=1) / scale
        if np.sum(edf2) > np.sum(edf1):
            edf2 = edf1
        V_sp = Vr
    return dict(Vp=Vb, Ve=Ve, V_sp=V_sp, edf=edf, edf1=edf1, edf2=edf2, hat=hat, F=F, R=R, Vc=Vc)


_ = warnings
