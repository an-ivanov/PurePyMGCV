"""Smoothness selection driver: ports of mgcv ``estimate.gam`` and ``am.fit``
(``mgcv.r``) for exponential family models.
"""

from __future__ import annotations

import math
import warnings

import numpy as np

from ..linalg.lapack import mroot
from .outer import gam_outer
from .reparam import mini_roots, total_penalty_space
from .setup import get_null_coef, initial_spg

__all__ = ["estimate_gam", "am_fit"]

_EPS = np.finfo(float).eps

METHODS = ("GCV.Cp", "GACV.Cp", "REML", "P-REML", "ML", "P-ML", "NCV")


def am_fit(G, control, gamma=1.0):
    """Port of mgcv ``am.fit``: Gaussian identity additive model by ``magic``."""
    from .magic import magic, magic_post_proc

    family = G.family
    intercept = G.intercept
    nobs = G.y.shape[0]
    y = G.y
    X = G.X
    if X.shape[1] == 0:
        raise ValueError("Model seems to contain no terms")
    weights = G.w
    n_score = int(np.sum(weights != 0))
    offset = G.offset
    scale = G.sig2
    msp = G.sp
    magic_control = dict(tol=G.conv_tol, step_half=G.max_half, rank_tol=control.rank_tol)
    good = weights > 0
    yg = y[good] - offset[good]
    Xg = X[good]
    wg = np.sqrt(weights[good])
    mr = magic(yg, Xg, msp, G.S, G.off, L=G.L, lsp0=G.lsp0, rank=G.rank, H=G.H,
               C=np.zeros((0, X.shape[1])), w=wg, gamma=gamma, scale=G.sig2, gcv=G.sig2 < 0,
               ridge_parameter=control.irls_reg, control=magic_control, n_score=n_score)
    coef = mr["b"]
    msp = mr["sp"]
    sig2 = mr["scale"]
    gcv_ubre = mr["score"]
    if np.any(~np.isfinite(coef)):
        warnings.warn("Non-finite coefficients at iteration")
    mu = eta = X @ coef + offset
    dev = float(np.sum(family.dev_resids(y, mu, weights)))
    residuals = np.full(nobs, np.nan)
    residuals[good] = yg - (mu - offset)[good]
    wtdmu = float(np.sum(weights * y)) / float(np.sum(weights)) if intercept else offset
    nulldev = float(np.sum(family.dev_resids(y, wtdmu, weights)))
    n_ok = nobs - int(np.sum(weights == 0))
    nulldf = n_ok - int(bool(intercept))
    mv = magic_post_proc(Xg, mr, w=wg ** 2)
    edf = mv["edf"]
    dev1 = scale * float(np.sum(weights)) if scale > 0 else dev
    aic_model = family.aic(y, np.ones(nobs), mu, weights, dev1) + 2 * float(np.sum(edf))
    if scale < 0:
        gcv_ubre_dev = n_score * dev / (n_score - gamma * float(np.sum(edf))) ** 2
    else:
        gcv_ubre_dev = dev / n_score + 2 * gamma * float(np.sum(edf)) / n_score - sig2
    return dict(coefficients=np.asarray(coef), residuals=residuals, fitted_values=mu, family=family,
                linear_predictors=eta, deviance=dev, null_deviance=nulldev, iter=1,
                weights=weights.copy(), prior_weights=weights, df_null=nulldf, y=y, converged=True,
                sig2=sig2, edf=edf, edf1=mv["edf1"], hat=mv["hat"], R=mr["R"], boundary=False,
                sp=msp, nsdf=G.nsdf, Ve=mv["Ve"], Vp=mv["Vb"], rV=mr["rV"], mgcv_conv=mr["gcv_info"],
                gcv_ubre=gcv_ubre, aic=aic_model, rank=mr["gcv_info"]["rank"],
                gcv_ubre_dev=gcv_ubre_dev, scale_estimated=scale < 0, scale=sig2, F=mv.get("F"),
                edf2=None, Vc=None, outer_info=None)


def _glm_null_deviance(y, offset, family, weights, control):
    """Deviance of ``glm(y ~ offset(offset))`` (intercept only with offset)."""
    ini = family.initialize(y, weights)
    yy = ini.y
    w = ini.weights
    eta = family.linkfun(ini.mustart)
    beta = 0.0
    dev_old = np.inf
    for _ in range(100):
        mu = family.linkinv(eta)
        mev = family.mu_eta(eta)
        z = eta - offset + (yy - mu) / mev
        ww = w * mev ** 2 / family.variance(mu)
        beta = float(np.sum(ww * z) / np.sum(ww))
        eta = beta + offset
        mu = family.linkinv(eta)
        dev = float(np.sum(family.dev_resids(yy, mu, w)))
        if abs(dev - dev_old) / (abs(dev) + 0.1) < 1e-8:
            break
        dev_old = dev
    return dev


def estimate_gam(G, method, optimizer, control, in_out=None, scale=0.0, gamma=1.0, start=None):
    """Port of mgcv ``estimate.gam`` (exponential and extended families, no NCV)."""
    if method in ("QNCV", "NCV"):
        raise NotImplementedError("NCV smoothness selection is not supported yet")
    extended = G.family.is_extended
    if extended and method not in ("REML", "ML", "NCV"):
        method = "REML"
    if optimizer[0] not in ("outer", "efs"):
        raise ValueError("unknown optimizer")
    if optimizer[0] == "efs":
        method = "REML"
    if method not in METHODS:
        raise ValueError("unknown smoothness selection criterion")
    family = G.family
    G.rS = mini_roots(G.S, G.off, G.X.shape[1], G.rank)
    reml = method in ("REML", "P-REML", "ML", "P-ML", "NCV")
    Ssp = total_penalty_space(G.S, G.H, G.off, G.X.shape[1])
    G.Eb = Ssp["E"]
    G.U1 = np.hstack([Ssp["Y"], Ssp["Z"]])
    G.Mp = Ssp["Z"].shape[1]
    G.UrS = [Ssp["Y"].T @ r for r in G.rS]
    if G.H is not None:
        G.UrS.append(Ssp["Y"].T @ mroot(G.H))
    outer_looping = (not G.am) or reml or method == "GACV.Cp"
    fam_name = family.family
    if scale == 0:
        G.sig2 = 1.0 if fam_name in ("binomial", "poisson") else -1.0
    else:
        G.sig2 = scale
    if reml:
        criterion = method
        if fam_name in ("binomial", "poisson"):
            scale = 1.0
        if extended and scale <= 0:
            scale = 1.0 if family.ext_scale is None else family.ext_scale
    else:
        if scale == 0:
            scale = 1.0 if fam_name in ("binomial", "poisson") else -1.0
        if scale > 0:
            criterion = "UBRE"
        else:
            criterion = "GCV" if method == "GCV.Cp" else "GACV"
    if scale > 0:
        if method == "P-ML":
            criterion = method = "ML"
        elif method == "P-REML":
            criterion = method = "REML"
    if extended and family.preinitialize is not None:  # usually initializes theta (and y)
        pini = family.preinitialize(G.y)
        if pini.get("family") is not None:
            G.family = family = pini["family"]
        if pini.get("Theta") is not None:
            family.put_theta(pini["Theta"])
        if pini.get("y") is not None:
            G.y = pini["y"]
    if len(G.sp) > 0:
        lsp2 = np.log(initial_spg(G.X, G.y, G.w, family, G.S, G.rank, G.off, offset=G.offset,
                                  L=G.L, lsp0=G.lsp0, E=G.Eb))
    else:
        lsp2 = np.zeros(0)
    if not outer_looping:
        obj = am_fit(G, control, gamma)
        lsp = np.log(obj["sp"]) if len(obj["sp"]) else np.zeros(0)
        obj["method"] = criterion
    else:
        if in_out is not None:
            if in_out.get("sp") is None or in_out.get("scale") is None or \
                    len(in_out["sp"]) != len(G.sp):
                raise ValueError("in.out incorrect: see documentation")
            lsp = np.log(np.asarray(in_out["sp"], dtype=float))
        else:
            lsp = lsp2
        null_coef, null_scale = get_null_coef(G)
        scale_as_sp = criterion in ("REML", "ML") and scale <= 0
        if scale_as_sp:
            log_scale = math.log(null_scale / 10) if in_out is None else math.log(in_out["scale"])
            lsp = np.concatenate([lsp, [log_scale]])
            if G.L is not None:
                L = G.L
                G.L = np.block([[L, np.zeros((L.shape[0], 1))],
                                [np.zeros((1, L.shape[1])), np.ones((1, 1))]])
            if G.lsp0 is not None:
                G.lsp0 = np.concatenate([G.lsp0, [0.0]])
        nth = 0
        if extended and family.n_theta > 0:  # family parameters go first in lsp
            th0 = family.get_theta()
            nth = th0.shape[0]
            lsp = np.concatenate([th0, lsp])
            if G.L is not None and nth > 0:
                L = G.L
                G.L = np.block([[np.eye(nth), np.zeros((nth, L.shape[1]))],
                                [np.zeros((L.shape[0], nth)), L]])
            if G.lsp0 is not None:
                G.lsp0 = np.concatenate([th0 * 0, G.lsp0])
        G.null_coef = null_coef
        obj = gam_outer(lsp, null_scale, family, control, method, optimizer, criterion, scale,
                        gamma, G, start=start)
        # mgcv: attr(REML, "ml.pen") (used by bam to report the actual RE/ML score)
        obj["ml_pen"] = obj.get("REML_ml_pen") if criterion in ("REML", "ML") else None
        if scale_as_sp:
            obj["sp"] = obj["sp"][:-1]
            if G.L is not None:
                G.L = G.L[:-1, :-1]
            G.lsp0 = G.lsp0[:-1]
        if nth > 0:  # drop the theta parameters
            obj["sp"] = obj["sp"][nth:]
            if G.L is not None:
                G.L = G.L[nth:, nth:]
            if G.lsp0 is not None:
                G.lsp0 = G.lsp0[nth:]
        obj["method"] = criterion
    if not extended and G.intercept and np.any(G.offset != 0):
        obj["null_deviance"] = _glm_null_deviance(obj["y"], G.offset, obj["family"],
                                                  obj["prior_weights"], control)
    if extended:  # the family may relabel itself and correct the (null) deviance
        posr = obj["family"].postproc(G.y, obj["prior_weights"], obj["fitted_values"],
                                      obj["linear_predictors"], G.offset, G.intercept)
        if posr.get("family") is not None:
            obj["family"].family = posr["family"]
        if posr.get("deviance") is not None:
            obj["deviance"] = posr["deviance"]
        if posr.get("null_deviance") is not None:
            obj["null_deviance"] = posr["null_deviance"]
    return obj


_ = _EPS
