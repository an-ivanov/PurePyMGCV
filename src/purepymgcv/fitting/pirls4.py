"""Newton P-IRLS for extended families: port of mgcv ``gam.fit4`` and ``dDeta``
(``gam.fit4.r``, mgcv 1.9-5).

Extended families (``families.extended``) supply derivatives of the deviance w.r.t. mu
and their parameters theta; ``dDeta`` turns them into derivatives w.r.t. the linear
predictor. ``gam_fit4`` fits the model by penalized Newton iterations at given theta and
log smoothing parameters, then calls ``gdi2`` for the (RE)ML score and its derivatives
w.r.t. [theta, log sp] (and log scale, if estimated).
"""

from __future__ import annotations

import math
import sys

import numpy as np

from .gdi import gdi2, pls_fit1
from .pirls import Fit3Result, _good_rows
from .reparam import gam_reparam

__all__ = ["dDeta", "gam_fit4"]

_EPS = sys.float_info.epsilon
_XMIN = sys.float_info.min


def _rowmul(a, v):
    """a * v by rows (``a`` an n-vector or an n by k matrix), as R's recycling does."""
    a = np.asarray(a, dtype=float)
    return a * v[:, None] if a.ndim == 2 else a * v


def _finite_rows(a):
    a = np.asarray(a, dtype=float)
    return np.isfinite(a.sum(axis=1)) if a.ndim == 2 else np.isfinite(a)


def dDeta(y, mu, wt, theta, fam, deriv=0) -> dict:
    """Derivatives of the deviance w.r.t. eta (and theta) from the family's derivatives
    w.r.t. mu, using the link derivative ratios g2g = g''/g'^2 etc. (mgcv ``dDeta``)."""
    r = fam.Dd(y, mu, theta, wt, level=deriv)
    with np.errstate(divide="ignore", invalid="ignore"):  # 0/0 etc. give NaN silently, as in R
        return _dDeta(r, mu, theta, fam, deriv)


def _dDeta(r, mu, theta, fam, deriv):
    d = dict(Deta=0, Dth=0, Dth2=0, Deta2=0, EDeta2=0, Detath=0, Deta3=0, Deta2th=0, Detath2=0,
             Deta4=0, Deta3th=0, Deta2th2=0)
    if fam.link == "identity":  # no transformation needed
        d["Deta"] = r["Dmu"]
        d["Deta2"] = r["Dmu2"]
        d["EDeta2"] = r["EDmu2"]
        d["Deta_Deta2"] = r["Dmu"] / r["Dmu2"]
        d["Deta_EDeta2"] = r["Dmu"] / r["EDmu2"]
        if deriv > 0:
            d["Dth"] = r.get("Dth", 0)
            d["Detath"] = r.get("Dmuth", 0)
            d["Deta3"] = r["Dmu3"]
            d["Deta2th"] = r.get("Dmu2th", 0)
            d["EDeta2th"] = r.get("EDmu2th")
            d["EDeta3"] = r.get("EDmu3")
        if deriv > 1:
            d["Deta4"] = r["Dmu4"]
            d["Dth2"] = r.get("Dth2", 0)
            d["Detath2"] = r.get("Dmuth2", 0)
            d["Deta2th2"] = r.get("Dmu2th2", 0)
            d["Deta3th"] = r.get("Dmu3th", 0)
    else:
        ig1 = fam.mu_eta(fam.linkfun(mu))
        ig12 = ig1 ** 2
        g2g = fam.g2g(mu)
        d["Deta"] = r["Dmu"] * ig1
        d["Deta2"] = r["Dmu2"] * ig12 - r["Dmu"] * g2g * ig1
        d["EDeta2"] = r["EDmu2"] * ig12
        d["Deta_Deta2"] = r["Dmu"] / (r["Dmu2"] * ig1 - r["Dmu"] * g2g)
        d["Deta_EDeta2"] = r["Dmu"] / (r["EDmu2"] * ig1)
        if deriv > 0:
            ig13 = ig12 * ig1
            d["Dth"] = r.get("Dth", 0)
            d["Detath"] = _rowmul(r["Dmuth"], ig1) if "Dmuth" in r else 0
            g3g = fam.g3g(mu)
            d["Deta3"] = r["Dmu3"] * ig13 - 3 * r["Dmu2"] * g2g * ig12 + r["Dmu"] * (3 * g2g ** 2 - g3g) * ig1
            if r.get("EDmu3") is not None:
                d["EDeta3"] = r["EDmu3"] * ig13 - 3 * r["EDmu2"] * g2g * ig12
            if "Dmu2th" in r:
                d["Deta2th"] = _rowmul(r["Dmu2th"], ig12) - _rowmul(r["Dmuth"], g2g * ig1)
            if r.get("EDmu2th") is not None:
                d["EDeta2th"] = _rowmul(r["EDmu2th"], ig12)
        if deriv > 1:
            g4g = fam.g4g(mu)
            d["Deta4"] = (ig12 ** 2 * r["Dmu4"] - 6 * r["Dmu3"] * ig13 * g2g
                          + r["Dmu2"] * (15 * g2g ** 2 - 4 * g3g) * ig12
                          - r["Dmu"] * (15 * g2g ** 3 - 10 * g2g * g3g + g4g) * ig1)
            d["Dth2"] = r.get("Dth2", 0)
            if "Dmuth2" in r:
                d["Detath2"] = _rowmul(r["Dmuth2"], ig1)
                d["Deta2th2"] = _rowmul(r["Dmu2th2"], ig12) - _rowmul(r["Dmuth2"], g2g * ig1)
                d["Deta3th"] = (_rowmul(r["Dmu3th"], ig13) - _rowmul(r["Dmu2th"], 3 * g2g * ig12)
                                + _rowmul(r["Dmuth"], (3 * g2g ** 2 - g3g) * ig1))
    good = np.isfinite(d["Deta"]) & np.isfinite(d["Deta2"])
    if deriv > 0:
        nth = len(np.atleast_1d(theta))
        good = good & np.isfinite(d["Deta3"])
        if nth > 0:
            good = good & _finite_rows(d["Dth"]) & _finite_rows(d["Detath"]) & _finite_rows(d["Deta2th"])
        if deriv > 1:
            good = good & np.isfinite(d["Deta4"])
            if nth > 0:
                good = (good & _finite_rows(d["Dth2"]) & _finite_rows(d["Detath2"])
                        & _finite_rows(d["Deta2th2"]) & _finite_rows(d["Deta3th"]))
    d["good"] = good
    return d


def _take(a, good):
    """Rows ``good`` of a derivative array (vector or matrix); scalars pass through."""
    a = np.asarray(a)
    return a[good] if a.ndim >= 1 and a.shape[0] == good.shape[0] else a


def gam_fit4(x, y, sp, Eb, UrS, weights=None, start=None, etastart=None, mustart=None,
             offset=None, U1=None, Mp=-1, family=None, control=None, deriv=2, gamma=1.0,
             scale=1.0, scoreType="REML", null_coef=None, **_):
    """Port of mgcv ``gam.fit4`` (REML and ML).

    ``sp`` holds the family's free theta parameters, then the log smoothing parameters,
    then the log scale parameter if ``scale <= 0``.
    """
    if scoreType not in ("REML", "ML"):
        raise NotImplementedError(f"scoreType {scoreType!r} is not supported for extended families")
    if control is None:
        from ..control import gam_control

        control = gam_control()
    warn: list[str] = []
    sp = np.asarray(sp, dtype=np.float64).ravel()
    if family.n_theta > 0:  # free family parameters come first
        theta = sp[: family.n_theta].copy()
        family.put_theta(theta)
        sp = sp[family.n_theta:]
    else:
        theta = family.get_theta()
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    if scale > 0:
        scale_known = True
    else:  # trial log scale is the final element of sp
        scale_known = False
        scale = math.exp(sp[-1])
        sp = sp[:-1]
    x = np.asarray(x, dtype=np.float64)
    nSp = sp.shape[0]
    rank_tol = _EPS * 100
    nobs, q = x.shape
    if null_coef is None:
        null_coef = np.zeros(q)
    if U1 is None:
        U1 = np.eye(q)
    if len(UrS):  # stable re-parameterization
        grderiv = deriv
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
    if q == 0:
        raise ValueError("emtpy models not available")
    if weights is None:
        weights = np.ones(nobs)
    if offset is None:
        offset = np.zeros(nobs)
    weights = np.asarray(weights, dtype=float)
    offset = np.asarray(offset, dtype=float)
    linkinv = family.linkinv
    dev_resids = family.dev_resids
    null_eta = x @ null_coef + offset
    mukeep = None if mustart is None else np.asarray(mustart, dtype=float)
    ini = family.initialize(y, weights)
    y = ini.y
    mustart = ini.mustart
    old_pdev = float(np.sum(dev_resids(y, linkinv(null_eta), weights, theta))) + float(null_coef @ St @ null_coef)
    if start is not None:  # check it is at least better than null.coef
        pdev = float(np.sum(dev_resids(y, linkinv(x @ start + offset), weights, theta))) + float(start @ St @ start)
        if pdev > old_pdev:
            start = mukeep = etastart = None
    coefold = null_coef
    etaold = x @ coefold + offset
    if mukeep is not None:
        mustart = mukeep
    if etastart is not None:
        eta = np.asarray(etastart, dtype=float)
    elif start is not None:
        coefold = start
        etaold = offset + x @ start
        eta = etaold
    else:
        eta = family.linkfun(mustart)
    mu = linkinv(eta)
    conv = boundary = False
    dd = dDeta(y, mu, weights, theta, family, 0)
    w = dd["Deta2"] * 0.5
    wz = w * (eta - offset) - 0.5 * dd["Deta"]
    z = (eta - offset) - dd["Deta_Deta2"]
    good = np.isfinite(z) & np.isfinite(w)
    coef = coefold
    dev = penalty = np.nan
    iter_ = 0
    for iter_ in range(1, control.maxit + 1):  # main fitting iteration
        if np.any(~good):
            use_wy = True
            good = np.isfinite(w) & np.isfinite(wz)
            z = np.where(np.isfinite(z), z, 0.0)
        else:
            use_wy = family.use_wz
        if not np.any(good):
            raise ValueError("no good data in iteration")
        beta, _, penalty, posdef = pls_fit1(z[good], _good_rows(x, good), w[good], wz[good],
                                            Sr.copy(), Eb, rank_tol, use_wy)
        if not posdef:  # indefinite: positive weights for this step
            good = np.isfinite(dd["Deta2"])
            good[good] = dd["Deta2"][good] > 0
            w = np.where(good, w, 0.0)
            wz = w * (eta - offset) - 0.5 * dd["Deta"]
            z = (eta - offset) - dd["Deta_Deta2"]
            good = np.isfinite(z) & np.isfinite(w)
            if np.any(~good):
                use_wy = True
                good = np.isfinite(w) & np.isfinite(wz)
                z = np.where(np.isfinite(z), z, 0.0)
            else:
                use_wy = family.use_wz
            beta, _, penalty, _ok = pls_fit1(z[good], _good_rows(x, good), w[good], wz[good],
                                             Sr.copy(), Eb, rank_tol, use_wy)
        start = beta
        eta = x @ start
        if np.any(~np.isfinite(start)):
            warn.append(f" gam.fit4 non-finite coefficients at iteration  {iter_}")
            return Fit3Result(REML=np.nan, warn=warn)
        eta = eta + offset
        mu = linkinv(eta)
        dev = float(np.sum(dev_resids(y, mu, weights, theta)))
        if not np.isfinite(dev):  # step halve under non-finite deviance
            if coefold is None:
                coefold = null_coef
                etaold = null_eta
            ii = 1
            while not np.isfinite(dev):
                if ii > control.maxit:
                    raise RuntimeError("inner loop 1; can't correct step size")
                ii += 1
                start = (start + coefold) / 2
                eta = (eta + etaold) / 2
                mu = linkinv(eta)
                dev = float(np.sum(dev_resids(y, mu, weights, theta)))
            boundary = True
            penalty = float(start @ St @ start)
        if not (family.valideta(eta) and family.validmu(mu)):  # step halve into the valid region
            ii = 1
            while not (family.valideta(eta) and family.validmu(mu)):
                if ii > control.maxit:
                    raise RuntimeError("inner loop 2; can't correct step size")
                ii += 1
                start = (start + coefold) / 2
                eta = (eta + etaold) / 2
                mu = linkinv(eta)
            boundary = True
            dev = float(np.sum(dev_resids(y, mu, weights, theta)))
            penalty = float(start @ St @ start)
        pdev = dev + penalty
        div_thresh = 10 * (0.1 + abs(old_pdev)) * _EPS ** 0.5
        if pdev - old_pdev > div_thresh:  # diverging: step halve
            ii = 1
            if iter_ == 1:  # immediate divergence: shrink towards zero
                etaold = null_eta
                coefold = null_coef
            while pdev - old_pdev > div_thresh:
                if ii > 100:
                    raise RuntimeError("inner loop 3; can't correct step size")
                ii += 1
                start = (start + coefold) / 2
                eta = (eta + etaold) / 2
                mu = linkinv(eta)
                dev = float(np.sum(dev_resids(y, mu, weights, theta)))
                penalty = float(start @ St @ start)
                pdev = dev + penalty
        dd = dDeta(y, mu, weights, theta, family, 0)  # new weights and pseudodata
        w = dd["Deta2"] * 0.5
        wz = w * (eta - offset) - 0.5 * dd["Deta"]
        z = (eta - offset) - dd["Deta_Deta2"]
        good = np.isfinite(z) & np.isfinite(w)
        if posdef and abs(pdev - old_pdev) / (0.1 + abs(pdev)) < control.epsilon:
            # check that the coefficients have converged well enough for implicit differentiation
            xs = x @ start
            grad = 2 * (_good_rows(x, good).T @ (w[good] * xs[good] - wz[good])) + 2 * (St @ start)
            if np.max(np.abs(grad)) > control.epsilon * (abs(pdev) + scale):
                old_pdev = pdev
                coef = coefold = start
                etaold = eta
            else:
                conv = True
                coef = start
                break
        else:
            old_pdev = pdev
            coef = coefold = start
            etaold = eta
    coef = T @ coef
    dd = dDeta(y, mu, weights, theta, family, deriv)
    w = dd["Deta2"] * 0.5
    z = (eta - offset) - dd["Deta_Deta2"]
    wf = np.maximum(0, dd["EDeta2"] * 0.5)  # Fisher type weights
    wz = w * (eta - offset) - 0.5 * dd["Deta"]
    good = np.isfinite(wz) & np.isfinite(w) & dd["good"]
    if not np.any(good):
        raise ValueError("not enough finite derivatives")
    residuals = z - (eta - offset)
    residuals = np.where(np.isfinite(residuals), residuals, np.nan)
    z = np.where(np.isfinite(z), z, 0.0)
    nth = theta.shape[0]
    ntot = nth + nSp
    if np.any(~good):  # drop !good from the derivatives, weights and pseudodata
        z, w, wz, wf = z[good], w[good], wz[good], wf[good]
        for k in ("Deta", "Deta2", "EDeta2", "Deta3", "Deta4", "Dth", "Detath", "Deta2th",
                  "Detath2", "Deta3th", "Deta2th2", "Dth2"):
            dd[k] = _take(dd[k], good)
    gdi_type = 1 if (np.any(np.abs(w) < _XMIN * 1e20) or np.any(~np.isfinite(z))) else 0
    oo = gdi2(_good_rows(x, good), Sr, Eb, rS, np.exp(sp), theta, z, w, wz, wf, dd["Dth"],
              dd["Deta"], dd["Deta2"], dd["Dth2"], dd["Detath"], dd["Deta2th"], dd["Deta3"],
              dd["Detath2"], dd["Deta4"], dd["Deta3th"], dd["Deta2th2"], rank_tol=_EPS ** 0.75,
              deriv=deriv, ML=scoreType == "ML", Mp=Mp, type_=gdi_type)
    rV = oo["rV"]
    db_drho = oo["b1"] if deriv else None
    dw_drho = oo["w1"] if deriv else None
    Kmat = np.zeros((nobs, q))
    Kmat[good, :] = oo["K"]
    # the REML/ML score and its derivatives
    lsf = family.ls(y, weights, theta, scale)
    remlInd = 1.0 if scoreType == "REML" else 0.0
    lsth1 = np.asarray(lsf["lsth1"], dtype=float)[:nth]
    lsth2 = np.atleast_2d(np.asarray(lsf["lsth2"], dtype=float))[:nth, :nth]
    REML = ((dev + oo["P0"]) / (2 * scale) - lsf["ls"]) / gamma + (oo["ldet"] - rp["det"]) / 2 \
        - remlInd * Mp * (math.log(2 * math.pi * scale) / 2 - math.log(gamma) / 2)
    ml_pen = oo["P0"] / (2 * scale * gamma) + (oo["ldet"] - rp["det"]) / 2 \
        - remlInd * Mp * (math.log(2 * math.pi * scale) / 2 - math.log(gamma) / 2)
    REML1 = REML2 = None
    if deriv:
        det1 = np.array(oo["ldet1"], dtype=float)
        ind = nth + np.arange(nSp)
        if nSp:
            det1[ind] -= rp["det1"]
        REML1 = ((oo["D1"] + oo["P1"]) / (2 * scale) - np.concatenate([lsth1, np.zeros(nSp)])) / gamma \
            + det1 / 2
        if deriv > 1:
            ldet2 = np.array(oo["ldet2"], dtype=float)
            ls2 = np.zeros((ntot, ntot))
            if nth > 0:
                ls2[:nth, :nth] = lsth2
            if nSp:
                ldet2[np.ix_(ind, ind)] -= rp["det2"]
            REML2 = ((oo["D2"] + oo["P2"]) / (2 * scale) - ls2) / gamma + ldet2 / 2
    if not scale_known and deriv:  # derivatives w.r.t. log scale
        lsth1_all = np.asarray(lsf["lsth1"], dtype=float)
        lsth2_all = np.atleast_2d(np.asarray(lsf["lsth2"], dtype=float))
        Dp = dev + oo["P0"]
        dlr_dlphi = (-Dp / (2 * scale) - lsth1_all[nth]) / gamma - remlInd * Mp / 2
        d2lr_d2lphi = (Dp / (2 * scale) - lsth2_all[nth, nth]) / gamma
        d2lr_dspphi = -(oo["D1"] + oo["P1"]) / (2 * scale * gamma)
        if nth > 0:
            d2lr_dspphi[:nth] -= lsth2_all[nth, :nth] / gamma
        REML1 = np.concatenate([REML1, [dlr_dlphi]])
        if deriv == 2:
            REML2 = np.vstack([np.hstack([REML2, d2lr_dspphi[:, None]]),
                               np.concatenate([d2lr_dspphi, [d2lr_d2lphi]])[None, :]])
    if deriv:
        db_drho = T @ db_drho
    if deriv > 0 and family.n_theta == 0 and nth > 0:  # drop derivatives for fixed theta
        REML1 = REML1[nth:]
        if deriv > 1:
            REML2 = REML2[nth:, nth:]
        db_drho = db_drho[:, nth:]
    wtdmu = float(np.sum(weights * y)) / float(np.sum(weights))
    nulldev = float(np.sum(dev_resids(y, np.full(nobs, wtdmu), weights)))  # corrected by postproc
    nulldf = nobs - int(np.sum(weights == 0))
    wt = np.zeros(nobs)
    ww = np.zeros(nobs)
    wt[good] = wf
    ww[good] = w
    if deriv and dw_drho.shape[0] != nobs:
        w1 = dw_drho
        dw_drho = np.zeros((nobs, w1.shape[1]))
        dw_drho[good, :] = w1
    # the scale estimate itself is passed as dev, as mgcv does (dev/sum(weights) is biased here)
    aic_model = family.aic(y, mu, theta, weights, scale * float(np.sum(weights)))
    return Fit3Result(
        coefficients=coef, residuals=residuals, fitted_values=mu, family=family,
        linear_predictors=eta, deviance=dev, null_deviance=nulldev, iter=iter_, weights=wt,
        prior_weights=weights, working_weights=ww, df_null=nulldf, y=y, converged=conv, z=z,
        boundary=boundary, REML=REML, REML1=REML1, REML2=REML2, REML_ml_pen=ml_pen, rV=T @ rV,
        db_drho=db_drho, dw_drho=dw_drho, scale_est=scale, reml_scale=scale, aic=aic_model,
        rank=oo["rank"], K=Kmat, control=control, dVkk=oo["dVkk"],
        ldetS1=rp["det1"] if grderiv else 0, warn=warn, n=np.ones(nobs),
    )
