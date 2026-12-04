"""Extended families for GAMs: port of mgcv's ``efam.r`` (Simon N. Wood, Natalya Pya)
and of ``fix.family.link.extended.family`` (``gam.fit3.r``), mgcv 1.9-5.

An extended family (class ``"extended.family"`` in mgcv) is defined by its deviance and
the derivatives of the deviance w.r.t. mu and the family's own parameters theta
(``Dd``), rather than by a variance function. Models are fitted by ``gam.fit4`` (Newton
P-IRLS), and theta is estimated with the smoothing parameters by (RE)ML.

Each family stores its current theta (``get_theta``/``put_theta``), as mgcv's families do
in their environment; fitting updates it in place.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
from scipy import special as sc

from .._roptimize import r_optimize
from .glm import _FAMILIES, Family, InitResult

__all__ = ["CensoredResponse", "ExtendedFamily", "as_response", "betar", "nb", "ocat", "scat", "tw",
           "ziP", "estimate_theta", "find_null_dev", "zipll"]

_EPS = sys.float_info.epsilon


def _arr(x):
    return np.asarray(x, dtype=np.float64)


class CensoredResponse(np.ndarray):
    """A response vector with censoring information: mgcv's ``y`` carrying
    ``attr(y, "censor")``, which the censored families' ``initialize`` makes from a two
    column response (first column ``y``, second column ``censor``).

    Indexing the rows subsets ``censor`` too (mgcv's ``family$subsety``); arithmetic
    gives plain arrays; ``np.asarray(y)`` gives the values alone (R's ``as.numeric``).
    """

    censor: np.ndarray | None

    def __new__(cls, y, censor=None):
        obj = np.array(y, dtype=np.float64).view(cls)
        obj.censor = None if censor is None else np.array(censor, dtype=np.float64)
        return obj

    def __array_finalize__(self, obj):
        c = getattr(obj, "censor", None)
        self.censor = c if (c is not None and getattr(obj, "shape", None) == self.shape) else None

    def __getitem__(self, idx):
        out = super().__getitem__(idx)
        if isinstance(out, CensoredResponse):
            c = self.censor
            out.censor = None
            if c is not None and out.ndim == 1 and self.ndim == 1:
                try:
                    cs = c[idx]
                except (IndexError, TypeError, ValueError):
                    cs = None
                if cs is not None and np.shape(cs) == out.shape:
                    out.censor = np.asarray(cs)
        return out

    def __array_ufunc__(self, ufunc, method, *inputs, out=None, **kwargs):
        inputs = tuple(x.view(np.ndarray) if isinstance(x, CensoredResponse) else x for x in inputs)
        if out is not None:
            kwargs["out"] = tuple(o.view(np.ndarray) if isinstance(o, CensoredResponse) else o
                                  for o in out)
        return getattr(ufunc, method)(*inputs, **kwargs)

    def __reduce__(self):
        fn, args, state = super().__reduce__()
        return fn, args, (state, self.censor)

    def __setstate__(self, state):
        nd_state, censor = state
        super().__setstate__(nd_state)
        self.censor = censor

    def __deepcopy__(self, memo):
        return CensoredResponse(self.view(np.ndarray), None if self.censor is None else self.censor)


def as_response(y):
    """``y`` as a float vector, keeping a :class:`CensoredResponse` (and its censoring)
    as it is."""
    return y if isinstance(y, CensoredResponse) else np.asarray(y, dtype=np.float64)


class ExtendedFamily(Family):
    """Base class: mgcv's ``extended.family``.

    Subclasses provide ``dev_resids``, ``Dd``, ``aic``, ``ls``, ``initialize`` and
    optionally ``preinitialize``, ``postproc``, ``variance`` and ``residuals``. Theta is
    kept on the working (e.g. log) scale; ``n_theta`` is the number of theta parameters
    to estimate (0 if theta is fixed).
    """

    n_theta: int = 0
    use_wz: bool = False  # base the P-IRLS on wz rather than sqrt(w)z
    no_r_sq: bool = False
    #: ``None`` (scale not a family parameter) or < 0 if estimated alongside theta
    ext_scale: float | None = None
    preinitialize = None  # optional (y) -> dict(Theta=..., y=...)

    def __init__(self, link=None):
        super().__init__(link)
        self._theta = np.zeros(0)
        self.ini_theta = np.zeros(0)

    @property
    def is_extended(self) -> bool:
        return True

    # -- theta ----------------------------------------------------------------
    def get_theta(self, trans: bool = False) -> np.ndarray:
        return self._theta.copy()

    def put_theta(self, theta) -> None:
        self._theta = np.atleast_1d(_arr(theta)).copy()

    def _th(self, theta):
        return self._theta if theta is None else np.atleast_1d(_arr(theta))

    # -- link derivative ratios: g2g = g''/g'^2, g3g = g'''/g'^3, g4g = g''''/g'^4 --------
    def g2g(self, mu):
        mu = _arr(mu)
        link = self.link
        if link == "identity":
            return np.zeros(mu.shape)
        if link == "log":
            return np.full(mu.shape, -1.0)
        if link == "inverse":
            return 2 * mu
        if link == "logit":
            return mu ** 2 - (1 - mu) ** 2
        if link == "sqrt":
            return -mu ** -0.5
        if link == "probit":
            return self.linkfun(mu)
        if link == "cauchit":
            eta = self.linkfun(mu)
            return eta / (1 + eta * eta)
        if link == "cloglog":
            return -np.log1p(-mu) - 1
        raise ValueError("link not implemented for extended families")

    def g3g(self, mu):
        mu = _arr(mu)
        link = self.link
        if link == "identity":
            return np.zeros(mu.shape)
        if link == "log":
            return np.full(mu.shape, 2.0)
        if link == "inverse":
            return 6 * mu ** 2
        if link == "logit":
            return 2 * mu ** 3 + 2 * (1 - mu) ** 3
        if link == "sqrt":
            return 3 * mu ** -1
        if link == "probit":
            eta = self.linkfun(mu)
            return 1 + 2 * eta ** 2
        if link == "cauchit":
            eta = self.linkfun(mu)
            eta2 = eta * eta
            return (1 + 3 * eta2) / (1 + eta2) ** 2
        if link == "cloglog":
            l1m = np.log1p(-mu)
            return l1m * (2 * l1m + 3) + 2
        raise ValueError("link not implemented for extended families")

    def g4g(self, mu):
        mu = _arr(mu)
        link = self.link
        if link == "identity":
            return np.zeros(mu.shape)
        if link == "log":
            return np.full(mu.shape, -6.0)
        if link == "inverse":
            return 24 * mu ** 3
        if link == "logit":
            return 6 * mu ** 4 - 6 * (1 - mu) ** 4
        if link == "sqrt":
            return -15 * mu ** -1.5
        if link == "probit":
            eta = self.linkfun(mu)
            return 7 * eta + 6 * eta ** 3
        if link == "cauchit":
            eta = self.linkfun(mu)
            eta2 = eta * eta
            return ((8 + 12 * eta2) / (1 + eta2) ** 2) * (eta / (1 + eta2))
        if link == "cloglog":
            l1m = np.log1p(-mu)
            return -l1m * (l1m * (6 * l1m + 11) + 12) - 6
        raise ValueError("link not implemented for extended families")

    # -- to be provided by the families -----------------------------------------
    def dev_resids(self, y, mu, wt, theta=None):  # type: ignore[override]
        raise NotImplementedError

    def Dd(self, y, mu, theta, wt, level=0) -> dict:
        raise NotImplementedError

    def aic(self, y, mu, theta, wt, dev):  # type: ignore[override]
        raise NotImplementedError

    def ls(self, y, w, theta, scale) -> dict:  # type: ignore[override]
        raise NotImplementedError

    def postproc(self, y, prior_weights, fitted, linear_predictors, offset, intercept) -> dict:
        return {}

    def __repr__(self):
        return f"\nFamily: {self.family} \nLink function: {self.link} \n"


def find_null_dev(family: ExtendedFamily, y, eta, offset, weights) -> float:
    """mgcv ``find.null.dev``: the deviance of the best constant-mean model."""
    y = as_response(y)
    offset = _arr(offset)
    weights = _arr(weights)

    def fnull(gamma):
        mu = family.linkinv(gamma + offset)
        return float(np.sum(family.dev_resids(y, mu, weights)))

    mu = family.linkinv(_arr(eta) - offset)
    mum = np.mean(mu * weights) / np.mean(weights)
    eta0 = float(family.linkfun(np.array([mum]))[0])
    deta = abs(eta0) * 0.1 + 1
    while True:
        lo, hi = eta0 - deta, eta0 + deta
        xmin, obj = r_optimize(fnull, lo, hi)
        if lo < xmin < hi:
            return obj
        deta *= 2


def _r_all_equal(target, current, tol=_EPS ** 0.5) -> bool:
    """``isTRUE(all.equal(target, current))`` for numeric vectors (mean relative difference)."""
    target = _arr(target)
    current = _arr(current)
    if target.shape != current.shape:
        return False
    nat = np.isnan(target)
    if np.any(nat != np.isnan(current)):
        return False
    out = nat | (target == current)
    if np.all(out):
        return True
    t = target[~out]
    c = current[~out]
    xy = float(np.sum(np.abs(t - c))) / t.shape[0]
    xn = float(np.sum(np.abs(t))) / t.shape[0]
    if np.isfinite(xn) and xn > tol:
        xy = xy / xn
    return not (np.isnan(xy) or xy > tol)


def estimate_theta(theta, family, y, mu, scale=1.0, wt=1.0, tol=1e-7, attachH=False):
    """mgcv ``estimate.theta``: Newton iteration for an extended family's theta given y
    and mu (and for the log scale too, appended to theta, if ``scale < 0``). Used by
    bam()'s performance iteration, alternating with the coefficient updates.

    Returns the new theta (with the log scale last if ``scale < 0``); with
    ``attachH=True`` returns ``(theta, H)``, H the Hessian of the negative log likelihood.
    """
    from ..linalg.lapack import r_eigen

    if not family.is_extended:
        raise TypeError("not an extended family")
    y = as_response(y)
    mu = _arr(mu)
    wt = _arr(wt)

    def nlogl(th_all, deriv=2):
        nth = th_all.shape[0] - (1 if scale < 0 else 0)
        if scale < 0:
            sc_ = float(np.exp(th_all[nth]))
            th = th_all[:nth]
            get_scale = True
        else:
            sc_ = scale
            th = th_all
            get_scale = False
        dev = float(np.sum(family.dev_resids(y, mu, wt, th))) / sc_
        Dd = family.Dd(y, mu, th, wt, level=deriv) if deriv > 0 else None
        ls = family.ls(y, wt, th, sc_)
        nll = dev / 2 - ls["ls"]
        g = H = None
        if deriv > 0:
            Dth = _arr(Dd["Dth"])
            g1 = (Dth[:, None] if Dth.ndim == 1 else Dth).sum(axis=0) / (2 * sc_)
            g = np.concatenate([g1, [-dev / 2]]) if get_scale else g1
            g = g - np.atleast_1d(_arr(ls["lsth1"]))[: g.shape[0]]
        if deriv > 1:
            D2 = _arr(Dd["Dth2"])
            x = (D2[:, None] if D2.ndim == 1 else D2).sum(axis=0) / (2 * sc_)
            Dth2 = np.zeros((nth, nth))
            k = 0
            for i in range(nth):
                for j in range(i, nth):
                    Dth2[i, j] = Dth2[j, i] = x[k]
                    k += 1
            if get_scale:
                Dth2 = np.block([[Dth2, -g1[:, None]], [-g1[None, :], np.array([[dev / 2]])]])
            m = g.shape[0]
            H = Dth2 - np.atleast_2d(_arr(ls["lsth2"]))[:m, :m]
        return nll, g, H

    if scale >= 0 and family.n_theta == 0:
        raise ValueError("erroneous call to estimate.theta - no free parameters")
    theta = np.atleast_1d(_arr(theta)).copy()
    n_theta = theta.shape[0]  # all of theta (family.n_theta == 0: theta fixed)
    if scale < 0:  # append an initial log scale (R's all.equal fails on y's censor attribute)
        same = getattr(y, "censor", None) is None and _r_all_equal(y, mu)
        ls0 = np.log(np.var(y, ddof=1) * 0.1) if same else \
            np.log(np.mean((y - mu) ** 2 / family.variance(mu)))
        theta = np.concatenate([theta, [ls0]])
    fixed = family.n_theta == 0  # only the log scale is free

    def reduce(g, H):
        return (g[n_theta:], H[n_theta:, n_theta:]) if fixed else (g, H)

    nll, g, H = nlogl(theta, 2)
    g, H = reduce(g, H)
    step_failed = False
    uconv = np.abs(g) > tol * (abs(nll) + 1)
    if np.sum(uconv):
        for _ in range(100):  # Newton loop
            vals, vecs = r_eigen(H[np.ix_(uconv, uconv)])
            if np.sum(vals <= 0) != 0:  # make the Hessian positive definite
                vals = np.abs(vals)
                thresh = np.max(vals) * 1e-5
                vals[vals < thresh] = thresh
            step0 = -(vecs @ ((vecs.T @ g[uconv]) / vals))
            if fixed:
                step0 = np.concatenate([np.zeros(n_theta), step0])
            ms = np.max(np.abs(step0))
            if ms > 4:  # limit the step length
                step0 = step0 * 4 / ms
            if fixed:  # R: step[uconv] <- step0 with uconv a single TRUE
                step = step0
            else:
                step = np.zeros(theta.shape[0])
                step[uconv] = step0
            nll1, g1, H1 = nlogl(theta + step, 2)
            it = 0
            while nll1 - nll > _EPS ** 0.75 * abs(nll):  # step halving
                step = step / 2
                it += 1
                if np.sum(theta != theta + step) == 0 or it > 25:
                    step_failed = True
                    break
                nll1 = nlogl(theta + step, 0)[0]
            if step_failed:
                break
            theta = theta + step
            nll, g, H = nlogl(theta, 2) if it > 0 else (nll1, g1, H1)
            g, H = reduce(g, H)
            uconv = np.abs(g) > tol * (abs(nll) + 1)
            if np.sum(uconv) == 0:
                break
    if step_failed:
        warnings.warn("step failure in theta estimation")
    return (theta, H) if attachH else theta


# ------------------------------------------------------------------ negative binomial


class nb(ExtendedFamily):
    """Negative binomial with theta estimated by (RE)ML (mgcv ``nb``).

    ``theta=None`` estimates theta; ``theta > 0`` fixes it; ``theta < 0`` starts the
    estimation at ``-theta``. Variance mu + mu^2/theta.
    """

    family = "negative binomial"
    valid_links = ("log", "identity", "sqrt")
    default_link = "log"

    def __init__(self, theta=None, link="log"):
        super().__init__(link)
        self.n_theta = 1
        if theta is not None and theta != 0:
            if theta > 0:
                ini = np.log(theta)  # fixed theta
                self.n_theta = 0
            else:
                ini = np.log(-theta)  # initial value
        else:
            ini = 0.0
        self.ini_theta = np.atleast_1d(_arr(ini))
        self.put_theta(self.ini_theta)

    def get_theta(self, trans: bool = False) -> np.ndarray:
        return np.exp(self._theta) if trans else self._theta.copy()

    def variance(self, mu):
        mu = _arr(mu)
        return mu + mu ** 2 / np.exp(self._theta[0])

    def validmu(self, mu) -> bool:
        return bool(np.all(_arr(mu) > 0))

    def dev_resids(self, y, mu, wt, theta=None):
        theta = np.exp(self._th(theta)[0])
        y = _arr(y)
        mu = np.array(mu, dtype=np.float64, copy=True)
        mu[mu <= 0] = np.nan
        return 2 * _arr(wt) * (y * np.log(np.maximum(1, y) / mu)
                                - (y + theta) * np.log((y + theta) / (mu + theta)))

    def Dd(self, y, mu, theta, wt, level=0) -> dict:
        theta = np.exp(np.atleast_1d(_arr(theta))[0])
        y = _arr(y)
        mu = _arr(mu)
        wt = _arr(wt)
        yth = y + theta
        muth = mu + theta
        r = {
            "Dmu": 2 * wt * (yth / muth - y / mu),
            "Dmu2": -2 * wt * (yth / muth ** 2 - y / mu ** 2),
            "EDmu2": 2 * wt * (1 / mu - 1 / muth),
        }
        if level > 0:
            r["Dth"] = -2 * wt * theta * (np.log(yth / muth) + (1 - yth / muth))
            r["Dmuth"] = 2 * wt * theta * (1 - yth / muth) / muth
            r["Dmu3"] = 4 * wt * (yth / muth ** 3 - y / mu ** 3)
            r["Dmu2th"] = 2 * wt * theta * (2 * yth / muth - 1) / muth ** 2
            r["EDmu2th"] = 2 * wt * theta / muth ** 2
        if level > 1:
            r["Dmu4"] = 2 * wt * (6 * y / mu ** 4 - 6 * yth / muth ** 4)
            r["Dth2"] = -2 * wt * theta * (np.log(yth / muth) + theta * yth / muth ** 2 - yth / muth
                                          - 2 * theta / muth + 1 + theta / yth)
            r["Dmuth2"] = 2 * wt * theta * (2 * theta * yth / muth ** 2 - yth / muth
                                            - 2 * theta / muth + 1) / muth
            r["Dmu2th2"] = 2 * wt * theta * (-6 * yth * theta / muth ** 2 + 2 * yth / muth
                                             + 4 * theta / muth - 1) / muth ** 2
            r["Dmu3th"] = 4 * wt * theta * (1 - 3 * yth / muth) / muth ** 3
        return r

    def aic(self, y, mu, theta, wt, dev):
        Theta = np.exp(self._th(theta)[0])
        y = _arr(y)
        mu = _arr(mu)
        term = ((y + Theta) * np.log(mu + Theta) - y * np.log(mu) + sc.gammaln(y + 1)
                - Theta * np.log(Theta) + sc.gammaln(Theta) - sc.gammaln(Theta + y))
        return 2 * float(np.sum(term * _arr(wt)))

    def ls(self, y, w, theta, scale) -> dict:
        """Saturated log likelihood and its derivatives w.r.t. log theta."""
        theta = float(np.atleast_1d(_arr(theta))[0])
        Theta = np.exp(theta)
        y = _arr(y)
        w = _arr(w)
        ylogy = np.zeros_like(y)
        ind = y > 0
        ylogy[ind] = y[ind] * np.log(y[ind])
        term = ((y + Theta) * np.log(y + Theta) - ylogy + sc.gammaln(y + 1) - Theta * np.log(Theta)
                + sc.gammaln(Theta) - sc.gammaln(Theta + y))
        ls = -float(np.sum(term * w))
        yth = y + Theta
        lyth = np.log(yth)
        psi0_yth = sc.digamma(yth)
        psi0_th = sc.digamma(Theta)
        term = Theta * (lyth - psi0_yth + psi0_th - theta)
        LSTH = (-term * w)[:, None]
        lsth = float(np.sum(LSTH))
        psi1_yth = sc.polygamma(1, yth)
        psi1_th = sc.polygamma(1, Theta)
        term = Theta * (lyth - Theta * psi1_yth - psi0_yth + Theta / yth + Theta * psi1_th
                        + psi0_th - theta - 1)
        lsth2 = -float(np.sum(term * w))
        return dict(ls=ls, lsth1=np.array([lsth]), LSTH1=LSTH, lsth2=np.array([[lsth2]]))

    def initialize(self, y, weights) -> InitResult:
        y = _arr(y)
        if np.any(y < 0):
            raise ValueError("negative values not allowed for the negative binomial family")
        return InitResult(y=y, weights=_arr(weights), mustart=y + (y == 0) / 6,
                          n=np.ones(y.shape[0]))

    def postproc(self, y, prior_weights, fitted, linear_predictors, offset, intercept) -> dict:
        theta = float(self.get_theta(trans=True)[0])
        return dict(null_deviance=find_null_dev(self, y, linear_predictors, offset, prior_weights),
                    family=f"Negative Binomial({_r_round_fmt(theta, 3)})")


def _r_round_fmt(x: float, digits: int) -> str:
    """``paste(round(x, digits))``: R prints the rounded value with up to 15 significant
    digits and no trailing zeros."""
    v = round(x, digits)
    s = f"{v:.15g}"
    return s


# ------------------------------------------------------------------------- Tweedie


def _tw_p(th, a, b):
    return (b + a * np.exp(-th)) / (1 + np.exp(-th)) if th > 0 else (b * np.exp(th) + a) / (np.exp(th) + 1)


class tw(ExtendedFamily):
    """Tweedie with power p estimated by (RE)ML, a < p < b (mgcv ``tw``).

    p = (a + b exp(theta))/(1 + exp(theta)); ``theta=None`` estimates p, ``theta`` in
    (a, b) fixes it, ``-theta`` in (a, b) starts the estimation there. Variance phi mu^p,
    the scale phi being estimated too.
    """

    family = "Tweedie"
    valid_links = ("log", "identity", "sqrt", "inverse")
    default_link = "log"
    canonical = "none"
    ext_scale = -1.0

    def __init__(self, theta=None, link="log", a=1.01, b=1.99):
        super().__init__(link)
        self.a = float(a)
        self.b = float(b)
        self.n_theta = 1
        if theta is not None and theta != 0:
            if abs(theta) <= a or abs(theta) >= b:
                raise ValueError("Tweedie p must be in interval (a,b)")
            if theta > 0:  # fixed p
                ini = np.log((theta - a) / (b - theta))
                self.n_theta = 0
            else:
                ini = np.log((-theta - a) / (b + theta))
        else:
            ini = 0.0
        self.ini_theta = np.atleast_1d(_arr(ini))
        self.put_theta(self.ini_theta)

    def _p(self, theta=None):
        return float(_tw_p(float(self._th(theta)[0]), self.a, self.b))

    def get_theta(self, trans: bool = False) -> np.ndarray:
        return np.array([self._p()]) if trans else self._theta.copy()

    def variance(self, mu):
        return _arr(mu) ** self._p()

    def validmu(self, mu) -> bool:
        return bool(np.all(_arr(mu) > 0))

    def dev_resids(self, y, mu, wt, theta=None):
        p = self._p(theta)
        y = _arr(y)
        mu = _arr(mu)
        y1 = y + (y == 0)
        th = np.log(y1 / mu) if p == 1 else (y1 ** (1 - p) - mu ** (1 - p)) / (1 - p)
        kappa = np.log(y1 / mu) if p == 2 else (y ** (2 - p) - mu ** (2 - p)) / (2 - p)
        return np.maximum(2 * (y * th - kappa) * _arr(wt), 0)

    def Dd(self, y, mu, theta, wt, level=0) -> dict:
        a, b = self.a, self.b
        th = float(np.atleast_1d(_arr(theta))[0])
        p = float(_tw_p(th, a, b))
        if th > 0:
            dpth1 = np.exp(-th) * (b - a) / (1 + np.exp(-th)) ** 2
            dpth2 = ((a - b) * np.exp(-th) + (b - a) * np.exp(-2 * th)) / (np.exp(-th) + 1) ** 3
        else:
            dpth1 = np.exp(th) * (b - a) / (np.exp(th) + 1) ** 2
            dpth2 = ((a - b) * np.exp(2 * th) + (b - a) * np.exp(th)) / (np.exp(th) + 1) ** 3
        y = _arr(y)
        mu = _arr(mu)
        wt = _arr(wt)
        mu1p = mu ** (1 - p)
        mup = mu ** p
        ymupi = y / mup
        r = {"Dmu": 2 * wt * (mu1p - ymupi),
             "Dmu2": 2 * wt * (mu ** (-1 - p) * p * y + (1 - p) / mup),
             "EDmu2": (2 * wt) / mup}
        if level > 0:
            i1p = 1 / (1 - p)
            y1 = y + (y == 0)
            logmu = np.log(mu)
            mu2p = mu * mu1p
            y2p = y ** (2 - p)
            r["Dth"] = 2 * wt * ((y2p * np.log(y1) - mu2p * logmu) / (2 - p)
                                 + (y * mu1p * logmu - y2p * np.log(y1)) / (1 - p)
                                 - (y2p - mu2p) / (2 - p) ** 2 + (y2p - y * mu1p) * i1p ** 2) * dpth1
            r["Dmuth"] = 2 * wt * logmu * (ymupi - mu1p) * dpth1
            mup1 = mu ** (-p - 1)
            r["Dmu3"] = -2 * wt * mup1 * p * (y / mu * (p + 1) + 1 - p)
            r["Dmu2th"] = 2 * wt * (mup1 * y * (1 - p * logmu) - (logmu * (1 - p) + 1) / mup) * dpth1
            r["EDmu3"] = -2 * wt * p * mup1
            r["EDmu2th"] = -2 * wt * logmu / mup * dpth1
        if level > 1:
            mup2 = mup1 / mu
            r["Dmu4"] = 2 * wt * mup2 * p * (p + 1) * (y * (p + 2) / mu + 1 - p)
            y2plogy = y2p * np.log(y1)
            y2plog2y = y2plogy * np.log(y1)
            r["Dth2"] = 2 * wt * (((mu2p * logmu ** 2 - y2plog2y) / (2 - p)
                                   + (y2plog2y - y * mu1p * logmu ** 2) / (1 - p)
                                   + 2 * (y2plogy - mu2p * logmu) / (2 - p) ** 2
                                   + 2 * (y * mu1p * logmu - y2plogy) / (1 - p) ** 2
                                   + 2 * (mu2p - y2p) / (2 - p) ** 3
                                   + 2 * (y2p - y * mu ** (1 - p)) / (1 - p) ** 3) * dpth1 ** 2) \
                + r["Dth"] * dpth2 / dpth1
            r["Dmuth2"] = 2 * wt * ((mu1p * logmu ** 2 - logmu ** 2 * ymupi) * dpth1 ** 2) \
                + r["Dmuth"] * dpth2 / dpth1
            r["Dmu2th2"] = 2 * wt * ((mup1 * logmu * y * (logmu * p - 2)
                                      + logmu / mup * (logmu * (1 - p) + 2)) * dpth1 ** 2) \
                + r["Dmu2th"] * dpth2 / dpth1
            r["Dmu3th"] = 2 * wt * mup1 * (y / mu * (logmu * (1 + p) * p - p - p - 1)
                                           + logmu * (1 - p) * p + p - 1 + p) * dpth1
        return r

    def aic(self, y, mu, theta, wt, dev):
        from .tweedie import ld_tweedie

        p = self._p(theta)
        wt = _arr(wt)
        scale = dev / float(np.sum(wt))
        return -2 * float(np.sum(ld_tweedie(y, mu, p=p, phi=scale)[:, 0] * wt)) + 2

    def ls(self, y, w, theta, scale) -> dict:
        """Saturated log likelihood and derivatives w.r.t. theta and log scale."""
        from .tweedie import ld_tweedie

        th = float(np.atleast_1d(_arr(theta))[0])
        Ls = _arr(w)[:, None] * ld_tweedie(y, y, rho=np.log(scale), theta=th, a=self.a, b=self.b)
        LS = Ls.sum(axis=0)
        return dict(ls=float(LS[0]), lsth1=np.array([LS[3], LS[1]]), LSTH1=Ls[:, [3, 1]],
                    lsth2=np.array([[LS[4], LS[5]], [LS[5], LS[2]]]))

    def initialize(self, y, weights) -> InitResult:
        y = _arr(y)
        return InitResult(y=y, weights=_arr(weights), mustart=y + (y == 0) * 0.1,
                          n=np.ones(y.shape[0]))

    def postproc(self, y, prior_weights, fitted, linear_predictors, offset, intercept) -> dict:
        return dict(null_deviance=find_null_dev(self, y, linear_predictors, offset, prior_weights),
                    family=f"Tweedie(p={_r_round_fmt(self._p(), 3)})")


# ------------------------------------------------------------------- beta regression


def _psi(n, x):
    """R ``psigamma(x, n)`` (digamma for n = 0)."""
    return sc.digamma(x) if n == 0 else sc.polygamma(n, x)


def _ldbeta(x, a, b):
    """log density of Beta(a, b) at x (R ``dbeta(x, a, b, log=TRUE)``, 0 < x < 1)."""
    return (a - 1) * np.log(x) + (b - 1) * np.log1p(-x) - sc.betaln(a, b)


class betar(ExtendedFamily):
    """Beta regression with precision theta estimated by (RE)ML (mgcv ``betar``).

    The response must be in (0, 1); values within ``eps`` of 0 or 1 are moved to eps or
    1 - eps. Variance mu(1 - mu)/(1 + theta). The deviance used in fitting is -2 log
    likelihood; the reported deviance subtracts the saturated log likelihood.
    """

    family = "Beta regression"
    valid_links = ("logit", "probit", "cloglog", "cauchit")
    default_link = "logit"

    def __init__(self, theta=None, link="logit", eps=sys.float_info.epsilon * 100):
        super().__init__(link)
        self.eps = float(eps)
        self.n_theta = 1
        if theta is not None and theta != 0:
            if theta > 0:
                ini = np.log(theta)
                self.n_theta = 0
            else:
                ini = np.log(-theta)
        else:
            ini = 0.0
        self.ini_theta = np.atleast_1d(_arr(ini))
        self.put_theta(self.ini_theta)

    def get_theta(self, trans: bool = False) -> np.ndarray:
        return np.exp(self._theta) if trans else self._theta.copy()

    def variance(self, mu):
        mu = _arr(mu)
        return mu * (1 - mu) / (1 + np.exp(self._theta[0]))

    def validmu(self, mu) -> bool:
        mu = _arr(mu)
        return bool(np.all((mu > 0) & (mu < 1)))

    def dev_resids(self, y, mu, wt, theta=None):  # -2 log likelihood
        theta = np.exp(self._th(theta)[0])
        y = _arr(y)
        muth = _arr(mu) * theta
        return 2 * _arr(wt) * (-sc.gammaln(theta) + sc.gammaln(muth) + sc.gammaln(theta - muth)
                               - muth * (np.log(y) - np.log1p(-y)) - theta * np.log1p(-y)
                               + np.log(y) + np.log1p(-y))

    def Dd(self, y, mu, theta, wt, level=0) -> dict:
        theta = np.exp(np.atleast_1d(_arr(theta))[0])
        y = _arr(y)
        mu = _arr(mu)
        wt = _arr(wt)
        onemu = 1 - mu
        muth = mu * theta
        onemuth = onemu * theta
        psi0_th = _psi(0, theta)
        psi1_th = _psi(1, theta)
        psi0_muth = _psi(0, muth)
        psi0_onemuth = _psi(0, onemuth)
        psi1_muth = _psi(1, muth)
        psi1_onemuth = _psi(1, onemuth)
        log_yoney = np.log(y) - np.log1p(-y)
        r = {"Dmu": 2 * wt * theta * (psi0_muth - psi0_onemuth - log_yoney),
             "Dmu2": 2 * wt * theta ** 2 * (psi1_muth + psi1_onemuth)}
        r["EDmu2"] = r["Dmu2"]
        if level > 0:
            psi2_muth = _psi(2, muth)
            psi2_onemuth = _psi(2, onemuth)
            r["Dth"] = 2 * wt * theta * (-mu * log_yoney - np.log1p(-y) + mu * psi0_muth
                                         + onemu * psi0_onemuth - psi0_th)
            r["Dmuth"] = r["Dmu"] + 2 * wt * theta ** 2 * (mu * psi1_muth - onemu * psi1_onemuth)
            r["Dmu3"] = 2 * wt * theta ** 3 * (psi2_muth - psi2_onemuth)
            r["Dmu2th"] = 2 * r["Dmu2"] + 2 * wt * theta ** 3 * (mu * psi2_muth + onemu * psi2_onemuth)
            r["EDmu2th"] = r["Dmu2th"]
        if level > 1:
            psi3_muth = _psi(3, muth)
            psi3_onemuth = _psi(3, onemuth)
            r["Dmu4"] = 2 * wt * theta ** 4 * (psi3_muth + psi3_onemuth)
            r["Dth2"] = r["Dth"] + 2 * wt * theta ** 2 * (mu ** 2 * psi1_muth + onemu ** 2 * psi1_onemuth
                                                          - psi1_th)
            r["Dmuth2"] = r["Dmuth"] + 2 * wt * theta ** 2 * (mu ** 2 * theta * psi2_muth + 2 * mu * psi1_muth
                                                              - theta * onemu ** 2 * psi2_onemuth
                                                              - 2 * onemu * psi1_onemuth)
            r["Dmu2th2"] = 2 * r["Dmu2th"] + 2 * wt * theta ** 3 * (
                mu ** 2 * theta * psi3_muth + 3 * mu * psi2_muth + onemu ** 2 * theta * psi3_onemuth
                + 3 * onemu * psi2_onemuth)
            r["Dmu3th"] = 3 * r["Dmu3"] + 2 * wt * theta ** 4 * (mu * psi3_muth - onemu * psi3_onemuth)
        return r

    def aic(self, y, mu, theta, wt, dev):
        theta = np.exp(self._th(theta)[0])
        y = _arr(y)
        muth = _arr(mu) * theta
        term = (-sc.gammaln(theta) + sc.gammaln(muth) + sc.gammaln(theta - muth)
                - (muth - 1) * np.log(y) - (theta - muth - 1) * np.log1p(-y))
        return 2 * float(np.sum(term * _arr(wt)))

    def ls(self, y, w, theta, scale) -> dict:  # zero: the deviance is -2 log likelihood
        return dict(ls=0.0, lsth1=np.zeros(1), LSTH1=np.zeros((len(y), 1)), lsth2=np.zeros((1, 1)))

    def preinitialize(self, y) -> dict:
        y = np.array(y, dtype=float, copy=True)
        eps = self.eps
        y[y >= 1 - eps] = 1 - eps
        y[y <= eps] = eps
        return {"y": y}

    def initialize(self, y, weights) -> InitResult:
        y = _arr(y)
        return InitResult(y=y, weights=_arr(weights), mustart=y.copy(), n=np.ones(y.shape[0]))

    def saturated_ll(self, y, wt, theta) -> dict:
        """The saturated log likelihood by Newton's method on logit(mu), per datum (theta on
        the original scale)."""
        def gbh(y, eta, phi, deriv, a):
            b = 1 - a
            ind = eta > 0
            expeta = np.empty_like(eta)
            expeta[ind] = np.exp(-eta[ind])
            expeta[~ind] = np.exp(eta[~ind])
            mu = np.empty_like(eta)
            mu[ind] = (a * expeta[ind] + b) / (1 + expeta[ind])
            mu[~ind] = (a + b * expeta[~ind]) / (1 + expeta[~ind])
            lv = _ldbeta(y, phi * mu, phi * (1 - mu))
            g = h = None
            if deriv:
                g = phi * np.log(y) - phi * np.log1p(-y) - phi * _psi(0, mu * phi) + phi * _psi(0, (1 - mu) * phi)
                h = -phi ** 2 * (_psi(1, mu * phi) + _psi(1, (1 - mu) * phi))
                dmueta1 = expeta * (b - a) / (1 + expeta) ** 2
                dmueta2 = np.sign(eta) * ((a - b) * expeta + (b - a) * expeta ** 2) / (expeta + 1) ** 3
                h = h * dmueta1 ** 2 + g * dmueta2
                g = g * dmueta1
            return lv, g, h, mu

        theta = float(np.atleast_1d(theta)[0])
        eps = self.eps
        y = np.array(y, dtype=float, copy=True)
        wt = _arr(wt)
        eta = y.copy()
        a = eps
        b = 1 - eps
        y[y < eps] = eps
        y[y > 1 - eps] = 1 - eps
        eta[y <= eps * 1.2] = eps * 1.2
        eta[y >= 1 - eps * 1.2] = 1 - eps * 1.2
        eta = np.log((eta - a) / (b - eta))
        n = y.shape[0]
        mu = np.arange(1, n + 1, dtype=float)
        LS = np.arange(1, n + 1, dtype=float)
        ii = np.arange(n)
        lv = None
        for _ in range(200):
            lv, g, h, m = gbh(y, eta, theta, True, eps / 10)
            conv = np.abs(g) < np.mean(np.abs(lv) + 0.1) * 1e-8
            if np.any(conv):
                LS[ii[conv]] = lv[conv]
                mu[ii[conv]] = m[conv]
                ii = ii[~conv]
                if ii.size:
                    y, eta, lv, g, h = y[~conv], eta[~conv], lv[~conv], g[~conv], h[~conv]
                else:
                    break
            h = -h
            hmin = np.max(h) * 1e-4
            h[h < hmin] = hmin
            delta = g / h
            ind = np.abs(delta) > 2
            delta[ind] = np.sign(delta[ind]) * 2
            l1 = gbh(y, eta + delta, theta, False, eps / 10)[0]
            ind = l1 < lv
            k = 0
            while np.any(ind) and k < 20:
                k += 1
                delta[ind] = delta[ind] / 2
                l1[ind] = gbh(y[ind], eta[ind] + delta[ind], theta, False, eps / 10)[0]
                ind = l1 < lv
            eta = eta + delta
        if ii.size:
            LS[ii] = lv
            warnings.warn("saturated likelihood may be inaccurate")
        return dict(f=float(np.sum(wt * LS)), term=LS, mu=mu)

    def postproc(self, y, prior_weights, fitted, linear_predictors, offset, intercept) -> dict:
        theta = float(self.get_theta(trans=True)[0])
        lf = self.saturated_ll(y, prior_weights, theta)
        l2 = self.dev_resids(y, fitted, prior_weights)
        pw = _arr(prior_weights)
        wtdmu = float(np.sum(pw * _arr(y))) / float(np.sum(pw)) if intercept else self.linkinv(offset)
        return dict(deviance=2 * lf["f"] + float(np.sum(l2)),
                    null_deviance=2 * lf["f"] + float(np.sum(self.dev_resids(y, wtdmu, prior_weights))),
                    family=f"Beta regression({_r_round_fmt(theta, 3)})")

    def residuals(self, obj, type="deviance"):
        if type == "working":
            return obj.working_residuals
        if type == "response":
            return obj.y - obj.fitted_values
        mu = obj.fitted_values
        if type == "deviance":
            y = obj.y
            lf = self.saturated_ll(y, obj.prior_weights, self.get_theta(trans=True))
            res = 2 * lf["term"] + self.dev_resids(y, mu, obj.prior_weights)
            res[res < 0] = 0
            return np.sqrt(res) * np.sign(y - mu)
        if type == "pearson":
            return (obj.y - mu) / self.variance(mu) ** 0.5
        raise ValueError(f"unknown residual type {type!r}")


# ------------------------------------------------------------------------ scaled t


class scat(ExtendedFamily):
    """Scaled t: y = mu + sigma t_nu, with nu > ``min_df`` and sigma estimated by (RE)ML
    (mgcv ``scat``). theta = (log(nu - min_df), log(sigma))."""

    family = "scaled t"
    valid_links = ("identity", "log", "inverse")
    default_link = "identity"

    def __init__(self, theta=None, link="identity", min_df=3):
        super().__init__(link)
        self.n_theta = 2
        if theta is not None and np.sum(np.asarray(theta) == 0) == 0:
            theta = np.asarray(theta, dtype=float)
            if abs(theta[0]) <= min_df:
                min_df = 0.9 * abs(theta[0])
                warnings.warn("Supplied df below min.df. min.df reset")
            if np.any(theta < 0):  # initial values
                ini = np.array([np.log(abs(theta[0]) - min_df), np.log(abs(theta[1]))])
            else:  # fixed theta
                ini = np.array([np.log(theta[0] - min_df), np.log(theta[1])])
                self.n_theta = 0
        else:
            ini = np.array([-2.0, -1.0])
        self.min_df = float(min_df)
        self.ini_theta = ini
        self.put_theta(ini)

    def get_theta(self, trans: bool = False) -> np.ndarray:
        th = self._theta.copy()
        if trans:
            th = np.exp(th)
            th[0] = th[0] + self.min_df
        return th

    def _nu_sig(self, theta=None):
        th = self._th(theta)
        return np.exp(th[0]) + self.min_df, np.exp(th[1])

    def variance(self, mu):
        nu, sig = self._nu_sig()
        return np.full(np.shape(mu), sig ** 2 * nu / (nu - 2))

    def validmu(self, mu) -> bool:
        return bool(np.all(np.isfinite(_arr(mu))))

    def dev_resids(self, y, mu, wt, theta=None):
        nu, sig = self._nu_sig(theta)
        return _arr(wt) * (nu + 1) * np.log1p((1 / nu) * ((_arr(y) - _arr(mu)) / sig) ** 2)

    def Dd(self, y, mu, theta, wt, level=0) -> dict:
        nu, sig = self._nu_sig(theta)
        th1 = float(np.atleast_1d(_arr(theta))[0])
        y = _arr(y)
        mu = _arr(mu)
        wt = _arr(wt)
        nu1 = nu + 1
        ym = y - mu
        nu2 = nu - self.min_df
        a = 1 + (ym / sig) ** 2 / nu
        nu1ym = nu1 * ym
        sig2a = sig ** 2 * a
        nusig2a = nu * sig2a
        f = nu1ym / nusig2a
        f1 = ym / nusig2a
        n = y.shape[0]
        oo = {"Dmu": -2 * wt * f, "Dmu2": 2 * wt * nu1 * (1 / nusig2a - 2 * f1 ** 2),
              "EDmu2": np.full(n, 2 * nu1 / sig ** 2 / (nu + 3))}
        if level > 0:
            nu1nusig2a = nu1 / nusig2a
            nu2nu = nu2 / nu
            fym = f * ym
            ff1 = f * f1
            f1ym = f1 * ym
            fymf1 = fym * f1
            ymsig2a = ym / sig2a
            oo["Dth"] = np.column_stack([1 * wt * nu2 * (np.log(a) - fym / nu), -2 * wt * fym])
            oo["Dmuth"] = np.column_stack([2 * wt * (f - ymsig2a - fymf1) * nu2nu,
                                           4 * wt * f * (1 - f1ym)])
            oo["Dmu3"] = 4 * wt * f * (3 / nusig2a - 4 * f1 ** 2)
            oo["Dmu2th"] = np.column_stack([
                2 * wt * (-nu1nusig2a + 1 / sig2a + 5 * ff1 - 2 * f1ym / sig2a - 4 * fymf1 * f1) * nu2nu,
                4 * wt * (-nu1nusig2a + ff1 * 5 - 4 * ff1 * f1ym)])
            oo["EDmu3"] = np.zeros(n)
            oo["EDmu2th"] = np.column_stack([np.full(n, 4 / (sig ** 2 * (nu + 3) ** 2) * np.exp(th1)),
                                             -2 * oo["EDmu2"]])
        if level > 1:
            nu1nu = nu1 / nu
            fymf1ym = fym * f1ym
            f1ymf1 = f1ym * f1
            oo["Dmu4"] = 12 * wt * (-nu1nusig2a / nusig2a + 8 * ff1 / nusig2a - 8 * ff1 * f1 ** 2)
            oo["Dmu3th"] = np.column_stack([
                4 * wt * (-6 * f / nusig2a + 3 * f1 / sig2a + 18 * ff1 * f1 - 4 * f1ymf1 / sig2a
                          - 12 * nu1ym * f1 ** 4) * nu2nu,
                48 * wt * f * (-1 / nusig2a + 3 * f1 ** 2 - 2 * f1ymf1 * f1)])
            oo["Dth2"] = np.column_stack([
                1 * wt * (nu2 * np.log(a) + nu2nu * ym ** 2 * (-2 * nu2 - nu1 + 2 * nu1 * nu2nu
                                                              - nu1 * nu2nu * f1ym) / nusig2a),
                2 * wt * (fym - ym * ymsig2a - fymf1ym) * nu2nu,
                4 * wt * fym * (1 - f1ym)])
            term = 2 * nu2nu - 2 * nu1nu * nu2nu - 1 + nu1nu
            oo["Dmuth2"] = np.column_stack([
                2 * wt * f1 * nu2 * (term - 2 * nu2nu * f1ym + 4 * fym * nu2nu / nu - fym / nu
                                     - 2 * fymf1ym * nu2nu / nu),
                4 * wt * (-f + ymsig2a + 3 * fymf1 - ymsig2a * f1ym - 2 * fymf1 * f1ym) * nu2nu,
                8 * wt * f * (-1 + 3 * f1ym - 2 * f1ym ** 2)])
            oo["Dmu2th2"] = np.column_stack([
                2 * wt * nu2 * (-term + 10 * nu2nu * f1ym - 16 * fym * nu2nu / nu - 2 * f1ym
                                + 5 * nu1nu * f1ym - 8 * nu2nu * f1ym ** 2 + 26 * fymf1ym * nu2nu / nu
                                - 4 * nu1nu * f1ym ** 2 - 12 * nu1nu * nu2nu * f1ym ** 3) / nusig2a,
                4 * wt * (nu1nusig2a - 1 / sig2a - 11 * nu1 * f1 ** 2 + 5 * f1ym / sig2a
                          + 22 * nu1 * f1ymf1 * f1 - 4 * f1ym ** 2 / sig2a - 12 * nu1 * f1ymf1 ** 2) * nu2nu,
                8 * wt * (nu1nusig2a - 11 * nu1 * f1 ** 2 + 22 * nu1 * f1ymf1 * f1 - 12 * nu1 * f1ymf1 ** 2)])
        return oo

    def aic(self, y, mu, theta, wt, dev):
        nu, sig = self._nu_sig(theta)
        term = (-sc.gammaln((nu + 1) / 2) + sc.gammaln(nu / 2) + np.log(sig * (np.pi * nu) ** 0.5)
                + (nu + 1) * np.log1p(((_arr(y) - _arr(mu)) / sig) ** 2 / nu) / 2)
        return 2 * float(np.sum(term * _arr(wt)))

    def ls(self, y, w, theta, scale) -> dict:
        y = _arr(y)
        w = np.broadcast_to(_arr(w), y.shape)
        nu, sig = self._nu_sig(theta)
        nu2 = nu - self.min_df
        nu2nu = nu2 / nu
        nu12 = (nu + 1) / 2
        term = sc.gammaln(nu12) - sc.gammaln(nu / 2) - np.log(sig * (np.pi * nu) ** 0.5)
        ls = float(np.sum(term * w))
        term = nu2 * _psi(0, nu12) / 2 - nu2 * _psi(0, nu / 2) / 2 - 0.5 * nu2nu
        LSTH = np.column_stack([w * term, -1 * w])
        lsth = LSTH.sum(axis=0)
        term = (nu2 ** 2 * _psi(1, nu12) / 4 + nu2 * _psi(0, nu12) / 2 - nu2 ** 2 * _psi(1, nu / 2) / 4
                - nu2 * _psi(0, nu / 2) / 2 + 0.5 * nu2nu ** 2 - 0.5 * nu2nu)
        lsth2 = np.zeros((2, 2))
        lsth2[0, 0] = float(np.sum(term * w))
        return dict(ls=ls, lsth1=lsth, LSTH1=LSTH, lsth2=lsth2)

    def preinitialize(self, y) -> dict:
        if self.n_theta > 0:  # moderate df and fairly high variance
            return {"Theta": np.array([1.5, np.log(0.8 * np.std(_arr(y), ddof=1))])}
        return {}

    def initialize(self, y, weights) -> InitResult:
        y = _arr(y)
        if np.any(np.isnan(y)):
            raise ValueError("NA values not allowed for the scaled t family")
        return InitResult(y=y, weights=_arr(weights), mustart=y + (y == 0) * 0.1,
                          n=np.ones(y.shape[0]))

    def postproc(self, y, prior_weights, fitted, linear_predictors, offset, intercept) -> dict:
        th = np.round(self.get_theta(trans=True), 3)
        lab = ["Inf" if (k == 0 and v > 999) else _r_round_fmt(v, 3) for k, v in enumerate(th)]
        return dict(null_deviance=find_null_dev(self, y, linear_predictors, offset, prior_weights),
                    family=f"Scaled t({','.join(lab)})")


# ------------------------------------------------------- zero inflated Poisson (ziP)

_DXMAX = sys.float_info.max
_LEPS3 = np.log(sys.float_info.epsilon) / 3


def _l1ee(x):
    """log(1 - exp(-exp(x))) (mgcv ``l1ee``)."""
    x = _arr(x)
    ind = x < _LEPS3
    ex = np.exp(x)
    exi = ex[ind]
    with np.errstate(divide="ignore"):
        lv = np.log(1 - np.exp(-ex))
    lv[ind] = np.log(exi - exi ** 2 / 2 + exi ** 3 / 6)
    ind = x < -np.log(_DXMAX)
    lv[ind] = x[ind]
    return lv


def _lee1(x):
    """log(exp(exp(x)) - 1) (mgcv ``lee1``)."""
    x = _arr(x)
    ind = x < _LEPS3
    ex = np.exp(x)
    exi = ex[ind]
    with np.errstate(over="ignore"):
        lv = np.log(np.exp(ex) - 1)
    lv[ind] = np.log(exi + exi ** 2 / 2 + exi ** 3 / 6)
    ind = x < -np.log(_DXMAX)
    lv[ind] = x[ind]
    ind = x > np.log(np.log(_DXMAX))
    lv[ind] = ex[ind]
    return lv


def _ldg(g, deriv=4):
    """Derivatives w.r.t. gamma of the ziP log likelihood for y > 0 (mgcv ``ldg``)."""
    g = _arr(g)
    eg = np.exp(g)
    a = np.empty_like(g)
    ind_a = g > _LEPS3
    with np.errstate(over="ignore", invalid="ignore"):
        a[ind_a] = eg[ind_a] / (1 - np.exp(-eg[ind_a]))
    a[~ind_a] = 1 + eg[~ind_a] / 2 + eg[~ind_a] ** 2 / 12
    ind = g < _LEPS3
    ghi = np.log(np.log(_DXMAX)) + 1
    ii = g > ghi
    with np.errstate(over="ignore", invalid="ignore"):
        l2 = a * (a - eg - 1)
    egi = eg[ind]
    b = egi * (1 + egi / 6) / 2
    l2[ind] = a[ind] * (b - egi)
    l2[ii] = -np.exp(g[ii])
    l3 = l4 = None
    if deriv > 1:
        with np.errstate(over="ignore", invalid="ignore"):
            l3 = a * (a * (-2 * a + 3 * (eg + 1)) - 3 * eg - eg ** 2 - 1)
        l3[ind] = a[ind] * (-b - 2 * b ** 2 + 3 * b * egi - egi ** 2)
        l3[ii] = -np.exp(g[ii])
    if deriv > 2:
        with np.errstate(over="ignore", invalid="ignore"):
            l4 = a * (6 * a ** 3 - 12 * (eg + 1) * a ** 2 + 4 * eg * a + 7 * (eg + 1) ** 2 * a
                      - (4 + 3 * eg) * eg - (eg + 1) ** 3)
        l4[ind] = a[ind] * (6 * b * (3 + 3 * b + b ** 2) - 12 * egi * (1 + 2 * b + b ** 2) - 12 * b * (2 - b)
                            + 4 * egi * (1 + b) + 7 * (egi ** 2 + 2 * egi + b * egi ** 2 + 2 * b * egi + b)
                            - (4 + 3 * egi) * egi - egi * (3 + 3 * egi + egi ** 2))
        l4[ii] = -np.exp(g[ii])
    l1 = -a
    ghi = np.log(_DXMAX) / 5
    ii = g > ghi
    if np.any(ii):
        v = -np.exp(ghi)
        for arr in (l1, l2, l3, l4):
            if arr is not None:
                arr[ii] = v
    return dict(l1=l1, l2=l2, l3=l3, l4=l4)


def _lde(eta, deriv=4):
    """Derivatives w.r.t. eta of the ziP log likelihood for y > 0 (mgcv ``lde``)."""
    eta = _arr(eta)
    ind = eta < _LEPS3
    ii = eta > np.log(_DXMAX)
    et = np.exp(eta)
    eti = et[ind]
    l1 = et.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        l1[~ind] = et[~ind] / (np.exp(et[~ind]) - 1)
    b = -eti * (1 + eti / 6) / 2
    l1[ind] = 1 + b
    l1[ii] = 0
    with np.errstate(over="ignore", invalid="ignore"):
        l2 = l1 * ((1 - et) - l1)
    l2[ind] = -b * (1 + eti + b) - eti
    l2[ii] = 0
    l3 = l4 = None
    if deriv > 1:
        ii = eta > np.log(_DXMAX) / 2
        with np.errstate(over="ignore", invalid="ignore"):
            l3 = l1 * ((1 - et) ** 2 - et - 3 * (1 - et) * l1 + 2 * l1 ** 2)
        l3[ind] = l1[ind] * (-3 * eti + eti ** 2 - 3 * (-eti + b - eti * b) + 2 * b * (2 + b))
        l3[ii] = 0
    if deriv > 2:
        ii = eta > np.log(_DXMAX) / 3
        with np.errstate(over="ignore", invalid="ignore"):
            l4 = l1 * ((3 * et - 4) * et + 4 * et * l1 + (1 - et) ** 3 - 7 * (1 - et) ** 2 * l1
                       + 12 * (1 - et) * l1 ** 2 - 6 * l1 ** 3)
        l4[ii] = 0
        l4[ind] = l1[ind] * (4 * l1[ind] * eti - eti ** 3 - b - 7 * b * eti ** 2 - eti ** 2 - 5 * eti
                             - 10 * b * eti - 12 * eti * b ** 2 - 6 * b ** 2 - 6 * b ** 3)
    return dict(l1=l1, l2=l2, l3=l3, l4=l4)


def zipll(y, g, eta, deriv=0) -> dict:
    """Zero inflated Poisson log likelihood and derivatives w.r.t. gamma (log Poisson mean)
    and eta, with 1 - p = exp(-exp(eta)) (mgcv ``zipll``). Derivative columns are ordered
    (g, e), (gg, ge, ee), (ggg, gge, gee, eee), (gggg, ggge, ggee, geee, eeee)."""
    y = _arr(y)
    g = _arr(g)
    eta = _arr(eta)
    zind = y == 0
    yp = y[~zind]
    et = np.exp(eta)
    lv = et.copy()
    lv[zind] = -et[zind]
    lv[~zind] = _l1ee(eta[~zind]) + yp * g[~zind] - _lee1(g[~zind]) - sc.gammaln(yp + 1)
    p = 1 - np.exp(-et)
    out = dict(l=lv, l1=None, l2=None, l3=None, l4=None, El2=None)
    if deriv:
        n = y.shape[0]
        le = _lde(eta, deriv)
        lg = _ldg(g, deriv)
        l1 = np.zeros((n, 2))
        l1[~zind, 0] = yp + lg["l1"][~zind]
        l1[zind, 1] = lv[zind]
        l1[~zind, 1] = le["l1"][~zind]
        l2 = np.zeros((n, 3))
        El2 = np.zeros((n, 3))
        l2[~zind, 0] = lg["l2"][~zind]
        l2[~zind, 2] = le["l2"][~zind]
        l2[zind, 2] = lv[zind]
        El2[:, 0] = p * lg["l2"]
        El2[:, 2] = -(1 - p) * et + p * le["l2"]
        out.update(l1=l1, l2=l2, El2=El2)
        if deriv > 1:
            l3 = np.zeros((n, 4))
            l3[~zind, 0] = lg["l3"][~zind]
            l3[~zind, 3] = le["l3"][~zind]
            l3[zind, 3] = lv[zind]
            out["l3"] = l3
        if deriv > 3:
            l4 = np.zeros((n, 5))
            l4[~zind, 0] = lg["l4"][~zind]
            l4[~zind, 4] = le["l4"][~zind]
            l4[zind, 4] = lv[zind]
            out["l4"] = l4
    return out


def _lind(l, th, deriv=0, k=0) -> dict:
    """th[0] + (k + exp(th[1])) l and its derivatives (mgcv ``lind``)."""
    l = _arr(l)
    th2 = np.exp(th[1])
    r = {"p": th[0] + (k + th2) * l, "p.l": k + th2, "p.ll": 0.0}
    if deriv:
        n = l.shape[0]
        p_th = np.zeros((n, 2))
        p_th[:, 0] = 1
        p_th[:, 1] = th2 * l
        p_lth = np.zeros((n, 2))
        p_lth[:, 1] = th2
        p_th2 = np.zeros((n, 3))
        p_th2[:, 2] = l * th2
        p_lth2 = np.zeros((n, 3))
        p_lth2[:, 2] = th2
        r.update({"p.th": p_th, "p.lth": p_lth, "p.llth": np.zeros((n, 2)), "p.lllth": np.zeros((n, 2)),
                  "p.lll": 0.0, "p.llll": 0.0, "p.th2": p_th2, "p.lth2": p_lth2,
                  "p.llth2": np.zeros((n, 3))})
    return r


class ziP(ExtendedFamily):
    """Zero inflated Poisson, in terms of the log Poisson mean gamma (the linear predictor):
    1 - p = exp(-exp(theta[0] + (b + exp(theta[1])) gamma)), p being the probability of
    potential presence (mgcv ``ziP``). Fitted values are gamma; ``predict(type="response")``
    gives E(y)."""

    family = "zero inflated Poisson"
    valid_links = ("identity",)
    default_link = "identity"
    no_r_sq = True

    def __init__(self, theta=None, link="identity", b=0.0):
        super().__init__(link)
        self.n_theta = 2
        if theta is not None:  # fixed theta
            ini = np.array([theta[0], theta[1]], dtype=float)
            self.n_theta = 0
        else:
            ini = np.zeros(2)
        self.b = max(float(b), 0.0)
        self.ini_theta = ini
        self.put_theta(ini)

    def get_theta(self, trans: bool = False) -> np.ndarray:
        th = self._theta.copy()
        if trans:
            th[1] = self.b + np.exp(th[1])
        return th

    def validmu(self, mu) -> bool:
        return bool(np.all(np.isfinite(_arr(mu))))

    def _p_lp(self, mu, theta):
        return theta[0] + (self.b + np.exp(theta[1])) * _arr(mu)

    def dev_resids(self, y, mu, wt, theta=None):  # -2 log likelihood; weights not used (mgcv)
        theta = self._th(theta)
        return -2 * zipll(y, mu, self._p_lp(mu, theta), deriv=0)["l"]

    def Dd(self, y, mu, theta, wt=None, level=0) -> dict:
        theta = self._th(theta)
        deriv = 1
        if level == 1:
            deriv = 2
        elif level > 1:
            deriv = 4
        y = _arr(y)
        mu = _arr(mu)
        n = y.shape[0]
        wt = np.ones(n) if wt is None else np.broadcast_to(_arr(wt), (n,))
        g = _lind(mu, theta, level, self.b)
        z = zipll(y, mu, g["p"], deriv)
        l1, l2, El2 = z["l1"], z["l2"], z["El2"]
        pl, pll = g["p.l"], g["p.ll"]
        c = lambda v: v[:, None]  # noqa: E731 - column vector, for R's recycling
        oo = {"Dmu": -2 * wt * (l1[:, 0] + l1[:, 1] * pl),
              "Dmu2": -2 * wt * (l2[:, 0] + 2 * l2[:, 1] * pl + l2[:, 2] * pl ** 2 + l1[:, 1] * pll),
              "EDmu2": -2 * wt * (El2[:, 0] + 2 * El2[:, 1] * pl + El2[:, 2] * pl ** 2)}
        if level > 0:
            l3 = z["l3"]
            pth, plth, pllth, plll = g["p.th"], g["p.lth"], g["p.llth"], g["p.lll"]
            w = c(wt)
            oo["Dth"] = -2 * w * c(l1[:, 1]) * pth
            oo["Dmuth"] = -2 * w * (c(l2[:, 1]) * pth + c(l2[:, 2] * pl) * pth + c(l1[:, 1]) * plth)
            oo["Dmu2th"] = -2 * w * (c(l3[:, 1]) * pth + 2 * c(l3[:, 2] * pl) * pth + 2 * c(l2[:, 1]) * plth
                                     + c(l3[:, 3] * pl ** 2) * pth
                                     + c(l2[:, 2]) * (2 * pl * plth + pth * pll) + c(l1[:, 1]) * pllth)
            oo["Dmu3"] = -2 * wt * (l3[:, 0] + 3 * l3[:, 1] * pl + 3 * l3[:, 2] * pl ** 2 + 3 * l2[:, 1] * pll
                                    + l3[:, 3] * pl ** 3 + 3 * l2[:, 2] * pl * pll + l1[:, 1] * plll)
        if level > 1:
            l4 = z["l4"]
            pth2, plth2, pllth2, plllth, pllll = g["p.th2"], g["p.lth2"], g["p.llth2"], g["p.lllth"], g["p.llll"]
            pthth = np.column_stack([pth[:, 0] ** 2, pth[:, 0] * pth[:, 1], pth[:, 1] ** 2])
            oo["Dth2"] = -2 * w * (c(l2[:, 2]) * pthth + c(l1[:, 1]) * pth2)
            plthth = np.column_stack([pth[:, 0] * plth[:, 0] * 2, pth[:, 0] * plth[:, 1] + pth[:, 1] * plth[:, 0],
                                      pth[:, 1] * plth[:, 1] * 2])
            oo["Dmuth2"] = -2 * w * (c(l3[:, 2]) * pthth + c(l2[:, 1]) * pth2 + c(l3[:, 3] * pl) * pthth
                                     + c(l2[:, 2]) * (pth2 * pl + plthth) + c(l1[:, 1]) * plth2)
            plthlth = np.column_stack([plth[:, 0] * plth[:, 0] * 2, plth[:, 0] * plth[:, 1] + plth[:, 1] * plth[:, 0],
                                       plth[:, 1] * plth[:, 1] * 2])
            pllthth = np.column_stack([pth[:, 0] * pllth[:, 0] * 2,
                                       pth[:, 0] * pllth[:, 1] + pth[:, 1] * pllth[:, 0],
                                       pth[:, 1] * pllth[:, 1] * 2])
            oo["Dmu2th2"] = -2 * w * (c(l4[:, 2]) * pthth + c(l3[:, 1]) * pth2 + 2 * c(l4[:, 3]) * pthth * pl
                                      + 2 * c(l3[:, 2]) * (pth2 * pl + plthth) + 2 * c(l2[:, 1]) * plth2
                                      + c(l4[:, 4]) * pthth * pl ** 2
                                      + c(l3[:, 3]) * (pth2 * pl ** 2 + 2 * plthth * pl + pthth * pll)
                                      + c(l2[:, 2]) * (plthlth + 2 * pl * plth2 + pllthth + pth2 * pll)
                                      + c(l1[:, 1]) * pllth2)
            oo["Dmu3th"] = -2 * w * (c(l4[:, 1]) * pth + 3 * c(l4[:, 2]) * pth * pl + 3 * c(l3[:, 1]) * plth
                                     + 2 * c(l4[:, 3]) * pth * pl ** 2
                                     + c(l3[:, 2]) * (6 * plth * pl + 3 * pth * pll) + 3 * c(l2[:, 1]) * pllth
                                     + c(l4[:, 3]) * pth * pl ** 2 + c(l4[:, 4]) * pth * pl ** 3
                                     + 3 * c(l3[:, 3]) * (pl ** 2 * plth + pth * pl * pll)
                                     + c(l2[:, 2]) * (3 * plth * pll + 3 * pl * pllth + pth * plll)
                                     + c(l1[:, 1]) * plllth)
            oo["Dmu4"] = -2 * wt * (l4[:, 0] + 4 * l4[:, 1] * pl + 6 * l4[:, 2] * pl ** 2 + 6 * l3[:, 1] * pll
                                    + 4 * l4[:, 3] * pl ** 3 + 12 * l3[:, 2] * pl * pll + 4 * l2[:, 1] * plll
                                    + l4[:, 4] * pl ** 4 + 6 * l3[:, 3] * pl ** 2 * pll
                                    + l2[:, 2] * (4 * pl * plll + 3 * pll ** 2) + l1[:, 1] * pllll)
        return oo

    def aic(self, y, mu, theta, wt, dev):
        theta = self._th(theta)
        return float(np.sum(-2 * _arr(wt) * zipll(y, mu, self._p_lp(mu, theta), 0)["l"]))

    def ls(self, y, w, theta, scale) -> dict:  # zero: the deviance is -2 log likelihood
        return dict(ls=0.0, lsth1=np.zeros(2), LSTH1=np.zeros((len(y), 2)), lsth2=np.zeros((2, 2)))

    def initialize(self, y, weights) -> InitResult:
        y = _arr(y)
        if np.any(y < 0):
            raise ValueError("negative values not allowed for the zero inflated Poisson family")
        if not np.allclose(y, np.round(y), rtol=1.5e-8, atol=0):
            raise ValueError("Non-integer response variables are not allowed with ziP ")
        if np.min(y) == 0 and np.max(y) == 1:
            raise ValueError("Using ziP for binary data makes no sense")
        return InitResult(y=y, weights=_arr(weights), mustart=np.log(y + (y == 0) / 5),
                          n=np.ones(y.shape[0]))

    def saturated_ll(self, y, wt=None):
        """-2 times the saturated log likelihood, per datum."""
        y = _arr(y)
        wt = np.ones(y.shape[0]) if wt is None else _arr(wt)
        pind = y > 0
        wt = wt[pind]
        yp = y[pind]
        mu = np.log(yp)
        theta = self.get_theta()
        r = self.Dd(yp, mu, theta, wt)
        lv = self.dev_resids(yp, mu, wt, theta)
        lmax = np.max(np.abs(lv))
        ucov = np.abs(r["Dmu"]) > lmax * 1e-7
        k = 0
        while True:
            step = -r["Dmu"] / r["Dmu2"]
            step[~ucov] = 0
            mu1 = mu + step
            l1 = self.dev_resids(yp, mu1, wt, theta)
            ind = (l1 > lv) & ucov
            kk = 0
            while np.any(ind) and kk < 50:
                step[ind] = step[ind] / 2
                mu1 = mu + step
                l1 = self.dev_resids(yp, mu1, wt, theta)
                ind = (l1 > lv) & ucov
                kk += 1
            mu = mu1
            lv = l1
            r = self.Dd(yp, mu, theta, wt)
            ucov = np.abs(r["Dmu"]) > lmax * 1e-7
            k += 1
            if not np.any(ucov) or k == 100:
                break
        out = np.zeros(y.shape[0])
        out[pind] = lv
        return out

    def postproc(self, y, prior_weights, fitted, linear_predictors, offset, intercept) -> dict:
        th = self.get_theta(trans=True)
        lf = self.saturated_ll(y, prior_weights)
        l2 = self.dev_resids(y, linear_predictors, prior_weights)
        y = _arr(y)

        def fnull(gamma):
            return float(np.sum(self.dev_resids(y, np.full(y.shape[0], gamma), prior_weights)))

        meany = float(np.mean(y))
        null_dev = r_optimize(fnull, meany / 5, meany * 3)[1] - float(np.sum(lf))
        return dict(family="Zero inflated Poisson(" + ",".join(_r_round_fmt(v, 3) for v in th) + ")",
                    deviance=float(np.sum(l2 - lf)), null_deviance=null_dev)

    def residuals(self, obj, type="deviance"):
        if type == "working":
            return obj.working_residuals
        if type == "response":
            # mgcv calls predict.gam: exact, not discretized, for discrete bam fits too
            return obj.y - obj.predict(type="response", discrete=False)
        if type == "deviance":
            y = obj.y
            res = self.dev_resids(y, obj.linear_predictors, obj.prior_weights) \
                - self.saturated_ll(y, obj.prior_weights)
            fv = obj.predict(type="response", discrete=False)
            return np.sqrt(np.maximum(res, 0)) * np.sign(y - fv)
        raise ValueError(f"{type} residuals are not available for the ziP family")

    def predict_response(self, se, X, beta, off, Vb):
        """E(y) (and its approximate standard error) from the model matrix rows X."""
        gamma = off + X @ beta
        sev = np.sqrt(np.maximum(0, np.sum((X @ Vb) * X, axis=1))) if se else None
        return self.response_from_lp(gamma, sev)

    def response_from_lp(self, gamma, sev=None):
        """E(y) (and its approximate standard error, given the linear predictor's ``sev``)
        from the linear predictor of the Poisson mean (mgcv's ziP ``predict``)."""
        theta = self.get_theta()
        gamma = _arr(gamma)
        eta = theta[0] + (self.b + np.exp(theta[1])) * gamma
        et = np.exp(eta)
        p = 1 - np.exp(-et)
        lam = np.exp(gamma)
        ind = gamma < np.log(sys.float_info.epsilon) / 2
        mu = p.copy()
        mu[~ind] = lam[~ind] / (1 - np.exp(-lam[~ind]))
        mu[ind] = 1
        fit = p * mu
        if sev is None:
            return fit, None
        dp_dg = np.exp(-et) * et * (self.b + np.exp(theta[1]))
        dmu_dg = (lam + 1) * mu - mu ** 2
        return fit, np.abs(dp_dg * mu + dmu_dg * p) * sev


# ---------------------------------------------------------- ordered categorical


def _fdiff(a, b):
    """Cancellation resistant F(b) - F(a), b > a, F the logistic cdf."""
    h = np.ones(b.shape[0])
    h[b > 0] = -1
    with np.errstate(over="ignore"):
        eb = np.exp(b * h)
    h = h * 0 + 1
    h[a > 0] = -1
    with np.errstate(over="ignore"):
        ea = np.exp(a * h)
    ind = b < 0
    bi, ai = eb[ind], ea[ind]
    h[ind] = bi / (1 + bi) - ai / (1 + ai)
    ind1 = a > 0
    bi, ai = eb[ind1], ea[ind1]
    h[ind1] = (ai - bi) / ((ai + 1) * (bi + 1))
    ind = ~ind & ~ind1
    bi, ai = eb[ind], ea[ind]
    h[ind] = (1 - ai * bi) / ((bi + 1) * (ai + 1))
    return h


def _abcd(x, level=-1):
    h = np.ones(x.shape[0])
    h[x > 0] = -1
    ex = np.exp(x * h)
    ex1 = ex + 1
    ex1k = ex1 ** 2
    aj = -ex / ex1k
    bj = cj = dj = None
    if level >= 0:
        ex1k = ex1k * ex1
        ex2 = ex ** 2
        bj = h * (ex - ex ** 2) / ex1k
        if level > 0:
            ex1k = ex1k * ex1
            ex3 = ex2 * ex
            cj = (-ex3 + 4 * ex2 - ex) / ex1k
            if level > 1:
                ex1k = ex1k * ex1
                ex4 = ex3 * ex
                dj = h * (-ex4 + 11 * ex3 - 11 * ex2 + ex) / ex1k
    return aj, bj, cj, dj


def _ocat_alpha(theta):
    """The R + 1 thresholds (-Inf, -1, -1 + cumsum(exp(theta)), Inf)."""
    R = len(theta) + 2
    alpha = np.zeros(R + 1)
    alpha[0] = -np.inf
    alpha[R] = np.inf
    alpha[1] = -1
    if R > 2:
        alpha[2:R] = alpha[1] + np.cumsum(np.exp(theta))
    return alpha


class ocat(ExtendedFamily):
    """Ordered categorical model for classes 1..R, by a logistic latent variable with cut
    points -1, -1 + cumsum(exp(theta)) (mgcv ``ocat``). Supply ``R`` or ``theta`` (R - 2
    values: negative ones are starting values, positive ones fix the cut points)."""

    family = "Ordered Categorical"
    valid_links = ("identity",)
    default_link = "identity"
    no_r_sq = True

    def __init__(self, theta=None, link="identity", R=None):
        super().__init__(link)
        if theta is None and R is None:
            raise ValueError("Must supply theta or R to ocat")
        if theta is not None:
            theta = np.atleast_1d(_arr(theta))
            R = theta.shape[0] + 2
        R = int(R)
        self.n_theta = R - 2
        if theta is not None and np.sum(theta == 0) == 0:
            if np.any(theta < 0):
                ini = np.log(np.abs(theta))
            else:
                ini = np.log(theta)
                self.n_theta = 0
        else:
            ini = np.full(R - 2, -1.0)
        self.R = R
        self.ini_theta = ini
        self.put_theta(ini)

    def get_theta(self, trans: bool = False) -> np.ndarray:
        theta = self._theta.copy()
        if trans:  # the finite cut points
            R = theta.shape[0] + 2
            alpha = np.zeros(R - 1)
            alpha[0] = -1
            if R > 2:
                alpha[1:] = alpha[0] + np.cumsum(np.exp(theta))
            theta = alpha
        return theta

    def validmu(self, mu) -> bool:
        return bool(np.all(np.isfinite(_arr(mu))))

    def _dev(self, y, mu, wt, theta=None):
        theta = self._th(theta)
        alpha = _ocat_alpha(theta)
        yi = np.asarray(y).astype(int)
        al1 = alpha[yi]
        al0 = alpha[yi - 1]
        mu = _arr(mu)
        s = np.sign((al1 + al0) / 2 - mu)
        f = _fdiff(al0 - mu, al1 - mu)
        return -2 * _arr(wt) * np.log(f), s

    def dev_resids(self, y, mu, wt, theta=None):
        return self._dev(y, mu, wt, theta)[0]

    def Dd(self, y, mu, theta, wt=None, level=0) -> dict:
        theta = np.atleast_1d(_arr(theta))
        y = np.asarray(y).astype(int)
        mu = _arr(mu)
        n = y.shape[0]
        wt = np.ones(n) if wt is None else np.broadcast_to(_arr(wt), (n,)).astype(float)
        R = theta.shape[0] + 2
        alpha = _ocat_alpha(theta)
        al1mu = alpha[y] - mu
        al0mu = alpha[y - 1] - mu
        f = np.maximum(_fdiff(al0mu, al1mu), sys.float_info.min)
        a1, b1, c1, d1 = _abcd(al1mu, level)
        a0, b0, c0, d0 = _abcd(al0mu, level)
        a = a1 - a0
        oo = {"D": -2 * wt * np.log(f)}
        if level >= 0:
            b = b1 - b0
            oo["Dmu"] = -2 * wt * a / f
            a2 = a ** 2
            oo["Dmu2"] = 2 * wt * (a2 / f - b) / f
            oo["EDmu2"] = oo["Dmu2"]
        if R < 3:
            level = 0  # no free parameters
        if level > 0:
            c = c1 - c0
            f2 = f ** 2
            a3 = a2 * a
            oo["Dmu3"] = 2 * wt * (-c - 2 * a3 / f2 + 3 * a * b / f) / f
            Dmua0 = 2 * (a0 * a / f - b0) / f
            Dmua1 = -2 * (a1 * a / f - b1) / f
            Dmu2a0 = -2 * (c0 + (a0 * (2 * a2 / f - b) - 2 * b0 * a) / f) / f
            Dmu2a1 = 2 * (c1 + (2 * (a1 * a2 / f - b1 * a) - a1 * b) / f) / f
            Da0 = -2 * a0 / f
            Da1 = 2 * a1 / f
            Dth = np.zeros((n, R - 2))
            Dmuth = np.zeros((n, R - 2))
            Dmu2th = np.zeros((n, R - 2))
            for k in range(1, R - 1):
                etk = np.exp(theta[k - 1])
                ind = y == k + 1
                wti = wt[ind]
                Dth[ind, k - 1] = wti * Da1[ind] * etk
                Dmuth[ind, k - 1] = wti * Dmua1[ind] * etk
                Dmu2th[ind, k - 1] = wti * Dmu2a1[ind] * etk
                if R > k + 2:
                    ind = (y > k + 1) & (y < R)
                    wti = wt[ind]
                    Dth[ind, k - 1] = wti * (Da1[ind] + Da0[ind]) * etk
                    Dmuth[ind, k - 1] = wti * (Dmua1[ind] + Dmua0[ind]) * etk
                    Dmu2th[ind, k - 1] = wti * (Dmu2a1[ind] + Dmu2a0[ind]) * etk
                ind = y == R
                wti = wt[ind]
                Dth[ind, k - 1] = wti * Da0[ind] * etk
                Dmuth[ind, k - 1] = wti * Dmua0[ind] * etk
                Dmu2th[ind, k - 1] = wti * Dmu2a0[ind] * etk
            oo.update(Dth=Dth, Dmuth=Dmuth, Dmu2th=Dmu2th, EDmu2th=Dmu2th)
        if level > 1:
            d = d1 - d0
            oo["Dmu4"] = 2 * wt * ((3 * b ** 2 + 4 * a * c) / f + a2 * (6 * a2 / f - 12 * b) / f2 - d) / f
            Dmu3a0 = 2 * ((a0 * c + 3 * c0 * a + 3 * b0 * b) / f - d0
                          + 6 * a * (a0 * a2 / f - b0 * a - a0 * b) / f2) / f
            Dmu3a1 = 2 * (d1 - (a1 * c + 3 * (c1 * a + b1 * b)) / f
                          + 6 * a * (b1 * a - a1 * a2 / f + a1 * b) / f2) / f
            Dmua0a0 = 2 * (c0 + (2 * a0 * (b0 - a0 * a / f) - b0 * a) / f) / f
            Dmua1a1 = 2 * ((b1 * a + 2 * a1 * (b1 - a1 * a / f)) / f - c1) / f
            Dmua0a1 = 2 * (a0 * (2 * a1 * a / f - b1) - b0 * a1) / f2
            Dmu2a0a0 = 2 * (d0 + (b0 * (2 * b0 - b) + 2 * c0 * (a0 - a)) / f
                            + 2 * (b0 * a2 + a0 * (3 * a0 * a2 / f - 4 * b0 * a - a0 * b)) / f2) / f
            Dmu2a1a1 = 2 * ((2 * c1 * (a + a1) + b1 * (2 * b1 + b)) / f
                            + 2 * (a1 * (3 * a1 * a2 / f - a1 * b) - b1 * a * (a + 4 * a1)) / f2 - d1) / f
            Dmu2a0a1 = 0
            Da0a0 = 2 * (b0 + a0 ** 2 / f) / f
            Da1a1 = -2 * (b1 - a1 ** 2 / f) / f
            Da0a1 = -2 * a0 * a1 / f2
            n2d = (R - 2) * (R - 1) // 2
            Dmu3th = np.zeros((n, R - 2))
            Dth2 = np.zeros((n, n2d))
            Dmuth2 = np.zeros((n, n2d))
            Dmu2th2 = np.zeros((n, n2d))
            i = -1
            for j in range(1, R - 1):
                for k in range(j, R - 1):
                    i += 1
                    ind = y >= j
                    wti = wt[ind]
                    ar_k = np.full(n, np.exp(theta[k - 1]))
                    ar1_k = ar_k.copy()
                    ar_k[(y == R) | (y <= k)] = 0
                    ar1_k[y < k + 2] = 0
                    ar_j = np.full(n, np.exp(theta[j - 1]))
                    ar1_j = ar_j.copy()
                    ar_j[(y == R) | (y <= j)] = 0
                    ar1_j[y < j + 2] = 0
                    ar_kj = np.zeros(n)
                    ar1_kj = np.zeros(n)
                    if k == j:
                        ar_kj[(y > k) & (y < R)] = np.exp(theta[k - 1])
                        ar1_kj[y > k + 1] = np.exp(theta[k - 1])
                        Dmu3th[ind, k - 1] = wti * (Dmu3a1[ind] * ar_k[ind] + Dmu3a0[ind] * ar1_k[ind])
                    Dth2[:, i] = wt * (Da1a1 * ar_k * ar_j + Da0a1 * ar_k * ar1_j + Da1 * ar_kj
                                       + Da0a0 * ar1_k * ar1_j + Da0a1 * ar1_k * ar_j + Da0 * ar1_kj)
                    Dmuth2[:, i] = wt * (Dmua1a1 * ar_k * ar_j + Dmua0a1 * ar_k * ar1_j + Dmua1 * ar_kj
                                         + Dmua0a0 * ar1_k * ar1_j + Dmua0a1 * ar1_k * ar_j + Dmua0 * ar1_kj)
                    Dmu2th2[:, i] = wt * (Dmu2a1a1 * ar_k * ar_j + Dmu2a0a1 * ar_k * ar1_j + Dmu2a1 * ar_kj
                                          + Dmu2a0a0 * ar1_k * ar1_j + Dmu2a0a1 * ar1_k * ar_j
                                          + Dmu2a0 * ar1_kj)
            oo.update(Dmu3th=Dmu3th, Dth2=Dth2, Dmuth2=Dmuth2, Dmu2th2=Dmu2th2)
        return oo

    def aic(self, y, mu, theta, wt, dev):
        theta = self._th(theta)
        alpha = _ocat_alpha(theta)
        yi = np.asarray(y).astype(int)
        f = _fdiff(alpha[yi - 1] - _arr(mu), alpha[yi] - _arr(mu))
        return -2 * float(np.sum(np.log(f) * _arr(wt)))

    def ls(self, y, w, theta, scale) -> dict:  # zero: the deviance is -2 log likelihood
        k = self.R - 2
        return dict(ls=0.0, lsth1=np.zeros(k), LSTH1=np.zeros((len(y), k)), lsth2=np.zeros((k, k)))

    def preinitialize(self, y) -> dict:
        R3 = self._theta.shape[0] + 2
        y = _arr(y)
        if R3 > 2 and self.n_theta > 0:  # initialize theta from the counts in each class
            yy = np.concatenate([np.arange(1, R3 + 1), y])
            yf = yy[np.isfinite(yy)].astype(int)
            p = np.cumsum(np.bincount(yf, minlength=np.max(yf) + 1)[1:] / yf.shape[0])
            eta = 5.0 if p[0] == 0 else -1 - np.log(p[0] / (1 - p[0]))
            th = np.full(R3 - 1, -1.0)
            for i in range(2, R3):
                th[i - 1] = np.log(p[i - 1] / (1 - p[i - 1])) + eta
            th = np.diff(th)
            th[th <= 0.01] = 0.01
            return {"Theta": np.log(th)}
        return {}

    def initialize(self, y, weights) -> InitResult:
        y = _arr(y)
        R = self._theta.shape[0] + 2
        if np.any(y < 1) or np.any(y > R):
            raise ValueError("values out of range")
        alpha = np.zeros(R + 1)
        alpha[0] = -2
        alpha[1] = -1
        if R > 2:
            alpha[2:R] = alpha[1] + np.cumsum(np.exp(self.get_theta()))
        alpha[R] = alpha[R - 1] + 1
        yi = y.astype(int)
        return InitResult(y=y, weights=_arr(weights), mustart=(alpha[yi] + alpha[yi - 1]) / 2,
                          n=np.ones(y.shape[0]))

    def postproc(self, y, prior_weights, fitted, linear_predictors, offset, intercept) -> dict:
        lab = ",".join(_r_round_fmt(v, 2) for v in self.get_theta(trans=True))
        return dict(null_deviance=find_null_dev(self, y, linear_predictors, offset, prior_weights),
                    family=f"Ordered Categorical({lab})")

    def residuals(self, obj, type="deviance"):
        if type == "working":
            return obj.working_residuals
        if type == "response":  # observed class minus the class of the latent mean
            alpha = _ocat_alpha(self.get_theta())
            mu = obj.linear_predictors
            fv = np.full(mu.shape[0], np.nan)
            for i in range(alpha.shape[0] - 1):
                fv[(mu > alpha[i]) & (mu <= alpha[i + 1])] = i + 1
            return obj.y - fv
        if type == "deviance":
            res, s = self._dev(obj.y, obj.fitted_values, obj.prior_weights)
            return np.sqrt(np.maximum(res, 0)) * s
        raise ValueError(f"{type} residuals are not available for the ocat family")

    def predict_response(self, se, X, beta, off, Vb):
        """Class probabilities (an n by R matrix) and approximate standard errors."""
        mu = off + X @ beta
        sev = np.sqrt(np.maximum(0, np.sum((X @ Vb) * X, axis=1))) if se else None
        return self.response_from_lp(mu, sev)

    def response_from_lp(self, mu, sev=None):
        """Class probabilities (an n by R matrix) and, given the latent mean's ``sev``,
        their approximate standard errors (mgcv's ocat ``predict``)."""
        theta = self.get_theta(trans=True)
        mu = _arr(mu)
        R = theta.shape[0]
        n = mu.shape[0]
        prob = np.zeros((n, R + 2))
        dp = np.zeros((n, R + 2))
        prob[:, R + 1] = 1
        for i in range(R):
            x = theta[i] - mu
            ind = x > 0
            prob[ind, i + 1] = 1 / (1 + np.exp(-x[ind]))
            ex = np.exp(x[~ind])
            prob[~ind, i + 1] = ex / (1 + ex)
            dp[:, i + 1] = prob[:, i + 1] * (prob[:, i + 1] - 1)
        prob = np.diff(prob, axis=1)
        dp = np.diff(dp, axis=1)
        return prob, (sev[:, None] * np.abs(dp) if sev is not None else None)


_FAMILIES.update({"nb": nb, "tw": tw, "betar": betar, "scat": scat, "ziP": ziP, "ocat": ocat})
