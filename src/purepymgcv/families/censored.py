"""Censored response families: port of mgcv's ``cpois``, ``cnorm``, ``bcg`` (Simon N.
Wood) and ``clog`` (Chris Shen) from ``efam.r``, with the helpers ``dppois``
(``efam.r``), ``dpnorm`` and ``logexm1`` (``misc.r``), mgcv 1.9-5.

The response is a two column matrix: the first column is ``y``; the second column says
how the observation is censored. Equal to ``y``: uncensored; ``-Inf`` (``bcg``: 0 or
less): left censored at ``y``; ``Inf``: right censored at ``y``; any other value: the
other end of the interval in which the observation lies. A plain vector response means
no censoring. ``initialize`` turns the matrix into a :class:`CensoredResponse` (mgcv: ``y``
with ``attr(y, "censor")``), which the families' functions read.

As in mgcv, the deviance of interval censored observations is taken relative to their
saturated likelihood. The AIC is -2 log likelihood (deviance less twice the saturated
log likelihood) for all four families: a deliberate deviation for ``cnorm``, ``bcg`` and
``clog``, whose mgcv 1.9-5 AICs leave out terms that depend on the fit (see
``_Censored.aic``). More deliberate deviations from mgcv 1.9-5: ``cpois`` uses the prior
weights, which mgcv's ignores, and its Fisher weights for zero counts are positive (see
``cpois``); ``clog``'s ``log1pexp`` is log(1 + e^x) for every x, where mgcv's returns e^x
for 33.3 < x <= 37 (see ``_log1pexp``); a negative theta given to ``cnorm`` (or sigma to
``bcg``) starts the estimation at the standard deviation -theta, as mgcv documents, where
mgcv's start at log sd = theta.
"""

from __future__ import annotations

import math
import sys
import warnings

import numpy as np
from scipy import special as sc

from .extended import CensoredResponse, ExtendedFamily, _r_round_fmt, find_null_dev
from .glm import _FAMILIES, InitResult

__all__ = ["bcg", "clog", "cnorm", "cpois"]

_EPS = sys.float_info.epsilon
_XT = math.log(1 / _EPS) + 1  # mgcv logexm1/logexp1: log(1/.Machine$double.eps) + 1
_LN_SQRT_2PI = 0.918938533204672741780329736406  # R's M_LN_SQRT_2PI
_LOG2 = math.log(2)
_HALF_LOG_2PI = math.log(2 * math.pi) / 2


def _arr(x):
    return np.asarray(x, dtype=np.float64)


def _vec(x, n: int):
    """x as a float n-vector (R recycling a length one argument)."""
    x = _arr(x)
    return np.array(np.broadcast_to(x, (n,)), dtype=np.float64) if x.shape != (n,) else x


def _ycens(y):
    """(y, yat): the response and mgcv's ``attr(y, "censor")`` (y itself when absent:
    no censoring). A two column response (mgcv's matrix ``y``) is split."""
    yat = getattr(y, "censor", None)
    yv = np.asarray(y, dtype=np.float64)
    if yv.ndim == 2:
        return np.ascontiguousarray(yv[:, 0]), np.ascontiguousarray(yv[:, 1])
    if yat is None:
        return yv, yv
    return yv, np.asarray(yat, dtype=np.float64)


def censored_response(y, check_nonneg: bool = False):
    """mgcv's censored family ``initialize``: a two column response becomes y (first
    column) with ``attr(y, "censor")`` (second column); a vector is left as it is."""
    if isinstance(y, CensoredResponse):
        return y
    ya = np.asarray(y, dtype=np.float64)
    if ya.ndim == 2 and ya.shape[1] == 1:
        ya = ya[:, 0]
    if ya.ndim == 2:
        if ya.shape[1] != 2:
            raise ValueError("a censored response must be a vector or a two column matrix")
        out = CensoredResponse(ya[:, 0], ya[:, 1])
        if check_nonneg and np.any(np.asarray(out) < 0):
            raise ValueError("response must be non-negative")
        return out
    return ya


def _initialize(family, y, weights, check_nonneg=False) -> InitResult:
    yy = censored_response(y, check_nonneg)
    yv = np.asarray(yy, dtype=np.float64)
    if family.link == "identity":
        mustart = yv.copy()
    else:  # mgcv: pmax(y, min(y > 0))
        mustart = np.maximum(yv, float(np.min(yv > 0)))
    return InitResult(y=yy, weights=_arr(weights), mustart=mustart, n=np.ones(yv.shape[0]))


# ----------------------------------------------------------------- shared helpers


def _logexm1(x):
    """mgcv ``logexm1``: log(e^x - 1) avoiding over/underflow."""
    x = np.array(x, dtype=np.float64, copy=True)
    ii = x < _XT
    with np.errstate(divide="ignore", invalid="ignore"):
        x[ii] = np.log(np.expm1(x[ii]))
    return x


def _logexp1(x):
    """mgcv ``logexp1`` (local to cnorm/bcg ``Dd``): log(e^x + 1)."""
    x = np.array(x, dtype=np.float64, copy=True)
    ii = x < _XT
    x[ii] = np.log(np.exp(x[ii]) + 1)
    return x


def _dnorm_log(x):
    """R's dnorm(x, log = TRUE)."""
    x = _arr(x)
    return -(_LN_SQRT_2PI + 0.5 * x * x)


def _pnorm_log(x):
    """R's pnorm(x, log.p = TRUE)."""
    return sc.log_ndtr(_arr(x))


def _dpnorm_log(x0, x1):
    """mgcv ``dpnorm(x0, x1, log.p = TRUE)``: log(pnorm(x1) - pnorm(x0)) avoiding
    cancellation."""
    x0 = np.array(x0, dtype=np.float64, copy=True)
    x1 = np.array(x1, dtype=np.float64, copy=True)
    if np.any(x0 >= x1):
        warnings.warn("some x0>=x1", stacklevel=2)
    ii = (x1 > 0) & (x0 > 0)
    d = x0[ii].copy()
    x0[ii] = -x1[ii]
    x1[ii] = -d
    p0 = _pnorm_log(x0)
    p1 = _pnorm_log(x1)
    return p0 + _logexm1(p1 - p0)


def _ddnorm(x0, x1, a0=0.0, a1=0.0, s0=1.0, s1=1.0, zero_signs=True):
    """mgcv's ``ddnorm`` (local to cnorm/bcg ``Dd``): log|c| and sign of
    c = s1 exp(a1) dnorm(x1) - s0 exp(a0) dnorm(x0), sj = +/-1 (0 for a zero term).
    ``zero_signs``: cnorm's version, which handles zero signs; bcg's does not."""
    x0 = _arr(x0)
    x1 = _arr(x1)
    n = x0.shape[0]
    if np.any(x0 >= x1):
        warnings.warn("some x0>=x1", stacklevel=2)
    s0 = _vec(s0, n)
    s1 = _vec(s1, n)
    p0 = _dnorm_log(x0) + a0
    p1 = _dnorm_log(x1) + a1
    dp = p0.copy()
    neg = ((s1 < 0) & (s0 > 0)) | ((s1 > 0) & (s0 > 0) & (p1 < p0)) | ((s1 < 0) & (s0 < 0) & (p1 > p0))
    sign = np.where(neg, -1.0, 1.0)
    sw = p0 > p1  # swap to avoid the log of a negative number
    p0, p1 = np.where(sw, p1, p0), np.where(sw, p0, p1)
    same = s0 * s1 > 0
    dp[same] = p0[same] + _logexm1(p1[same] - p0[same])
    if zero_signs:
        opp = s0 * s1 < 0
        dp[opp] = p0[opp] + _logexp1(p1[opp] - p0[opp])
        ii = s0 == 0
        sign[ii] = s1[ii]
        dp[ii] = p1[ii]
        ii = s1 == 0
        sign[ii] = -s0[ii]
        dp[ii] = p0[ii]
    else:
        opp = ~same
        dp[opp] = p0[opp] + _logexp1(p1[opp] - p0[opp])
    return dp, sign


def _lab(x):
    """log|x| (R's log(abs(x)))."""
    return np.log(np.abs(x))


# ------------------------------------------------------------------ Poisson helpers


def _dpois_log(x, lam):
    """R's dpois(x, lam, log = TRUE)."""
    x, lam = np.broadcast_arrays(_arr(x), _arr(lam))
    out = np.full(x.shape, -np.inf)
    nan = np.isnan(x) | np.isnan(lam) | (lam < 0)
    out[nan] = np.nan
    xr = np.rint(x)
    with np.errstate(invalid="ignore"):
        nonint = ~nan & np.isfinite(x) & (np.abs(x - xr) > 1e-7 * np.maximum(1.0, np.abs(x)))
    if np.any(nonint):
        warnings.warn("non-integer x in dpois", stacklevel=2)
    ok = ~nan & ~nonint & np.isfinite(x) & (x >= 0)
    l0 = ok & (lam == 0)
    out[l0] = np.where(xr[l0] == 0, 0.0, -np.inf)
    m = ok & ~l0 & np.isfinite(lam)
    out[m] = sc.xlogy(xr[m], lam[m]) - lam[m] - sc.gammaln(xr[m] + 1)
    return out


def _ppois_log_sum(k, lam, lower):
    """log P(X <= k) (lower) or log P(X > k) for X ~ Poisson(lam), summing the log
    probabilities (used where the incomplete gamma function underflows)."""
    if lower:
        j = np.arange(k, -1, -1.0)  # from k down: the largest term first when lam > k
    else:
        j = k + 1 + np.arange(0.0, 2000.0)
    t = sc.xlogy(j, lam) - lam - sc.gammaln(j + 1)
    m = np.max(t)
    return m + math.log(np.sum(np.exp(t - m)))


def _ppois_log(q, lam, lower=True):
    """R's ppois(q, lam, lower.tail, log.p = TRUE)."""
    q, lam = np.broadcast_arrays(_arr(q), _arr(lam))
    out = np.empty(q.shape)
    nan = np.isnan(q) | np.isnan(lam) | (lam < 0)
    out[nan] = np.nan
    neg = ~nan & (q < 0)
    out[neg] = -np.inf if lower else 0.0
    one = ~nan & ~neg & ((lam == 0) | ~np.isfinite(q))
    out[one] = 0.0 if lower else -np.inf
    m = ~nan & ~neg & ~one
    k = np.floor(q[m] + 1e-7)
    lm = lam[m]
    p = sc.gammaincc(k + 1, lm) if lower else sc.gammainc(k + 1, lm)
    with np.errstate(divide="ignore"):
        lp = np.log(p)
    for i in np.flatnonzero(p == 0):  # underflow: R's pgamma stays finite in log space
        lp[i] = _ppois_log_sum(float(k[i]), float(lm[i]), lower)
    out[m] = lp
    return out


def _dppois(y0, y1, mu):
    """mgcv ``dppois``: log(ppois(y1, mu) - ppois(y0, mu)) without underflow to log(0)."""
    y0, y1, mu = np.broadcast_arrays(_arr(y0), _arr(y1), _arr(mu))
    n = y1.shape[0]
    p1 = np.zeros(n)
    p0 = np.zeros(n)
    p = np.zeros(n)
    i1 = y1 < mu  # else log(1 - p1)
    p1[i1] = _ppois_log(y1[i1], mu[i1], True)
    p1[~i1] = _ppois_log(y1[~i1], mu[~i1], False)
    i0 = y0 < mu
    p0[i0] = _ppois_log(y0[i0], mu[i0], True)
    p0[~i0] = _ppois_log(y0[~i0], mu[~i0], False)
    free = np.ones(n, dtype=bool)
    with np.errstate(divide="ignore", invalid="ignore"):
        ii = y1 < 0  # both probabilities 0
        p[ii] = -np.inf
        free[ii] = False
        ii = i1 & (y0 < 0) & free  # y0 probability 0, y1 lower tail
        p[ii] = p1[ii]
        free[ii] = False
        ii = ~i1 & (y0 < 0) & free  # y0 probability 0, y1 upper tail
        p[ii] = np.log(1 - np.exp(p1[ii]))
        free[ii] = False
        ii = i1 & i0 & free  # both lower tail
        p[ii] = p0[ii] + _logexm1(p1[ii] - p0[ii])
        free[ii] = False
        ii = ~i1 & ~i0 & free  # both upper tail
        p[ii] = p1[ii] + _logexm1(p0[ii] - p1[ii])
        free[ii] = False
        ii = ~i1 & i0 & free  # opposite tails: no cancellation problem
        p[ii] = np.log(1 - np.exp(p1[ii]) - np.exp(p0[ii]))
    return p


class _Censored(ExtendedFamily):
    """Shared parts of the censored families."""

    valid_links = ("log", "identity", "sqrt")
    variance = None  # mgcv: no variance function (no Pearson residuals)

    def validmu(self, mu) -> bool:
        mu = _arr(mu)
        if self.link == "identity":
            return bool(np.all(np.isfinite(mu)))
        return bool(np.all(mu > 0))

    def initialize(self, y, weights) -> InitResult:
        return _initialize(self, y, weights)

    def aic(self, y, mu, theta, wt, dev):
        """-2 log likelihood: the deviance (``dev_resids``) less twice the saturated log
        likelihood (``ls``), as for cpois.

        Deliberate deviation: mgcv 1.9-5's cnorm and bcg AICs leave out the log sd terms
        (and bcg's Box-Cox Jacobian) of uncensored observations, and cnorm's treats any
        second column value <= 0 as left censoring; clog's does not depend on mu at all. So
        their AIC, logLik and likelihood ratio tests barely reflect the fit."""
        th = self._th(theta)
        return float(np.sum(self.dev_resids(y, mu, wt, th))) - 2 * float(self.ls(y, wt, th, 1.0)["ls"])

    def _label(self) -> str:
        th = self.get_theta(trans=True)
        return f"{self.family}({','.join(_r_round_fmt(float(v), 3) for v in th)})"

    def postproc(self, y, prior_weights, fitted, linear_predictors, offset, intercept) -> dict:
        y = censored_response(y)
        return dict(null_deviance=find_null_dev(self, y, linear_predictors, offset, prior_weights),
                    family=self._label())


# --------------------------------------------------------------- censored Poisson


class cpois(ExtendedFamily):
    """Censored Poisson (mgcv ``cpois``): counts that may be left, right or interval
    censored. No family parameters.

    Deliberate deviations from mgcv 1.9-5:

    * Each observation's deviance, its derivatives, log likelihood (AIC) and saturated log
      likelihood are multiplied by its prior weight, as for ``poisson``, so weights of 2
      give the fit to the duplicated data. mgcv's ``dev.resids``, ``Dd``, ``aic`` and ``ls``
      ignore the weights, so its fits do not depend on them.
    * The Fisher weights (``EDmu2``) of uncensored observations are the expected Poisson
      ones, 2 w/mu, as ``poisson``'s. mgcv's are the observed second derivatives, 0 for
      zero counts: ``bam()``'s chunked fit drops observations with zero Fisher weight, so it
      fits as if there were no zero counts and does not converge, and ``gam()``'s edf and
      covariance matrix (which use the Fisher weights) leave out the zeros' information."""

    family = "cpois"
    valid_links = ("log", "identity", "sqrt")
    default_link = "log"
    variance = None

    def __init__(self, link="log"):
        super().__init__(link)
        self.n_theta = 0

    def get_theta(self, trans: bool = False) -> np.ndarray:
        return np.zeros(0)

    def put_theta(self, theta) -> None:  # mgcv: no theta
        return None

    def validmu(self, mu) -> bool:
        mu = _arr(mu)
        if self.link == "identity":
            return bool(np.all(np.isfinite(mu)))
        if self.link == "log":
            return bool(np.all(mu > 0))
        return bool(np.all(mu >= 0))

    def dev_resids(self, y, mu, wt, theta=None):
        y, yat = _ycens(y)
        n = y.shape[0]
        mu = _vec(mu, n)
        wt = _vec(wt, n)
        d = np.zeros(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            ii = yat == y  # uncensored
            if np.any(ii):
                d[ii] = 2 * (_dpois_log(y[ii], y[ii]) - _dpois_log(y[ii], mu[ii]))
            ii = np.isfinite(yat) & (yat != y)  # interval censored
            if np.any(ii):
                y1 = np.maximum(yat[ii], y[ii])
                y0 = np.minimum(yat[ii], y[ii])
                f1 = np.floor(y1)
                f0 = np.floor(y0)
                musat = np.exp((sc.gammaln(f1 + 1) - sc.gammaln(f0 + 1)) / (f1 - f0))
                d[ii] = 2 * (_dppois(y0, y1, musat) - _dppois(y0, y1, mu[ii]))
            ii = yat == -np.inf  # left censored (saturated likelihood 1)
            if np.any(ii):
                d[ii] = -2 * _ppois_log(y[ii], mu[ii], True)
            ii = yat == np.inf  # right censored
            if np.any(ii):
                d[ii] = -2 * _ppois_log(y[ii], mu[ii], False)
        return d * wt  # mgcv 1.9-5: d (deviation)

    def Dd(self, y, mu, theta, wt, level=0) -> dict:
        y, yat = _ycens(y)
        n = y.shape[0]
        mu = _vec(mu, n)
        wt = _vec(wt, n)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            iu = yat == y
            ii = np.isfinite(yat * y) & (yat != y)
            il = yat == -np.inf
            ir = yat == np.inf
            f1 = np.zeros(n)
            f2 = np.zeros(n)
            f3 = np.zeros(n)
            f4 = np.zeros(n)
            if np.any(iu):  # uncensored
                yiu = y[iu]
                miu = mu[iu]
                lf = _dpois_log(yiu, miu)
                f1[iu] = np.exp(_dpois_log(yiu - 1, miu) - lf)
                f2[iu] = np.exp(_dpois_log(yiu - 2, miu) - lf)
                if level > 0:
                    f3[iu] = np.exp(_dpois_log(yiu - 3, miu) - lf)
                if level > 1:
                    f4[iu] = np.exp(_dpois_log(yiu - 4, miu) - lf)
            if np.any(ii):  # interval censored
                y0 = np.minimum(y[ii], yat[ii])
                y1 = np.maximum(y[ii], yat[ii])
                mii = mu[ii]
                lg = _dppois(y0, y1, mii)
                f1[ii] = np.exp(_dppois(y0 - 1, y1 - 1, mii) - lg)
                f2[ii] = np.exp(_dppois(y0 - 2, y1 - 2, mii) - lg)
                if level > 0:
                    f3[ii] = np.exp(_dppois(y0 - 3, y1 - 3, mii) - lg)
                if level > 1:
                    f4[ii] = np.exp(_dppois(y0 - 4, y1 - 4, mii) - lg)
            for lt in (True, False):  # left, then right censoring
                ind = il if lt else ir
                if np.any(ind):
                    yil = y[ind]
                    mil = mu[ind]
                    lf = _ppois_log(yil, mil, lt)
                    f1[ind] = np.exp(_ppois_log(yil - 1, mil, lt) - lf)
                    f2[ind] = np.exp(_ppois_log(yil - 2, mil, lt) - lf)
                    if level > 0:
                        f3[ind] = np.exp(_ppois_log(yil - 3, mil, lt) - lf)
                    if level > 1:
                        f4[ind] = np.exp(_ppois_log(yil - 4, mil, lt) - lf)
            # mgcv 1.9-5: -2 * (...), without the weights (deviation)
            r = {"Dmu": -2 * wt * (f1 - 1), "Dmu2": -2 * wt * (f2 - f1 ** 2)}
            r["EDmu2"] = r["Dmu2"].copy()
            # Fisher weights must be positive, but the observed Dmu2 is 0 at y = 0: the expected
            # Poisson value for uncensored observations and for left censoring below 1 (y = 0).
            # mgcv 1.9-5 keeps Dmu2 (deviation), so bam()'s chunked fit drops zero counts.
            ie = iu | (il & (y < 1))
            r["EDmu2"][ie] = 2 * wt[ie] / mu[ie]
            if level > 0:
                r["Dmu3"] = -2 * wt * (f3 - 3 * f1 * f2 + 2 * f1 ** 3)
            if level > 1:
                r["Dmu4"] = -2 * wt * (f4 - 4 * f3 * f1 + 12 * f1 ** 2 * f2 - 3 * f2 ** 2 - 6 * f1 ** 4)
        return r

    def aic(self, y, mu, theta, wt, dev):
        y, yat = _ycens(y)
        n = y.shape[0]
        mu = _vec(mu, n)
        d = np.zeros(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            ii = np.isnan(yat) | (yat == y)
            if np.any(ii):
                d[ii] = _dpois_log(y[ii], mu[ii])
            ii = np.isfinite(yat) & (yat != y)
            if np.any(ii):
                y1 = np.maximum(yat[ii], y[ii])
                y0 = np.minimum(yat[ii], y[ii])
                d[ii] = _dppois(y0, y1, mu[ii])
            ii = yat == -np.inf
            if np.any(ii):
                d[ii] = _ppois_log(y[ii], mu[ii], True)
            ii = yat == np.inf
            if np.any(ii):
                d[ii] = _ppois_log(y[ii], mu[ii], False)
        return -2 * float(np.sum(d * _vec(wt, n)))  # mgcv 1.9-5: sum(d) (deviation)

    def ls(self, y, w, theta, scale) -> dict:
        y, yat = _ycens(y)
        n = y.shape[0]
        w = _vec(w, n)
        d = np.zeros(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            ii = yat == y
            if np.any(ii):
                d[ii] = _dpois_log(y[ii], y[ii])
            ii = np.isfinite(yat) & (yat != y)
            if np.any(ii):
                y1 = np.maximum(yat[ii], y[ii])
                y0 = np.minimum(yat[ii], y[ii])
                f1 = np.floor(y1)
                f0 = np.floor(y0)
                mus = np.exp((sc.gammaln(f1 + 1) - sc.gammaln(f0 + 1)) / (f1 - f0))
                d[ii] = _dppois(y0, y1, mus)
        # right or left censored saturated log likelihoods are zero
        return dict(ls=float(np.sum(d * w)),  # mgcv 1.9-5: sum(d) (deviation)
                    lsth1=np.zeros(1), LSTH1=np.zeros((n, 1)), lsth2=np.zeros((1, 1)))

    def initialize(self, y, weights) -> InitResult:
        return _initialize(self, y, weights)

    def postproc(self, y, prior_weights, fitted, linear_predictors, offset, intercept) -> dict:
        y = censored_response(y)
        return dict(null_deviance=find_null_dev(self, y, linear_predictors, offset, prior_weights),
                    family="cpois")


# ----------------------------------------------------------------- censored normal


class cnorm(_Censored):
    """Censored normal (mgcv ``cnorm``): y ~ N(mu, exp(2 theta)/w), observations may be
    left, right or interval censored (Tobit regression, log-normal AFT models, rounded
    data).

    ``theta=None`` (or 0) estimates theta = log sd, starting at 0; ``theta > 0`` fixes the
    standard deviation (not its log); ``theta < 0`` starts the estimation at sd = -theta,
    as mgcv documents. Deliberate deviation: mgcv 1.9-5 starts at log sd = theta itself.
    """

    family = "cnorm"
    default_link = "identity"

    def __init__(self, theta=None, link="identity"):
        super().__init__(link)
        self.n_theta = 1
        ini = 0.0
        if theta is not None:
            th = np.atleast_1d(_arr(theta))
            if th.shape[0] != 1:
                raise ValueError("theta should be length 1")
            if th[0] < 0:  # minus the initial sd
                ini = math.log(-float(th[0]))
            elif th[0] > 0:  # fixed sd
                ini = math.log(float(th[0]))
                self.n_theta = 0
        self.ini_theta = np.array([ini])
        self.put_theta(self.ini_theta)

    def get_theta(self, trans: bool = False) -> np.ndarray:
        return np.exp(self._theta) if trans else self._theta.copy()

    def dev_resids(self, y, mu, wt, theta=None):
        y, yat = _ycens(y)
        n = y.shape[0]
        mu = _vec(mu, n)
        th = float(self._th(theta)[0]) - np.log(_vec(wt, n)) / 2
        d = np.zeros(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            ii = yat == y  # uncensored
            if np.any(ii):
                d[ii] = (y[ii] - mu[ii]) ** 2 * np.exp(-2 * th[ii])
            ii = np.isfinite(yat) & (yat != y)  # interval censored
            if np.any(ii):
                y1 = np.maximum(yat[ii], y[ii])
                y0 = np.minimum(yat[ii], y[ii])
                eth = np.exp(-th[ii])
                zz = (y1 - y0) * eth / 2
                d[ii] = 2 * _dpnorm_log(-zz, zz) - 2 * _dpnorm_log((y0 - mu[ii]) * eth, (y1 - mu[ii]) * eth)
            ii = yat == -np.inf  # left censored
            if np.any(ii):
                d[ii] = -2 * _pnorm_log((y[ii] - mu[ii]) * np.exp(-th[ii]))
            ii = yat == np.inf  # right censored
            if np.any(ii):
                d[ii] = -2 * _pnorm_log(-(y[ii] - mu[ii]) * np.exp(-th[ii]))
        return d

    def Dd(self, y, mu, theta, wt, level=0) -> dict:
        y, yat = _ycens(y)
        n = y.shape[0]
        mu = _vec(mu, n)
        th = float(np.atleast_1d(_arr(theta))[0]) - np.log(_vec(wt, n)) / 2
        th3 = 3 * th
        eth = np.exp(-th)
        e2th = eth * eth
        yat = yat.copy()
        iu = yat == y
        ii = np.isfinite(yat) & (yat != y)
        il = yat == -np.inf
        yat[il] = 0
        ir = yat == np.inf
        Dmu = np.zeros(n)
        Dmu2 = np.zeros(n)
        Dth = np.zeros(n)
        Dmuth = np.zeros(n)
        Dmu2th = np.zeros(n)
        Dmu3 = np.zeros(n)
        Dth2 = np.zeros(n)
        Dmuth2 = np.zeros(n)
        Dmu2th2 = np.zeros(n)
        Dmu4 = np.zeros(n)
        Dmu3th = np.zeros(n)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if np.any(iu):  # uncensored
                ethi = eth[iu]
                e2thi = e2th[iu]
                z = (y[iu] - mu[iu]) * ethi
                Dmu[iu] = Dmui = -2 * z * ethi
                Dmu2[iu] = 2 * e2thi
                if level > 0:
                    Dth[iu] = -2 * (z ** 2 - 1)
                    Dmuth[iu] = -2 * Dmui
                    Dmu3[iu] = 0
                    Dmu2th[iu] = -4 * e2thi
                if level > 1:
                    Dmu4[iu] = 0
                    Dmu3th[iu] = 0
                    Dth2[iu] = 4 * z ** 2
                    Dmuth2[iu] = 4 * Dmui
                    Dmu2th2[iu] = 8 * e2thi
            if np.any(ii):  # interval censored
                y0 = np.minimum(y[ii], yat[ii])
                y1 = np.maximum(y[ii], yat[ii])
                ethi = eth[ii]
                e2thi = e2th[ii]
                thi = th[ii]
                th3i = th3[ii]
                z0 = (y0 - mu[ii]) * ethi
                z1 = (y1 - mu[ii]) * ethi
                ldp = _dpnorm_log(z0, z1)
                ldd, sldd = _ddnorm(z0, z1)
                ldzdz, sldzdz = _ddnorm(z0, z1, _lab(z0), _lab(z1), np.sign(z0), np.sign(z1))
                Dmu[ii] = Dmui = 2 * sldd * np.exp(-thi + ldd - ldp)
                Dt = 2 * sldzdz * np.exp(ldzdz - ldp)
                Dmu2[ii] = Dmui ** 2 / 2 + e2thi * Dt
                if level > 0:
                    ldz2dz2, s2 = _ddnorm(z0, z1, np.log(z0 ** 2), np.log(z1 ** 2), np.sign(z0 ** 2),
                                          np.sign(z1 ** 2))
                    ldz3dz3, s3 = _ddnorm(z0, z1, _lab(z0 ** 3), _lab(z1 ** 3), np.sign(z0), np.sign(z1))
                    Dmu2i = Dmu2[ii]
                    z12 = z1 ** 2
                    z02 = z0 ** 2
                    z13 = z12 * z1
                    z03 = z02 * z0
                    Dmu3[ii] = (Dmui * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi)
                                + 2 * s2 * np.exp(ldz2dz2 - ldp - th3i))
                    Dth[ii] = Dt
                    Dmuth[ii] = Dmt = Dmui * Dt / 2 - Dmui + 2 * s2 * np.exp(ldz2dz2 - ldp - thi)
                    Dtt = Dt ** 2 / 2 - Dt + 2 * s3 * np.exp(ldz3dz3 - ldp)
                    Dmu2th[ii] = Dmui * Dmt + e2thi * (Dtt - 2 * Dt)
                if level > 1:
                    Dmu3i = Dmu3[ii]
                    Dmu2t = Dmu2th[ii]
                    a1 = 2 * z13 * ethi + Dmui * z12 - 4 * z1 * ethi
                    a0 = 2 * z03 * ethi + Dmui * z02 - 4 * z0 * ethi
                    lda1a1, sa = _ddnorm(z0, z1, _lab(a0), _lab(a1), np.sign(a0), np.sign(a1))
                    Dmu4[ii] = (Dmu2i * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi)
                                + Dmui * (3 * Dmu3i - Dmui * Dmu2i) / 2 + sa * np.exp(lda1a1 - ldp - th3i))
                    ldz4dz4, s4 = _ddnorm(z0, z1, np.log(z0 ** 4), np.log(z1 ** 4), np.sign(z0 ** 2),
                                          np.sign(z1 ** 2))
                    Dmu3th[ii] = (Dmt * (3 * Dmu2i / 2 - Dmui ** 2 / 4) + Dmui * (3 * Dmu2t - Dmui * Dmt) / 2
                                  + e2thi * (2 * Dmui - Dmt) + (Dt - 10) * s2 * np.exp(ldz2dz2 - ldp - th3i)
                                  + 2 * s4 * np.exp(ldz4dz4 - ldp - th3i))
                    Dth2[ii] = Dtt
                    Dmuth2[ii] = Dmtt = ((Dmt * Dt + Dmui * Dtt) / 2 - Dmt
                                         + (Dt - 6) * s2 * np.exp(ldz2dz2 - ldp - thi)
                                         + 2 * s4 * np.exp(ldz4dz4 - ldp - thi))
                    a1 = z13 * (z12 - 3)
                    a0 = z03 * (z02 - 3)
                    lda6a6, s6 = _ddnorm(z0, z1, _lab(a0), _lab(a1), np.sign(a0), np.sign(a1))
                    Dttt = Dtt * (Dt - 1) + Dt * s3 * np.exp(ldz3dz3 - ldp) + 2 * s6 * np.exp(lda6a6 - ldp)
                    Dmu2th2[ii] = Dmt ** 2 + Dmui * Dmtt + e2thi * (Dttt - 4 * Dtt + 4 * Dt)
            if np.any(il):  # left censoring (y0 = -Inf)
                y1 = y[il]
                ethi = eth[il]
                e2thi = e2th[il]
                thi = th[il]
                th3i = th3[il]
                z1 = (y1 - mu[il]) * ethi
                ldp = _pnorm_log(z1)
                ldn = _dnorm_log(z1)
                Dmu[il] = Dmui = 2 * np.exp(-thi + ldn - ldp)
                Dt = 2 * np.sign(z1) * np.exp(ldn + _lab(z1) - ldp)
                Dmu2[il] = Dmui ** 2 / 2 + e2thi * Dt
                if level > 0:
                    Dmu2i = Dmu2[il]
                    z12 = z1 ** 2
                    z13 = z12 * z1
                    Dmu3[il] = (Dmui * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi)
                                + 2 * np.sign(z12) * np.exp(ldn + _lab(z12) - ldp - th3i))
                    Dth[il] = Dt
                    Dmuth[il] = Dmt = (Dmui * Dt / 2 - Dmui
                                       + 2 * np.sign(z12) * np.exp(ldn + _lab(z12) - ldp - thi))
                    Dtt = Dt ** 2 / 2 - Dt + 2 * np.sign(z13) * np.exp(ldn + _lab(z13) - ldp)
                    Dmu2th[il] = Dmui * Dmt + e2thi * (Dtt - 2 * Dt)
                if level > 1:
                    z14 = z13 * z1
                    Dmu3i = Dmu3[il]
                    Dmu2t = Dmu2th[il]
                    a1 = 2 * z13 * ethi + Dmui * z12 - 4 * z1 * ethi
                    Dmu4[il] = (Dmu2i * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi)
                                + Dmui * (3 * Dmu3i - Dmui * Dmu2i) / 2
                                + np.sign(a1) * np.exp(ldn + _lab(a1) - ldp - th3i))
                    Dmu3th[il] = (Dmt * (3 * Dmu2i / 2 - Dmui ** 2 / 4) + Dmui * (3 * Dmu2t - Dmui * Dmt) / 2
                                  + e2thi * (2 * Dmui - Dmt) + (Dt - 10) * np.exp(ldn + np.log(z12) - ldp - th3i)
                                  + 2 * np.exp(ldn + np.log(z14) - ldp - th3i))
                    Dth2[il] = Dtt
                    Dmuth2[il] = Dmtt = ((Dmt * Dt + Dmui * Dtt) / 2 - Dmt
                                         + (Dt - 6) * np.exp(ldn + np.log(z12) - ldp - thi)
                                         + 2 * np.sign(z14) * np.exp(ldn + _lab(z14) - ldp - thi))
                    a1 = z13 * (z12 - 3)
                    Dttt = (Dtt * (Dt - 1) + Dt * np.sign(z13) * np.exp(ldn + _lab(z13) - ldp)
                            + 2 * np.sign(a1) * np.exp(ldn + _lab(a1) - ldp))
                    Dmu2th2[il] = Dmt ** 2 + Dmui * Dmtt + e2thi * (Dttt - 4 * Dtt + 4 * Dt)
            if np.any(ir):  # right censoring (y1 = Inf)
                y0 = y[ir]
                ethi = eth[ir]
                e2thi = e2th[ir]
                thi = th[ir]
                th3i = th3[ir]
                z0 = (y0 - mu[ir]) * ethi
                ldp = _pnorm_log(-z0)
                ldn = _dnorm_log(z0)
                Dmu[ir] = Dmui = -2 * np.exp(-thi + ldn - ldp)
                Dt = -2 * np.sign(z0) * np.exp(ldn + _lab(z0) - ldp)
                Dmu2[ir] = Dmui ** 2 / 2 + e2thi * Dt
                if level > 0:
                    Dmu2i = Dmu2[ir]
                    z02 = z0 ** 2
                    z03 = z02 * z0
                    Dmu3[ir] = (Dmui * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi)
                                - 2 * np.sign(z02) * np.exp(ldn + _lab(z02) - ldp - th3i))
                    Dth[ir] = Dt
                    Dmuth[ir] = Dmt = (Dmui * Dt / 2 - Dmui
                                       - 2 * np.sign(z02) * np.exp(ldn + _lab(z02) - ldp - thi))
                    Dtt = Dt ** 2 / 2 - Dt - 2 * np.sign(z03) * np.exp(ldn + _lab(z03) - ldp)
                    Dmu2th[ir] = Dmui * Dmt + e2thi * (Dtt - 2 * Dt)
                if level > 1:
                    z04 = z03 * z0
                    Dmu3i = Dmu3[ir]
                    Dmu2t = Dmu2th[ir]
                    a1 = 2 * z03 * ethi + Dmui * z02 - 4 * z0 * ethi
                    Dmu4[ir] = (Dmu2i * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi)
                                + Dmui * (3 * Dmu3i - Dmui * Dmu2i) / 2
                                - np.sign(a1) * np.exp(ldn + _lab(a1) - ldp - th3i))
                    Dmu3th[ir] = (Dmt * (3 * Dmu2i / 2 - Dmui ** 2 / 4) + Dmui * (3 * Dmu2t - Dmui * Dmt) / 2
                                  + e2thi * (2 * Dmui - Dmt) - (Dt - 10) * np.exp(ldn + np.log(z02) - ldp - th3i)
                                  - 2 * np.exp(ldn + np.log(z04) - ldp - th3i))
                    Dth2[ir] = Dtt
                    Dmuth2[ir] = Dmtt = ((Dmt * Dt + Dmui * Dtt) / 2 - Dmt
                                         - (Dt - 6) * np.exp(ldn + np.log(z02) - ldp - thi)
                                         - 2 * np.exp(ldn + np.log(z04) - ldp - thi))
                    a1 = z03 * (z02 - 3)
                    Dttt = (Dtt * (Dt - 1) - Dt * np.sign(z03) * np.exp(ldn + _lab(z03) - ldp)
                            - 2 * np.sign(a1) * np.exp(ldn + _lab(a1) - ldp))
                    Dmu2th2[ir] = Dmt ** 2 + Dmui * Dmtt + e2thi * (Dttt - 4 * Dtt + 4 * Dt)
        r = {"Dmu": Dmu, "Dmu2": Dmu2, "EDmu2": Dmu2.copy()}
        if level > 0:
            r.update(Dth=Dth, Dmuth=Dmuth, Dmu3=Dmu3, Dmu2th=Dmu2th, EDmu2th=Dmu2th.copy())
        if level > 1:
            r.update(Dmu4=Dmu4, Dth2=Dth2, Dmuth2=Dmuth2, Dmu2th2=Dmu2th2, Dmu3th=Dmu3th)
        return r

    def ls(self, y, w, theta, scale) -> dict:
        y, yat = _ycens(y)
        n = y.shape[0]
        th = float(self._th(theta)[0]) - np.log(_vec(w, n)) / 2
        ls = 0.0
        ii = yat == y
        if np.any(ii):
            ls = ls + float(np.sum(-th[ii] - _HALF_LOG_2PI))
        ii = np.isfinite(yat) & (yat != y)
        if np.any(ii):
            y1 = np.maximum(yat[ii], y[ii])
            y0 = np.minimum(yat[ii], y[ii])
            zz = (y1 - y0) * np.exp(-th[ii]) / 2
            ls = ls + float(np.sum(_dpnorm_log(-zz, zz)))
        return dict(ls=ls, lsth1=np.zeros(1), LSTH1=np.zeros((n, 1)), lsth2=np.zeros((1, 1)))


# ------------------------------------------------------- censored Box-Cox Gaussian


def _bc(y, la, deriv=0, ls_variant=False):
    """bcg's Box-Cox transform z = (y^la - 1)/la and its first two derivatives w.r.t.
    la (mgcv's local ``bc``; ``ls_variant``: the version in ``ls``, which treats y <= 0
    as y == 0)."""
    y = _arr(y)
    n = y.shape[0]
    la = np.full(n, float(la))
    nina = ~np.isnan(y)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        logy = y.copy()
        ylly = y.copy()
        z = y.copy()
        z1 = np.full(n, np.nan)
        z2 = np.full(n, np.nan)
        logy[nina] = np.log(y[nina])
        ylly[nina] = logy[nina] * y[nina] ** la[nina]
        ii = nina & (np.abs(la) < 1e-7)
        if np.any(ii):
            ylly[ii] = y[ii] ** la[ii] * logy[ii]
            yl2 = ylly[ii] * logy[ii]
            z[ii] = ylly[ii] - yl2 * la[ii] / 2 + yl2 * logy[ii] * la[ii] ** 2 / 6
        ii = ~ii & nina
        if np.any(ii):
            z[ii] = (y[ii] ** la[ii] - 1) / la[ii]
        y0 = (y <= 0) if ls_variant else (y == 0)
        z[nina & (y == np.inf) & (la >= 0)] = np.inf
        z[nina & y0 & (la <= 0)] = -np.inf
        if deriv > 0:
            ii = nina & (np.abs(la) < 1e-4)
            if np.any(ii):
                c0 = ylly[ii] * logy[ii]
                c1 = c0 * logy[ii]
                z1[ii] = c0 / 2 - c1 * la[ii] / 6
                if deriv > 1:
                    c2 = c1 * logy[ii]
                    z2[ii] = c1 / 3 - c2 * la[ii] / 12
            ii = ~ii & nina
            z1[ii] = ylly[ii] / la[ii] - z[ii] / la[ii]
            if deriv > 1:
                z2[ii] = ylly[ii] * (logy[ii] - 2 / la[ii]) / la[ii] + 2 * z[ii] / la[ii] ** 2
            ii = nina & (((y == np.inf) & (la < 0)) | ((y == 0) & (la > 0)))
            z1[ii] = 1 / la[ii] ** 2
            if deriv > 1:
                z2[ii] = -2 * z1[ii] / la[ii]
            ii = nina & (y == np.inf) & (la >= 0)
            z1[ii] = np.inf
            if deriv > 1:
                z2[ii] = np.inf
            ii = nina & (y == 0) & (la <= 0)
            z1[ii] = np.inf
            if deriv > 1:
                z2[ii] = -np.inf
    return z, z1, z2


class bcg(_Censored):
    """Box-Cox transformed Gaussian, possibly censored (mgcv ``bcg``): (y^lambda - 1)/lambda
    ~ N(mu, sigma^2/w) for y >= 0. theta = (lambda, log sigma).

    ``theta=None`` estimates both, starting at (1, 0); ``theta=(lambda, sigma)`` with
    sigma > 0 fixes them; with sigma <= 0 they are initial values: lambda, and the
    standard deviation -sigma (log sigma 0 when sigma is 0).

    Censoring as in :mod:`~purepymgcv.families.censored`, except that a second column
    value of 0 or less means left censoring. Deliberate deviations: mgcv 1.9-5 stores a
    fixed theta as ``c(lambda, log(theta))``, three values (lambda used as sigma), and
    its gam() then fails; we store (lambda, log sigma), as mgcv documents. And with
    sigma < 0, mgcv 1.9-5 starts at log sigma = sigma itself, where its documentation
    (?cnorm) says -sigma is the initial value; we start at log(-sigma).
    """

    family = "bcg"
    default_link = "identity"

    def __init__(self, theta=None, link="identity"):
        super().__init__(link)
        self.n_theta = 2
        ini = np.array([1.0, 0.0])
        if theta is not None:
            th = np.array(theta, dtype=np.float64).ravel()
            if th.shape[0] != 2:
                raise ValueError("theta should be length 2")
            if th[1] <= 0:  # initial values
                ini = th.copy()
                if th[1] < 0:  # minus the initial sigma
                    ini[1] = math.log(-th[1])
            else:  # fixed
                ini = np.array([th[0], math.log(th[1])])
                self.n_theta = 0
        self.ini_theta = ini
        self.put_theta(ini)

    def get_theta(self, trans: bool = False) -> np.ndarray:
        th = self._theta.copy()
        if trans:
            th[1] = np.exp(th[1])
        return th

    def initialize(self, y, weights) -> InitResult:
        return _initialize(self, y, weights, check_nonneg=True)

    def _thla(self, theta, wt, n):
        th_ = self._th(theta)
        return float(th_[1]) - np.log(_vec(wt, n)) / 2, float(th_[0])

    def dev_resids(self, y, mu, wt, theta=None):
        y, yat = _ycens(y)
        n = y.shape[0]
        mu = _vec(mu, n)
        th, la = self._thla(theta, wt, n)
        d = np.zeros(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            ii = yat == y  # uncensored
            if np.any(ii):
                d[ii] = (_bc(y[ii], la)[0] - mu[ii]) ** 2 * np.exp(-2 * th[ii])
            ii = np.isfinite(yat) & (yat > 0) & (yat != y)  # interval censored
            if np.any(ii):
                y1 = np.maximum(yat[ii], y[ii])
                y0 = np.minimum(yat[ii], y[ii])
                b0 = _bc(y0, la)[0]
                b1 = _bc(y1, la)[0]
                eth = np.exp(-th[ii])
                zz = (b1 - b0) * eth / 2
                d[ii] = 2 * _dpnorm_log(-zz, zz) - 2 * _dpnorm_log((b0 - mu[ii]) * eth, (b1 - mu[ii]) * eth)
            ii = yat <= 0  # left censored
            if np.any(ii):
                d[ii] = -2 * _pnorm_log((_bc(y[ii], la)[0] - mu[ii]) * np.exp(-th[ii]))
            ii = yat == np.inf  # right censored
            if np.any(ii):
                d[ii] = -2 * _pnorm_log(-(_bc(y[ii], la)[0] - mu[ii]) * np.exp(-th[ii]))
        return d

    def dev_resids_sign(self, y, mu, theta=None):
        """The sign of the deviance residuals: mgcv's ``attr(d, "sign")``, sign(bc(y) - mu)."""
        y, _ = _ycens(y)
        la = float(self._th(theta)[0])
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.sign(_bc(y, la)[0] - _vec(mu, y.shape[0]))

    def Dd(self, y, mu, theta, wt, level=0) -> dict:
        y, yat = _ycens(y)
        n = y.shape[0]
        mu = _vec(mu, n)
        theta = np.atleast_1d(_arr(theta))
        th = float(theta[1]) - np.log(_vec(wt, n)) / 2
        th2 = 2 * th
        th3 = 3 * th
        la = float(theta[0])
        eth = np.exp(-th)
        e2th = eth * eth
        yat = yat.copy()
        iu = yat == y
        ii = np.isfinite(yat) & (yat > 0) & (yat != y)
        il = yat <= 0
        yat[il] = 0
        ir = yat == np.inf
        with np.errstate(divide="ignore", invalid="ignore"):
            logy = np.log(y)
        Dmu = np.zeros(n)
        Dmu2 = np.zeros(n)
        Dth = np.zeros((n, 2))  # columns l, t
        Dmuth = np.zeros((n, 2))
        Dmu2th = np.zeros((n, 2))
        Dmu3 = np.zeros(n)
        Dth2 = np.zeros((n, 3))  # columns ll, lt, tt
        Dmuth2 = np.zeros((n, 3))
        Dmu2th2 = np.zeros((n, 3))
        Dmu4 = np.zeros(n)
        Dmu3th = np.zeros((n, 2))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if np.any(iu):  # uncensored
                ethi = eth[iu]
                e2thi = e2th[iu]
                bz, bly, blly = _bc(y[iu], la, level)
                z = (bz - mu[iu]) * ethi
                Dmu[iu] = Dmui = -2 * z * ethi
                Dmu2[iu] = 2 * e2thi
                if level > 0:
                    Dth[iu, 0] = -2 * (logy[iu] - ethi * z * bly)
                    Dth[iu, 1] = -2 * (z ** 2 - 1)
                    Dmuth[iu, 0] = -2 * e2thi * bly
                    Dmuth[iu, 1] = -2 * Dmui
                    Dmu3[iu] = 0
                    Dmu2th[iu, 0] = 0
                    Dmu2th[iu, 1] = -4 * e2thi
                if level > 1:
                    Dmu4[iu] = 0
                    Dmu3th[iu, :] = 0
                    Dth2[iu, 0] = 2 * (e2thi * bly ** 2 + ethi * z * blly)
                    Dth2[iu, 1] = -4 * ethi * z * bly
                    Dth2[iu, 2] = 4 * z ** 2
                    Dmuth2[iu, 0] = -2 * e2thi * blly
                    Dmuth2[iu, 1] = 4 * e2thi * bly
                    Dmuth2[iu, 2] = 4 * Dmui
                    Dmu2th2[iu, 0] = 0
                    Dmu2th2[iu, 1] = 0
                    Dmu2th2[iu, 2] = 8 * e2thi
            if np.any(ii):  # interval censored
                y0 = np.minimum(y[ii], yat[ii])
                y1 = np.maximum(y[ii], yat[ii])
                ethi = eth[ii]
                e2thi = e2th[ii]
                thi = th[ii]
                th3i = th3[ii]
                th2i = th2[ii]
                bz0, bly0, blly0 = _bc(y0, la, level)
                z0 = (bz0 - mu[ii]) * ethi
                bz1, bly1, blly1 = _bc(y1, la, level)
                z1 = (bz1 - mu[ii]) * ethi
                ldp = _dpnorm_log(z0, z1)

                def ddn(a0=0.0, a1=0.0, s0=1.0, s1=1.0, z0=z0, z1=z1):
                    return _ddnorm(z0, z1, a0, a1, s0, s1, zero_signs=False)

                ldd, sldd = ddn()
                ldzdz, sldzdz = ddn(_lab(z0), _lab(z1), np.sign(z0), np.sign(z1))
                Dmu[ii] = Dmui = 2 * sldd * np.exp(-thi + ldd - ldp)
                Dt = 2 * sldzdz * np.exp(ldzdz - ldp)
                Dmu2[ii] = Dmui ** 2 / 2 + e2thi * Dt
                if level > 0:
                    ldz2dz2, s2 = ddn(np.log(z0 ** 2), np.log(z1 ** 2))
                    ldz3dz3, s3 = ddn(_lab(z0 ** 3), _lab(z1 ** 3), np.sign(z0), np.sign(z1))
                    ldbdb, sb = ddn(_lab(bly0), _lab(bly1), np.sign(bly0), np.sign(bly1))
                    ldbzdbz, sbz = ddn(_lab(bly0 * z0), _lab(bly1 * z1), np.sign(bly0 * z0), np.sign(bly1 * z1))
                    ldbz2dbz2, sbz2 = ddn(_lab(bly0 * z0 ** 2), _lab(bly1 * z1 ** 2), np.sign(bly0),
                                          np.sign(bly1))
                    Dmu2i = Dmu2[ii]
                    z12 = z1 ** 2
                    z02 = z0 ** 2
                    z13 = z12 * z1
                    z03 = z02 * z0
                    Dmu3[ii] = (Dmui * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi)
                                + 2 * s2 * np.exp(ldz2dz2 - ldp - th3i))
                    Dth[ii, 0] = Dl = -2 * sb * np.exp(ldbdb - ldp - thi)
                    Dth[ii, 1] = Dt
                    Dmuth[ii, 0] = Dml = Dl * Dmui / 2 - 2 * sbz * np.exp(ldbzdbz - ldp - th2i)
                    Dmuth[ii, 1] = Dmt = Dmui * Dt / 2 - Dmui + 2 * s2 * np.exp(ldz2dz2 - ldp - thi)
                    Dtt = Dt ** 2 / 2 - Dt + 2 * s3 * np.exp(ldz3dz3 - ldp)
                    Dlt = Dl * Dt / 2 - Dl - 2 * sbz2 * np.exp(ldbz2dbz2 - ldp - thi)
                    Dmu2th[ii, 0] = Dmui * Dml + e2thi * Dlt
                    Dmu2th[ii, 1] = Dmui * Dmt + e2thi * (Dtt - 2 * Dt)
                if level > 1:
                    z14 = z13 * z1
                    z04 = z03 * z0
                    th4i = 4 * thi
                    Dmu3i = Dmu3[ii]
                    Dmu2t = Dmu2th[ii, 1]
                    Dmu2l = Dmu2th[ii, 0]
                    a1 = 2 * z13 * ethi + Dmui * z12 - 4 * z1 * ethi
                    a0 = 2 * z03 * ethi + Dmui * z02 - 4 * z0 * ethi
                    lda1a1, sa1 = ddn(_lab(a0), _lab(a1), np.sign(a0), np.sign(a1))
                    Dmu4[ii] = (Dmu2i * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi)
                                + Dmui * (3 * Dmu3i - Dmui * Dmu2i) / 2 + sa1 * np.exp(lda1a1 - ldp - th3i))
                    a1 = bly1 * z1 * (2 - z12)
                    a0 = bly0 * z0 * (2 - z02)
                    lda2a2, sa2 = ddn(_lab(a0), _lab(a1), np.sign(a0), np.sign(a1))
                    Dmu3th[ii, 0] = (Dml * (3 * Dmu2i / 2 - Dmui ** 2 / 4) + Dmui * (3 * Dmu2l - Dmui * Dml) / 2
                                     - e2thi * Dml + Dl * s2 * np.exp(ldz2dz2 - ldp - th3i)
                                     + 2 * sa2 * np.exp(lda2a2 - ldp - th4i))
                    ldz4dz4, s4 = ddn(np.log(z0 ** 4), np.log(z1 ** 4))
                    Dmu3th[ii, 1] = (Dmt * (3 * Dmu2i / 2 - Dmui ** 2 / 4) + Dmui * (3 * Dmu2t - Dmui * Dmt) / 2
                                     + e2thi * (2 * Dmui - Dmt) + (Dt - 10) * s2 * np.exp(ldz2dz2 - ldp - th3i)
                                     + 2 * s4 * np.exp(ldz4dz4 - ldp - th3i))
                    a1 = bly1 ** 2 * z1 * ethi - blly1
                    a0 = bly0 ** 2 * z0 * ethi - blly0
                    lda3a3, sa3 = ddn(_lab(a0), _lab(a1), np.sign(a0), np.sign(a1))
                    Dth2[ii, 0] = Dll = Dl ** 2 / 2 + 2 * sa3 * np.exp(lda3a3 - ldp - thi)
                    Dth2[ii, 1] = Dlt
                    Dth2[ii, 2] = Dtt
                    a1 = bly1 ** 2 * (z12 - 1) * ethi - blly1 * z1
                    a0 = bly0 ** 2 * (z02 - 1) * ethi - blly0 * z0
                    lda4a4, sa4 = ddn(_lab(a0), _lab(a1), np.sign(a0), np.sign(a1))
                    Dmuth2[ii, 0] = Dmll = ((Dl * Dml + Dmui * Dll) / 2
                                            - Dl * sbz * np.exp(ldbzdbz - ldp - th2i)
                                            + 2 * sa4 * np.exp(lda4a4 - ldp - th2i))
                    ldbz3dbz3, sbz3 = ddn(_lab(bly0 * z0 ** 3), _lab(bly1 * z1 ** 3), np.sign(bly0 * z0),
                                          np.sign(bly1 * z1))
                    Dmuth2[ii, 1] = Dmlt = ((Dl * Dmt + Dmui * Dlt) / 2
                                            + (6 - Dt) * sbz * np.exp(ldbzdbz - ldp - th2i)
                                            - 2 * sbz3 * np.exp(ldbz3dbz3 - ldp - th2i))
                    Dmuth2[ii, 2] = Dmtt = ((Dmt * Dt + Dmui * Dtt) / 2 - Dmt
                                            + (Dt - 6) * s2 * np.exp(ldz2dz2 - ldp - thi)
                                            + 2 * s4 * np.exp(ldz4dz4 - ldp - thi))
                    a1 = z1 * (bly1 ** 2 * (z12 - 2) * ethi - blly1 * z1)
                    a0 = z0 * (bly0 ** 2 * (z02 - 2) * ethi - blly0 * z0)
                    lda5a5, sa5 = ddn(_lab(a0), _lab(a1), np.sign(a0), np.sign(a1))
                    Dllt = ((Dl * Dlt + Dt * Dll) / 2 - Dll - Dl * sbz2 * np.exp(ldbz2dbz2 - ldp - thi)
                            + 2 * sa5 * np.exp(lda5a5 - ldp - thi))
                    ldbz4dbz4, sbz4 = ddn(_lab(bly0 * z0 ** 4), _lab(bly1 * z1 ** 4), np.sign(bly0),
                                          np.sign(bly1))
                    Dltt = ((Dl * Dtt + Dt * Dlt) / 2 - Dlt + (6 - Dt) * sbz2 * np.exp(ldbz2dbz2 - ldp - thi)
                            - 2 * sbz4 * np.exp(ldbz4dbz4 - ldp - thi))
                    a1 = z13 * (z12 - 3)
                    a0 = z03 * (z02 - 3)
                    lda6a6, sa6 = ddn(_lab(a0), _lab(a1), np.sign(a0), np.sign(a1))
                    Dttt = Dtt * (Dt - 1) + Dt * s3 * np.exp(ldz3dz3 - ldp) + 2 * sa6 * np.exp(lda6a6 - ldp)
                    Dmu2th2[ii, 0] = Dml ** 2 + Dmui * Dmll + e2thi * Dllt
                    Dmu2th2[ii, 1] = Dml * Dmt + Dmui * Dmlt + e2thi * (Dltt - 2 * Dlt)
                    Dmu2th2[ii, 2] = Dmt ** 2 + Dmui * Dmtt + e2thi * (Dttt - 4 * Dtt + 4 * Dt)
            if np.any(il):  # left censoring (y0 = 0, z0 = -Inf)
                y1 = y[il]
                ethi = eth[il]
                e2thi = e2th[il]
                thi = th[il]
                th3i = th3[il]
                th2i = th2[il]
                bz1, bly1, blly1 = _bc(y1, la, level)
                z1 = (bz1 - mu[il]) * ethi
                ldp = _pnorm_log(z1)
                ldn = _dnorm_log(z1)

                def ex(a, sub, ldn=ldn, ldp=ldp):  # sign(a) exp(ldn + log|a| - ldp - sub)
                    return np.sign(a) * np.exp(ldn + _lab(a) - ldp - sub)

                Dmu[il] = Dmui = 2 * np.exp(-thi + ldn - ldp)
                Dt = 2 * np.sign(z1) * np.exp(ldn + _lab(z1) - ldp)
                Dmu2[il] = Dmui ** 2 / 2 + e2thi * Dt
                if level > 0:
                    Dmu2i = Dmu2[il]
                    z12 = z1 ** 2
                    z13 = z12 * z1
                    Dmu3[il] = Dmui * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi) + 2 * ex(z12, th3i)
                    Dth[il, 0] = Dl = -2 * ex(bly1, thi)
                    Dth[il, 1] = Dt
                    a1 = bly1 * z1
                    Dmuth[il, 0] = Dml = Dl * Dmui / 2 - 2 * ex(a1, th2i)
                    Dmuth[il, 1] = Dmt = Dmui * Dt / 2 - Dmui + 2 * ex(z12, thi)
                    Dtt = Dt ** 2 / 2 - Dt + 2 * ex(z13, 0.0)
                    a1 = bly1 * z12
                    Dlt = Dl * Dt / 2 - Dl - 2 * ex(a1, thi)
                    Dmu2th[il, 0] = Dmui * Dml + e2thi * Dlt
                    Dmu2th[il, 1] = Dmui * Dmt + e2thi * (Dtt - 2 * Dt)
                if level > 1:
                    z14 = z13 * z1
                    th4i = 4 * thi
                    Dmu3i = Dmu3[il]
                    Dmu2t = Dmu2th[il, 1]
                    Dmu2l = Dmu2th[il, 0]
                    a1 = 2 * z13 * ethi + Dmui * z12 - 4 * z1 * ethi
                    Dmu4[il] = (Dmu2i * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi)
                                + Dmui * (3 * Dmu3i - Dmui * Dmu2i) / 2 + ex(a1, th3i))
                    a1 = bly1 * z1 * (2 - z12)
                    Dmu3th[il, 0] = (Dml * (3 * Dmu2i / 2 - Dmui ** 2 / 4) + Dmui * (3 * Dmu2l - Dmui * Dml) / 2
                                     - e2thi * Dml + Dl * ex(z12, th3i) + 2 * ex(a1, th4i))
                    Dmu3th[il, 1] = (Dmt * (3 * Dmu2i / 2 - Dmui ** 2 / 4) + Dmui * (3 * Dmu2t - Dmui * Dmt) / 2
                                     + e2thi * (2 * Dmui - Dmt) + (Dt - 10) * np.exp(ldn + np.log(z12) - ldp - th3i)
                                     + 2 * np.exp(ldn + np.log(z14) - ldp - th3i))
                    a1 = bly1 ** 2 * z1 * ethi - blly1
                    Dth2[il, 0] = Dll = Dl ** 2 / 2 + 2 * ex(a1, thi)
                    Dth2[il, 1] = Dlt
                    Dth2[il, 2] = Dtt
                    a2 = bly1 ** 2 * (z12 - 1) * ethi - blly1 * z1
                    a1 = bly1 * z1
                    Dmuth2[il, 0] = Dmll = (Dl * Dml + Dmui * Dll) / 2 - Dl * ex(a1, th2i) + 2 * ex(a2, th2i)
                    a2 = bly1 * z13
                    Dmuth2[il, 1] = Dmlt = (Dl * Dmt + Dmui * Dlt) / 2 + (6 - Dt) * ex(a1, th2i) - 2 * ex(a2, th2i)
                    Dmuth2[il, 2] = Dmtt = ((Dmt * Dt + Dmui * Dtt) / 2 - Dmt
                                            + (Dt - 6) * np.exp(ldn + np.log(z12) - ldp - thi) + 2 * ex(z14, thi))
                    a2 = z1 * (bly1 ** 2 * (z12 - 2) * ethi - blly1 * z1)
                    a1 = bly1 * z12
                    Dllt = (Dl * Dlt + Dt * Dll) / 2 - Dll - Dl * ex(a1, thi) + 2 * ex(a2, thi)
                    a1 = bly1 * z12
                    a2 = bly1 * z14
                    Dltt = (Dl * Dtt + Dt * Dlt) / 2 - Dlt + (6 - Dt) * ex(a1, thi) - 2 * ex(a2, thi)
                    a1 = z13 * (z12 - 3)
                    Dttt = Dtt * (Dt - 1) + Dt * ex(z13, 0.0) + 2 * ex(a1, 0.0)
                    Dmu2th2[il, 0] = Dml ** 2 + Dmui * Dmll + e2thi * Dllt
                    Dmu2th2[il, 1] = Dml * Dmt + Dmui * Dmlt + e2thi * (Dltt - 2 * Dlt)
                    Dmu2th2[il, 2] = Dmt ** 2 + Dmui * Dmtt + e2thi * (Dttt - 4 * Dtt + 4 * Dt)
            if np.any(ir):  # right censoring (y1 = Inf)
                y0 = y[ir]
                ethi = eth[ir]
                e2thi = e2th[ir]
                thi = th[ir]
                th3i = th3[ir]
                th2i = th2[ir]
                bz0, bly0, blly0 = _bc(y0, la, level)
                z0 = (bz0 - mu[ir]) * ethi
                ldp = _pnorm_log(-z0)
                ldn = _dnorm_log(z0)

                def ex(a, sub, ldn=ldn, ldp=ldp):
                    return np.sign(a) * np.exp(ldn + _lab(a) - ldp - sub)

                Dmu[ir] = Dmui = -2 * np.exp(-thi + ldn - ldp)
                Dt = -2 * np.sign(z0) * np.exp(ldn + _lab(z0) - ldp)
                Dmu2[ir] = Dmui ** 2 / 2 + e2thi * Dt
                if level > 0:
                    Dmu2i = Dmu2[ir]
                    z02 = z0 ** 2
                    z03 = z02 * z0
                    Dmu3[ir] = Dmui * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi) - 2 * ex(z02, th3i)
                    Dth[ir, 0] = Dl = 2 * ex(bly0, thi)
                    Dth[ir, 1] = Dt
                    a1 = bly0 * z0
                    Dmuth[ir, 0] = Dml = Dl * Dmui / 2 + 2 * ex(a1, th2i)
                    Dmuth[ir, 1] = Dmt = Dmui * Dt / 2 - Dmui - 2 * ex(z02, thi)
                    Dtt = Dt ** 2 / 2 - Dt - 2 * ex(z03, 0.0)
                    a1 = bly0 * z02
                    Dlt = Dl * Dt / 2 - Dl + 2 * ex(a1, thi)
                    Dmu2th[ir, 0] = Dmui * Dml + e2thi * Dlt
                    Dmu2th[ir, 1] = Dmui * Dmt + e2thi * (Dtt - 2 * Dt)
                if level > 1:
                    z04 = z03 * z0
                    th4i = 4 * thi
                    Dmu3i = Dmu3[ir]
                    Dmu2t = Dmu2th[ir, 1]
                    Dmu2l = Dmu2th[ir, 0]
                    a1 = 2 * z03 * ethi + Dmui * z02 - 4 * z0 * ethi
                    Dmu4[ir] = (Dmu2i * (3 * Dmu2i / 2 - Dmui ** 2 / 4 - e2thi)
                                + Dmui * (3 * Dmu3i - Dmui * Dmu2i) / 2 - ex(a1, th3i))
                    a1 = bly0 * z0 * (2 - z02)
                    Dmu3th[ir, 0] = (Dml * (3 * Dmu2i / 2 - Dmui ** 2 / 4) + Dmui * (3 * Dmu2l - Dmui * Dml) / 2
                                     - e2thi * Dml - Dl * ex(z02, th3i) - 2 * ex(a1, th4i))
                    Dmu3th[ir, 1] = (Dmt * (3 * Dmu2i / 2 - Dmui ** 2 / 4) + Dmui * (3 * Dmu2t - Dmui * Dmt) / 2
                                     + e2thi * (2 * Dmui - Dmt) - (Dt - 10) * np.exp(ldn + np.log(z02) - ldp - th3i)
                                     - 2 * np.exp(ldn + np.log(z04) - ldp - th3i))
                    a1 = bly0 ** 2 * z0 * ethi - blly0
                    Dth2[ir, 0] = Dll = Dl ** 2 / 2 - 2 * ex(a1, thi)
                    Dth2[ir, 1] = Dlt
                    Dth2[ir, 2] = Dtt
                    a2 = bly0 ** 2 * (z02 - 1) * ethi - blly0 * z0
                    a1 = bly0 * z0
                    Dmuth2[ir, 0] = Dmll = (Dl * Dml + Dmui * Dll) / 2 + Dl * ex(a1, th2i) - 2 * ex(a2, th2i)
                    a2 = bly0 * z03
                    Dmuth2[ir, 1] = Dmlt = (Dl * Dmt + Dmui * Dlt) / 2 - (6 - Dt) * ex(a1, th2i) + 2 * ex(a2, th2i)
                    Dmuth2[ir, 2] = Dmtt = ((Dmt * Dt + Dmui * Dtt) / 2 - Dmt
                                            - (Dt - 6) * np.exp(ldn + np.log(z02) - ldp - thi)
                                            - 2 * np.exp(ldn + np.log(z04) - ldp - thi))
                    a2 = z0 * (bly0 ** 2 * (z02 - 2) * ethi - blly0 * z0)
                    a1 = bly0 * z02
                    Dllt = (Dl * Dlt + Dt * Dll) / 2 - Dll + Dl * ex(a1, thi) - 2 * ex(a2, thi)
                    a2 = bly0 * z04
                    Dltt = (Dl * Dtt + Dt * Dlt) / 2 - Dlt - (6 - Dt) * ex(a1, thi) + 2 * ex(a2, thi)
                    a1 = z03 * (z02 - 3)
                    Dttt = Dtt * (Dt - 1) - Dt * ex(z03, 0.0) - 2 * ex(a1, 0.0)
                    Dmu2th2[ir, 0] = Dml ** 2 + Dmui * Dmll + e2thi * Dllt
                    Dmu2th2[ir, 1] = Dml * Dmt + Dmui * Dmlt + e2thi * (Dltt - 2 * Dlt)
                    Dmu2th2[ir, 2] = Dmt ** 2 + Dmui * Dmtt + e2thi * (Dttt - 4 * Dtt + 4 * Dt)
        r = {"Dmu": Dmu, "Dmu2": Dmu2, "EDmu2": Dmu2.copy()}
        if level > 0:
            r.update(Dth=Dth, Dmuth=Dmuth, Dmu3=Dmu3, Dmu2th=Dmu2th, EDmu2th=Dmu2th.copy())
        if level > 1:
            r.update(Dmu4=Dmu4, Dth2=Dth2, Dmuth2=Dmuth2, Dmu2th2=Dmu2th2, Dmu3th=Dmu3th)
        return r

    def ls(self, y, w, theta, scale) -> dict:
        y, yat = _ycens(y)
        n = y.shape[0]
        th, la = self._thla(theta, w, n)
        ls = 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            ii = yat == y
            if np.any(ii):
                ls = ls + float(np.sum((la - 1) * np.log(y[ii]) - th[ii] - _HALF_LOG_2PI))
            ii = np.isfinite(yat) & (yat > 0) & (yat != y)
            if np.any(ii):
                y1 = np.maximum(yat[ii], y[ii])
                y0 = np.minimum(yat[ii], y[ii])
                zz = (_bc(y1, la, ls_variant=True)[0] - _bc(y0, la, ls_variant=True)[0]) * np.exp(-th[ii]) / 2
                ls = ls + float(np.sum(_dpnorm_log(-zz, zz)))
        return dict(ls=ls, lsth1=np.zeros(2), LSTH1=np.zeros((n, 2)), lsth2=np.zeros((2, 2)))


# ---------------------------------------------------------------- censored logistic


def _log1pexp(x):
    """clog's ``log1pexp``: log(1 + e^x) without overflow.

    Deliberate deviation: mgcv 1.9-5's first case is ``x <= 37`` instead of ``x <= -37``;
    the later cases overwrite it up to 33.3, which leaves e^x for 33.3 < x <= 37. An
    observation 33.3 to 37 scale units below its fitted value then gets a deviance of order
    1e15, and fits with such outliers fail or go wrong."""
    x = _arr(x)
    result = x.copy()
    ii = x <= -37
    result[ii] = np.exp(x[ii])
    ii = (-37 < x) & (x <= 18)
    result[ii] = np.log1p(np.exp(x[ii]))
    ii = (18 < x) & (x <= 33.3)
    result[ii] = x[ii] + np.exp(-x[ii])
    return result


def _log1mexp(a):
    """clog's ``log1mexp``: log(1 - e^(-a)) for a > 0 (0 otherwise)."""
    a = _arr(a)
    result = np.zeros(a.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        ii = (0 < a) & (a <= _LOG2)
        result[ii] = np.log(-np.expm1(-a[ii]))
        ii = a > _LOG2
        result[ii] = np.log1p(-np.exp(-a[ii]))
    return result


class clog(_Censored):
    """Censored logistic (mgcv ``clog``, by Chris Shen): y - mu follows a logistic
    distribution with scale exp(theta)/sqrt(w); observations may be left, right or
    interval censored (log-logistic AFT models).

    ``theta=None`` (or 0) estimates theta, starting at 0; ``theta > 0`` fixes the scale
    (not its log); ``theta < 0`` starts the estimation at log(-theta).
    """

    family = "clog"
    default_link = "identity"

    def __init__(self, theta=None, link="identity"):
        super().__init__(link)
        self.n_theta = 1
        ini = 0.0
        if theta is not None and float(np.atleast_1d(_arr(theta))[0]) != 0:
            th = float(np.atleast_1d(_arr(theta))[0])
            if th > 0:
                ini = math.log(th)
                self.n_theta = 0
            else:
                ini = math.log(-th)
        self.ini_theta = np.array([ini])
        self.put_theta(self.ini_theta)

    def get_theta(self, trans: bool = False) -> np.ndarray:
        return np.exp(self._theta) if trans else self._theta.copy()

    @staticmethod
    def _sets(y, yat):
        with np.errstate(invalid="ignore"):
            return (yat == y, np.isfinite(yat * y) & (yat != y), yat == -np.inf, yat == np.inf)

    def dev_resids(self, y, mu, wt, theta=None):
        theta = float(self._th(theta)[0])
        y, yat = _ycens(y)
        n = y.shape[0]
        mu = _vec(mu, n)
        wt = _vec(wt, n)
        d = np.zeros(n)
        iu, ii, il, ir = self._sets(y, yat)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if np.any(iu):
                si = math.exp(theta) / np.sqrt(wt[iu])
                mui = mu[iu]
                yi = y[iu]
                d[iu] = 2 * (-2 * _LOG2 + ((yi - mui) / si) + 2 * _log1pexp(-(yi - mui) / si))
            if np.any(ii):
                si = math.exp(theta) / np.sqrt(wt[ii])
                mui = mu[ii]
                yl = np.minimum(y[ii], yat[ii])
                yr = np.maximum(y[ii], yat[ii])
                lm = ((yr - yl) / (2 * si)) + _log1mexp((yr - yl) / (2 * si)) - _log1pexp((yr - yl) / (2 * si))
                lv = _log1mexp((yr - yl) / si) - _log1pexp((yl - mui) / si) - _log1pexp(-(yr - mui) / si)
                d[ii] = 2 * (lm - lv)
            if np.any(il):
                si = math.exp(theta) / np.sqrt(wt[il])
                lv = -_log1pexp(-(y[il] - mu[il]) / si)
                d[il] = 2 * (0 - lv)
            if np.any(ir):
                si = math.exp(theta) / np.sqrt(wt[ir])
                yl = y[ir]
                mui = mu[ir]
                lv = (-(yl - mui) / si) - _log1pexp(-(yl - mui) / si)
                d[ir] = 2 * (0 - lv)
        return d

    def Dd(self, y, mu, theta, wt, level=0) -> dict:
        theta = float(np.atleast_1d(_arr(theta))[0])
        y, yat = _ycens(y)
        n = y.shape[0]
        mu = _vec(mu, n)
        wt = _vec(wt, n)
        iu, ii, il, ir = self._sets(y, yat)
        Dmu = np.zeros(n)
        Dmu2 = np.zeros(n)
        Dth = np.zeros(n)
        Dmuth = np.zeros(n)
        Dmu3 = np.zeros(n)
        Dmu2th = np.zeros(n)
        Dmu4 = np.zeros(n)
        Dth2 = np.zeros(n)
        Dmuth2 = np.zeros(n)
        Dmu2th2 = np.zeros(n)
        Dmu3th = np.zeros(n)
        em1 = np.expm1
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if np.any(iu):  # uncensored
                si = math.exp(theta) / np.sqrt(wt[iu])
                yi = y[iu]
                mui = mu[iu]
                alphai = 1 / (2 + em1((yi - mui) / si))
                Dmu[iu] = Dmui = (2 / si) * (2 * alphai - 1)
                Dmu2[iu] = Dmu2i = (4 / si ** 2) * alphai * (1 - alphai)
                if level > 0:
                    Dmuth[iu] = Dmuthi = -Dmui + (yi - mui) * Dmu2i
                    Dth[iu] = (yi - mui) * Dmui
                    Dmu3[iu] = Dmu3i = (-1 / 2) * Dmui * Dmu2i
                    Dmu2th[iu] = Dmu2thi = -2 * Dmu2i + (1 / 2) * (mui - yi) * Dmui * Dmu2i
                if level > 1:
                    Dth2[iu] = (yi - mui) * Dmuthi
                    Dmuth2[iu] = -Dmuthi + (yi - mui) * Dmu2thi
                    Dmu4[iu] = (-1 / 2) * (Dmu2i ** 2 + Dmui * Dmu3i)
                    Dmu3th[iu] = (-1 / 2) * (Dmu2i * Dmuthi + Dmui * Dmu2thi)
                    Dmu2th2[iu] = -2 * Dmu2thi + (1 / 2) * (mui - yi) * (Dmui * Dmu2thi + Dmu2i * Dmuthi)
            if np.any(ii):  # interval censored
                yl = np.minimum(y[ii], yat[ii])
                yr = np.maximum(y[ii], yat[ii])
                si = math.exp(theta) / np.sqrt(wt[ii])
                mui = mu[ii]
                alphai = 1 / (2 + em1(-(yr - mui) / si))
                betai = 1 / (2 + em1(-(yl - mui) / si))
                Dmu[ii] = Dmui = (2 / si) * (1 - alphai - betai)
                Dmu2[ii] = Dmu2i = (2 / si ** 2) * (alphai - alphai ** 2 + betai - betai ** 2)
                if level > 0:
                    Dmuth[ii] = Dmuthi = -Dmui + (2 / si ** 2) * ((yr - mui) * (alphai - alphai ** 2)
                                                                  + (yl - mui) * (betai - betai ** 2))
                    lmth = (yr - yl) * (1 / si) * (1 / (em1(-(yr - yl) / (2 * si)) - em1((yr - yl) / (2 * si))))
                    lth = (1 / si) * (-(yr - yl) * (1 / (em1((yr - yl) / si)))
                                      + (yl - mui) * (1 / (em1((mui - yl) / si) + 2))
                                      - (yr - mui) * (1 / (em1((yr - mui) / si) + 2)))
                    Dth[ii] = 2 * (lmth - lth)
                    Dmu3[ii] = Dmu3i = (4 / si ** 2) * (alphai ** 2 - alphai ** 3 + betai ** 2 - betai ** 3) - Dmu2i
                    Dmu2th[ii] = Dmu2thi = (-2 * Dmu2i + (-1 / si) * (Dmuthi + Dmui)
                                            + (4 / si ** 3) * ((yr - mui) * (alphai ** 2 - alphai ** 3)
                                                               + (yl - mui) * (betai ** 2 - betai ** 3)))
                if level > 1:
                    lmth2 = (-lmth - (1 / 2) * (yr - yl) ** 2 * (1 / si ** 2)
                             * (1 / (em1(-(yr - yl) / (2 * si)) + -em1((yr - yl) / (2 * si)))) ** 2
                             * (2 + em1(-(yr - yl) / (2 * si)) + em1((yr - yl) / (2 * si))))
                    lth2 = (-lth - (1 / si ** 2) * ((yr - yl) ** 2 * (1 / (em1((yr - yl) / si)))
                                                    * (1 / (-em1(-(yr - yl) / si)))
                                                    + (yl - mui) ** 2 * (1 / (em1((mui - yl) / si) + 2))
                                                    * (1 / (em1((yl - mui) / si) + 2))
                                                    + (yr - mui) ** 2 * (1 / (em1((yr - mui) / si) + 2))
                                                    * (1 / (em1((mui - yr) / si) + 2))))
                    Dth2[ii] = 2 * (lmth2 - lth2)
                    Dmuth2[ii] = Dmuth2i = (-3 * Dmuthi - 2 * Dmui
                                            + (-2 / si ** 3) * ((yr - mui) ** 2 * (1 - 2 * alphai) * (alphai - alphai ** 2)
                                                                + (yl - mui) ** 2 * (1 - 2 * betai) * (betai - betai ** 2)))
                    Dmu4[ii] = ((-4 / si ** 3) * ((2 * alphai - 3 * alphai ** 2) * (alphai - alphai ** 2)
                                                  + (2 * betai - 3 * betai ** 2) * (betai - betai ** 2)) - Dmu3i)
                    Dmu3th[ii] = (-2 * Dmu3i + 2 * (1 / si ** 3)
                                  * ((yr - mui) * (alphai - alphai ** 2) * (1 - 6 * alphai + 6 * alphai ** 2)
                                     + (yl - mui) * (betai - betai ** 2) * (1 - 6 * betai + 6 * betai ** 2)))
                    Dmu2th2[ii] = (-2 * Dmu2thi + (1 / si) * (Dmui - Dmuth2i)
                                   + (-12 / si ** 3) * ((yr - mui) * (alphai ** 2 - alphai ** 3)
                                                        + (yl - mui) * (betai ** 2 - betai ** 3))
                                   + (-4 / si ** 4) * ((yr - mui) ** 2 * (2 * alphai - 3 * alphai ** 2)
                                                       * (alphai - alphai ** 2)
                                                       + (yl - mui) ** 2 * (2 * betai - 3 * betai ** 2)
                                                       * (betai - betai ** 2)))
            if np.any(il):  # left censored
                si = math.exp(theta) / np.sqrt(wt[il])
                yr = y[il]
                mui = mu[il]
                alphai = 1 / (2 + em1(-(yr - mui) / si))
                Dmu[il] = Dmui = (2 / si) * (1 - alphai)
                Dmu2[il] = Dmu2i = (2 / si ** 2) * (alphai - alphai ** 2)
                if level > 0:
                    Dmuth[il] = Dmuthi = -Dmui + (yr - mui) * Dmu2i
                    Dth[il] = (yr - mui) * Dmui
                    Dmu3[il] = Dmu3i = (1 / si) * (2 * alphai - 1) * Dmu2i
                    Dmu2th[il] = Dmu2thi = -2 * Dmu2i + (1 / si) * (yr - mui) * (2 * alphai - 1) * Dmu2i
                if level > 1:
                    Dth2[il] = (yr - mui) * Dmuthi
                    Dmuth2[il] = -Dmuthi + (yr - mui) * Dmu2thi
                    Dmu4[il] = -Dmu2i ** 2 + (1 / si) * (2 * alphai - 1) * Dmu3i
                    Dmu3th[il] = -(yr - mui) * Dmu2i ** 2 + (1 / si) * (2 * alphai - 1) * (Dmu2thi - Dmu2i)
                    Dmu2th2[il] = (-2 * Dmu2thi - (yr - mui) ** 2 * Dmu2i ** 2
                                   + (1 / si) * (yr - mui) * (2 * alphai - 1) * (Dmu2thi - Dmu2i))
            if np.any(ir):  # right censored
                si = math.exp(theta) / np.sqrt(wt[ir])
                yl = y[ir]
                mui = mu[ir]
                betai = 1 / (2 + em1(-(yl - mui) / si))
                Dmu[ir] = Dmui = -(2 / si) * betai
                Dmu2[ir] = Dmu2i = (2 / si ** 2) * (betai - betai ** 2)
                if level > 0:
                    Dmuth[ir] = Dmuthi = -Dmui + (yl - mui) * Dmu2i
                    Dth[ir] = (yl - mui) * Dmui
                    Dmu3[ir] = Dmu3i = (-1 / si) * (1 - 2 * betai) * Dmu2i
                    Dmu2th[ir] = Dmu2thi = -(2 + (1 / si) * (yl - mui) * (1 - 2 * betai)) * Dmu2i
                if level > 1:
                    Dth2[ir] = (yl - mui) * Dmuthi
                    Dmuth2[ir] = -Dmuthi + (yl - mui) * Dmu2thi
                    Dmu4[ir] = -Dmu2i ** 2 + (-1 / si) * (1 - 2 * betai) * Dmu3i
                    Dmu3th[ir] = (1 / si) * (1 - 2 * betai) * (Dmu2i - Dmu2thi) - (yl - mui) * Dmu2i ** 2
                    Dmu2th2[ir] = ((1 / si) * (yl - mui) * (1 - 2 * betai) * (Dmu2i - Dmu2thi)
                                   + -(yl - mui) ** 2 * Dmu2i ** 2 - 2 * Dmu2thi)
        EDmu2 = Dmu2.copy()
        EDmu2[Dmu2 < 0] = 0
        r = {"Dmu": Dmu, "Dmu2": Dmu2, "EDmu2": EDmu2}
        if level > 0:
            r.update(Dth=Dth, Dmuth=Dmuth, Dmu3=Dmu3, Dmu2th=Dmu2th, EDmu2th=Dmu2th.copy())
        if level > 1:
            r.update(Dmu4=Dmu4, Dth2=Dth2, Dmuth2=Dmuth2, Dmu2th2=Dmu2th2, Dmu3th=Dmu3th)
        return r

    def ls(self, y, w, theta, scale) -> dict:
        theta = float(np.atleast_1d(_arr(theta))[0])
        y, yat = _ycens(y)
        n = y.shape[0]
        w = _vec(w, n)
        iu, ii, _, _ = self._sets(y, yat)
        lv = np.zeros(n)
        l1 = np.zeros(n)
        l2 = np.zeros(n)
        em1 = np.expm1
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if np.any(iu):
                si = math.exp(theta) / np.sqrt(w[iu])
                lv[iu] = -np.log1p(si - 1) - 2 * _LOG2
                l1[iu] = -1
            if np.any(ii):
                si = math.exp(theta) / np.sqrt(w[ii])
                yl = np.minimum(y[ii], yat[ii])
                yr = np.maximum(y[ii], yat[ii])
                lv[ii] = ((yr - yl) / (2 * si)) + _log1mexp((yr - yl) / (2 * si)) - _log1pexp((yr - yl) / (2 * si))
                lmth = (yr - yl) * (1 / si) * (1 / (em1(-(yr - yl) / (2 * si)) - em1((yr - yl) / (2 * si))))
                l1[ii] = lmth
                l2[ii] = (-lmth - (1 / 2) * (yr - yl) ** 2 * (1 / si ** 2)
                          * (1 / (em1(-(yr - yl) / (2 * si)) + -em1((yr - yl) / (2 * si)))) ** 2
                          * (2 + em1(-(yr - yl) / (2 * si)) + em1((yr - yl) / (2 * si))))
        return dict(ls=float(np.sum(lv)), lsth1=np.array([float(np.sum(l1))]), LSTH1=l1[:, None],
                    lsth2=np.array([[float(np.sum(l2))]]))


_FAMILIES.update({"cpois": cpois, "cnorm": cnorm, "bcg": bcg, "clog": clog})
