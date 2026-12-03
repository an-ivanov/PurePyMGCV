"""Exponential family distributions for GAMs.

Ports R's ``gaussian``, ``binomial``, ``poisson``, ``Gamma``,
``inverse.gaussian``, ``quasi``, ``quasibinomial`` and ``quasipoisson``
families (``stats/R/family.R``) together with the additions mgcv makes in
``fix.family.link``, ``fix.family.var``, ``fix.family.ls`` and ``fix.family``
(``gam.fit3.r``): derivatives of the link up to 4th order, of the variance
function up to 3rd order, and the saturated log likelihood with its
derivatives w.r.t. the scale parameter.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import special as sc

from .links import Link, make_link

__all__ = [
    "Family", "gaussian", "binomial", "poisson", "Gamma", "inverse_gaussian", "quasi",
    "quasibinomial", "quasipoisson", "InitResult", "get_family",
]


@dataclass
class InitResult:
    y: np.ndarray
    weights: np.ndarray
    mustart: np.ndarray
    n: np.ndarray


def _arr(x):
    return np.asarray(x, dtype=np.float64)


def _r_sd(y):
    y = _arr(y)
    return float(np.std(y, ddof=1)) if y.size > 1 else float("nan")


class Family:
    """Base class: an R ``family`` object extended as mgcv requires."""

    family: str = ""
    canonical: str = "none"
    valid_links: tuple = ()
    default_link: str = "identity"
    scale: float = -1.0  # 1 if the scale parameter is known

    def __init__(self, link=None):
        link = self.default_link if link is None else link
        if isinstance(link, str) and self.valid_links and link not in self.valid_links \
                and not link.startswith("mu^"):
            raise ValueError(
                f"link \"{link}\" not available for {self.family} family; available links are "
                + ", ".join(f"'{lk}'" for lk in self.valid_links))
        self._link: Link = make_link(link)

    # -- link ------------------------------------------------------------------
    @property
    def link(self) -> str:
        return self._link.name

    def linkfun(self, mu):
        return self._link.linkfun(mu)

    def linkinv(self, eta):
        return self._link.linkinv(eta)

    def mu_eta(self, eta):
        return self._link.mu_eta(eta)

    def valideta(self, eta) -> bool:
        return bool(self._link.valideta(eta))

    def d2link(self, mu):
        return self._link.d2link(mu)

    def d3link(self, mu):
        return self._link.d3link(mu)

    def d4link(self, mu):
        return self._link.d4link(mu)

    # -- variance -------------------------------------------------------------
    def variance(self, mu):
        raise NotImplementedError

    def dvar(self, mu):
        raise NotImplementedError

    def d2var(self, mu):
        raise NotImplementedError

    def d3var(self, mu):
        raise NotImplementedError

    def validmu(self, mu) -> bool:
        return True

    # -- likelihood ---------------------------------------------------------
    def dev_resids(self, y, mu, wt):
        raise NotImplementedError

    def aic(self, y, n, mu, wt, dev):
        return float("nan")

    def ls(self, y, w, n, scale):
        raise NotImplementedError

    def initialize(self, y, weights) -> InitResult:
        raise NotImplementedError

    # -- misc ---------------------------------------------------------------
    def __repr__(self):
        return f"\nFamily: {self.family} \nLink function: {self.link} \n"

    @property
    def is_extended(self) -> bool:
        return False

    def __eq__(self, other):
        return isinstance(other, Family) and self.family == other.family and self.link == other.link

    def __hash__(self):
        return hash((self.family, self.link))


# --------------------------------------------------------------------- gaussian


class gaussian(Family):
    family = "gaussian"
    canonical = "identity"
    valid_links = ("inverse", "log", "identity")
    default_link = "identity"

    def variance(self, mu):
        return np.ones_like(_arr(mu))

    def dvar(self, mu):
        return np.zeros_like(_arr(mu))

    d2var = d3var = dvar

    def dev_resids(self, y, mu, wt):
        return _arr(wt) * (_arr(y) - _arr(mu)) ** 2

    def aic(self, y, n, mu, wt, dev):
        nobs = len(y)
        return nobs * (math.log(dev / nobs * 2 * math.pi) + 1) + 2 - float(np.sum(np.log(wt)))

    def ls(self, y, w, n, scale):
        w = _arr(w)
        pos = w > 0
        nobs = int(np.sum(pos))
        return np.array([-nobs * math.log(2 * math.pi * scale) / 2 + float(np.sum(np.log(w[pos]))) / 2,
                         -nobs / (2 * scale), nobs / (2 * scale * scale)])

    def initialize(self, y, weights) -> InitResult:
        # mgcv fix.family version
        y = _arr(y)
        n = np.ones_like(y)
        if self.link == "inverse":
            mustart = y + (y == 0) * _r_sd(y) * 0.01
        elif self.link == "log":
            mustart = np.maximum(y, 0.01 * _r_sd(y))
        else:
            mustart = y.copy()
        return InitResult(y, _arr(weights), mustart, n)


# --------------------------------------------------------------------- binomial


def _y_log_y(y, mu):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(y != 0, y * np.log(np.where(y != 0, y, 1.0) / mu), 0.0)


def _vectors(y, mu, wt):
    """y, mu, wt broadcast to a common 1-D shape (read-only views), or None if that is
    not 1-D."""
    y, mu, wt = _arr(y), _arr(mu), _arr(wt)
    try:
        shape = np.broadcast_shapes(y.shape, mu.shape, wt.shape)
    except ValueError:
        return None
    if len(shape) != 1:
        return None
    return tuple(np.broadcast_to(a, shape) for a in (y, mu, wt))


@njit(cache=True, nogil=True, error_model="numpy")  # x/0 gives inf/nan, as in numpy
def _binomial_dev_kernel(y, mu, wt, out):
    # 2 wt (y log(y/mu) + (1-y) log((1-y)/(1-mu))), each term 0 where its y is 0: one
    # pass with the arithmetic of the vectorized expression below
    for i in range(out.shape[0]):
        yi = y[i]
        mi = mu[i]
        a = yi * math.log(yi / mi) if yi != 0 else 0.0
        y1 = 1 - yi
        b = y1 * math.log(y1 / (1 - mi)) if y1 != 0 else 0.0
        out[i] = 2 * wt[i] * (a + b)
    return out


def _binomial_dev_resids(y, mu, wt):
    v = _vectors(y, mu, wt)
    if v is not None:
        return _binomial_dev_kernel(*v, np.empty(v[0].shape[0]))
    y, mu, wt = _arr(y), _arr(mu), _arr(wt)
    return 2 * wt * (_y_log_y(y, mu) + _y_log_y(1 - y, 1 - mu))


def _binomial_initialize(y, weights, family_name):
    weights = _arr(weights).copy()
    from ..formula.evaluate import Factor

    if isinstance(y, Factor):
        y = (y.codes != 0).astype(np.float64)
    y = np.asarray(y)
    if y.ndim == 1 or (y.ndim == 2 and y.shape[1] == 1):
        y = _arr(y).ravel().copy()
        n = np.ones_like(y)
        y[weights == 0] = 0
        if np.any((y < 0) | (y > 1)):
            raise ValueError("y values must be 0 <= y <= 1")
        mustart = (weights * y + 0.5) / (weights + 1)
        return InitResult(y, weights, mustart, n)
    if y.ndim == 2 and y.shape[1] == 2:
        y1 = _arr(y[:, 0])
        n = y1 + _arr(y[:, 1])
        with np.errstate(divide="ignore", invalid="ignore"):
            yy = y1 / n
        yy[n == 0] = 0
        weights = weights * n
        mustart = (n * yy + 0.5) / (n + 1)
        return InitResult(yy, weights, mustart, n)
    raise ValueError(f"for the '{family_name}' family, y must be a vector of 0 and 1's\n"
                     "or a 2 column matrix where col 1 is no. successes and col 2 is no. failures")


def _dbinom_log(x, size, prob):
    x, size, prob = _arr(x), _arr(size), _arr(prob)
    with np.errstate(divide="ignore", invalid="ignore"):
        lc = sc.gammaln(size + 1) - sc.gammaln(x + 1) - sc.gammaln(size - x + 1)
        return lc + sc.xlogy(x, prob) + sc.xlog1py(size - x, -prob)


class binomial(Family):
    family = "binomial"
    canonical = "logit"
    valid_links = ("logit", "probit", "cloglog", "cauchit", "log")
    default_link = "logit"
    scale = 1.0

    def variance(self, mu):
        mu = _arr(mu)
        return mu * (1 - mu)

    def dvar(self, mu):
        return 1 - 2 * _arr(mu)

    def d2var(self, mu):
        return np.full_like(_arr(mu), -2.0)

    def d3var(self, mu):
        return np.zeros_like(_arr(mu))

    def validmu(self, mu):
        mu = _arr(mu)
        return bool(np.all(np.isfinite(mu)) and np.all((mu > 0) & (mu < 1)))

    def dev_resids(self, y, mu, wt):
        return _binomial_dev_resids(y, mu, wt)

    def aic(self, y, n, mu, wt, dev):
        n = _arr(n)
        wt = _arr(wt)
        m = n if np.any(n > 1) else wt
        with np.errstate(divide="ignore", invalid="ignore"):
            fac = np.where(m > 0, wt / m, 0.0)
        ll = _dbinom_log(np.round(m * _arr(y)), np.round(m), _arr(mu))
        return -2 * float(np.sum(np.where(fac != 0, fac * ll, 0.0)))

    def ls(self, y, w, n, scale):
        return np.array([-self.aic(y, n, y, w, 0) / 2, 0.0, 0.0])

    def initialize(self, y, weights):
        return _binomial_initialize(y, weights, "binomial")


class quasibinomial(binomial):
    family = "quasibinomial"
    scale = -1.0

    def aic(self, y, n, mu, wt, dev):
        return float("nan")

    def ls(self, y, w, n, scale):
        return _quasi_ls(w, scale)

    def initialize(self, y, weights):
        return _binomial_initialize(y, weights, "quasibinomial")


# ---------------------------------------------------------------------- poisson


@njit(cache=True, nogil=True, error_model="numpy")
def _poisson_dev_kernel(y, mu, wt, out):
    # one pass with the arithmetic of the vectorized expression below (R's dev.resids)
    for i in range(out.shape[0]):
        yi = y[i]
        mi = mu[i]
        if yi > 0:
            out[i] = 2 * (wt[i] * (yi * math.log(yi / mi) - (yi - mi)))
        else:
            out[i] = 2 * (mi * wt[i])
    return out


def _poisson_dev_resids(y, mu, wt):
    v = _vectors(y, mu, wt)
    if v is not None:
        return _poisson_dev_kernel(*v, np.empty(v[0].shape[0]))
    y, mu, wt = _arr(y), _arr(mu), _arr(wt)
    r = mu * wt
    p = y > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(p, wt * (y * np.log(np.where(p, y, 1.0) / mu) - (y - mu)), r)
    return 2 * r


def _dpois_log(x, lam):
    x, lam = _arr(x), _arr(lam)
    with np.errstate(divide="ignore", invalid="ignore"):
        return sc.xlogy(x, lam) - lam - sc.gammaln(x + 1)


class poisson(Family):
    family = "poisson"
    canonical = "log"
    valid_links = ("log", "identity", "sqrt")
    default_link = "log"
    scale = 1.0

    def variance(self, mu):
        return _arr(mu)

    def dvar(self, mu):
        return np.ones_like(_arr(mu))

    def d2var(self, mu):
        return np.zeros_like(_arr(mu))

    d3var = d2var

    def validmu(self, mu):
        mu = _arr(mu)
        return bool(np.all(np.isfinite(mu)) and np.all(mu > 0))

    def dev_resids(self, y, mu, wt):
        return _poisson_dev_resids(y, mu, wt)

    def aic(self, y, n, mu, wt, dev):
        return -2 * float(np.sum(_dpois_log(y, mu) * _arr(wt)))

    def ls(self, y, w, n, scale):
        return np.array([float(np.sum(_dpois_log(y, y) * _arr(w))), 0.0, 0.0])

    def initialize(self, y, weights):
        y = _arr(y)
        if np.any(y < 0):
            raise ValueError("negative values not allowed for the 'Poisson' family")
        return InitResult(y, _arr(weights), y + 0.1, np.ones_like(y))


class quasipoisson(poisson):
    family = "quasipoisson"
    scale = -1.0

    def aic(self, y, n, mu, wt, dev):
        return float("nan")

    def ls(self, y, w, n, scale):
        return _quasi_ls(w, scale)

    def initialize(self, y, weights):
        y = _arr(y)
        if np.any(y < 0):
            raise ValueError("negative values not allowed for the 'quasiPoisson' family")
        return InitResult(y, _arr(weights), y + 0.1, np.ones_like(y))


# ------------------------------------------------------------------------ Gamma


class Gamma(Family):
    family = "Gamma"
    canonical = "inverse"
    valid_links = ("inverse", "log", "identity")
    default_link = "inverse"

    def variance(self, mu):
        return _arr(mu) ** 2

    def dvar(self, mu):
        return 2 * _arr(mu)

    def d2var(self, mu):
        return np.full_like(_arr(mu), 2.0)

    def d3var(self, mu):
        return np.zeros_like(_arr(mu))

    def validmu(self, mu):
        mu = _arr(mu)
        return bool(np.all(np.isfinite(mu)) and np.all(mu > 0))

    def dev_resids(self, y, mu, wt):
        y, mu, wt = _arr(y), _arr(mu), _arr(wt)
        with np.errstate(divide="ignore", invalid="ignore"):
            return -2 * wt * (np.log(np.where(y == 0, 1.0, y / mu)) - (y - mu) / mu)

    def aic(self, y, n, mu, wt, dev):
        y, mu, wt = _arr(y), _arr(mu), _arr(wt)
        nn = float(np.sum(wt))
        disp = dev / nn
        shape = 1 / disp
        scale = mu * disp
        ll = (shape - 1) * np.log(y) - y / scale - sc.gammaln(shape) - shape * np.log(scale)
        return -2 * float(np.sum(ll * wt)) + 2

    def ls(self, y, w, n, scale):
        y, w = _arr(y), _arr(w)
        pos = w > 0
        y = y[pos]
        w = w[pos]
        sc_ = scale / w
        k = -sc.gammaln(1 / sc_) - np.log(sc_) / sc_ - 1 / sc_
        r0 = float(np.sum(k - np.log(y)))
        k = (sc.digamma(1 / sc_) + np.log(sc_)) / (sc_ * sc_)
        r1 = float(np.sum(k / w))
        k = (-sc.polygamma(1, 1 / sc_) / sc_ + (1 - 2 * np.log(sc_) - 2 * sc.digamma(1 / sc_))) / sc_ ** 3
        r2 = float(np.sum(k / w ** 2))
        return np.array([r0, r1, r2])

    def initialize(self, y, weights):
        y = _arr(y)
        if np.any(y <= 0):
            raise ValueError("non-positive values not allowed for the 'Gamma' family")
        return InitResult(y, _arr(weights), y.copy(), np.ones_like(y))


# ------------------------------------------------------------- inverse.gaussian


class inverse_gaussian(Family):
    family = "inverse.gaussian"
    canonical = "1/mu^2"
    valid_links = ("1/mu^2", "inverse", "identity", "log")
    default_link = "1/mu^2"

    def variance(self, mu):
        return _arr(mu) ** 3

    def dvar(self, mu):
        return 3 * _arr(mu) ** 2

    def d2var(self, mu):
        return 6 * _arr(mu)

    def d3var(self, mu):
        return np.full_like(_arr(mu), 6.0)

    def validmu(self, mu):
        return True

    def dev_resids(self, y, mu, wt):
        y, mu, wt = _arr(y), _arr(mu), _arr(wt)
        return wt * ((y - mu) ** 2) / (y * mu ** 2)

    def aic(self, y, n, mu, wt, dev):
        wt = _arr(wt)
        sw = float(np.sum(wt))
        return sw * (1 + math.log(dev / sw * 2 * math.pi)) + 3 * float(np.sum(np.log(y) * wt)) + 2

    def ls(self, y, w, n, scale):
        y, w = _arr(y), _arr(w)
        ii = w > 0
        nobs = int(np.sum(ii))
        return np.array([-float(np.sum(np.log(2 * math.pi * scale * y[ii] ** 3))) / 2
                         + float(np.sum(np.log(w[ii]))) / 2,
                         -nobs / (2 * scale), nobs / (2 * scale * scale)])

    def initialize(self, y, weights):
        y = _arr(y)
        if np.any(y <= 0):
            raise ValueError("positive values only are allowed for the 'inverse.gaussian' family")
        return InitResult(y, _arr(weights), y.copy(), np.ones_like(y))


# ------------------------------------------------------------------------ quasi


def _quasi_ls(w, scale):
    w = _arr(w)
    pos = w > 0
    nobs = int(np.sum(pos))
    return np.array([-nobs * math.log(scale) / 2 + float(np.sum(np.log(w[pos]))) / 2,
                     -nobs / (2 * scale), nobs / (2 * scale * scale)])


class quasi(Family):
    family = "quasi"
    valid_links = ("logit", "probit", "cloglog", "identity", "inverse", "log", "1/mu^2", "sqrt")
    default_link = "identity"
    _VARS = ("constant", "mu(1-mu)", "mu", "mu^2", "mu^3")

    def __init__(self, link="identity", variance="constant"):
        if variance not in self._VARS:
            raise ValueError(f"variance function not recognized for quasi: {variance!r}")
        self.varfun = variance
        super().__init__(link)  # mgcv: canonical is "none" for quasi

    def variance(self, mu):
        mu = _arr(mu)
        return {"constant": lambda: np.ones_like(mu), "mu(1-mu)": lambda: mu * (1 - mu),
                "mu": lambda: mu, "mu^2": lambda: mu ** 2, "mu^3": lambda: mu ** 3}[self.varfun]()

    def dvar(self, mu):
        mu = _arr(mu)
        return {"constant": lambda: np.zeros_like(mu), "mu(1-mu)": lambda: 1 - 2 * mu,
                "mu": lambda: np.ones_like(mu), "mu^2": lambda: 2 * mu,
                "mu^3": lambda: 3 * mu ** 2}[self.varfun]()

    def d2var(self, mu):
        mu = _arr(mu)
        return {"constant": lambda: np.zeros_like(mu), "mu(1-mu)": lambda: np.full_like(mu, -2.0),
                "mu": lambda: np.zeros_like(mu), "mu^2": lambda: np.full_like(mu, 2.0),
                "mu^3": lambda: 6 * mu}[self.varfun]()

    def d3var(self, mu):
        mu = _arr(mu)
        return np.full_like(mu, 6.0) if self.varfun == "mu^3" else np.zeros_like(mu)

    def validmu(self, mu):
        mu = _arr(mu)
        if self.varfun == "mu(1-mu)":
            return bool(np.all((mu > 0) & (mu < 1)))
        if self.varfun in ("mu", "mu^2", "mu^3"):
            return bool(np.all(mu > 0))
        return True

    def dev_resids(self, y, mu, wt):
        y, mu, wt = _arr(y), _arr(mu), _arr(wt)
        v = self.varfun
        with np.errstate(divide="ignore", invalid="ignore"):
            if v == "constant":
                return wt * (y - mu) ** 2
            if v == "mu(1-mu)":
                return _binomial_dev_resids(y, mu, wt)
            if v == "mu":
                return 2 * wt * (y * np.log(np.where(y == 0, 1.0, y / mu)) - (y - mu))
            if v == "mu^2":
                return np.maximum(-2 * wt * (np.log(np.where(y == 0, 1.0, y) / mu) - (y - mu) / mu), 0)
            return wt * ((y - mu) ** 2) / (y * mu ** 2)

    def ls(self, y, w, n, scale):
        return _quasi_ls(w, scale)

    def initialize(self, y, weights):
        y = _arr(y)
        if self.varfun == "mu(1-mu)":
            mustart = np.maximum(0.001, np.minimum(0.999, y))
        elif self.varfun == "constant":
            mustart = y.copy()
        else:
            mustart = y + 0.1 * (y == 0)
        return InitResult(y, _arr(weights), mustart, np.ones_like(y))


_FAMILIES = {
    "gaussian": gaussian, "binomial": binomial, "poisson": poisson, "Gamma": Gamma,
    "gamma": Gamma, "inverse.gaussian": inverse_gaussian, "inverse_gaussian": inverse_gaussian,
    "quasi": quasi, "quasibinomial": quasibinomial, "quasipoisson": quasipoisson,
}


def get_family(family) -> Family:
    """Accept a Family instance, class, or name (``"poisson"``, ``"binomial(link='probit')"``)."""
    if isinstance(family, Family):
        return family
    if isinstance(family, type) and issubclass(family, Family):
        return family()
    if isinstance(family, str):
        name = family.strip()
        if "(" in name:
            from ..formula.evaluate import evaluate
            from ..formula.parser import Call, call_args, parse

            node = parse(name)
            if isinstance(node, Call) and node.fname in _FAMILIES:
                pos, named = call_args(node)
                args = [evaluate(p) for p in pos]
                kw = {k: evaluate(v) for k, v in named.items()}
                return _FAMILIES[node.fname](*args, **kw)
        if name in _FAMILIES:
            return _FAMILIES[name]()
    raise ValueError(f"family not recognized: {family!r}")
