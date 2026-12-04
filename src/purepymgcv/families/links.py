"""Link functions with the derivatives mgcv needs.

Ports R's ``make.link`` (``linkfun``, ``linkinv``, ``mu.eta``,
``valideta``) and mgcv's ``fix.family.link`` additions ``d2link``,
``d3link`` and ``d4link`` (derivatives of g(mu) w.r.t. mu), including R's
numerical safeguards (thresholds, ``.Machine$double.eps`` floors).
"""

from __future__ import annotations

import math

import numpy as np
from scipy import special as sc

__all__ = ["Link", "make_link"]

_EPS = np.finfo(float).eps
_THRESH = 30.0
_MTHRESH = -30.0
_INVEPS = 1.0 / _EPS


class Link:
    """A link function g with inverse and derivatives."""

    def __init__(self, name, linkfun, linkinv, mu_eta, valideta, d2link, d3link, d4link,
                 power=None):
        self.name = name
        self.linkfun = linkfun
        self.linkinv = linkinv
        self.mu_eta = mu_eta
        self.valideta = valideta
        self.d2link = d2link
        self.d3link = d3link
        self.d4link = d4link
        self.power = power

    def __repr__(self):
        return f"Link({self.name!r})"


def _arr(x):
    return np.asarray(x, dtype=np.float64)


def _true(eta):
    return True


def _identity():
    z = lambda mu: np.zeros_like(_arr(mu))  # noqa: E731
    return Link("identity", lambda mu: _arr(mu), lambda eta: _arr(eta),
                lambda eta: np.ones_like(_arr(eta)), _true, z, z, z)


def _log_linkfun(mu):
    with np.errstate(divide="ignore"):  # log(0) = -Inf, silently as in R
        return np.log(_arr(mu))


def _log():
    return Link("log", _log_linkfun,
                lambda eta: np.maximum(np.exp(_arr(eta)), _EPS),
                lambda eta: np.maximum(np.exp(_arr(eta)), _EPS), _true,
                lambda mu: -1 / _arr(mu) ** 2, lambda mu: 2 / _arr(mu) ** 3,
                lambda mu: -6 / _arr(mu) ** 4)


def _logit_linkinv(eta):
    eta = _arr(eta)
    tmp = np.where(eta < _MTHRESH, _EPS, np.where(eta > _THRESH, _INVEPS, np.exp(np.clip(eta, -700, 700))))
    return tmp / (1 + tmp)


def _logit_mu_eta(eta):
    eta = _arr(eta)
    e = np.exp(np.clip(eta, -700, 700))
    opexp = 1 + e
    return np.where((eta > _THRESH) | (eta < _MTHRESH), _EPS, e / (opexp * opexp))


def _logit():
    def linkfun(mu):
        mu = _arr(mu)
        if np.any((mu < 0) | (mu > 1)):
            raise ValueError("Value out of range (0, 1)")
        with np.errstate(divide="ignore"):
            return np.log(mu / (1 - mu))

    return Link("logit", linkfun, _logit_linkinv, _logit_mu_eta, _true,
                lambda mu: 1 / (1 - _arr(mu)) ** 2 - 1 / _arr(mu) ** 2,
                lambda mu: 2 / (1 - _arr(mu)) ** 3 + 2 / _arr(mu) ** 3,
                lambda mu: 6 / (1 - _arr(mu)) ** 4 - 6 / _arr(mu) ** 4)


def _dnorm(x):
    return np.exp(-0.5 * x * x) / math.sqrt(2 * math.pi)


def _probit():
    thresh = -sc.ndtri(_EPS)

    def linkinv(eta):
        return sc.ndtr(np.clip(_arr(eta), -thresh, thresh))

    def mu_eta(eta):
        return np.maximum(_dnorm(_arr(eta)), _EPS)

    def d2(mu):
        eta = sc.ndtri(_arr(mu))
        return eta / np.maximum(_dnorm(eta), _EPS) ** 2

    def d3(mu):
        eta = sc.ndtri(_arr(mu))
        return (1 + 2 * eta ** 2) / np.maximum(_dnorm(eta), _EPS) ** 3

    def d4(mu):
        eta = sc.ndtri(_arr(mu))
        return (7 * eta + 6 * eta ** 3) / np.maximum(_dnorm(eta), _EPS) ** 4

    return Link("probit", lambda mu: sc.ndtri(_arr(mu)), linkinv, mu_eta, _true, d2, d3, d4)


def _cauchit():
    thresh = -math.tan(math.pi * (_EPS - 0.5))

    def linkinv(eta):
        x = np.clip(_arr(eta), -thresh, thresh)
        with np.errstate(divide="ignore"):
            y = np.arctan(1 / x) / math.pi
        # R pcauchy: tails via atan(1/x) for accuracy
        return np.where(x > 1, (0.5 - y) + 0.5, np.where(x < -1, -y, 0.5 + np.arctan(x) / math.pi))

    def mu_eta(eta):
        eta = _arr(eta)
        return np.maximum(1 / (math.pi * (1 + eta * eta)), _EPS)

    def q(mu):
        return np.tan(math.pi * (_arr(mu) - 0.5))

    def d2(mu):
        eta = q(mu)
        return 2 * math.pi * math.pi * eta * (1 + eta * eta)

    def d3(mu):
        eta = q(mu)
        eta2 = eta * eta
        return 2 * math.pi ** 3 * (1 + 3 * eta2) * (1 + eta2)

    def d4(mu):
        eta = q(mu)
        eta2 = eta * eta
        return 2 * math.pi ** 4 * (8 * eta + 12 * eta2 * eta) * (1 + eta2)

    return Link("cauchit", q, linkinv, mu_eta, _true, d2, d3, d4)


def _cloglog():
    def linkinv(eta):
        return np.maximum(np.minimum(-np.expm1(-np.exp(_arr(eta))), 1 - _EPS), _EPS)

    def mu_eta(eta):
        eta = np.minimum(_arr(eta), 700)
        return np.maximum(np.exp(eta) * np.exp(-np.exp(eta)), _EPS)

    def d2(mu):
        l1m = np.log1p(-_arr(mu))
        return -1 / ((1 - _arr(mu)) ** 2 * l1m) * (1 + 1 / l1m)

    def d3(mu):
        mu = _arr(mu)
        l1m = np.log1p(-mu)
        mu3 = (1 - mu) ** 3
        return (-2 - 3 * l1m - 2 * l1m ** 2) / mu3 / l1m ** 3

    def d4(mu):
        mu = _arr(mu)
        l1m = np.log1p(-mu)
        mu4 = (1 - mu) ** 4
        return (-12 - 11 * l1m - 6 * l1m ** 2 - 6 / l1m) / mu4 / l1m ** 3

    return Link("cloglog", lambda mu: np.log(-np.log(1 - _arr(mu))), linkinv, mu_eta, _true,
                d2, d3, d4)


def _sqrt():
    return Link("sqrt", lambda mu: np.sqrt(_arr(mu)), lambda eta: _arr(eta) ** 2,
                lambda eta: 2 * _arr(eta),
                lambda eta: bool(np.all(np.isfinite(eta)) and np.all(_arr(eta) > 0)),
                lambda mu: -0.25 * _arr(mu) ** -1.5, lambda mu: 0.375 * _arr(mu) ** -2.5,
                lambda mu: -0.9375 * _arr(mu) ** -3.5)


def _inverse():
    return Link("inverse", lambda mu: 1 / _arr(mu), lambda eta: 1 / _arr(eta),
                lambda eta: -1 / (_arr(eta) ** 2),
                lambda eta: bool(np.all(np.isfinite(eta)) and np.all(_arr(eta) != 0)),
                lambda mu: 2 / _arr(mu) ** 3,
                lambda mu: -6 / (_arr(mu) ** 2 * _arr(mu) ** 2),
                lambda mu: 24 / ((_arr(mu) ** 2) ** 2 * _arr(mu)))


def _inv_mu2():
    return Link("1/mu^2", lambda mu: 1 / _arr(mu) ** 2, lambda eta: 1 / np.sqrt(_arr(eta)),
                lambda eta: -1 / (2 * _arr(eta) ** 1.5),
                lambda eta: bool(np.all(np.isfinite(eta)) and np.all(_arr(eta) > 0)),
                lambda mu: 6 * _arr(mu) ** -4, lambda mu: -24 * _arr(mu) ** -5,
                lambda mu: 120 * _arr(mu) ** -6)


def power_link(lam: float) -> Link:
    """R ``power(lambda)`` link (log link when lambda <= 0)."""
    if lam <= 0:
        return _log()
    if lam == 1:
        return _identity()
    name = f"mu^{lam:g}"
    return Link(name, lambda mu: _arr(mu) ** lam,
                lambda eta: np.maximum(_arr(eta) ** (1 / lam), _EPS),
                lambda eta: np.maximum((1 / lam) * _arr(eta) ** (1 / lam - 1), _EPS),
                lambda eta: bool(np.all(np.isfinite(eta)) and np.all(_arr(eta) > 0)),
                lambda mu: (lam * (lam - 1)) * _arr(mu) ** (lam - 2),
                lambda mu: (lam * (lam - 1) * (lam - 2)) * _arr(mu) ** (lam - 3),
                lambda mu: (lam * (lam - 1) * (lam - 2) * (lam - 3)) * _arr(mu) ** (lam - 4),
                power=lam)


_LINKS = {
    "identity": _identity, "log": _log, "logit": _logit, "probit": _probit,
    "cauchit": _cauchit, "cloglog": _cloglog, "sqrt": _sqrt, "inverse": _inverse,
    "1/mu^2": _inv_mu2,
}


def make_link(link) -> Link:
    if isinstance(link, Link):
        return link
    if isinstance(link, str):
        if link in _LINKS:
            return _LINKS[link]()
        if link.startswith("mu^"):
            return power_link(float(link[3:]))
    raise ValueError(f"link \"{link}\" not recognised")
