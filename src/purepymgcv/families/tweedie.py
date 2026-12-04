"""The Tweedie log density and its derivatives: port of mgcv's ``ldTweedie``
(``gam.fit3.r``) and of the series summation ``tweedious`` (``misc.c``), mgcv 1.9-5.

The density for 1 < p < 2 is evaluated by the series of Dunn & Smyth (2005, Statistics
and Computing 15:267-280), summed upwards from its largest term and then downwards, each
direction until a term is below eps^2 times the largest, as mgcv does. The terms depend on
j alone (not on y), so they are computed once for the needed range of j (``tweedious``
buffers them the same way); the per-observation sums run in a Numba kernel, in mgcv's
order.
"""

from __future__ import annotations

import math
import sys
import warnings

import numpy as np
from numba import njit
from scipy import special as sc
from scipy import stats

__all__ = ["ld_tweedie"]

_EPS = sys.float_info.epsilon
_JAL_LIM = 50_000_000  # mgcv's limit on the buffered series length


def _p_dp(th, a, b):
    """p = (a + b exp(th))/(1 + exp(th)) and dp/dth, d2p/dth2 (elementwise)."""
    th = np.asarray(th, dtype=float)
    p = np.empty_like(th)
    d1 = np.empty_like(th)
    d2 = np.empty_like(th)
    ind = th > 0
    ethi = np.exp(-th[ind])
    ethni = np.exp(th[~ind])
    p[ind] = (b + a * ethi) / (1 + ethi)
    p[~ind] = (b * ethni + a) / (ethni + 1)
    d1[ind] = ethi * (b - a) / (1 + ethi) ** 2
    d1[~ind] = ethni * (b - a) / (ethni + 1) ** 2
    d2[ind] = ((a - b) * ethi + (b - a) * ethi ** 2) / (ethi + 1) ** 3
    d2[~ind] = ((a - b) * ethni ** 2 + (b - a) * ethni) / (ethni + 1) ** 3
    return p, d1, d2


def _jterms(j, w_base, wp_base, wp2_base, alpha, onep, onep2):
    """The y-free parts of log W_j and its derivatives, for true indices j."""
    j = np.asarray(j, dtype=float)
    ja = -j * alpha
    wb = j * w_base - sc.gammaln(j + 1) - sc.gammaln(ja)
    wb1 = -j / onep
    xx = j / onep2
    x = xx * sc.digamma(ja)
    wp1 = j * wp_base + x
    wp2 = j * wp2_base + 2 * x / onep - sc.polygamma(1, ja) * xx * xx
    wpp = j / onep2
    return wb, wb1, wp1, wp2, wpp


@njit(cache=True, nogil=True)
def _series(y, alogy, logy1p2, logy1p3, wb, wb1, wp1, wp2, wpp, j0, p, phi, onep, dpth1,
            dpth2, log_eps, out, i_start):  # pragma: no cover - compiled
    """Sum the series for y[i_start:], terms for true j = j0 .. j0+len(wb)-1 available.

    Returns (i, code): code 0 all done; 1 observation i needs terms above the buffer, 2
    below it; 3 the series index overflows (mgcv's eps = -2)."""
    jtop = j0 + wb.shape[0] - 1
    for i in range(i_start, y.shape[0]):
        x = y[i] ** (2 - p) / (phi * (2 - p))
        if x > 2147483647.0:  # (int) overflow in mgcv
            return i, 3
        j_max = math.floor(x)
        if x - j_max > 0.5 or j_max < 1:
            j_max += 1
        if abs(j_max - x) > 1:
            return i, 3
        jm = int(j_max)
        if jm > jtop:
            return i, 1
        if jm < j0:
            return i, 2
        wmax = wb[jm - j0] - jm * alogy[i]
        wmin = wmax + log_eps
        wi = w1i = w2i = wdlogwdp = wdW2d2W = dWpp = 0.0
        j = jm
        while True:  # upsweep
            if j > jtop:
                return i, 1
            jb = j - j0
            wj = wb[jb] - j * alogy[i]
            w1j = wb1[jb]
            wp1j = wp1[jb] - j * logy1p2[i]
            wp2j = wp2[jb] - 2 * j * logy1p3[i]
            wp2j = wp1j * dpth2 + wp2j * dpth1 * dpth1
            wp1j *= dpth1
            wppj = wpp[jb] * dpth1
            wjs = math.exp(wj - wmax)
            wi += wjs
            w1i += wjs * w1j
            w2i += wjs * w1j * w1j
            wdlogwdp += wjs * wp1j
            wdW2d2W += wjs * (wp1j * wp1j + wp2j)
            dWpp += wjs * (wp1j * j / onep + wppj)
            if wj < wmin:
                break
            j += 1
        j = jm - 1
        while j >= 1:  # downsweep
            if j < j0:
                return i, 2
            jb = j - j0
            wj = wb[jb] - j * alogy[i]
            w1j = wb1[jb]
            wp1j = wp1[jb] - j * logy1p2[i]
            wp2j = wp2[jb] - 2 * j * logy1p3[i]
            wp2j = wp1j * dpth2 + wp2j * dpth1 * dpth1
            wp1j *= dpth1
            wppj = wpp[jb] * dpth1
            wjs = math.exp(wj - wmax)
            wi += wjs
            w1i += wjs * w1j
            w2i += wjs * w1j * w1j
            wdlogwdp += wjs * wp1j
            wdW2d2W += wjs * (wp1j * wp1j + wp2j)
            dWpp += wjs * (wp1j * j / onep + wppj)
            if wj < wmin:
                break
            j -= 1
        out[i, 0] = wmax + math.log(wi)
        out[i, 1] = -w1i / wi
        out[i, 2] = w2i / wi - (w1i / wi) * (w1i / wi)
        out[i, 3] = wdlogwdp / wi
        out[i, 4] = wdW2d2W / wi - (wdlogwdp / wi) * (wdlogwdp / wi)
        out[i, 5] = (w1i / wi) * (wdlogwdp / wi) + dWpp / wi
    return y.shape[0], 0


def _tweedious(y, th, rho, a, b, eps=_EPS ** 2):
    """Port of mgcv ``tweedious``: log W and its derivatives w.r.t. rho = log(phi) and th
    (columns: log W, dlogW/drho, d2/drho2, dlogW/dth, d2/dth2, d2/dth drho), for y > 0.
    Returns ``(out, code)``; code -1 if the series ran out of buffer, -2 on index overflow
    (rows from there on are NaN), as mgcv's ``eps``."""
    y = np.asarray(y, dtype=float)
    n = y.shape[0]
    phi = math.exp(rho)
    if th > 0:
        exp_th = math.exp(-th)
        x = 1 + exp_th
        p = (b + a * exp_th) / x
        x1 = x * x
        dpth1 = exp_th * (b - a) / x1
        dpth2 = ((a - b) * exp_th + (b - a) * exp_th * exp_th) / (x1 * x)
    else:
        exp_th = math.exp(th)
        x = exp_th + 1
        p = (b * exp_th + a) / x
        x1 = x * x
        dpth1 = exp_th * (b - a) / x1
        dpth2 = ((a - b) * exp_th * exp_th + (b - a) * exp_th) / (x * x1)
    log_eps = math.log(eps)
    onep = 1 - p
    onep2 = onep * onep
    alpha = (2 - p) / onep
    w_base = alpha * math.log(p - 1) + rho / onep - math.log(2 - p)
    wp_base = (math.log(-onep) + rho) / onep2 - alpha / onep + 1 / (2 - p)
    wp2_base = 2 * (math.log(-onep) + rho) / (onep2 * onep) - (3 * alpha - 2) / onep2 \
        + 1 / ((2 - p) * (2 - p))
    logy = np.log(y)
    alogy = alpha * logy
    logy1p2 = logy / onep2
    logy1p3 = logy1p2 / onep
    out = np.full((n, 6), np.nan)
    if n == 0:
        return out, 0
    xlo = float(np.min(y)) ** (2 - p) / (phi * (2 - p))
    xhi = float(np.max(y)) ** (2 - p) / (phi * (2 - p))
    if xhi > 2147483647.0:
        return out, -2
    j_lo = max(int(math.floor(xlo)), 1)
    j_hi = max(int(math.ceil(xhi)), j_lo)
    j0 = max(j_lo - 1000, 1)
    jend = j_hi + 1000  # buffered true j: j0 .. jend
    args = (w_base, wp_base, wp2_base, alpha, onep, onep2)
    terms = _jterms(np.arange(j0, jend + 1), *args)
    i = 0
    code = 0
    while True:
        i, status = _series(y, alogy, logy1p2, logy1p3, *terms, j0, p, phi, onep, dpth1, dpth2,
                            log_eps, out, i)
        if status == 0:
            break
        if status == 3:
            code = -2
            break
        if jend - j0 + 1 >= _JAL_LIM:
            code = -1
            break
        if status == 1:  # extend forwards by 1000
            new = _jterms(np.arange(jend + 1, jend + 1001), *args)
            terms = tuple(np.concatenate([t, u]) for t, u in zip(terms, new, strict=True))
            jend += 1000
        else:  # extend backwards by 1000, or to j = 1
            m = min(1000, j0 - 1)
            new = _jterms(np.arange(j0 - m, j0), *args)
            terms = tuple(np.concatenate([u, t]) for t, u in zip(terms, new, strict=True))
            j0 -= m
    return out, code


def ld_tweedie(y, mu=None, p=1.5, phi=1.0, rho=None, theta=None, a=1.001, b=1.999):
    """mgcv ``ldTweedie`` (without ``all.derivs``): an n by 6 array with the log Tweedie
    density for 1 <= p <= 2 and its derivatives. Given ``rho`` = log(phi) and ``theta``
    (p = (a + b exp(theta))/(1 + exp(theta))), the columns are l, dl/drho, d2l/drho2,
    dl/dtheta, d2l/dtheta2, d2l/dtheta drho; otherwise derivatives w.r.t. phi and p."""
    y = np.atleast_1d(np.asarray(y, dtype=float))
    n = y.shape[0]
    mu = y if mu is None else np.asarray(mu, dtype=float)
    if rho is not None and theta is not None and np.all(np.isfinite(rho)) and \
            np.all(np.isfinite(theta)):  # working parameters: derivatives w.r.t. them
        if a >= b or a <= 1 or b >= 2:
            raise ValueError("1<a<b<2 (strict) required")
        work_param = True
        buffer = np.unique(theta).size == 1 and np.unique(rho).size == 1
        theta = np.broadcast_to(np.asarray(theta, dtype=float), (n,)).copy()
        rho = np.broadcast_to(np.asarray(rho, dtype=float), (n,)).copy()
        phi = np.exp(rho)
        p, dpth1, dpth2 = _p_dp(theta, a, b)
    else:
        work_param = False
        p = np.atleast_1d(np.asarray(p, dtype=float))
        phi = np.atleast_1d(np.asarray(phi, dtype=float))
        buffer = np.unique(p).size == 1 and np.unique(phi).size == 1
        rho = np.log(phi)
        if np.min(p) >= 1 and np.max(p) <= 2:
            ind = (p > 1) & (p < 2)
            if np.any(ind):
                p_ind = p[ind]
                if np.min(p_ind) <= a:
                    a = (1 + np.min(p_ind)) / 2
                if np.max(p_ind) >= b:
                    b = (2 + np.max(p_ind)) / 2
                pb = np.broadcast_to(p, (n,)) if p.size != n else p
                indn = np.broadcast_to(ind, (n,)) if ind.size != n else ind
                pabp = np.zeros(n)
                theta = np.zeros(n)
                dthp1 = np.zeros(n)
                dthp2 = np.zeros(n)
                pi_ = pb[indn]
                pabp[indn] = (pi_ - a) / (b - pi_)
                theta[indn] = np.log((pi_ - a) / (b - pi_))
                dthp1[indn] = (1 + pabp[indn]) / (pi_ - a)
                dthp2[indn] = (pabp[indn] + 1) / ((pi_ - a) * (b - pi_)) - (pabp[indn] + 1) / (pi_ - a) ** 2
    if np.min(p) < 1 or np.max(p) > 2:
        raise ValueError("p must be in [1,2]")
    ld = np.empty((n, 6))
    ld[:, :3] = y[:, None]
    ld[:, 3:] = np.nan
    p = np.broadcast_to(p, (n,)).astype(float) if p.size != n else p.astype(float)
    phi = np.broadcast_to(phi, (n,)).astype(float) if phi.size != n else phi.astype(float)
    mu = np.broadcast_to(mu, (n,)).astype(float) if mu.size != n else mu.astype(float)
    ind = p == 2
    if np.any(ind):  # gamma
        yi, ph, mi = y[ind], phi[ind], mu[ind]
        if np.any(yi <= 0):
            raise ValueError("y must be strictly positive for a Gamma density")
        ld[ind, 0] = stats.gamma.logpdf(yi, a=1 / ph, scale=ph * mi)
        ld[ind, 1] = (sc.digamma(1 / ph) + np.log(ph) - 1 + yi / mi - np.log(yi / mi)) / (ph * ph)
        ld[ind, 2] = -2 * ld[ind, 1] / ph + (1 - sc.polygamma(1, 1 / ph) / ph) / ph ** 3
    ind = p == 1
    if np.any(ind):  # Poisson like
        yi, ph, mi = y[ind], phi[ind], mu[ind]
        if not np.allclose(yi / ph, np.round(yi / ph), rtol=1.5e-8, atol=0):
            raise ValueError("y must be an integer multiple of phi for Tweedie(p=1)")
        indi = (yi != 0) | (mi != 0)
        bkt = np.zeros_like(yi)
        bkt[indi] = yi[indi] * np.log((mi / ph)[indi]) - mi[indi]
        dig = sc.digamma(yi / ph + 1)
        trig = sc.polygamma(1, yi / ph + 1)
        ld[ind, 0] = bkt / ph - sc.gammaln(yi / ph + 1)
        ld[ind, 1] = (-bkt - yi + dig * yi) / ph ** 2
        ld[ind, 2] = (2 * bkt + 3 * yi - 2 * dig * yi - trig * yi ** 2 / ph) / ph ** 3
    ind = (y == 0) & (p > 1) & (p < 2)  # zeros
    ld[ind, :] = 0
    ind = ind & (mu > 0)
    if np.any(ind):
        mi, pi_, ph = mu[ind], p[ind], phi[ind]
        l0 = -mi ** (2 - pi_) / (ph * (2 - pi_))
        ld[ind, 0] = l0
        ld[ind, 1] = -l0 / ph
        ld[ind, 2] = -2 * ld[ind, 1] / ph
        ld[ind, 3] = -l0 * (np.log(mi) - 1 / (2 - pi_))
        ld[ind, 4] = 2 * ld[ind, 3] / (2 - pi_) + l0 * np.log(mi) ** 2
        ld[ind, 5] = -ld[ind, 3] / ph
    if np.sum(~ind) == 0:  # as mgcv: all zeros returned untransformed
        return ld
    ind = np.flatnonzero((y > 0) & (p > 1) & (p < 2))
    oo = None
    if ind.size:
        yi, mi, pi_ = y[ind], mu[ind], p[ind]
        if not buffer:
            raise NotImplementedError("ldTweedie with varying p or phi is not supported yet")
        oo, code = _tweedious(yi, float(theta[0]), float(rho[0]), a, b)
        if code == -2:  # failure of the series
            oo[:, 1:] = np.nan
        elif code == -1:
            warnings.warn("Tweedie density may be unreliable - series not fully converged")
        phii = phi[ind]
        if not work_param:  # to p and phi derivatives
            dthp1i = dthp1[ind]
            oo[:, 2] = oo[:, 2] / phii ** 2 - oo[:, 1] / phii ** 2
            oo[:, 1] = oo[:, 1] / phii
            oo[:, 4] = oo[:, 4] * dthp1i ** 2 + dthp2[ind] * oo[:, 3]
            oo[:, 3] = oo[:, 3] * dthp1i
            oo[:, 5] = oo[:, 5] * dthp1i / phii
        log_mu = np.log(mi)
        onep = 1 - pi_
        twop = 2 - pi_
        mu1p = mi ** onep
        k_theta = mi * mu1p / twop
        th1 = mu1p / onep
        a1 = yi / onep - mi / twop
        l_base = mu1p * a1 / phii
        ld[ind, 0] = l_base - np.log(yi)
        ld[ind, 1] = -l_base / phii
        ld[ind, 2] = 2 * l_base / phii ** 2
        x = th1 * yi * (1 / onep - log_mu) / phii + k_theta * (log_mu - 1 / twop) / phii
        ld[ind, 3] = x
        ld[ind, 4] = th1 * yi * (log_mu ** 2 - 2 * log_mu / onep + 2 / onep ** 2) / phii \
            - k_theta * (log_mu ** 2 - 2 * log_mu / twop + 2 / twop ** 2) / phii
        ld[ind, 5] = -x / phii
    if work_param:  # to derivatives w.r.t. the working parameters
        ld[:, 2] = ld[:, 2] * phi ** 2 + ld[:, 1] * phi
        ld[:, 1] = ld[:, 1] * phi
        ld[:, 4] = ld[:, 4] * dpth1 ** 2 + ld[:, 3] * dpth2
        ld[:, 3] = ld[:, 3] * dpth1
        ld[:, 5] = ld[:, 5] * dpth1 * phi
    if oo is not None:
        ld[ind, :] += oo
    return ld
