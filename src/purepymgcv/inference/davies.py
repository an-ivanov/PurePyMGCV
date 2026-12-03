"""Davies' (1980) algorithm for the distribution of a linear combination of
chi-squared random variables: an exact port of mgcv ``davies.c`` (Simon Wood's
C translation of Davies' Algol 60 code), including R's ``log1pmx`` and
``revsort`` which it relies on.

``davies(lb, nc, n, sigma, c, lim, acc)`` evaluates Pr(Q < c) where
Q = sum_j lb[j] X_j + sigma X_0, X_j ~ chi^2_{n[j]}(nc[j]), X_0 ~ N(0,1).
It returns ``(prob, trace, ifault)`` exactly as the C routine:
ifault 0 ok, 1 accuracy not obtained, 2 round-off possibly significant,
3 invalid parameters, 4 unable to locate integration parameters.

Reference: Davies, R.B. (1980) JRSS C 29, 323-333.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

__all__ = ["davies", "log1pmx"]

_SCALEFACTOR = 1.157920892373162e77  # 2^256, as R's pgamma.c


@njit(cache=True, nogil=True)
def _logcf(x, i, d, eps):
    # continued fraction for sum_k x^k/(i+k*d) (R pgamma.c logcf)
    c1 = 2 * d
    c2 = i + d
    c4 = c2 + d
    a1 = c2
    b1 = i * (c2 - i * x)
    b2 = d * d * x
    a2 = c4 * c2 - b2
    b2 = c4 * b1 - i * b2
    while abs(a2 * b1 - a1 * b2) > abs(eps * b1 * b2):
        c3 = c2 * c2 * x
        c2 += d
        c4 += d
        a1 = c4 * a2 - c3 * a1
        b1 = c4 * b2 - c3 * b1
        c3 = c1 * c1 * x
        c1 += d
        c4 += d
        a2 = c4 * a1 - c3 * a2
        b2 = c4 * b1 - c3 * b2
        if abs(b2) > _SCALEFACTOR:
            a1 /= _SCALEFACTOR
            b1 /= _SCALEFACTOR
            a2 /= _SCALEFACTOR
            b2 /= _SCALEFACTOR
        elif abs(b2) < 1 / _SCALEFACTOR:
            a1 *= _SCALEFACTOR
            b1 *= _SCALEFACTOR
            a2 *= _SCALEFACTOR
            b2 *= _SCALEFACTOR
    return a2 / b2


@njit(cache=True, nogil=True)
def log1pmx(x):
    """log(1+x) - x, accurately (R ``log1pmx``)."""
    minLog1Value = -0.79149064
    if x > 1 or x < minLog1Value:
        return math.log1p(x) - x
    r = x / (2 + x)
    y = r * r
    if abs(x) < 1e-2:
        two = 2.0
        return r * ((((two / 9 * y + two / 7) * y + two / 5) * y + two / 3) * y - x)
    return r * (2 * y * _logcf(y, 3.0, 2.0, 1e-14) - x)


@njit(cache=True, nogil=True, inline="always")
def _ln1(x, first):
    if first:
        return math.log1p(x)
    return log1pmx(x)


@njit(cache=True, nogil=True)
def _revsort(a, ib):
    """R ``revsort``: heapsort a[] into descending order, permuting ib[] alongside."""
    n = a.shape[0]
    if n <= 1:
        return
    l = (n >> 1) + 1
    ir = n
    while True:
        if l > 1:
            l -= 1
            ra = a[l - 1]
            ii = ib[l - 1]
        else:
            ra = a[ir - 1]
            ii = ib[ir - 1]
            a[ir - 1] = a[0]
            ib[ir - 1] = ib[0]
            ir -= 1
            if ir == 1:
                a[0] = ra
                ib[0] = ii
                return
        i = l
        j = l << 1
        while j <= ir:
            if j < ir and a[j - 1] > a[j]:
                j += 1
            if ra > a[j - 1]:
                a[i - 1] = a[j - 1]
                ib[i - 1] = ib[j - 1]
                i = j
                j += i
            else:
                j = ir + 1
        a[i - 1] = ra
        ib[i - 1] = ii


@njit(cache=True, nogil=True)
def _errbd(u, sigsq, r, n, lb, nc, cnt):
    """Bound on tail probability; returns (bound, cx)."""
    cnt[0] += 1
    cx = u * sigsq
    sum1 = u * cx
    u = u * 2
    for j in range(r - 1, -1, -1):
        nj = n[j]
        lj = lb[j]
        ncj = nc[j]
        x = u * lj
        y = 1.0 - x
        cx += lj * (ncj / y + nj) / y
        xy = x / y
        sum1 = sum1 + ncj * xy * xy + nj * (x * xy + _ln1(-x, False))
    return math.exp(-0.5 * sum1), cx


@njit(cache=True, nogil=True)
def _ctff(accx, upn, mean, lmin, lmax, sigsq, r, n, lb, nc, cnt):
    """Find cutoff; returns (c2, new upn)."""
    u2 = upn
    u1 = 0.0
    c1 = mean
    rb = 2 * lmax if u2 > 0 else 2 * lmin
    while True:
        e, c2 = _errbd(u2 / (1 + u2 * rb), sigsq, r, n, lb, nc, cnt)
        if e <= accx:
            break
        u1 = u2
        c1 = c2
        u2 = u2 * 2
    while True:
        if (c1 - mean) / (c2 - mean) >= 0.9:
            break
        u = (u1 + u2) * 0.5
        e, cst = _errbd(u / (1 + u * rb), sigsq, r, n, lb, nc, cnt)
        if e > accx:
            u1 = u
            c1 = cst
        else:
            u2 = u
            c2 = cst
    return c2, u2


@njit(cache=True, nogil=True)
def _truncation(u, tausq, sigsq, r, n, lb, nc, cnt):
    cnt[0] += 1
    pi = math.asin(1.0) * 2
    sum1 = 0.0
    prod2 = 0.0
    prod3 = 0.0
    s = 0
    sum2 = (sigsq + tausq) * u * u
    prod1 = 2 * sum2
    u = 2 * u
    for j in range(r):
        lj = lb[j]
        ncj = nc[j]
        nj = n[j]
        x = u * lj
        x = x * x
        sum1 += ncj * x / (1 + x)
        if x > 1:
            prod2 += nj * math.log(x)
            prod3 += nj * _ln1(x, True)
            s = s + nj
        else:
            prod1 += nj * _ln1(x, True)
    sum1 = sum1 * 0.5
    prod2 += prod1
    prod3 += prod1
    x = math.exp(-sum1 - 0.25 * prod2) / pi
    y = math.exp(-sum1 - 0.25 * prod3) / pi
    if s == 0:
        err1 = 1.0
    else:
        err1 = 2.0 * x / s
    if prod3 > 1:
        err2 = 2.5 * y
    else:
        err2 = 1.0
    if err2 < err1:
        err1 = err2
    x = 0.5 * sum2
    if x <= y:
        err2 = 1.0
    else:
        err2 = y / x
    if err1 < err2:
        x = err1
    else:
        x = err2
    return x


@njit(cache=True, nogil=True)
def _findu(utx, accx, sigsq, r, n, lb, nc, cnt):
    a = (2.0, 1.4, 1.2, 1.1)
    ut = utx
    u = ut * 0.25
    if _truncation(u, 0.0, sigsq, r, n, lb, nc, cnt) > accx:
        while _truncation(ut, 0.0, sigsq, r, n, lb, nc, cnt) > accx:
            ut = ut * 4
    else:
        ut = u
        u = u / 4
        while _truncation(u, 0.0, sigsq, r, n, lb, nc, cnt) <= accx:
            ut = u
            u = u / 4
    for i in range(4):
        u = ut / a[i]
        if _truncation(u, 0.0, sigsq, r, n, lb, nc, cnt) <= accx:
            ut = u
    return ut


@njit(cache=True, nogil=True)
def _integrate(nterm, interv, tausq, main, c, intl, ersm, sigsq, r, n, lb, nc):
    pi = math.asin(1.0) * 2
    inpi = interv / pi
    for k in range(nterm, -1, -1):
        u = (k + 0.5) * interv
        sum1 = -2 * u * c
        sum2 = abs(sum1)
        sum3 = -0.5 * sigsq * u * u
        for j in range(r - 1, -1, -1):
            nj = n[j]
            x = 2 * lb[j] * u
            y = x * x
            sum3 = sum3 - 0.25 * nj * _ln1(y, True)
            y = nc[j] * x / (1 + y)
            z = nj * math.atan(x) + y
            sum1 += z
            sum2 += abs(z)
            sum3 += -0.5 * x * y
        x = inpi * math.exp(sum3) / u
        if not main:
            x = x * (1 - math.exp(-0.5 * tausq * u * u))
        sum1 = math.sin(0.5 * sum1) * x
        sum2 = 0.5 * sum2 * x
        intl += sum1
        ersm += sum2
    return intl, ersm


@njit(cache=True, nogil=True)
def _cfe(x, th, ln28, r, n, lb, nc, cnt):
    """Returns (value, fail)."""
    cnt[0] += 1
    pi = math.asin(1.0) * 2
    axl = abs(x)
    sxl = -1 if x < 0 else 1
    sum1 = 0.0
    for j in range(r - 1, -1, -1):
        t = th[j]
        if lb[t] * sxl > 0.0:
            lj = abs(lb[t])
            axl1 = axl - lj * (n[t] + nc[t])
            axl2 = lj / ln28
            if axl1 > axl2:
                axl = axl1
            else:
                if axl > axl2:
                    axl = axl2
                sum1 = (axl - axl1) / lj
                for k in range(j - 1, -1, -1):
                    sum1 += n[th[k]] + nc[th[k]]
                break
    if sum1 > 100.0:
        return 1.0, True
    lj = 2.0 ** (sum1 * 0.25) / (pi * axl * axl)
    return lj, False


@njit(cache=True, nogil=True)
def _davies(lb, nc, n, sigma, c, lim, acc):
    r = lb.shape[0]
    trace = np.zeros(7)
    cnt = np.zeros(1, dtype=np.int64)
    ifault = 0
    ln28 = math.log(2.0) / 8
    pi = math.asin(1.0) * 2
    intl = 0.0
    ersm = 0.0
    acc1 = acc
    fail = False
    alb = np.empty(r)
    th = np.empty(r, dtype=np.int64)
    for j in range(r):
        alb[j] = abs(lb[j])
        th[j] = j
    _revsort(alb, th)
    sd = sigsq = sigma * sigma
    lmax = 0.0
    lmin = 0.0
    mean = 0.0
    for j in range(r):
        nj = n[j]
        lj = lb[j]
        ncj = nc[j]
        if nj < 0 or ncj < 0:
            return c, trace, 3
        sd += lj * lj * (2.0 * nj + 4.0 * ncj)
        mean += lj * (nj + ncj)
        if lmax < lj:
            lmax = lj
        elif lmin > lj:
            lmin = lj
    if sd == 0.0:
        return (1.0 if c > 0.0 else 0.0), trace, 0
    if lmin == 0.0 and lmax == 0.0 and sigma == 0.0:
        return c, trace, 3
    sd = math.sqrt(sd)
    almx = -lmin if lmax < -lmin else lmax
    utx = 16.0 / sd
    up = 4.5 / sd
    un = -up
    utx = _findu(utx, 0.5 * acc1, sigsq, r, n, lb, nc, cnt)
    if c != 0.0 and almx > 0.07 * sd:
        cf, fail = _cfe(c, th, ln28, r, n, lb, nc, cnt)
        tausq = 0.25 * acc1 / cf
        if not fail:
            if _truncation(utx, tausq, sigsq, r, n, lb, nc, cnt) < 0.2 * acc1:
                sigsq = sigsq + tausq
                utx = _findu(utx, 0.25 * acc1, sigsq, r, n, lb, nc, cnt)
                trace[5] = math.sqrt(tausq)
    trace[4] = utx
    acc1 = 0.5 * acc1
    intv = 0.0
    nt = 0
    while True:
        cc, up = _ctff(acc1, up, mean, lmin, lmax, sigsq, r, n, lb, nc, cnt)
        d1 = cc - c
        if d1 < 0.0:
            trace[6] = cnt[0]
            return 1.0, trace, ifault
        cc, un = _ctff(acc1, un, mean, lmin, lmax, sigsq, r, n, lb, nc, cnt)
        d2 = c - cc
        if d2 < 0.0:
            trace[6] = cnt[0]
            return 0.0, trace, ifault
        if d1 > d2:
            intv = 2 * pi / d1
        else:
            intv = 2 * pi / d2
        x = utx / intv
        nt = int(math.floor(x))
        if x - nt > 0.5:
            nt += 1
        x = 3.0 / math.sqrt(acc1)
        ntm = int(math.floor(x))
        if x - ntm > 0.5:
            ntm += 1
        if nt > ntm * 1.5:
            intv1 = utx / ntm
            x = 2 * pi / intv1
            if x <= abs(c):
                break
            cf1, fail1 = _cfe(c - x, th, ln28, r, n, lb, nc, cnt)
            cf2, fail2 = _cfe(c + x, th, ln28, r, n, lb, nc, cnt)
            fail = fail2  # (as C: 'fail' reflects the last cfe call)
            tausq = 0.33 * acc1 / (1.1 * (cf1 + cf2))
            if fail:
                break
            acc1 = acc1 * 0.67
            if ntm > lim:
                trace[6] = cnt[0]
                return -1.0, trace, ifault
            intl, ersm = _integrate(ntm, intv1, tausq, False, c, intl, ersm, sigsq, r, n, lb, nc)
            lim = lim - ntm
            sigsq = sigsq + tausq
            trace[2] += 1.0
            trace[1] += ntm + 1
            utx = _findu(utx, 0.25 * acc1, sigsq, r, n, lb, nc, cnt)
            acc1 = 0.75 * acc1
        else:
            break
    trace[3] = intv
    if nt > lim:
        trace[6] = cnt[0]
        return -1.0, trace, 1
    intl, ersm = _integrate(nt, intv, 0.0, True, c, intl, ersm, sigsq, r, n, lb, nc)
    trace[2] += 1
    trace[1] += nt + 1
    res = 0.5 - intl
    trace[0] = ersm
    x = ersm + acc / 10.0
    j = 1
    for _ in range(4):
        if j * x == j * ersm:
            ifault = 2
        j = j * 2
    trace[6] = cnt[0]
    return res, trace, ifault


def davies(lb, nc, n, sigma: float, c: float, lim: int = 100000, acc: float = 2e-5):
    """Pr(Q < c) for Q = sum lb[j] chi^2_{n[j]}(nc[j]) + sigma N(0,1).

    Returns ``(prob, trace, ifault)`` (see module docstring).
    """
    lb = np.ascontiguousarray(lb, dtype=np.float64)
    nc = np.ascontiguousarray(nc, dtype=np.float64)
    n = np.ascontiguousarray(n, dtype=np.int64)
    return _davies(lb, nc, n, float(sigma), float(c), int(lim), float(acc))
