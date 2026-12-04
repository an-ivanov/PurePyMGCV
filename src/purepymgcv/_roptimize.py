"""R's ``optimize()``: Brent's one-dimensional minimizer (``Brent_fmin`` in R's
``src/library/stats/src/optimize.c``, a translation of the netlib Fortran ``fmin``),
reproduced step for step so that results match R's.

Copyright (C) The R Core Team; distributed under the GNU General Public License,
version 2 or later.
"""

from __future__ import annotations

import math
import sys

__all__ = ["r_optimize"]

_DBL_EPSILON = sys.float_info.epsilon


def _brent_fmin(ax: float, bx: float, f, tol: float) -> float:
    c = (3.0 - math.sqrt(5.0)) * 0.5  # squared inverse of the golden ratio
    eps = math.sqrt(_DBL_EPSILON)
    a = ax
    b = bx
    v = a + c * (b - a)
    w = v
    x = v
    d = 0.0
    e = 0.0
    fx = f(x)
    fv = fx
    fw = fx
    tol3 = tol / 3.0
    while True:
        xm = (a + b) * 0.5
        tol1 = eps * abs(x) + tol3
        t2 = tol1 * 2.0
        if abs(x - xm) <= t2 - (b - a) * 0.5:  # stopping criterion
            break
        p = 0.0
        q = 0.0
        r = 0.0
        if abs(e) > tol1:  # fit a parabola
            r = (x - w) * (fx - fv)
            q = (x - v) * (fx - fw)
            p = (x - v) * q - (x - w) * r
            q = (q - r) * 2.0
            if q > 0.0:
                p = -p
            else:
                q = -q
            r = e
            e = d
        if abs(p) >= abs(q * 0.5 * r) or p <= q * (a - x) or p >= q * (b - x):
            # a golden-section step
            e = b - x if x < xm else a - x
            d = c * e
        else:  # a parabolic-interpolation step
            d = p / q
            u = x + d
            if u - a < t2 or b - u < t2:  # f must not be evaluated too close to ax or bx
                d = tol1
                if x >= xm:
                    d = -d
        # f must not be evaluated too close to x
        if abs(d) >= tol1:
            u = x + d
        elif d > 0.0:
            u = x + tol1
        else:
            u = x - tol1
        fu = f(u)
        # update a, b, v, w and x
        if fu <= fx:
            if u < x:
                b = x
            else:
                a = x
            v = w
            w = x
            x = u
            fv = fw
            fw = fx
            fx = fu
        else:
            if u < x:
                a = u
            else:
                b = u
            if fu <= fw or w == x:
                v = w
                fv = fw
                w = u
                fw = fu
            elif fu <= fv or v == x or v == w:
                v = u
                fv = fu
    return x


def r_optimize(f, lower: float, upper: float, tol: float = _DBL_EPSILON ** 0.25):
    """R ``optimize(f, c(lower, upper), tol = tol)``: returns ``(minimum, objective)``, the
    objective being ``f`` evaluated again at the minimum, as R does."""
    xmin = _brent_fmin(float(lower), float(upper), lambda t: float(f(t)), float(tol))
    return xmin, float(f(xmin))
