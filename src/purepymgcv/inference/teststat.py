"""Approximate p-values for GAM terms, as used by ``summary.gam``.

Ports from mgcv ``mgcv.r``: ``psum.chisq``, ``liu2``, ``testStat`` (Wood, 2013,
Biometrika 100(1):221-228), ``recov``/``reTest`` (Wood, 2013, Biometrika
100(4):1005-1010), ``packing.ind`` and the parametric term/coefficient tests
of ``summary.gam``. All functions take explicit arrays rather than a fitted
model object; see each docstring for the mgcv gam-object fields to pass.

``summary_subsample(n, n_coef)`` reproduces the R-RNG row sub-sampling
(``temp.seed(11)``) summary.gam uses when it must build a model matrix for a
large model without an ``R`` factor.
"""

from __future__ import annotations

import math
import warnings
from typing import NamedTuple

import numpy as np
from scipy import special as sc
from scipy import stats

from .._rrng import RRandom
from ..linalg.lapack import chol, mroot, r_eigen
from ..linalg.linpack import LinpackQR
from .davies import davies

__all__ = [
    "TestResult", "psum_chisq", "liu2", "pnchisq", "test_stat", "recov", "re_test",
    "parametric_term_tests", "coefficient_table", "summary_subsample", "pinv_rank",
]

_EPS = np.finfo(float).eps
_M_LN2 = math.log(2.0)
_DBL_MIN_EXP = -1021


class TestResult(NamedTuple):
    stat: float
    pval: float
    rank: float


# --------------------------------------------------------------- chi^2 sums


def psum_chisq(q, lb, df=None, nc=None, sigz=0.0, lower_tail=False, tol=2e-5, nlim=100000):
    """mgcv ``psum.chisq``: Pr(q > sum_j lb[j] X_j + sigz Z) (upper tail by default),
    X_j ~ chi^2(df[j], nc[j]), Z ~ N(0,1), via Davies' method with a Liu et al.
    fallback. Returns an array (or a float for scalar ``q``)."""
    scalar = np.ndim(q) == 0
    q = np.atleast_1d(np.asarray(q, dtype=np.float64))
    lb = np.atleast_1d(np.asarray(lb, dtype=np.float64))
    r = lb.shape[0]
    df = np.ones(r) if df is None else np.atleast_1d(np.asarray(df, dtype=np.float64))
    nc = np.zeros(r) if nc is None else np.atleast_1d(np.asarray(nc, dtype=np.float64))
    if df.shape[0] == 1:
        df = np.repeat(df, r)
    if nc.shape[0] == 1:
        nc = np.repeat(nc, r)
    if df.shape[0] != r or nc.shape[0] != r:
        raise ValueError("lengths of lb, df and nc must match")
    df = np.round(df)
    if np.any(df < 1):
        raise ValueError("df must be positive integers")
    if np.all(lb == 0):
        raise ValueError("at least one element of lb must be non-zero")
    if sigz < 0:
        sigz = 0.0
    p = q.copy()
    dfi = df.astype(np.int64)
    for i in range(q.shape[0]):
        c, _, ifault = davies(lb, nc, dfi, sigz, q[i], nlim, tol)
        if ifault != 0:
            if ifault == 2:
                warnings.warn("danger of round-off error")
                p[i] = c if lower_tail else 1 - c
            else:
                warnings.warn("failure of Davies method, falling back on Liu et al approximtion")
                p[i] = liu2(q[i], lb, h=df) if np.all(nc == 0) else np.nan
        else:
            p[i] = c if lower_tail else 1 - c
    return float(p[0]) if scalar else p


def _pchisq(x, df, lower_tail):
    x = np.asarray(x, dtype=np.float64)
    with np.errstate(all="ignore"):
        if lower_tail:
            return np.where(x <= 0, 0.0, sc.gammainc(df / 2.0, np.maximum(x, 0) / 2.0))
        return np.where(x <= 0, 1.0, sc.gammaincc(df / 2.0, np.maximum(x, 0) / 2.0))


def pnchisq(x, f, theta, lower_tail=False):
    """R ``pchisq(x, f, ncp=theta)`` (``pnchisq``), Poisson mixture for theta < 80."""
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    out = np.empty_like(x)
    for idx, xi in enumerate(x):
        if xi <= 0.0:
            if xi == 0.0 and f == 0.0:
                L = -0.5 * theta
                out[idx] = math.exp(L) if lower_tail else -math.expm1(L)
            else:
                out[idx] = 0.0 if lower_tail else 1.0
            continue
        if not np.isfinite(xi):
            out[idx] = 1.0 if lower_tail else 0.0
            continue
        if theta < 80:
            lam = 0.5 * theta
            i = np.arange(110)
            if lower_tail and f > 0.0 and math.log(xi) < _M_LN2 + 2 / f * (
                    math.lgamma(f / 2.0 + 1) + _M_LN2 * _DBL_MIN_EXP):
                lpr = np.empty(110)
                acc = -lam
                for k in range(110):
                    lpr[k] = acc
                    acc += math.log(lam) - math.log(k + 1) if lam > 0 else -np.inf
                with np.errstate(all="ignore"):
                    lp = np.log(sc.gammainc((f + 2 * i) / 2.0, xi / 2.0))
                s = sc.logsumexp(lpr + lp)
                s2 = sc.logsumexp(lpr)
                out[idx] = math.exp(s - s2)
            else:
                pr = np.empty(110)
                pr[0] = math.exp(-lam)
                for k in range(1, 110):
                    pr[k] = pr[k - 1] * lam / k
                terms = _pchisq(xi, f + 2.0 * i, lower_tail)
                out[idx] = float(np.sum(pr * terms) / np.sum(pr))
        else:
            out[idx] = stats.ncx2.cdf(xi, f, theta) if lower_tail else stats.ncx2.sf(xi, f, theta)
            if not lower_tail and out[idx] < 0:
                out[idx] = 0.0
    return out


def liu2(x, lam, h=None, lower_tail=False):
    """mgcv ``liu2``: Liu et al. (2009)/Pearson approximation to
    Pr[sum_i lam_i chi^2_{h_i} > x] (upper tail by default)."""
    scalar = np.ndim(x) == 0
    x = np.atleast_1d(np.asarray(x, dtype=np.float64))
    lam = np.atleast_1d(np.asarray(lam, dtype=np.float64))
    h = np.ones_like(lam) if h is None else np.atleast_1d(np.asarray(h, dtype=np.float64))
    if h.shape[0] != lam.shape[0]:
        raise ValueError("lambda and h should have the same length!")
    lh = lam * h
    muQ = float(np.sum(lh))
    lh = lh * lam
    c2 = float(np.sum(lh))
    lh = lh * lam
    c3 = float(np.sum(lh))
    xpos = x > 0
    res = 1 + 0 * x
    if not np.any(xpos) or c2 <= 0:
        return float(res[0]) if scalar else res
    s1 = c3 / c2 ** 1.5
    s2 = float(np.sum(lh * lam)) / c2 ** 2
    sigQ = math.sqrt(2 * c2)
    t = (x[xpos] - muQ) / sigQ
    if s1 ** 2 > s2:
        a = 1 / (s1 - math.sqrt(s1 ** 2 - s2))
        delta = s1 * a ** 3 - a ** 2
        l = a ** 2 - 2 * delta
    else:
        a = 1 / s1
        delta = 0.0
        if c3 == 0:
            return float(res[0]) if scalar else res
        l = c2 ** 3 / c3 ** 2
    muX = l + delta
    sigX = math.sqrt(2) * a
    res[xpos] = pnchisq(t * sigX + muX, l, delta, lower_tail=lower_tail)
    return float(res[0]) if scalar else res


# ------------------------------------------------------------------ testStat


def test_stat(p, X, V, rank=None, type=0, res_df=-1.0) -> TestResult:
    """mgcv ``testStat`` (Wood, 2013): Wald type test of a smooth term.

    p: coefficients of the term; X: the matching columns of the model matrix,
    or (as ``summary.gam`` does when the fit has one) of ``object$R``; V: the
    term's block of the Bayesian covariance matrix ``Vp``; rank: an edf
    estimate (summary.gam passes ``min(ncol(X), sum(edf1[term]))``); type: 0
    (fractional truncation) or 1 (rounding); res_df: residual df if the scale
    is estimated (``length(y) - sum(edf)``), otherwise <= 0.
    """
    p = np.asarray(p, dtype=np.float64)
    X = np.atleast_2d(np.asarray(X, dtype=np.float64))
    V = np.atleast_2d(np.asarray(V, dtype=np.float64))
    qrx = LinpackQR(X, tol=0.0)
    R = qrx.R()
    piv = qrx.pivot
    V = R @ V[np.ix_(piv, piv)] @ R.T
    V = (V + V.T) / 2
    vals, vecs = r_eigen(V)
    siv = np.sign(vecs[0, :])
    siv[siv == 0] = 1
    vecs = vecs * siv
    if rank is None:
        rank = float(V.shape[0])
    rank = float(rank)
    k = max(0, int(math.floor(rank)))
    nu = abs(rank - k)
    if type == 1:
        if rank > k + 0.05 or k == 0:
            k = k + 1
        nu = 0.0
        rank = float(k)
    k1 = k + 1 if nu > 0 else k
    r_est = int(np.sum(vals > vals.max() * _EPS ** 0.9))
    if r_est < k1:
        k1 = k = r_est
        nu = 0.0
        rank = float(r_est)
    vec = vecs
    if k1 < vec.shape[1]:
        # R: vec[, 1:k1] -- note 1:0 selects column 1 when k1 == 0
        vec = vec[:, [0]] if k1 == 0 else vec[:, :k1]
    vec = vec.copy()
    if nu > 0 and k > 0:
        if k > 1:
            vec[:, : k - 1] = vec[:, : k - 1] / np.sqrt(vals[: k - 1])
        b12 = 0.5 * nu * (1 - nu)
        if b12 < 0:
            b12 = 0.0
        b12 = math.sqrt(b12)
        B = np.array([[1.0, b12], [b12, nu]])
        ev = np.diag(vals[k - 1 : k1] ** -0.5)
        B = ev @ B @ ev
        ebv, ebV = r_eigen(B)
        rB = ebV @ np.diag(np.sqrt(ebv)) @ ebV.T
        vec1 = vec.copy()
        vec1[:, k - 1 : k1] = (rB @ np.diag([-1.0, 1.0]) @ vec[:, k - 1 : k1].T).T
        vec[:, k - 1 : k1] = (rB @ vec[:, k - 1 : k1].T).T
    else:
        if k == 0:
            vec = vec * math.sqrt(1 / vals[0])
        else:
            vec = vec / np.sqrt(vals[:k])
        vec1 = vec
        if k == 1:
            rank = 1.0
    Rp = R @ p
    d = float(np.sum((vec.T @ Rp) ** 2))
    d1 = float(np.sum((vec1.T @ Rp) ** 2))
    rank1 = rank
    if nu > 0:
        if k1 == 1:
            rank1 = 1.0
            val = np.ones(1)
        else:
            val = np.ones(k1)
            rp = nu + 1
            val[k - 1] = (rp + math.sqrt(rp * (2 - rp))) / 2
            val[k1 - 1] = rp - val[k - 1]
        if res_df <= 0:
            pval = (psum_chisq(d, val) + psum_chisq(d1, val)) / 2
        else:
            k0 = max(1, round(res_df))
            dfv = np.concatenate([np.ones(val.shape[0]), [k0]])
            pval = (psum_chisq(0.0, np.concatenate([val, [-d / k0]]), df=dfv)
                    + psum_chisq(0.0, np.concatenate([val, [-d1 / k0]]), df=dfv)) / 2
    else:
        pval = 2.0
    if pval > 1:
        if res_df <= 0:
            pval = (stats.chi2.sf(d, rank1) + stats.chi2.sf(d1, rank1)) / 2
        else:
            pval = (stats.f.sf(d / rank1, rank1, res_df) + stats.f.sf(d1 / rank1, rank1, res_df)) / 2
    return TestResult(d, float(min(1.0, pval)), rank)


# -------------------------------------------------------------------- reTest


def _add_block(A, first, last, S, scale):
    """``packing.ind`` fill: add scale*S to the diagonal block(s) A[first:last] (1-based)."""
    m = S.shape[0]
    size = last - first + 1
    kk = int(round(size / m))
    if kk * m != size:
        raise ValueError("incorrect sub-block size")
    for i in range(kk):
        s = first - 1 + i * m
        A[s:s + m, s:s + m] += scale * S


def _move_last(A, cols):
    keep = np.setdiff1d(np.arange(A.shape[1]), cols)
    return np.hstack([A[:, keep], A[:, cols]])


def recov(coefficients, R, Ve, Vp, sig2, smooths, full_sp, re=(), m=None):
    """mgcv ``recov``: frequentist covariance treating smooths ``re`` as random,
    and (if ``m`` is given) the R factor ``Rm`` of the unpenalized covariance of
    smooth ``m``. Indices ``re`` and ``m`` are 0-based. ``smooths`` items need
    ``first_para``, ``last_para`` (1-based, as mgcv) and ``S`` (list of penalty
    matrices); ``full_sp`` holds the smoothing parameters of all penalties in
    order (``object$full.sp``, or ``object$sp`` if absent). Returns ``(Ve, Rm)``.
    """
    coefficients = np.asarray(coefficients, dtype=np.float64)
    R = np.asarray(R, dtype=np.float64)
    full_sp = np.atleast_1d(np.asarray(full_sp, dtype=np.float64))
    np_ = coefficients.shape[0]
    re = list(re)
    if len(re) < 1:
        Rm = None
        if m is not None:
            S1 = np.zeros((np_, np_))
            k = 0
            for s in smooths:
                if len(s.S) > 0:
                    for Sj in s.S:
                        _add_block(S1, s.first_para, s.last_para, np.asarray(Sj), full_sp[k])
                        k += 1
            LRB = np.vstack([R, mroot(S1).T])
            ii = np.arange(smooths[m].first_para - 1, smooths[m].last_para)
            LRB = _move_last(LRB, ii)
            nlast = ii.shape[0]
            Rfull = LinpackQR(LRB, tol=0.0).R()
            jj = np.arange(LRB.shape[1] - nlast, LRB.shape[1])
            Rm = Rfull[np.ix_(jj, jj)]
        return (Ve.T + Ve) * 0.5, Rm
    if m is not None and m in re:
        raise ValueError("m can't be in re")
    p = np_
    rind = np.zeros(p, dtype=bool)
    for i in re:
        rind[smooths[i].first_para - 1 : smooths[i].last_para] = True
    p2 = int(rind.sum())
    p1 = p - p2
    mp = np.zeros(p, dtype=np.int64)
    mp[rind] = np.arange(1, p2 + 1)
    mp[~rind] = np.arange(1, p1 + 1)
    R1 = R[:, ~rind]
    R2 = R[:, rind]
    S1 = np.zeros((p1, p1))
    S2 = np.zeros((p2, p2))
    k = 0
    for i, s in enumerate(smooths):
        if len(s.S) > 0:
            is_random = i in re
            f = mp[s.first_para - 1]
            lst = mp[s.last_para - 1]
            for Sj in s.S:
                _add_block(S2 if is_random else S1, f, lst, np.asarray(Sj), full_sp[k])
                k += 1
    if S2.shape[0] == 1:
        S2[0, 0] = 1 / math.sqrt(S2[0, 0])
    elif np.max(np.abs(np.diag(np.diag(S2)) - S2)) == 0:
        ds2 = np.diag(S2).copy()
        ind = ds2 > ds2.max() * _EPS ** 0.8
        ds2[ind] = 1 / ds2[ind]
        ds2[~ind] = 0
        np.fill_diagonal(S2, np.sqrt(ds2))
    else:
        vals, vecs = r_eigen((S2 + S2.T) / 2)
        ind = vals > vals.max() * _EPS ** 0.8
        vals[ind] = 1 / vals[ind]
        vals[~ind] = 0
        S2 = np.sqrt(vals)[:, None] * vecs.T
    A = S2 @ R2.T
    L = chol(np.eye(R.shape[0]) + A.T @ A)
    Rm = None
    if m is not None:
        LRB = np.vstack([L @ R1, mroot(S1).T])
        ii = mp[smooths[m].first_para - 1 : smooths[m].last_para] - 1
        LRB = _move_last(LRB, ii)
        nlast = ii.shape[0]
        Rfull = LinpackQR(LRB, tol=0.0).R()
        jj = np.arange(LRB.shape[1] - nlast, LRB.shape[1])
        Rm = Rfull[np.ix_(jj, jj)]
    LRV = L @ R @ Vp
    return (LRV.T @ LRV) / sig2, Rm


def re_test(m, coefficients, R, Vp, Ve, sig2, smooths, full_sp, scale_estimated,
            df_residual) -> TestResult:
    """mgcv ``reTest`` (dense case): test of a fully penalized smooth ``m`` (0-based)
    for equality to zero, treating other ``random`` smooths as random effects.

    Inputs from a fitted gam object: ``coefficients``; ``R`` (``object$R``, the
    R factor of sqrt(W)X); ``Vp``; ``Ve``; ``sig2`` (``object$sig2``);
    ``smooths`` (objects with ``first_para``, ``last_para`` (1-based), ``S`` and
    an optional ``random`` flag, True for ``bs="re"``); ``full_sp``
    (``object$full.sp`` or ``object$sp``); ``scale_estimated``;
    ``df_residual`` (``object$df.residual``).
    """
    rind = [i for i, s in enumerate(smooths) if getattr(s, "random", False) and i != m]
    Ve_r, Rm = recov(coefficients, R, np.asarray(Ve, dtype=np.float64), np.asarray(Vp, dtype=np.float64),
                     sig2, smooths, full_sp, rind, m)
    ind = np.arange(smooths[m].first_para - 1, smooths[m].last_para)
    B = mroot(Ve_r[np.ix_(ind, ind)])
    b_hat = np.asarray(coefficients, dtype=np.float64)[ind]
    d = Rm @ b_hat
    stat = float(np.sum(d * d)) / sig2
    RB = Rm @ B
    ev = r_eigen(RB.T @ RB / sig2)[0].copy()
    ev[ev < 0] = 0
    rank = int(np.sum(ev > ev.max() * _EPS ** 0.8))
    if scale_estimated:
        k = max(1, round(df_residual))
        pval = psum_chisq(0.0, np.concatenate([ev, [-stat / k]]),
                          df=np.concatenate([np.ones(ev.shape[0]), [k]]))
    else:
        pval = psum_chisq(stat, ev)
    return TestResult(stat, float(max(0.0, pval)), rank)


# ---------------------------------------------------- parametric term tests


def pinv_rank(V, M, rank_tol=1e-6):
    """summary.gam's local ``pinv``: eigen based pseudo-inverse of rank <= M.
    Returns ``(Vinv, rank)``."""
    vals, vecs = r_eigen(V)
    M1 = int(np.sum(vals > rank_tol * vals[0]))
    if M > M1:
        M = M1
    d = vals.copy()
    if M < d.shape[0]:
        d[M:] = 1.0
    d = 1 / d
    if M < d.shape[0]:
        d[M:] = 0.0
    return vecs @ (d[:, None] * vecs.T), M


def coefficient_table(coef, se, est_disp, residual_df):
    """Per coefficient tests of summary.gam's ``p.table``.

    Returns ``(t, pval, stat_name, p_name)``: z tests if the scale is known,
    else t tests on ``residual_df = length(y) - sum(edf)`` degrees of freedom.
    """
    coef = np.asarray(coef, dtype=np.float64)
    se = np.asarray(se, dtype=np.float64)
    t = coef / se
    if not est_disp:
        pv = 2 * stats.norm.sf(np.abs(t))
        return t, pv, "z value", "Pr(>|z|)"
    pv = 2 * stats.t.sf(np.abs(t), residual_df)
    return t, pv, "t value", "Pr(>|t|)"


def parametric_term_tests(coef, covmat, assign, est_disp, residual_df):
    """Whole-term Wald tests of summary.gam's ``pTerms.table``.

    coef: parametric coefficients (``object$coefficients[1:nsdf]``); covmat: the
    matching block of ``Vp`` (or ``Ve`` when ``freq=TRUE``); assign: term index
    of each parametric column (R's ``object$assign``, 0 for the intercept).
    Returns arrays ``(df, chi_sq, pval)`` over terms 1..max(assign); with an
    estimated scale the table shows ``chi_sq/df`` as ``F``.
    """
    coef = np.asarray(coef, dtype=np.float64)
    covmat = np.atleast_2d(np.asarray(covmat, dtype=np.float64))
    assign = np.asarray(assign)
    nt = int(assign.max()) if assign.size else 0
    dfs = np.zeros(nt)
    chi = np.zeros(nt)
    pv = np.zeros(nt)
    for i in range(1, nt + 1):
        ind = assign == i
        b = coef[ind]
        V = covmat[np.ix_(ind, ind)]
        if b.shape[0] == 1:
            nb = 1
            c = float(b[0] * b[0] / V[0, 0])
        else:
            Vi, nb = pinv_rank(V, b.shape[0], rank_tol=_EPS ** 0.5)
            c = float(b @ Vi @ b)
        dfs[i - 1] = nb
        chi[i - 1] = c
        if not est_disp:
            pv[i - 1] = stats.chi2.sf(c, nb)
        else:
            pv[i - 1] = stats.f.sf(c / nb, nb, residual_df)
    return dfs, chi, pv


def summary_subsample(n: int, n_coef: int):
    """Rows summary.gam samples (``temp.seed(11)``) when it must form the model
    matrix for p-values (no ``R`` factor): ``None`` if no sub-sampling, else
    0-based row indices identical to R's."""
    sub_samp = max(1000, 2 * n_coef)
    if n > sub_samp:
        return RRandom(11).sample_index(n, sub_samp)
    return None
