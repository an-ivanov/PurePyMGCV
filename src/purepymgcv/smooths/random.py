"""Simple random effects (``bs="re"``) and factor smooth interactions
(``bs="fs"``).

Ports mgcv ``smooth.info.re.smooth.spec``, ``smooth.construct.re.smooth.spec``,
``Predict.matrix.random.effect``, ``smooth.info.fs.smooth.spec``,
``smooth.construct.fs.smooth.spec``, ``Predict.matrix.fs.interaction`` and
``nat.param`` (``smooth.r``).

``s(f, x, bs="re")`` has model matrix ``~ f:x - 1`` with an identity
penalty. ``s(x, f, bs="fs")`` builds one copy of a base smooth of x per level
of factor f, re-parameterized (``nat.param`` type 1) so that the range space
penalty is the identity, with extra null space penalties; one smoothing
parameter per penalty is shared by all levels.
"""

from __future__ import annotations

import copy
import warnings

import numpy as np
from scipy.linalg import solve_triangular

from ..formula.evaluate import Factor, as_factor, r_mean
from ..linalg.lapack import Rrank, r_eigen
from .registry import Smooth, get_smooth_class, register_smooth

__all__ = ["RandomEffect", "FactorSmooth", "nat_param"]

_EPS = np.finfo(float).eps


def _blas_dqrdc2(x, tol):
    """LINPACK dqrdc2 using the same BLAS kernels (dnrm2/dscal/ddot/daxpy) that
    R's qr() calls, so that the result is bit-identical to R with the same BLAS.

    Bit-exactness matters in ``nat.param``: dsyevr's eigenvector signs are not
    continuous in tiny perturbations of its input."""
    import scipy.linalg.blas as B

    x = np.array(x, dtype=np.float64, order="F", copy=True)
    n, p = x.shape
    qraux = np.array([B.dnrm2(x[:, j]) for j in range(p)])
    work = np.column_stack([qraux, qraux]).copy()
    work[work[:, 1] == 0, 1] = 1.0
    jpvt = np.arange(p)
    k = p + 1
    for l in range(min(n, p)):
        while not (l + 1 >= k or qraux[l] >= work[l, 1] * tol):
            cols = list(range(l)) + list(range(l + 1, p)) + [l]
            x[:, l:] = x[:, cols[l:]]
            jpvt[l:] = jpvt[cols[l:]]
            qraux[l:] = qraux[cols[l:]]
            work[l:] = work[cols[l:]]
            k -= 1
        if l == n - 1:
            continue
        nrmxl = B.dnrm2(x[l:, l])
        if nrmxl == 0.0:
            continue
        if x[l, l] != 0.0:
            nrmxl = float(np.copysign(nrmxl, x[l, l]))
        x[l:, l] = B.dscal(1.0 / nrmxl, x[l:, l])
        x[l, l] = 1.0 + x[l, l]
        for j in range(l + 1, p):
            t = -B.ddot(x[l:, l], x[l:, j]) / x[l, l]
            x[l:, j] = B.daxpy(x[l:, l], x[l:, j], a=t)
            if qraux[j] != 0.0:
                tt = max(1.0 - (abs(x[l, j]) / qraux[j]) ** 2, 0.0)
                if abs(tt) < 1e-6:
                    qraux[j] = B.dnrm2(x[l + 1:, j])
                    work[j, 0] = qraux[j]
                else:
                    qraux[j] = qraux[j] * np.sqrt(tt)
        qraux[l] = x[l, l]
        x[l, l] = -nrmxl
    rank = min(k - 1, n)
    return x, qraux, rank, jpvt


def _blas_qy(qr, qraux, k, Y):
    """LINPACK dqrsl Q %*% Y with BLAS ddot/daxpy (as R's qr.qy)."""
    import scipy.linalg.blas as B

    Y = np.array(Y, dtype=np.float64, order="F", copy=True)
    n = qr.shape[0]
    ju = min(k, n - 1)
    for c in range(Y.shape[1]):
        y = Y[:, c]
        for j in range(ju - 1, -1, -1):
            if qraux[j] == 0.0:
                continue
            u = qr[j:, j].copy()
            u[0] = qraux[j]
            t = -B.ddot(u, y[j:]) / u[0]
            y[j:] = B.daxpy(u, y[j:], a=t)
    return Y


def nat_param(X, S, rank=None, type=0, tol=_EPS ** 0.8, unit_fnorm=True):
    """mgcv ``nat.param`` (types 0 and 1; types 2/3 via eigen of S)."""
    X = np.asarray(X, dtype=np.float64)
    S = np.asarray(S, dtype=np.float64)
    p = X.shape[1]
    if type in (2, 3):
        vals, vecs = r_eigen(S)
        if rank is None or rank < 1 or rank > S.shape[1]:
            rank = int(np.sum(vals > vals.max() * tol))
        null_exists = rank < p
        E = np.ones(p)
        E[:rank] = np.sqrt(vals[:rank])
        Xr = X @ vecs
        col_norm = np.sum(Xr ** 2, axis=0) / E ** 2
        av_norm = float(np.mean(col_norm[:rank]))
        if null_exists:
            E[rank:] = np.sqrt(col_norm[rank:] / av_norm)
        P = vecs / E
        Xr = Xr / E
        if null_exists and type == 3 and rank < p - 1:
            ind = np.arange(rank, p)
            rind = ind[::-1]
            Xn = Xr[:, ind]
            n = Xn.shape[0]
            Xn = Xn - np.mean(Xn, axis=0)
            ev, U = r_eigen(Xn.T @ Xn)
            Xr[:, rind] = Xr[:, ind] @ U
            P[:, rind] = P[:, ind] @ U
        scale = 1.0
        if unit_fnorm:
            scale = 1 / np.sqrt(np.mean(Xr[:, :rank] ** 2))
            Xr[:, :rank] *= scale
            P[:rank, :] *= scale  # (sic) mgcv scales rows of P here
            if null_exists:
                scalef = 1 / np.sqrt(np.mean(Xr[:, rank:] ** 2))
                Xr[:, rank:] *= scalef
                P[rank:, :] *= scalef
        return dict(X=Xr, D=np.full(rank, scale ** 2), P=P, rank=rank, type=type)
    qr, qraux, qrank, _ = _blas_dqrdc2(X, tol)
    R = np.triu(qr[: min(qr.shape), :])
    if Rrank(R) < R.shape[1]:
        warnings.warn("smooth model matrix not full rank")
    Rt = R.T
    RSR = solve_triangular(Rt, solve_triangular(Rt, S.T, lower=True).T, lower=True)
    vals, vecs = r_eigen(RSR)
    if rank is None or rank < 1 or rank > S.shape[1]:
        rank = int(np.sum(vals > vals.max() * tol))
    null_exists = rank < p
    D = vals[:rank].copy()
    n = X.shape[0]
    Q = _blas_qy(qr, qraux, qrank, np.eye(n, p))
    Xn = Q @ vecs
    P = solve_triangular(R[:p, :p], vecs, lower=False)
    if type == 1:
        E = np.concatenate([np.sqrt(D), np.ones(p - D.shape[0])])
        P = P / E
        Xn = Xn / E
        D = D * 0 + 1
    if unit_fnorm:
        scale = 1 / np.sqrt(r_mean((Xn[:, :rank] ** 2).ravel(order="F")))
        Xn[:, :rank] *= scale
        P[:, :rank] *= scale
        D = D * scale ** 2
        if null_exists:
            scalef = 1 / np.sqrt(r_mean((Xn[:, rank:] ** 2).ravel(order="F")))
            Xn[:, rank:] *= scalef
            P[:, rank:] *= scalef
    return dict(X=Xn, D=D, P=P, rank=rank, type=type)


def _re_design(term, data, levels=None):
    """Model matrix of ``~ t1:t2:... - 1`` (all factors with indicator coding)."""
    n = None
    cols = None
    lev_out = {}
    for t in term:
        v = data[t]
        if isinstance(v, Factor):
            f = v if levels is None or t not in levels else v.recode(levels[t])
            lev_out[t] = list(f.levels)
            nl = f.nlevels
            M = np.zeros((len(f), nl))
            ok = f.codes >= 0
            M[np.flatnonzero(ok), f.codes[ok]] = 1.0
            M[~ok, :] = np.nan
        else:
            v = np.asarray(v)
            if v.dtype.kind == "b":  # R model.matrix treats logicals as factors
                f = as_factor(v) if levels is None or t not in levels else as_factor(v, levels=levels[t])
                lev_out[t] = list(f.levels)
                M = np.zeros((len(f), f.nlevels))
                ok = f.codes >= 0
                M[np.flatnonzero(ok), f.codes[ok]] = 1.0
            else:
                M = np.asarray(v, dtype=np.float64).reshape(-1, 1)
        if n is None:
            n = M.shape[0]
            cols = np.ones((n, 1))
        cols = (cols[:, :, None] * M[:, None, :]).reshape(n, -1, order="F")
    return cols, lev_out


@register_smooth("re")
class RandomEffect(Smooth):
    """Simple i.i.d. Gaussian random effect (``random.effect``)."""

    noterp = True

    @staticmethod
    def smooth_info(spec):
        spec.extra["tensor_possible"] = True
        return spec

    @classmethod
    def construct(cls, spec, data, knots):
        if spec.id is not None:
            raise ValueError("random effects don't work with ids.")
        obj = cls(spec)
        X, levels = _re_design(obj.term, data)
        obj.levels = levels
        obj.X = X
        obj.bs_dim = X.shape[1]
        xt = obj.xt if isinstance(obj.xt, dict) else {}
        if xt.get("S") is None:
            obj.S = [np.eye(obj.bs_dim)]
            obj.rank = [obj.bs_dim]
        else:
            Sx = xt["S"]
            obj.S = list(Sx) if isinstance(Sx, (list, tuple)) else [Sx]
            obj.S = [np.asarray(s_, dtype=np.float64) for s_ in obj.S]
            for s_ in obj.S:
                if s_.shape != (obj.bs_dim, obj.bs_dim):
                    raise ValueError("supplied S matrices are wrong diminsion")
            obj.rank = list(np.atleast_1d(xt.get("rank")))
        obj.null_space_dim = 0
        obj.C = np.zeros((0, X.shape[1]))
        obj.side_constrain = False
        obj.plot_me = True
        obj.te_ok = 2
        obj.random = True
        return obj

    def predict_matrix(self, data):
        X, _ = _re_design(self.term, data, self.levels)
        X[~np.isfinite(X)] = 0.0
        return X


@register_smooth("fs")
class FactorSmooth(Smooth):
    """Smooth-factor interaction (``fs.interaction``)."""

    @staticmethod
    def smooth_info(spec):
        spec.extra["tensor_possible"] = True
        return spec

    @classmethod
    def construct(cls, spec, data, knots):
        xt = spec.xt
        base_xt = xt
        if xt is None:
            base_bs = "tp"
        elif isinstance(xt, dict):
            base_bs = xt.get("bs", "tp")
        else:
            base_bs = xt[0] if isinstance(xt, (list, tuple)) else str(xt)
            base_xt = None
        fterm = None
        for t in spec.term:
            if isinstance(data.get(t), Factor):
                if fterm is None:
                    fterm = t
                else:
                    raise ValueError("fs smooths can only have one factor argument")
        if fterm is None:
            bspec = copy.deepcopy(spec)
            bspec.bs = base_bs
            bspec.xt = base_xt
            return get_smooth_class(base_bs).construct(bspec, data, knots)
        if len(spec.term) == 1:
            bspec = copy.deepcopy(spec)
            bspec.bs = "re"
            return RandomEffect.construct(bspec, data, knots)
        fac = data[fterm]
        bdata = {k: v for k, v in data.items() if k != fterm}
        bspec = copy.deepcopy(spec)
        bspec.term = [t for t in spec.term if t != fterm]
        bspec.dim = len(bspec.term)
        bspec.bs = base_bs
        bspec.xt = base_xt
        base = get_smooth_class(base_bs).construct(bspec, bdata, knots)
        if len(base.S) > 1:
            raise ValueError('"fs" smooth cannot use a multiply penalized basis (wrong basis in xt)')
        obj = cls(spec)
        obj.dim = base.dim  # R: dim is reduced to the non-factor terms
        obj.base_smooth = base
        rank0 = base.rank[0] if isinstance(base.rank, (list, tuple)) else int(base.rank)
        obj.base = dict(bs=base_bs, bs_dim=base.bs_dim, rank=rank0,
                        null_space_dim=base.null_space_dim, term=list(base.term))
        rp = nat_param(base.X, base.S[0], rank=rank0, type=1)
        null_d = base.X.shape[1] - rank0
        obj.P = rp["P"]
        obj.fterm = fterm
        if not isinstance(fac, Factor):
            warnings.warn("no factor supplied to fs smooth")
        obj.flev = list(fac.levels)
        nf = len(obj.flev)
        Xb = rp["X"]
        obj.Xb = Xb
        pb = Xb.shape[1]
        fs_ = fac.as_strings()
        X = np.zeros((Xb.shape[0], pb * nf))
        for i, lv in enumerate(obj.flev):
            X[:, i * pb:(i + 1) * pb] = Xb * (fs_ == lv).astype(np.float64)[:, None]
        obj.X = X
        dvec = np.concatenate([rp["D"], np.zeros(null_d)])
        S = [np.diag(np.tile(dvec, nf))]
        for i in range(null_d):
            um = np.zeros(pb)
            um[rank0 + i] = 1.0
            S.append(np.diag(np.tile(um, nf)))
        obj.S = S
        obj.bs_dim = X.shape[1]
        obj.te_ok = 0
        obj.rank = [rank0 * nf] + [nf] * null_d
        obj.side_constrain = False
        obj.null_space_dim = 0
        obj.C = np.zeros((0, X.shape[1]))
        obj.plot_me = True
        obj.df = base.df if base.df is not None else base.bs_dim
        return obj

    def predict_matrix(self, data):
        fac = data[self.fterm]
        bdata = {k: v for k, v in data.items() if k != self.fterm}
        Xb = self.base_smooth.predict_matrix(bdata) @ self.P
        fs_ = fac.as_strings() if isinstance(fac, Factor) else np.asarray(fac).astype(str)
        nf = len(self.flev)
        pb = Xb.shape[1]
        X = np.zeros((Xb.shape[0], pb * nf))
        for i, lv in enumerate(self.flev):
            X[:, i * pb:(i + 1) * pb] = Xb * (fs_ == lv).astype(np.float64)[:, None]
        return X
