"""Tensor product smooths ``te()`` and tensor product interactions ``ti()``.

Ports mgcv ``smooth.construct.tensor.smooth.spec``,
``Predict.matrix.tensor.smooth`` and ``XZKr`` (``smooth.r``), using
``tensor.prod.model.matrix``/``tensor.prod.penalties`` from
:mod:`purepymgcv.linalg.kron` (Wood, 2006, Biometrics 62:1025-1036).

Marginal bases are optionally re-parameterized (``np=TRUE``) so that their
coefficients are function values at evenly spaced points, marginal
penalties are scaled by their one norm, and for ``ti()`` the marginals are
constrained (sum to zero) before forming the product.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..formula.evaluate import Factor, r_seq_len_out
from ..linalg.kron import tensor_prod_model_matrix, tensor_prod_penalties
from ..linalg.lapack import svd
from .registry import Smooth, get_smooth_class, register_smooth
from .smoothcon import predict_mat, smooth_con

__all__ = ["TensorSmooth", "xzkr"]

_EPS = np.finfo(float).eps


def xzkr(X, m) -> np.ndarray:
    """mgcv ``XZKr``: transpose of X post-multiplied by the Kronecker product of
    sum-to-zero contrasts ``rbind(diag(m_i - 1), -1)`` and a final identity."""
    X = np.asarray(X, dtype=np.float64)
    n = X.shape[0]
    m = [int(v) for v in np.atleast_1d(m)]
    p = X.shape[1] // int(np.prod(m))
    v = X.reshape(-1, order="F")
    for mi in m:
        A = v.reshape((v.size // mi, mi), order="F")
        A = (A[:, : mi - 1] - A[:, [mi - 1]]).T
        v = A.reshape(-1, order="F")
    A = v.reshape((v.size // p, p), order="F").T
    v = A.reshape(-1, order="F")
    return v.reshape((v.size // n, n), order="F")


def _rank_of(sm) -> int:
    r = sm.rank
    if isinstance(r, (list, tuple, np.ndarray)):
        return int(np.atleast_1d(r)[0])
    return int(r)


def _unique_in_order(x):
    if isinstance(x, Factor):
        _, first = np.unique(x.codes, return_index=True)
        idx = np.sort(first)
        return x.take(idx)
    x = np.asarray(x)
    _, first = np.unique(x, return_index=True)
    return x[np.sort(first)]


@register_smooth("tensor", "tensor.inter")
class TensorSmooth(Smooth):
    """Tensor product smooth (``tensor.smooth``)."""

    @classmethod
    def construct(cls, spec, data, knots):
        obj = cls(spec)
        obj.bs_dim = None
        inter = bool(spec.inter)
        m = len(spec.margin)
        if inter:
            mc = [True] * m if spec.mc is None else [bool(v) for v in spec.mc]
            sparse_cons = [0] * m if spec.sparse_cons is None else list(spec.sparse_cons)
        else:
            mc = [False] * m
            sparse_cons = [0] * m
        obj.inter = inter
        obj.mc = mc
        obj.sparse_cons = sparse_cons
        obj.fx = list(spec.fx)
        obj.np = bool(spec.np)
        obj.plot_me = True
        Xm, Sm, d, r, nr = [], [], [], [], []
        C = None
        margins = []
        for i, ms in enumerate(spec.margin):
            dat = {t: data[t] for t in ms.term}
            knt = None
            if knots is not None:
                knt = {t: knots[t] for t in ms.term if t in knots and knots[t] is not None} or None
            if mc[i]:
                n_i = len(dat[ms.term[0]])
                mg = smooth_con(ms, dat, knt, absorb_cons=True, n=n_i, sparse_cons=sparse_cons[i])[0]
            else:
                mg = get_smooth_class(ms.bs).construct(ms, dat, knt)
                mg.rank = [int(v) for v in np.atleast_1d(mg.rank)]
            te_ok = getattr(mg, "te_ok", None)
            if te_ok is not None:
                if te_ok == 0:
                    raise ValueError("attempt to use unsuitable marginal smooth class")
                if te_ok == 2:
                    obj.plot_me = False
            if len(mg.S) > 1:
                raise ValueError("Sorry, tensor products of smooths with multiple penalties are not supported.")
            Xm.append(mg.X)
            Sm.append(mg.S[0])
            d.append(mg.S[0].shape[0])
            r.append(_rank_of(mg))
            nr.append(int(mg.null_space_dim))
            if not inter and mg.C is not None and isinstance(mg.C, np.ndarray) and mg.C.ndim == 2 \
                    and mg.C.shape[0] == 0:
                C = np.zeros((0, 0))
            margins.append(mg)
        XP = [None] * m
        if obj.np:
            for i in range(m):
                mg = margins[i]
                if mg.dim == 1 and not getattr(mg, "noterp", False):
                    x = data[mg.term[0]]
                    npar = mg.X.shape[1]
                    if isinstance(x, Factor):
                        knt = _unique_in_order(x)
                    else:
                        x = np.asarray(x, dtype=np.float64)
                        knt = r_seq_len_out(float(x.min()), float(x.max()), npar)
                    pd = {mg.term[0]: knt}
                    Xp = predict_mat(mg, pd) if mc[i] else mg.predict_matrix(pd)
                    u, s, vt = svd(Xp)
                    if s[npar - 1] / s[0] < _EPS ** 0.66:
                        XP[i] = None
                        warnings.warn("reparameterization unstable for margin: not done")
                    else:
                        XP[i] = vt.T @ (u.T / s[:, None])
                        mg.X = Xm[i] = Xm[i] @ XP[i]
                        Sm[i] = XP[i].T @ Sm[i] @ XP[i]
        D_exists = all(isinstance(getattr(mg, "D", None), list) and len(mg.D) > 0
                       and isinstance(mg.D[0], np.ndarray) for mg in margins)
        Dm = [mg.D[0] for mg in margins] if D_exists else None
        for i in range(m):
            snorm = float(np.max(np.sum(np.abs(Sm[i]), axis=0)))
            Sm[i] = Sm[i] / snorm
            margins[i].S = [Sm[i]]
            if D_exists:
                ssc = margins[i].S_scale
                if ssc is not None and len(ssc) > 0:
                    snorm = snorm * ssc[0]
                Dm[i] = Dm[i] / np.sqrt(snorm)
                margins[i].D = [Dm[i]]
        max_rank = int(np.prod(d))
        r = [int(round(max_rank * ri / di)) for ri, di in zip(r, d, strict=True)]
        X = tensor_prod_model_matrix(Xm)
        S = tensor_prod_penalties(Sm)
        D = tensor_prod_penalties(Dm) if D_exists else None
        for i in range(m - 1, -1, -1):
            if obj.fx[i]:
                del S[i]
                if D is not None:
                    del D[i]
                del r[i]
        if any(getattr(mg, "Ain", None) is not None for mg in margins) and not inter:
            raise NotImplementedError("marginal inequality constraints are not supported")
        if isinstance(margins[0].xt, dict) and margins[0].xt.get("dropu"):
            raise NotImplementedError("xt$dropu (reduced tensor products) is not supported")
        obj.X = X
        obj.S = S
        obj.D = D
        obj.side_constrain = not inter
        obj.C = np.zeros((0, 0)) if inter else C
        obj.df = X.shape[1]
        obj.null_space_dim = int(np.prod(nr))
        obj.rank = r
        obj.XP = XP
        obj.margin = margins
        for mg in margins:  # model matrices are not needed after setup
            mg.X = None
        return obj

    def predict_matrix(self, data):
        Xs = []
        for i, mg in enumerate(self.margin):
            dat = {t: data[t] for t in mg.term}
            n_i = len(dat[mg.term[0]])
            Xi = predict_mat(mg, dat, n=n_i) if self.mc[i] else mg.predict_matrix(dat)
            if self.XP[i] is not None:
                Xi = Xi @ self.XP[i]
            Xs.append(Xi)
        return tensor_prod_model_matrix(Xs)
