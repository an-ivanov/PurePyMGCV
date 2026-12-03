"""Identifiability side constraints for nested smooths: ports of mgcv
``gam.side``, ``fixDependence`` and ``augment.smX`` (``mgcv.r``).

When smooths share covariates (e.g. ``s(x) + s(z) + s(x, z)``), columns of the
higher dimensional smooths that are linearly dependent on the lower
dimensional ones (and the intercept) are deleted, with dependence judged on
model matrices augmented with square root penalties.
"""

from __future__ import annotations

import warnings

import numpy as np

from ..linalg.lapack import mroot, pqr, qr_qy, qr_R, r_eigen
from ..linalg.linpack import LinpackQR

__all__ = ["gam_side", "fix_dependence"]

_EPS = np.finfo(float).eps


def fix_dependence(X1, X2, tol=_EPS ** 0.5, rank_def=0, strict=False):
    """Columns (0-based) of X2 to delete so that [X1, X2] has full column rank."""
    qr1, tau1, piv1 = pqr(X1)
    R11 = abs(qr1[0, 0])
    r = X1.shape[1]
    n = X1.shape[0]
    if strict:
        QtX2 = qr_qy(qr1, tau1, X2, transpose=True)
        QtX2[r:, :] = 0.0
        mdiff = np.mean(np.abs(X2 - qr_qy(qr1, tau1, QtX2)), axis=0)
        if rank_def > 0:
            from scipy.stats import rankdata

            ind = np.flatnonzero(rankdata(mdiff) <= rank_def)
        else:
            ind = np.flatnonzero(mdiff < R11 * tol)
        return ind if ind.size else None
    QtX2 = qr_qy(qr1, tau1, X2, transpose=True)[r:n, :]
    qr2, tau2, piv2 = pqr(QtX2)
    R = qr_R(qr2, rows=min(QtX2.shape))
    r0 = r = R.shape[0]
    if 0 < rank_def <= R.shape[0]:
        r0 = r - rank_def
    else:
        while r0 > 0 and np.mean(np.abs(R[r0 - 1 : r, r0 - 1 : r])) < R11 * tol:
            r0 -= 1
    r0 += 1
    if r0 > r:
        return None
    return piv2[r0 - 1 : r]


def _augment_smX(sm, nobs, np_, nc):
    ns = len(sm.S)
    nco = sm.C.shape[0] if (sm.C is not None and isinstance(sm.C, np.ndarray) and sm.C.ndim == 2) else 0
    if ns == 0 and nc == 0:
        return np.vstack([sm.X, np.zeros((np_, sm.X.shape[1]))])
    X = np.vstack([sm.X, np.zeros((np_ + nc, sm.X.shape[1]))])
    if ns:
        ind = np.mean(np.abs(sm.S[0]), axis=0) != 0
        sqrmaX = np.mean(np.abs(sm.X[:, ind])) ** 2
        alpha = sqrmaX / np.mean(np.abs(sm.S[0][np.ix_(ind, ind)]))
        St = sm.S[0] * alpha
        for i in range(1, ns):
            ind = np.mean(np.abs(sm.S[i]), axis=0) != 0
            alpha = sqrmaX / np.mean(np.abs(sm.S[i][np.ix_(ind, ind)]))
            St = St + sm.S[i] * alpha
        rS = mroot(St, rank=St.shape[1])
        X[nobs + sm._p_ind, :] = rS.T
    if nco:
        Cn = sm.C / np.max(np.sum(np.abs(sm.C), axis=0))
        X[nobs + np_ : nobs + np_ + nco, :] = Cn
    return X


def gam_side(sm: list, Xp: np.ndarray, tol=_EPS ** 0.5, with_pen=True) -> list:
    """Port of mgcv ``gam.side``; modifies and returns the list of smooths."""
    m = len(sm)
    if m == 0:
        return sm
    if not with_pen:
        with_pen = Xp.shape[0] < Xp.shape[1] + sum(s.X.shape[1] for s in sm)
    v_names = []
    max_dim = 1
    for s in sm:
        vn = list(s.term)
        if s.by != "NA":
            vn = [v + s.by for v in vn]
        if s.by_level is not None:
            vn = [v + s.by_level for v in vn]
        s._vn = vn
        v_names.extend(vn)
        max_dim = max(max_dim, s.dim)
    lv = len(v_names)
    uv = list(dict.fromkeys(v_names))
    if lv == len(uv):
        for s in sm:
            del s._vn
        return sm
    intercept = False
    if Xp.shape[1]:
        sds = np.std(Xp, axis=0, ddof=1) if Xp.shape[0] > 1 else np.zeros(Xp.shape[1])
        if np.sum(sds < _EPS ** 0.75) > 0:
            intercept = True
        else:
            f = np.ones(Xp.shape[0])
            q = LinpackQR(Xp)
            qtf = q.qty(f)
            qtf[q.rank:] = 0
            ff = q.qy(qtf)
            if np.max(np.abs(ff - f)) < _EPS ** 0.75:
                intercept = True
    sm_id = {v: [] for v in uv}
    for d in range(1, max_dim + 1):
        for i, s in enumerate(sm):
            if s.dim == d and s.side_constrain:
                for j in range(d):
                    sm_id[s._vn[j]].append(i)
    if max_dim == 1:
        warnings.warn("model has repeated 1-d smooths of same variable.")
    nc = 0
    if with_pen:
        k = 0
        for s in sm:
            k1 = k + s.X.shape[1]
            s._p_ind = np.arange(k, k1)
            k = k1
            if s.C is not None and isinstance(s.C, np.ndarray) and s.C.ndim == 2:
                nc = max(s.C.shape[0], nc)
        np_ = k
    nobs = sm[0].X.shape[0]
    Xa = {}
    for d in range(1, max_dim + 1):
        for i, s in enumerate(sm):
            if not (s.dim == d and s.side_constrain):
                continue
            if with_pen:
                X1 = np.zeros((nobs + np_ + nc, 1 if intercept else 0))
                if intercept:
                    X1[:nobs, 0] = 1.0
            else:
                X1 = np.ones((nobs, int(intercept)))
            comp = []
            for j in range(d):
                b = sm_id[s._vn[j]]
                kpos = b.index(i)
                for l in range(kpos):
                    if b[l] not in comp:
                        comp.append(b[l])
                        if with_pen:
                            if b[l] not in Xa:
                                Xa[b[l]] = _augment_smX(sm[b[l]], nobs, np_, nc)
                            X1 = np.hstack([X1, Xa[b[l]]])
                        else:
                            X1 = np.hstack([X1, sm[b[l]].X])
            if X1.shape[1] == int(intercept):
                ind = None
            else:
                if with_pen:
                    if i not in Xa:
                        Xa[i] = _augment_smX(s, nobs, np_, nc)
                    ind = fix_dependence(X1, Xa[i], tol=tol)
                else:
                    ind = fix_dependence(X1, s.X, tol=tol)
            if ind is not None:
                ind = np.asarray(ind)
                s.X = np.delete(s.X, ind, axis=1)
                nsmS = len(s.S)
                ranks = list(s.rank)
                S_scale = list(s.S_scale)
                for jj in range(nsmS - 1, -1, -1):
                    Sj = np.delete(np.delete(s.S[jj], ind, axis=0), ind, axis=1)
                    s.S[jj] = Sj
                    rank = 0 if not np.any(Sj != 0) else LinpackQR(Sj, tol=tol).rank
                    ranks[jj] = rank
                    if rank == 0:
                        del ranks[jj]
                        del s.S[jj]
                        del S_scale[jj]
                        if s.L is not None:
                            s.L = np.delete(s.L, jj, axis=0)
                s.rank = ranks
                s.S_scale = S_scale
                mi = len(s.S)
                if mi > 0:
                    St = s.S[0] / np.linalg.norm(s.S[0], "fro")
                    if mi > 1:
                        for jj in range(mi):
                            St = St + s.S[jj] / np.linalg.norm(s.S[jj], "fro")
                    ev = r_eigen(St)[0]
                    s.null_space_dim = int(np.sum(ev < ev.max() * _EPS ** 0.75))
                if s.C is not None and isinstance(s.C, np.ndarray) and s.C.ndim == 2:
                    s.C = np.delete(s.C, ind, axis=1)
                if s.L is not None:
                    keep = np.sum(s.L != 0, axis=0) != 0
                    s.L = s.L[:, keep]
                s.df = s.X.shape[1]
                ind0 = [] if s.del_index is None else list(s.del_index)
                s.del_index = np.asarray(ind0 + list(ind), dtype=np.int64)
                if s.Xp is not None:
                    raise NotImplementedError("prediction constraints with side conditions")
    for s in sm:
        if hasattr(s, "_vn"):
            del s._vn
        if hasattr(s, "_p_ind"):
            del s._p_ind
    return sm
