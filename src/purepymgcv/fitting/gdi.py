"""Derivatives of GAM smoothness selection criteria: port of mgcv ``gdi.c``
(``pls_fit1``, ``gdiPK``, ``ift1``, ``gdi1``, ``get_bSb``, ``pearson2``,
``get_ddetXWXpS``, ``get_trA2``, ``MLpenalty1``, ``Rinv`` and the
pivoting/dropping helpers).

The penalized least squares fit uses a pivoted QR of sqrt|W|X augmented by
the penalty square root, with exact handling of negative Newton weights, rank
truncation based on a well scaled penalty, and derivatives of the
coefficients obtained by the implicit function theorem (Wood, 2011, JRSSB).

Second derivative arrays are stored with one column per pair (m, k), k >= m,
in mgcv's packing order.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

from ..linalg.lapack import R_cond, pqr, qr_qy, qr_R, svd

__all__ = ["pls_fit1", "gdi1"]


def _fro(X) -> float:
    return float(np.sqrt(np.sum(X * X)))


def _pairs(M: int):
    return [(m, k) for m in range(M) for k in range(m, M)]


def _rinv(R: np.ndarray) -> np.ndarray:
    c = R.shape[1]
    return solve_triangular(np.triu(R[:c, :c]), np.eye(c), lower=False)


class _PMap:
    """P = R^{-1} (V) application helpers (``applyP``/``applyPt``)."""

    def __init__(self, R: np.ndarray, Vt: np.ndarray | None):
        self.R = np.triu(R)
        self.Vt = Vt

    def P(self, x):
        if self.Vt is not None:
            x = self.Vt.T @ x
        return solve_triangular(self.R, x, lower=False)

    def Pt(self, x):
        y = solve_triangular(self.R, x, lower=False, trans="T")
        if self.Vt is not None:
            y = self.Vt @ y
        return y


def _neg_svd(IQrows: np.ndarray, rank: int, n_neg: int):
    k = max(rank + 1, n_neg)
    IQ = np.zeros((k, rank))
    IQ[:n_neg, :] = IQrows
    _, d, Vt = svd(IQ)
    return d, Vt


# ------------------------------------------------------------------- pls_fit1


def pls_fit1(y, X, w, wy, E, Es, rank_tol, use_wy=False):
    """Port of ``pls_fit1``.

    Returns ``(beta, eta, penalty, ok)``; ``ok=False`` signals that X'WX+S was
    not positive definite (the caller then switches to Fisher weights).
    """
    n, q = X.shape
    rE = E.shape[0]
    rr = min(q, n)
    nr = rr + rE
    nz = max(n, nr)
    raw = np.sqrt(np.abs(w))
    neg = w < 0
    nind = np.flatnonzero(neg)
    z = np.zeros(nz)
    z[:n] = y * raw
    z[nind] = -z[nind]
    WX = np.asfortranarray(raw[:, None] * X)
    qrWX, tau, pivot = pqr(WX, overwrite=True)
    R1p = qr_R(qrWX, rows=rr)
    R1 = np.empty_like(R1p)
    R1[:, pivot] = R1p
    Rnorm = _fro(R1)
    Enorm = _fro(Es)
    Raug = np.vstack([R1 / Rnorm, Es / Enorm])
    qrR, tau1, pivot1 = pqr(Raug)
    rank = min(q, nr)
    while rank > 0 and rank_tol * R_cond(qrR, rank) > 1:
        rank -= 1
    n_drop = q - rank
    if n_drop:
        drop = np.sort(pivot1[rank:])
        R1 = np.delete(R1, drop, axis=1)
        E = np.delete(E, drop, axis=1)
    else:
        drop = np.zeros(0, dtype=np.int64)
    Raug = np.vstack([R1, E])
    qrR, tau1, pivot1 = pqr(Raug)
    Rr = np.triu(qrR[:rank, :rank])
    d = Vt = None
    if nind.size:
        Q = qr_qy(qrR, tau1, np.eye(nr, rank), k=rank)
        Q1 = np.zeros((n, rank))
        Q1[:rr, :] = Q[:rr, :]
        Q1 = qr_qy(qrWX, tau, Q1, k=rr)
        d, Vt = _neg_svd(Q1[nind, :], rank, nind.size)
        d = 1 - 2 * d * d
        if np.any(d < -rank_tol):
            return None, None, None, False
        d = np.where(d <= 0, 0.0, 1.0 / np.where(d <= 0, 1.0, d))
    beta_p = np.zeros(rank)
    eta = None
    penalty = 0.0
    work_q = None
    if not use_wy:
        zt = qr_qy(qrWX, tau, z[:n], transpose=True, k=rr)
        zz = np.zeros(nz)
        zz[:rank] = zt[:rank]
        zz2 = qr_qy(qrR, tau1, zz[:nr], transpose=True, k=rank)
        zz = np.zeros(nz)
        zz[:rank] = zz2[:rank]
        work_q = zz[:rank].copy()
        ytmp = zz[:rank].copy()
        if Vt is not None:
            t = d * (Vt @ zz[:rank])
            ytmp = Vt.T @ t
            zz[:rank] = ytmp
        zz3 = qr_qy(qrR, tau1, zz[:nr], k=rank)
        penalty = float(np.sum(zz3[rr:nr] ** 2))
        zfull = np.zeros(n)
        m = min(rank, n)
        zfull[:m] = zz3[:m]
        zfull = qr_qy(qrWX, tau, zfull, k=rr)
        with np.errstate(divide="ignore", invalid="ignore"):
            eta = zfull / raw
        beta_p = ytmp
    work = X.T @ wy
    if n_drop:
        work = np.delete(work, drop)
    work = work[pivot1]
    if not use_wy:
        t = Rr.T @ work_q - work
        if np.sum(t * t) > rank_tol * np.sum(work * work):
            use_wy = True
    if use_wy:
        zr = solve_triangular(Rr, work, lower=False, trans="T")
        if Vt is not None:
            zr = Vt.T @ (d * (Vt @ zr))
        beta_p = zr
    coef_p = solve_triangular(Rr, beta_p, lower=False)
    keep = np.setdiff1d(np.arange(q), drop) if n_drop else np.arange(q)
    beta = np.zeros(q)
    beta[keep[pivot1[:rank]]] = coef_p
    if use_wy:
        eta = X @ beta
        Eb = E @ beta[keep]
        penalty = float(np.sum(Eb * Eb))
    return beta, eta, penalty, True


# ---------------------------------------------------------------------- gdiPK


def _gdiPK(X, E, Es, rS, z, raw, nind, Mp, rank_tol, deriv2, REML):
    n, q = X.shape
    Enrow = E.shape[0]
    neg_w = nind.size
    zz = z * raw
    zz[nind] = -zz[nind]
    WX = np.asfortranarray(raw[:, None] * X)
    qrWX, tau, pivot = pqr(WX, overwrite=True)
    rr = min(q, n)
    R1p = qr_R(qrWX, rows=rr)
    R1 = np.empty_like(R1p)
    R1[:, pivot] = R1p
    Rnorm = _fro(R1)
    Enorm = _fro(Es)
    nr = rr + Enrow
    qrR, tau1, pivot1 = pqr(np.vstack([R1 / Rnorm, Es / Enorm]))
    rank = min(q, nr)
    while rank > 0 and rank_tol * R_cond(qrR, rank) > 1:
        rank -= 1
    nulli = -np.ones(q)
    nulli[q - Mp:] = 1.0
    n_drop = q - rank
    drop = np.sort(pivot1[rank:]) if n_drop else np.zeros(0, dtype=np.int64)
    if n_drop:
        R1 = np.delete(R1, drop, axis=1)
        E = np.delete(E, drop, axis=1)
        X = np.delete(X, drop, axis=1)
        rS = [np.delete(r, drop, axis=0) for r in rS]
        nulli = np.delete(nulli, drop)
    qrR, tau1, pivot1 = pqr(np.vstack([R1, E]))
    nulli = nulli[pivot1]
    dev_hess = None
    if deriv2:
        R1p = R1[:, pivot1]
        dev_hess = R1p.T @ R1p
    Q = qr_qy(qrR, tau1, np.eye(nr, rank), k=rank)
    Q1 = np.zeros((n, rank))
    m = min(rr, n)
    Q1[:m, :] = Q[:m, :]
    Q1 = qr_qy(qrWX, tau, Q1, k=rr)
    Rup = np.triu(qrR[:rank, :rank])
    Ri = _rinv(Rup)
    ldetI2D = 0.0
    Vt = None
    if neg_w:
        d, Vt = _neg_svd(Q1[nind, :], rank, neg_w)
        if deriv2:
            DVtR = d[:, None] * (Vt @ Rup)
            dev_hess = dev_hess - 2 * (DVtR.T @ DVtR)
        dd = 1 - 2 * d * d
        pos = dd > 0
        ldetI2D = float(np.sum(np.log(dd[pos])))
        wk = np.where(pos, np.sqrt(np.where(pos, dd, 1.0)), 0.0)
        dinv = np.where(pos, 1.0 / np.where(pos, wk, 1.0), 0.0)
        Rh = wk[:, None] * (Vt @ Rup)
        Vt = dinv[:, None] * Vt
        P = Ri @ Vt.T
        K = Q1 @ Vt.T
    else:
        K = Q1
        P = Ri
        Rh = Rup
    ldetXWXS = 0.0
    if REML > 0:
        ldetXWXS = 2 * float(np.sum(np.log(np.abs(np.diag(Rup))))) + ldetI2D
    rS = [r[pivot1] for r in rS]
    E = E[:, pivot1]
    X = np.asfortranarray(X[:, pivot1])
    pm = _PMap(Rup, Vt)
    Ktz = K.T @ zz
    Q1tz = Q1.T @ zz
    Wz = raw * raw * z
    Wz[nind] = -Wz[nind]
    XtWz = X.T @ Wz
    t = Rup.T @ Q1tz - XtWz
    if np.sum(t * t) > rank_tol * np.sum(XtWz * XtWz):
        PKtz = pm.P(pm.Pt(XtWz))
    else:
        PKtz = pm.P(Ktz)
    return dict(R=qrR, Rup=Rup, Rh=Rh, nulli=nulli, dev_hess=dev_hess, P=P, K=K, Vt=Vt,
                PKtz=PKtz, Q1=Q1, pivot1=pivot1, drop=drop, rank=rank, n_drop=n_drop,
                ldetXWXS=ldetXWXS, X=X, E=E, rS=rS, pm=pm, nr=nr)


# ------------------------------------------------------------------------ ift


def _ift1(pm: _PMap, X, rS, beta, sp, dwdeta, deriv2):
    M = len(sp)
    r = beta.shape[0]
    n = X.shape[0]
    b1 = np.zeros((r, M))
    for i in range(M):
        Skb = rS[i] @ (rS[i].T @ beta) * (-sp[i])
        b1[:, i] = pm.P(pm.Pt(Skb))
    eta1 = X @ b1
    b2 = eta2 = None
    if deriv2:
        pairs = _pairs(M)
        b2 = np.zeros((r, len(pairs)))
        for c, (i, k) in enumerate(pairs):
            f = -eta1[:, i] * eta1[:, k] * dwdeta
            Skb = X.T @ f
            Skb += -sp[i] * (rS[i] @ (rS[i].T @ b1[:, k]))
            Skb += -sp[k] * (rS[k] @ (rS[k].T @ b1[:, i]))
            col = pm.P(pm.Pt(Skb))
            if i == k:
                col = col + b1[:, i]
            b2[:, c] = col
        eta2 = X @ b2
    _ = n
    return b1, b2, eta1, eta2


# ---------------------------------------------------------------- components


def _get_bSb(sp, E, rS, beta, b1, b2, deriv):
    M = len(sp)
    Sb = E.T @ (E @ beta)
    bSb = float(beta @ Sb)
    if deriv <= 0:
        return bSb, None, None
    Skb = np.zeros((beta.shape[0], M))
    bSb1 = np.zeros(M)
    for i in range(M):
        Skb[:, i] = rS[i] @ ((rS[i].T @ beta) * sp[i])
        bSb1[i] = float(beta @ Skb[:, i])
    bSb2 = np.zeros((M, M))
    if deriv > 1:
        pairs = _pairs(M)
        c = 0
        for m in range(M):
            Sbm = E.T @ (E @ b1[:, m])
            for k in range(m, M):
                v = 2 * float(b2[:, c] @ Sb)
                v += 2 * float(b1[:, k] @ Sbm)
                v += 2 * float(b1[:, m] @ Skb[:, k])
                v += 2 * float(b1[:, k] @ Skb[:, m])
                if k == m:
                    v += bSb1[k]
                bSb2[k, m] = bSb2[m, k] = v
                c += 1
        _ = pairs
    bSb1 = bSb1 + 2 * (b1.T @ Sb)
    return bSb, bSb1, bSb2


def _pearson2(y, mu, V, V1, V2, g1, g2, pw, eta1, eta2, M, deriv, deriv2):
    resid = y - mu
    xx = resid * pw / V
    P = float(np.sum(xx * resid))
    P1 = P2 = None
    if deriv:
        Pe1 = -xx * (2 + resid * V1) / g1
        P1 = (Pe1[:, None] * eta1).sum(axis=0)
        if deriv2:
            Pe2 = -Pe1 * g2 / g1 + (2 * pw / V + 2 * xx * V1 - Pe1 * V1 * g1
                                     - xx * resid * (V2 - V1 * V1)) / (g1 * g1)
            P2 = np.zeros((M, M))
            for c, (m, k) in enumerate(_pairs(M)):
                v = float(np.sum(Pe1 * eta2[:, c] + Pe2 * (eta1[:, m] * eta1[:, k])))
                P2[k, m] = P2[m, k] = v
    return P, P1, P2


def _get_ddetXWXpS(P, K, sp, rS, Tk, Tkm, deriv, M0=0):
    """Derivatives of log|X'WX + S| (``get_ddetXWXpS``)."""
    M = len(sp)
    Mtot = M0 + M
    if not deriv:
        return None, None
    diagKKt = np.sum(K * K, axis=1)
    det1 = Tk.T @ diagKKt
    deriv2 = deriv == 2
    KtTK = None
    if deriv2:
        KtTK = [K.T @ (Tk[:, k][:, None] * K) for k in range(Mtot)]
    trPtSP = np.zeros(M)
    PtSP = []
    for m in range(M):
        PtrSm = P.T @ rS[m]
        trPtSP[m] = sp[m] * float(np.sum(PtrSm * PtrSm))
        det1[m + M0] += trPtSP[m]
        if deriv2:
            PtSP.append(PtrSm @ PtrSm.T)
    det2 = None
    if deriv2:
        det2 = np.zeros((Mtot, Mtot))
        c = 0
        for m in range(Mtot):
            for k in range(m, Mtot):
                v = float(Tkm[:, c] @ diagKKt)
                v -= float(np.sum(KtTK[k] * KtTK[m]))
                if k >= M0 and k == m:
                    v += trPtSP[m - M0]
                if m >= M0:
                    v -= sp[m - M0] * float(np.sum(KtTK[k] * PtSP[m - M0]))
                if k >= M0:
                    v -= sp[k - M0] * float(np.sum(KtTK[m] * PtSP[k - M0]))
                if k >= M0 and m >= M0:
                    v -= sp[m - M0] * sp[k - M0] * float(np.sum(PtSP[k - M0] * PtSP[m - M0]))
                det2[k, m] = det2[m, k] = v
                c += 1
    return det1, det2


def _get_trA2(P, K, sp, rS, Tk, Tkm, w, deriv):
    """tr(A) and derivatives (``get_trA2``)."""
    M = len(sp)
    Ip = np.where(w < 0, -1.0, 1.0)
    neg_w = bool(np.any(w < 0))
    diagKKt = np.sum(K * K, axis=1)
    trA = float(np.sum(Ip * diagKKt)) if neg_w else float(np.sum(diagKKt))
    if not deriv:
        return trA, None, None
    deriv2 = deriv == 2
    KtK = K.T @ (Ip[:, None] * K)
    KKtK = K @ KtK
    diagKKtKKt = np.sum(KKtK * K, axis=1)
    if deriv2:
        KtTK = [K.T @ (Tk[:, k][:, None] * K) for k in range(M)]
        KtTKKtK = [KtTK[k] @ KtK for k in range(M)]
    trA1 = Tk.T @ diagKKt - Tk.T @ diagKKtKKt
    trA2 = np.zeros((M, M))
    if deriv2:
        dd = diagKKt - diagKKtKKt
        for c, (m, k) in enumerate(_pairs(M)):
            v = float(Tkm[:, c] @ dd)
            v -= 2 * float(np.sum(KtTK[k] * KtTK[m]))
            v += 2 * float(np.sum(KtTK[k] * KtTKKtK[m]))
            trA2[k, m] = trA2[m, k] = v
    diagKPtSPKt = np.zeros((K.shape[0], M))
    diagKPtSPKtKKt = np.zeros((K.shape[0], M)) if deriv2 else None
    PtSP = []
    PtSPKtK = []
    for m in range(M):
        PtrSm = P.T @ rS[m]
        KPtrSm = K @ PtrSm
        if deriv2:
            KtKPtrSm = KtK @ PtrSm
            PtSP.append(PtrSm @ PtrSm.T)
            KKtKPtrSm = KKtK @ PtrSm
            PtSPKtK.append(PtrSm @ KtKPtrSm.T)
            diagKPtSPKtKKt[:, m] = np.sum(KPtrSm * KKtKPtrSm, axis=1)
        diagKPtSPKt[:, m] = np.sum(KPtrSm * KPtrSm, axis=1)
        if neg_w:
            xx = sp[m] * float(diagKPtSPKt[:, m] @ Ip)
        else:
            xx = sp[m] * float(np.sum(diagKPtSPKt[:, m]))
        trA1[m] -= xx
        if deriv2:
            trA2[m, m] -= xx
    if deriv2:
        for m in range(M):
            for k in range(m, M):
                v = 2 * sp[m] * float(diagKPtSPKtKKt[:, m] @ Tk[:, k])
                v += 2 * sp[k] * float(diagKPtSPKtKKt[:, k] @ Tk[:, m])
                v -= sp[m] * float(diagKPtSPKt[:, m] @ Tk[:, k])
                v -= sp[k] * float(diagKPtSPKt[:, k] @ Tk[:, m])
                v += 2 * sp[k] * sp[m] * float(np.sum(PtSP[m] * PtSPKtK[k]))
                trA2[k, m] += v
                if k != m:
                    trA2[m, k] = trA2[k, m]
    return trA, trA1, trA2


def _ml_penalty1(Tk, Tkm, nulli, R, Q, nind, sp, rS, rank_tol, deriv, M0=0):
    """ML version of log|X'WX+S| restricted to the penalty range space (``MLpenalty1``)."""
    q = R.shape[0]
    drop = np.flatnonzero(nulli > 0)
    RU1 = np.delete(np.triu(R[:q, :q]), drop, axis=1)
    qM = RU1.shape[1]
    qrU, tauU, pivU = pqr(RU1)
    Ri = _rinv(qrU[:qM, :qM])
    Qb = qr_qy(qrU, tauU, np.eye(q, qM), k=qM)
    ldetI2D = 0.0
    if nind.size:
        IQrows = Q[nind, :]
        k = max(q + 1, nind.size)
        IQ = np.zeros((k, q))
        IQ[: nind.size] = IQrows
        IQQ = IQ @ Qb
        _, d, Vt = svd(IQQ)
        d = 1 - 2 * d * d
        pos = d > 0
        ldetI2D = float(np.sum(np.log(d[pos])))
        d = np.where(pos, 1.0 / np.sqrt(np.where(pos, d, 1.0)), 0.0)
        Vt = d[:, None] * Vt
        P = Ri @ Vt.T
        K = Q @ (Qb @ Vt.T)
    else:
        P = Ri
        K = Q @ Qb
    ldet = 2 * float(np.sum(np.log(np.abs(np.diag(qrU)[:qM])))) + ldetI2D
    rS = [np.delete(r, drop, axis=0)[pivU] for r in rS]
    det1 = det2 = None
    if deriv:
        det1, det2 = _get_ddetXWXpS(P, K, sp, rS, Tk, Tkm, deriv, M0)
    _ = rank_tol
    return ldet, det1, det2


# ----------------------------------------------------------------------- gdi1


def gdi1(X, E, Es, rS, sp, z, w, wf, alpha, mu, y, p_weights, g1, g2, g3, g4, V0, V1, V2, V3,
         rank_tol, deriv, REML, fisher, Mp):
    """Port of ``gdi1`` (link and variance derivatives as ratios, see mgcv).

    Returns a dict with the mgcv output names (beta, b1, w1, D1, D2, P0, P1,
    P2, trA, trA1, trA2, rV, reml_penalty, bSb, rank, K, dVkk).
    """
    n, q = X.shape
    M = len(sp)
    deriv2 = deriv == 2
    raw = np.sqrt(np.abs(w))
    nind = np.flatnonzero(w < 0)
    pk = _gdiPK(np.asarray(X, dtype=float), np.array(E, dtype=float), Es,  # X is not modified
                [np.asarray(r, dtype=float) for r in rS], z, raw, nind, Mp, rank_tol, deriv2, REML)
    rank = pk["rank"]
    Xp = pk["X"]
    rSp = pk["rS"]
    pm = pk["pm"]
    b1 = b2 = eta1 = eta2 = None
    D1 = np.zeros(M)
    D2 = np.zeros((M, M))
    Tk = Tkm = Tfk = Tfkm = None
    w1 = None
    dVkk = np.zeros((M, M))
    if deriv:
        if fisher:
            a1 = -w * (V1 + 2 * g2) / g1
            a2 = a1 * (a1 / w - g2 / g1) - w * (V2 - V1 * V1 + 2 * g3 - 2 * g2 * g2) / (g1 * g1)
        else:
            xx = V2 - V1 * V1 + g3 - g2 * g2
            alpha1 = (-(V1 + g2) + (y - mu) * xx) / alpha
            alpha2 = (-2 * xx + (y - mu) * (V3 - 3 * V1 * V2 + 2 * V1 ** 3 + g4 - 3 * g3 * g2
                                             + 2 * g2 ** 3)) / alpha
            a1 = w * (alpha1 - V1 - 2 * g2) / g1
            a2 = a1 * (a1 / w - g2 / g1) - w * (alpha1 * alpha1 - alpha2 + V2 - V1 * V1
                                                + 2 * g3 - 2 * g2 * g2) / (g1 * g1)
            if not REML:
                af1 = -wf * (V1 + 2 * g2) / g1
                af2 = af1 * (af1 / wf - g2 / g1) - wf * (V2 - V1 * V1 + 2 * g3
                                                         - 2 * g2 * g2) / (g1 * g1)
        v1 = -2 * p_weights * (y - mu) / (V0 * g1)
        dev_grad = Xp.T @ v1
        dev_hess = pk["dev_hess"] * 2.0 if deriv2 else None
        b1, b2, eta1, eta2 = _ift1(pm, Xp, rSp, pk["PKtz"], sp, a1, deriv2)
        if M > 0:
            RB = pk["Rh"] @ b1
            dVkk = RB.T @ RB
        w1 = a1[:, None] * eta1
        pairs = _pairs(M)
        w2 = None
        if deriv2:
            w2 = a1[:, None] * eta2
            for c, (m, k) in enumerate(pairs):
                w2[:, c] += a2 * eta1[:, m] * eta1[:, k]
        wi = 1.0 / np.abs(w)
        Tk = wi[:, None] * w1
        Tkm = wi[:, None] * w2 if deriv2 else None
        if not REML and not fisher:
            w1 = af1[:, None] * eta1
            if deriv2:
                w2 = af1[:, None] * eta2
                for c, (m, k) in enumerate(pairs):
                    w2[:, c] += af2 * eta1[:, m] * eta1[:, k]
            wi = 1.0 / wf
            Tfk = wi[:, None] * w1
            Tfkm = wi[:, None] * w2 if deriv2 else None
        D1 = b1.T @ dev_grad
        if deriv2:
            D2 = b1.T @ dev_hess @ b1
            for c, (m, k) in enumerate(pairs):
                D2[k, m] += float(dev_grad @ b2[:, c])
                D2[m, k] = D2[k, m]
    bSb = 0.0
    if REML:
        bSb, bSb1, bSb2 = _get_bSb(sp, pk["E"], rSp, pk["PKtz"], b1, b2, deriv)
        if deriv:
            D1 = D1 + bSb1
            if deriv2:
                D2 = D2 + bSb2
    P0, P1, P2 = _pearson2(y, mu, V0, V1, V2, g1, g2, p_weights, eta1, eta2, M, deriv, deriv2)
    if REML:
        j = n - Mp
        P0 /= j
        if deriv:
            P1 = P1 / j
            if deriv2:
                P2 = P2 / j
    drop = pk["drop"]
    pivot1 = pk["pivot1"]
    keep = np.setdiff1d(np.arange(q), drop) if pk["n_drop"] else np.arange(q)
    full_idx = keep[pivot1[:rank]]
    b1_full = None
    if deriv:
        b1_full = np.zeros((q, M))
        b1_full[full_idx, :] = b1
    beta = np.zeros(q)
    beta[full_idx] = pk["PKtz"]
    trA1 = np.zeros(M)
    trA2 = np.zeros((M, M))
    reml_penalty = 0.0
    if REML > 0:
        reml_penalty = pk["ldetXWXS"]
        if deriv:
            trA1, d2 = _get_ddetXWXpS(pk["P"], pk["K"], sp, rSp, Tk, Tkm, deriv)
            if d2 is not None:
                trA2 = d2
    elif REML < 0:
        reml_penalty, t1, t2 = _ml_penalty1(Tk, Tkm, pk["nulli"], pk["Rup"], pk["Q1"], nind, sp,
                                            rSp, rank_tol, deriv)
        if deriv:
            trA1 = t1
            if t2 is not None:
                trA2 = t2
    if fisher:
        Pt, Kt, wfx = pk["P"], pk["K"], w
        Tfk, Tfkm = Tk, Tkm
        piv2 = None
    else:
        Ep = pk["E"]
        WX2 = np.vstack([np.sqrt(wf)[:, None] * Xp, Ep])
        qr2, tau2, piv2 = pqr(WX2)
        Pt = _rinv(qr2[:rank, :rank])
        Q = qr_qy(qr2, tau2, np.eye(WX2.shape[0], rank), k=rank)
        Kt = Q[:n, :]
        wfx = wf
        if deriv:
            rSp = [r[piv2] for r in rSp]
    trA, t1, t2 = _get_trA2(Pt, Kt, sp, rSp, Tfk, Tfkm, wfx, 0 if REML else deriv)
    if not REML and deriv:
        trA1 = t1
        if t2 is not None:
            trA2 = t2
    if piv2 is not None:
        Pu = np.empty_like(Pt)
        Pu[piv2, :] = Pt
        Pt = Pu
    rV = np.zeros((q, q))
    rV[full_idx, :rank] = Pt
    Kout = np.zeros((n, q))
    Kout[:, :rank] = Kt
    return dict(beta=beta, b1=b1_full, w1=w1, D1=D1, D2=D2, P0=P0, P1=P1, P2=P2, trA=trA,
                trA1=trA1, trA2=trA2, rV=rV, reml_penalty=reml_penalty, bSb=bSb, rank=rank,
                K=Kout, dVkk=dVkk)
