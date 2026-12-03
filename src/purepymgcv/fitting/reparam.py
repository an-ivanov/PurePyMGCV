"""Stable penalty re-parameterization and penalty space utilities.

Ports: mgcv ``gam.reparam`` (``gam.fit3.r``) with its C engine
``get_stableS`` and ``qr_ldet_inv`` (``gdi.c``), ``totalPenalty``,
``totalPenaltySpace`` and ``mini.roots`` (``gam.fit3.r``).

``gam_reparam`` finds an orthogonal similarity transform of the total penalty
S = sum_i lambda_i S_i that avoids "dominant machine zero leakage" between
penalty components, and evaluates log|S|+ with derivatives w.r.t. the log
smoothing parameters (Wood, 2011, JRSSB 73(1), Appendix B).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_triangular

from ..linalg.lapack import mroot, pqr, qr_qy, r_eigen, symeig

__all__ = ["gam_reparam", "get_stableS", "total_penalty", "total_penalty_space", "mini_roots"]

_EPS = np.finfo(float).eps


def qr_ldet_inv(X: np.ndarray, get_inv: bool):
    """log|X| and (optionally) X^{-1} by pivoted QR (``qr_ldet_inv``)."""
    r = X.shape[0]
    qr, tau, piv = pqr(X)
    d = np.abs(np.diag(qr))
    ldet = float(np.sum(np.log(d)))
    Xi = None
    if get_inv:
        Qt = qr_qy(qr, tau, np.eye(r), transpose=True)
        Xi_p = solve_triangular(np.triu(qr), Qt, lower=False)
        Xi = np.empty_like(Xi_p)
        Xi[piv, :] = Xi_p  # unpivot rows
    return ldet, Xi


def get_stableS(sp, rS: list, deriv: int, d_tol: float, r_tol: float, fixed_penalty: bool):
    """Port of ``get_stableS``.

    ``rS`` holds the q x ncol_i square roots (plus the fixed penalty root last
    if ``fixed_penalty``). Returns ``(S, Qf, rS_new, det, det1, det2)``.
    """
    M = len(sp)
    q = rS[0].shape[0]
    rS = [np.array(r, dtype=np.float64, copy=True) for r in rS]
    if fixed_penalty:
        Mf = M + 1
        spf = np.concatenate([np.asarray(sp, dtype=float), [1.0]])
    else:
        Mf = M
        spf = np.asarray(sp, dtype=float)
    Si = [rS[i] @ rS[i].T for i in range(Mf)]
    K = 0
    Q = q
    gamma = np.ones(Mf, dtype=bool)
    frob = np.zeros(Mf)
    S = np.zeros((q, q))
    Qf = np.zeros((q, q))
    it = 0
    while True:
        it += 1
        max_frob = 0.0
        for i in range(Mf):
            if gamma[i]:
                frob[i] = np.sqrt(np.sum(Si[i] * Si[i]))
                if frob[i] * spf[i] > max_frob:
                    max_frob = frob[i] * spf[i]
        alpha = np.zeros(Mf, dtype=bool)
        gamma1 = np.zeros(Mf, dtype=bool)
        for i in range(Mf):
            if gamma[i]:
                if frob[i] * spf[i] > max_frob * d_tol:
                    alpha[i] = True
                else:
                    gamma1[i] = True
        n_gamma1 = int(gamma1.sum())
        if n_gamma1:
            Sb = np.zeros((Q, Q))
            for i in range(Mf):
                if alpha[i]:
                    Sb += Si[i] / frob[i]
            ev = symeig(Sb, vectors=False)[0]  # ascending
            r = 1
            while r < Q and ev[Q - r - 1] > ev[Q - 1] * r_tol:
                r += 1
        else:
            r = Q
        if Q == r:
            if it == 1:
                for i in range(Mf):
                    S += Si[i] * spf[i]
                Qf = np.eye(q)
            break
        Sb = np.zeros((Q, Q))
        for i in range(Mf):
            if alpha[i]:
                Sb += Si[i] * spf[i]
        ev, U = symeig(Sb, descending=True)
        if it == 1:
            Qf = U.copy()
        else:
            Qf[:, K:] = Qf[:, K:] @ U
        Sg = np.zeros((Q, Q))
        for i in range(Mf):
            if gamma1[i]:
                Sg += Si[i] * spf[i]
        if K > 0:
            Bm = S[:K, K:] @ U
            S[:K, K:] = Bm
            S[K:, :K] = Bm.T
        C = U.T @ (Sg @ U)
        C[np.arange(r), np.arange(r)] += ev[:r]
        S[K:, K:] = C
        for k in range(M):
            if alpha[k]:
                Cm = rS[k][K:, :]
                Bm = U[:, :r].T @ Cm
                rS[k][K:K + r, :] = Bm
                rS[k][K + r:, :] = 0.0
            elif gamma1[k]:
                Cm = rS[k][K:, :]
                rS[k][K:, :] = U.T @ Cm
        Qr = Q - r
        Un = U[:, r:]
        for i in range(Mf):
            if gamma1[i]:
                Si[i] = Un.T @ (Si[i] @ Un)
        K += r
        Q = Qr
        gamma = gamma1
    det, B = qr_ldet_inv(S.copy(), get_inv=deriv > 0)
    det1 = np.zeros(M)
    det2 = np.zeros((M, M))
    if deriv:
        for i in range(M):
            det1[i] = np.sum((B @ rS[i]) * rS[i]) * sp[i]
    if deriv == 2:
        SiS = [(B @ rS[i]) @ rS[i].T for i in range(M)]
        for i in range(M):
            for j in range(i, M):
                v = -sp[i] * sp[j] * np.sum(SiS[i] * SiS[j].T)
                det2[i, j] = det2[j, i] = v
        for i in range(M):
            det2[i, i] += det1[i]
    return S, Qf, rS, det, det1, det2


def gam_reparam(rS: list, lsp, deriv: int):
    """Port of mgcv ``gam.reparam``.

    Returns a dict with ``S, E, Qs, rS, det, det1, det2, fixed_penalty``.
    """
    q = rS[0].shape[0]
    M = len(lsp)
    fixed_penalty = len(rS) > M
    d_tol = _EPS ** 0.3
    r_tol = _EPS ** 0.75
    S, Qs, rS2, det, det1, det2 = get_stableS(np.exp(lsp), rS, deriv, d_tol, r_tol, fixed_penalty)
    S = (S + S.T) * 0.5
    p = np.sqrt(np.abs(np.diag(S)))
    p[p == 0] = 1.0
    St = S / p[:, None] / p[None, :]  # R: t(t(S/p)/p)
    St = (St + St.T) * 0.5
    E = (mroot(St, rank=q) * p[:, None]).T
    return {
        "S": S, "E": E, "Qs": Qs, "rS": rS2, "det": det,
        "det1": det1 if deriv > 0 else None, "det2": det2 if deriv > 1 else None,
        "fixed_penalty": fixed_penalty,
    }


def total_penalty(S, H, off, theta, p):
    St = np.zeros((p, p)) if H is None else np.array(H, dtype=float, copy=True)
    theta = np.exp(theta)
    for i in range(len(theta)):
        k0 = off[i] - 1
        k1 = k0 + S[i].shape[0]
        St[k0:k1, k0:k1] += S[i] * theta[i]
    return St


def total_penalty_space(S, H, off, p):
    """mgcv ``totalPenaltySpace``: range (Y) and null (Z) bases and E with E'E = St."""
    if H is not None and np.sqrt(np.sum(H * H)) == 0:
        H = None
    St = np.zeros((p, p)) if H is None else H / np.sqrt(np.sum(H * H))
    for i in range(len(S)):
        k0 = off[i] - 1
        k1 = k0 + S[i].shape[0]
        St[k0:k1, k0:k1] += S[i] / np.sqrt(np.sum(S[i] * S[i]))
    vals, vecs = r_eigen(St)
    ind = vals > vals.max() * _EPS ** 0.66 if vals.size else np.zeros(0, dtype=bool)
    Y = vecs[:, ind]
    Z = vecs[:, ~ind]
    E = np.sqrt(vals[ind])[:, None] * Y.T
    return {"Y": Y, "Z": Z, "E": E}


def mini_roots(S, off, np_, rank=None):
    """mgcv ``mini.roots``: B_i (np x r_i) with S_i = B_i B_i' embedded at off[i]."""
    m = len(S)
    if m == 0:
        return []
    if rank is None:
        rank = [-1] * m
    B = []
    for i in range(m):
        b = mroot(S[i], rank=int(rank[i]))
        Bi = np.zeros((np_, b.shape[1]))
        Bi[off[i] - 1: off[i] - 1 + b.shape[0], :] = b
        B.append(Bi)
    return B
