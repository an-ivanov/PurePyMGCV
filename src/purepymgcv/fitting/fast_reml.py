"""Fast (Newton) REML smoothness selection with block diagonal penalties.

Port of mgcv 1.9-5 ``fast-REML.r``: ``singleStrans``, ``iniStrans``,
``Sl.setup``, ``Sl.Sb``, ``Sl.rSb``, ``Sl.inirep``, ``Sl.initial.repara``,
``ldetSblock``, ``ginv1``, ``ldetSt``, ``ldetS``, ``Sl.addS``, ``Sl.addS0``,
``Sl.repa``, ``Sl.repara``, ``Sl.mult``, ``Sl.termMult``, ``d.detXXS``,
``Sl.ift``, ``Sl.iftChol``, ``Sl.fitChol``, ``Sl.fit``, ``fast.REML.fit``,
``ident.test``, ``Sl.drop``, ``Sl.Xprep`` and ``Sl.postproc``.

Data structures
---------------
``Sl`` is an :class:`SlList` (a ``list`` of :class:`SlBlock`) mirroring mgcv's
list of penalty blocks; the list attributes ``E``, ``S``, ``lambda``,
``cholesky`` and ``drop`` are stored as attributes ``E``, ``S``, ``lambda_``,
``cholesky`` and ``drop``.

Each :class:`SlBlock` is a dict (with attribute access) using mgcv's field
names with dots replaced by underscores: ``start``, ``stop``, ``S`` (list),
``rS`` (list), ``rank``, ``srank``, ``repara``, ``linear``, ``nl_reg``,
``lambda`` (use ``blk["lambda"]``; ``lambda`` is a Python keyword), ``D``,
``Di``, ``ind``, ``ldet``, ``ev``, ``U``, ``Srp``, ``St``, ``S0``.

Index conventions: ``start``/``stop`` are **1-based inclusive** coefficient
positions exactly as in mgcv (Python slice ``start-1:stop``); ``ind`` is a
boolean mask over the block's coefficients. Everything else that indexes
coefficients (``drop``, ``undrop`` from :func:`ident_test`, the ``ind``
entries of reparameterization lists returned by :func:`ldetS`, pivots) is
**0-based**.

Not ported: non-linear penalty blocks (smooths with ``updateS``), sparse
matrix branches (``sparse=TRUE``), multi-threaded variants (``nt>1`` simply
uses BLAS) and ``Sl.ncv`` (NCV).
"""

from __future__ import annotations

import warnings

import numpy as np
import scipy.linalg as sla
import scipy.linalg.lapack as _lp
from scipy.linalg import solve_triangular

from ..linalg.lapack import Rrank, chol, mroot, pchol, pqr, qr_qy, qr_R, r_eigen
from ..linalg.linpack import LinpackQR
from .reparam import gam_reparam

__all__ = [
    "SlBlock", "SlList", "single_strans", "ini_strans", "sl_setup", "sl_Sb", "sl_rSb", "sl_inirep",
    "sl_initial_repara", "ldetS_block", "ginv1", "ldetSt", "ldetS", "sl_addS", "sl_addS0",
    "sl_repa", "sl_repara", "sl_mult", "sl_termMult", "d_detXXS", "sl_ift", "sl_iftChol",
    "sl_fitChol", "sl_fit", "fast_REML_fit", "ident_test", "sl_drop", "sl_Xprep", "sl_postproc",
]

_EPS = np.finfo(float).eps


# ----------------------------------------------------------------- containers


class SlBlock(dict):
    """One penalty block (an element of mgcv's ``Sl`` list)."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v

    def copy(self) -> SlBlock:
        out = SlBlock(self)
        for k in ("S", "rS", "Srp", "S0"):
            if k in out and isinstance(out[k], list):
                out[k] = list(out[k])
        return out

    def gind(self) -> np.ndarray:
        """0-based global coefficient indices of the block's penalized coefs."""
        return np.arange(self["start"] - 1, self["stop"])[self["ind"]]

    def gall(self) -> np.ndarray:
        """0-based global indices of all the block's coefficients."""
        return np.arange(self["start"] - 1, self["stop"])


class SlList(list):
    """mgcv's ``Sl`` penalty block list with its attributes."""

    def __init__(self, blocks=(), E=None, S=None, lambda_=None, cholesky=False, drop=None):
        super().__init__(blocks)
        self.E = E
        self.S = S
        self.lambda_ = lambda_
        self.cholesky = cholesky
        self.drop = drop

    def copy(self) -> SlList:
        return SlList([b.copy() for b in self], E=self.E, S=self.S, lambda_=self.lambda_,
                      cholesky=self.cholesky, drop=self.drop)


# --------------------------------------------------------------------- helpers


def _norm1(A) -> float:
    """R ``norm(A)`` (default type "O": maximum absolute column sum)."""
    A = np.asarray(A, dtype=float)
    if A.size == 0:
        return 0.0
    if A.ndim == 1:
        return float(np.sum(np.abs(A)))
    return float(np.max(np.sum(np.abs(A), axis=0)))


def _is_diagonal(A) -> bool:
    """Matrix::isDiagonal for a dense square matrix."""
    A = np.asarray(A)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        return False
    off = A - np.diag(np.diag(A))
    return not np.any(off != 0)


def _chol2inv(R) -> np.ndarray:
    """R ``chol2inv(R)``: (R'R)^{-1} via LAPACK dpotri."""
    R = np.array(np.triu(R), dtype=float, order="F", copy=True)
    n = R.shape[0]
    if n == 0:
        return np.zeros((0, 0))
    inv, info = _lp.dpotri(R, lower=0, overwrite_c=1)
    if info != 0:
        raise np.linalg.LinAlgError(f"dpotri failed (info={info})")
    iu = np.triu_indices(n, 1)
    inv[(iu[1], iu[0])] = inv[iu]
    return inv


def _fsolveT(R, B):
    """R ``forwardsolve(t(R), B)`` with R upper triangular: R^{-T} B."""
    return solve_triangular(R, B, lower=False, trans="T")


def _bsolve(R, B):
    """R ``backsolve(R, B)``: R^{-1} B."""
    return solve_triangular(R, B, lower=False)


def _inv_perm(piv: np.ndarray) -> np.ndarray:
    ip = np.empty_like(piv)
    ip[piv] = np.arange(piv.shape[0])
    return ip


def _kappa(A) -> float:
    """R ``kappa(A)`` (default qr method): 1/rcond of the triangular QR factor."""
    q = LinpackQR(A)
    R = np.asfortranarray(np.triu(q.qr[: min(q.qr.shape), :]))
    if R.shape[0] != R.shape[1] or R.shape[0] == 0:
        return float("inf")
    rcond, info = _lp.dtrcon(R, norm="1", uplo="U", diag="N")
    return float("inf") if rcond == 0 else 1.0 / rcond


# ---------------------------------------------------------- initial transforms


def single_strans(S, rank=None, ldet=False):
    """mgcv ``singleStrans``: D with t(D) S D a partial identity (Cholesky based)."""
    S = np.asarray(S, dtype=float)
    R, piv, _ = pchol(S, tol=-1.0)
    k = S.shape[1]
    if rank is None:
        rank = Rrank(R)
        normS = _norm1(S)
        while rank > 1 and np.max(np.abs(R[: rank - 1, rank - 1:k].T @ R[: rank - 1, rank - 1:k]
                                         - S[rank - 1:k, rank - 1:k])) < _EPS ** 0.75 * normS:
            rank -= 1
    rank = int(rank)
    if rank < k:
        R[rank:k, :] = 0.0
        R[np.arange(rank, k), np.arange(rank, k)] = 1.0
    ld = 2 * float(np.sum(np.log(np.diag(chol(R[:rank, :] @ R[:rank, :].T))))) if ldet else 0.0
    Rinv = sla.solve(R, np.eye(k))
    Ri = np.empty_like(R)
    Ri[piv, :] = Rinv
    Rc = np.empty_like(R)
    Rc[:, piv] = R
    return {"D": Ri, "Di": Rc, "rank": rank, "ldet": ld}


def ini_strans(S, rank=None, trans_ldet=False):
    """mgcv ``iniStrans``: confine all S_i of a block to the leading rank block."""
    S = [np.asarray(s, dtype=float) for s in S]
    m = len(S)
    St = S[0] / _norm1(S[0])
    for i in range(1, m):
        St = St + S[i] / _norm1(S[i])
    R, piv, _ = pchol(St, tol=-1.0)
    p = St.shape[0]
    if rank is None:
        rank = Rrank(R)
        normS = _norm1(St)
        while rank > 1 and np.max(np.abs(R[: rank - 1, rank - 1:p].T @ R[: rank - 1, rank - 1:p]
                                         - St[rank - 1:p, rank - 1:p])) < _EPS ** 0.75 * normS:
            rank -= 1
    rank = int(rank)
    ipiv = _inv_perm(piv)
    if rank == p:
        return {"S": S, "T": np.eye(p), "Ti": np.eye(p), "rank": p, "trans_ldet": 0.0}
    R[rank:p, rank:p] = np.eye(p - rank)
    Snew = []
    for Si in S:
        A = Si[np.ix_(piv, piv)]
        t1 = _fsolveT(R, A)
        t2 = _fsolveT(R, t1.T)[:rank, :rank]
        Snew.append((t2 + t2.T) * 0.5)
    T = _bsolve(R, np.eye(p))[ipiv, :]
    tl = 2 * float(np.sum(np.log(np.diag(chol(R[:rank, :] @ R[:rank, :].T))))) if trans_ldet else 0.0
    return {"S": Snew, "T": T, "Ti": R[:, ipiv], "rank": rank, "trans_ldet": tl}


# -------------------------------------------------------------------- Sl.setup


def _smooth_attr(sm, name, default=None):
    return getattr(sm, name, default)


def sl_setup(G, cholesky=False, no_repara=False, sparse=False, keepS=False) -> SlList:
    """Port of mgcv ``Sl.setup``: block diagonal penalty structure from ``G``.

    Only dense, linear-in-smoothing-parameter penalties are supported.
    """
    if sparse:
        raise NotImplementedError("sparse Sl.setup is not supported")
    Sl = SlList(cholesky=cholesky)
    n_pp = int(getattr(G, "n_paraPen", 0) or 0)
    if n_pp:
        off_pp = list(G.off[:n_pp])
        uoff = list(dict.fromkeys(off_pp))
        for o in uoff:
            ind = [i for i in range(n_pp) if G.off[i] == o]
            if len(ind) > 1:
                nr = max(G.S[k].shape[0] for k in ind)
                blk = SlBlock(S=[])
                for k in ind:
                    nk = G.S[k].shape[0]
                    if nr > nk:
                        Sk = np.zeros((nr, nr))
                        Sk[:nk, :nk] = G.S[k]
                    else:
                        Sk = np.asarray(G.S[k], dtype=float)
                    blk.S.append(Sk)
                blk.start = int(G.off[ind[0]])
                blk.stop = blk.start + nr - 1
                blk["lambda"] = np.ones(len(ind))
                blk.repara = False
            else:
                k = ind[0]
                blk = SlBlock(start=int(G.off[k]), stop=int(G.off[k]) + G.S[k].shape[0] - 1,
                              rank=int(G.rank[k]), S=[np.asarray(G.S[k], dtype=float)])
                blk["lambda"] = 1.0
                blk.repara = not no_repara
            blk.linear = True
            blk.nl_reg = None
            Sl.append(blk)
    for sm in G.smooth:
        fixed = bool(_smooth_attr(sm, "fixed", False))
        S_list = list(_smooth_attr(sm, "S", []) or [])
        m = 0 if fixed else len(S_list)
        if m == 0:
            continue
        if _smooth_attr(sm, "updateS") is not None:
            raise NotImplementedError("non-linear penalty blocks (updateS) are not supported")
        nl_reg = _smooth_attr(sm, "nl_reg")
        rank_attr = _smooth_attr(sm, "rank")
        rank_list = [int(r) for r in np.atleast_1d(rank_attr)] if rank_attr is not None else None
        base = dict(nl_reg=None if (nl_reg is None or nl_reg <= 0) else float(nl_reg),
                    start=int(sm.first_para), stop=int(sm.last_para), srank=rank_list,
                    repara=bool(_smooth_attr(sm, "repara", True)) and not no_repara, linear=True)
        if m == 1:
            blk = SlBlock(base)
            blk.rank = rank_list[0] if rank_list else None
            blk.S = [np.asarray(S_list[0], dtype=float)]
            blk["lambda"] = 1.0
            Sl.append(blk)
            continue
        Sb = [np.asarray(s, dtype=float) for s in S_list]
        nb = Sb[0].shape[0]
        sbdiag = [_is_diagonal(s) for s in Sb]
        sbStart = []
        sbStop = []
        for s in Sb:
            rows = np.flatnonzero(np.sum(np.abs(s), axis=1) > 0)
            sbStart.append(int(rows.min()))
            sbStop.append(int(rows.max()))
        split_ok = True
        for j in range(m):
            itot = np.zeros(nb, dtype=bool)
            if all(sbdiag):
                for k in range(m):
                    if j != k:
                        itot[np.diag(Sb[k]) != 0] = True
                if np.any(itot[np.diag(Sb[j]) != 0]):
                    split_ok = False
                    break
            else:
                for k in range(m):
                    if j != k:
                        itot[sbStart[k]:sbStop[k] + 1] = True
                if np.any(itot[sbStart[j]:sbStop[j] + 1]):
                    split_ok = False
                    break
        if split_ok:
            for j in range(m):
                ind = slice(sbStart[j], sbStop[j] + 1)
                blk = SlBlock(S=[Sb[j][ind, ind]], start=int(sm.first_para) + sbStart[j],
                              stop=int(sm.first_para) + sbStop[j],
                              rank=rank_list[j] if rank_list else None, repara=not no_repara,
                              linear=True, nl_reg=None)
                blk["lambda"] = 1.0
                Sl.append(blk)
        else:
            blk = SlBlock(base)
            blk.S = Sb
            blk["lambda"] = np.ones(m)
            blk.rank = None
            Sl.append(blk)
    if len(Sl) == 0:
        return Sl
    np_ = G.X.shape[1]
    S_tot = np.zeros((np_, np_))
    E = np.zeros((np_, np_))
    lam: list[float] = []
    for blk in Sl:
        if keepS:
            blk.S0 = list(blk.S)
        if not blk.linear:
            raise NotImplementedError("non-linear penalty blocks are not supported")
        if len(blk.S) == 1:
            S1 = blk.S[0]
            if _is_diagonal(S1):
                D = np.diag(S1).copy()
                ind = D > 0
                blk.rank = int(np.sum(ind))
                blk.ldet = float(np.sum(np.log(D[ind]))) if cholesky else 0.0
                D[ind] = 1 / np.sqrt(D[ind])
                D[~ind] = 1.0
                blk.D = D
                blk.ind = ind
                blk.Di = None
            else:
                if cholesky and blk.get("nl_reg") is None:
                    tr = single_strans(S1, blk.get("rank"), ldet=not blk.repara)
                    ind = np.zeros(tr["D"].shape[1], dtype=bool)
                    ind[: tr["rank"]] = True
                    blk.D = tr["D"]
                    blk.Di = tr["Di"]
                    blk.rank = tr["rank"]
                    blk.ldet = tr["ldet"]
                else:
                    vals, U = r_eigen(S1)
                    if blk.get("rank") is None:
                        blk.rank = int(np.sum(vals > _EPS ** 0.8 * np.max(vals)))
                    blk.ldet = 0.0
                    ind = np.zeros(vals.shape[0], dtype=bool)
                    ind[: blk.rank] = True
                    if blk.get("nl_reg") is None:
                        Dv = vals.copy()
                        Dv[ind] = 1 / np.sqrt(Dv[ind])
                        Dv[~ind] = 1.0
                        blk.D = U * Dv[None, :]
                        blk.Di = U.T / Dv[:, None]
                    else:
                        blk.repara = False
                        blk.ev = vals
                        blk.U = U
                        blk.Di = None
                blk.ind = ind
            if blk.repara:
                gi = blk.gind()
                E[gi, gi] = 1.0
                S_tot[gi, gi] = 1.0
                lam.append(1.0)
            elif blk.get("Di") is None and blk.get("ev") is None:
                gi = blk.gind()
                Dd = 1 / blk.D[blk.ind]
                D2 = Dd ** 2
                Dn = float(np.sqrt(np.sum(D2)))
                E[gi, gi] = Dd / Dn
                S_tot[gi, gi] = D2 / Dn ** 2
                lam.append(1 / Dn ** 2)
            else:
                if blk.get("nl_reg") is None:
                    Dm = blk.Di[: blk.rank, :]
                else:
                    Dm = np.sqrt(blk.ev + blk.nl_reg)[:, None] * blk.U.T
                Dn = _norm1(Dm)
                Dm = Dm / Dn
                s0 = blk.start - 1
                E[s0:s0 + Dm.shape[0], s0:s0 + Dm.shape[1]] = Dm
                if blk.get("nl_reg") is None:
                    Dm2 = blk.Di[: blk.rank, :].T @ blk.Di[: blk.rank, :]
                else:
                    Dm2 = blk.U @ ((blk.ev + blk.nl_reg)[:, None] * blk.U.T)
                Dm2 = Dm2 / Dn ** 2
                S_tot[s0:s0 + Dm2.shape[0], s0:s0 + Dm2.shape[1]] = Dm2
                lam.append(1 / Dn ** 2)
        else:
            ind_mask = np.zeros(blk.S[0].shape[1], dtype=bool)
            if cholesky:
                tr = ini_strans(blk.S, blk.get("rank"), trans_ldet=not blk.repara)
                if not blk.repara:
                    blk.rS = []
                newS = list(blk.S)
                for i, Si in enumerate(tr["S"]):
                    if blk.repara:
                        newS[i] = Si
                    else:
                        blk.rS.append(Si)
                blk.S = newS
                ind = np.arange(tr["rank"])
                blk.rank = tr["rank"]
                blk.D = tr["T"]
                blk.Di = tr["Ti"]
                blk.ldet = tr["trans_ldet"]
            else:
                blk.ldet = 0.0
                blk.rS = []
                St = blk.S[0].copy()
                for j in range(1, len(blk.S)):
                    St = St + blk.S[j]
                vals, U = r_eigen(St)
                blk.D = U
                blk.Di = None
                if blk.get("rank") is None:
                    blk.rank = int(np.sum(vals > _EPS ** 0.8 * np.max(vals)))
                ind = np.arange(blk.rank)
                Ur = U[:, ind]
                newS = list(blk.S)
                for j in range(len(blk.S)):
                    bob = Ur.T @ blk.S[j] @ Ur
                    bob = (bob.T + bob) / 2
                    if blk.repara:
                        newS[j] = bob
                    blk.rS.append(mroot(bob, rank=blk.rank))
                blk.S = newS
            ind_mask[ind] = True
            blk.ind = ind_mask
            Snorm = _norm1(blk.S[0])
            St = blk.S[0] / Snorm
            lam.append(1 / Snorm)
            for j in range(1, len(blk.S)):
                Snorm = _norm1(blk.S[j])
                St = St + blk.S[j] / Snorm
                lam.append(1 / Snorm)
            St = (St.T + St) / 2
            Sr = mroot(St, rank=blk.rank).T
            s0 = blk.start - 1
            E[s0:s0 + Sr.shape[0], s0:s0 + Sr.shape[1]] = Sr
            S_tot[s0:s0 + St.shape[0], s0:s0 + St.shape[1]] = St
    Sl.E = E
    Sl.S = S_tot
    Sl.lambda_ = np.asarray(lam, dtype=float)
    Sl.cholesky = cholesky
    return Sl


# ---------------------------------------------------------- penalty products


def sl_Sb(Sl, rho, beta):
    """mgcv ``Sl.Sb``: S beta after the initial reparameterization."""
    rho = np.asarray(rho, dtype=float)
    beta = np.asarray(beta, dtype=float)
    a = np.zeros_like(beta)
    k = 0
    for blk in Sl:
        ind = blk.gind()
        if len(blk.S) == 1:
            a[ind] = a[ind] + beta[ind] * np.exp(rho[k])
            k += 1
        else:
            for j in range(len(blk.S)):
                a[ind] = a[ind] + np.exp(rho[k]) * (blk.S[j] @ beta[ind])
                k += 1
    return a


def sl_rSb(Sl, rho, beta):
    """mgcv ``Sl.rSb``: all rS' beta products stacked (sum of squares = b'Sb)."""
    rho = np.asarray(rho, dtype=float)
    beta = np.asarray(beta, dtype=float)
    kk = 0
    for blk in Sl:
        kk += len(blk.S) * int(np.sum(blk.ind))
    a = np.zeros(kk)
    k = 0
    kk = 0
    for blk in Sl:
        ind = blk.gind()
        if len(blk.S) == 1:
            a[kk:kk + ind.shape[0]] = beta[ind] * np.exp(rho[k] / 2)
            k += 1
            kk += ind.shape[0]
        else:
            for j in range(len(blk.S)):
                a[kk:kk + ind.shape[0]] = np.exp(rho[k] / 2) * (beta[ind] @ blk.rS[j])
                k += 1
                kk += ind.shape[0]
    return a


def sl_inirep(Sl, X, l=0, r=0, nt=1):
    """mgcv ``Sl.inirep``: apply initial Sl reparameterization (or inverse) to X.

    ``l``/``r`` in {-2,-1,0,1,2}: 0 no-op, 1 D, 2 t(D), -1 Di (t(D) if Di absent),
    -2 t(Di) (D if Di absent).
    """
    if len(Sl) == 0 and not l and not r:
        return X
    X = np.array(X, dtype=float, copy=True)

    def mat(blk, code):
        D = blk.D
        Dm = np.diag(D) if D.ndim == 1 else D
        nuDi = blk.get("Di") is None
        Di = None if nuDi else blk.Di
        if code == 1:
            return Dm
        if code == 2:
            return Dm.T
        if code == -1:
            return Dm.T if nuDi else Di
        return Dm if nuDi else Di.T

    for blk in Sl:
        if not blk.repara:
            continue
        ind = blk.gall()
        if X.ndim == 2:
            if l:
                X[ind, :] = mat(blk, l) @ X[ind, :]
            if r:
                # (sic) mgcv selects the right transform using l, not r
                X[:, ind] = X[:, ind] @ mat(blk, l if l else 0) if l else X[:, ind] @ mat(blk, -2)
        else:
            if l:
                X[ind] = mat(blk, l) @ X[ind]
            if r:
                X[ind] = X[ind] @ mat(blk, l) if l else X[ind] @ mat(blk, -2)
    return X


def sl_initial_repara(Sl, X, inverse=False, both_sides=True, cov=True, nt=1):
    """Port of mgcv ``Sl.initial.repara`` (dense)."""
    if len(Sl) == 0:
        return X
    X = np.array(X, dtype=float, copy=True)
    is_mat = X.ndim == 2
    if inverse:
        if is_mat:
            if cov:
                for blk in Sl:
                    if not blk.repara:
                        continue
                    ind = blk.gall()
                    D = blk.D
                    if D.ndim == 2:
                        if both_sides:
                            X[ind, :] = D @ X[ind, :]
                        X[:, ind] = X[:, ind] @ D.T
                    else:
                        X[:, ind] = X[:, ind] * D[None, :]
                        if both_sides:
                            X[ind, :] = D[:, None] * X[ind, :]
            else:
                for blk in Sl:
                    if not blk.repara:
                        continue
                    ind = blk.gall()
                    D = blk.D
                    if D.ndim == 2:
                        Di = D.T if blk.get("Di") is None else blk.Di
                        if both_sides:
                            X[ind, :] = Di.T @ X[ind, :]
                        X[:, ind] = X[:, ind] @ Di
                    else:
                        Di = 1 / D
                        X[:, ind] = X[:, ind] * Di[None, :]
                        if both_sides:
                            X[ind, :] = Di[:, None] * X[ind, :]
        else:
            for blk in Sl:
                if not blk.repara:
                    continue
                ind = blk.gall()
                D = blk.D
                X[ind] = D @ X[ind] if D.ndim == 2 else D * X[ind]
    else:
        for blk in Sl:
            if not blk.repara:
                continue
            ind = blk.gall()
            D = blk.D
            if is_mat:
                if D.ndim == 2:
                    if both_sides:
                        X[ind, :] = D.T @ X[ind, :]
                    X[:, ind] = X[:, ind] @ D
                else:
                    if both_sides:
                        X[ind, :] = D[:, None] * X[ind, :]
                    X[:, ind] = X[:, ind] * D[None, :]
            else:
                if both_sides:
                    X[ind] = D.T @ X[ind] if D.ndim == 2 else D * X[ind]
                else:
                    if D.ndim == 2:
                        X[ind] = (D.T @ X[ind]) if blk.get("Di") is None else (blk.Di @ X[ind])
                    else:
                        X[ind] = X[ind] / D
    return X


# ------------------------------------------------------------ log determinants


def ldetS_block(rS, rho, deriv=2, root=False, nt=1):
    """mgcv ``ldetSblock``: log|S| and derivatives for a full rank block."""
    lam = np.exp(np.asarray(rho, dtype=float))
    m = len(rS)
    S = (rS[0] @ rS[0].T) * lam[0]
    p = S.shape[1]
    for i in range(1, m):
        S = S + (rS[i] @ rS[i].T) * lam[i]
    E = None if root else S
    d = np.diag(S).copy()
    d[d <= 0] = 1.0
    d = np.sqrt(d)
    Sd = S / d[:, None] / d[None, :]
    R, piv, r = pchol(Sd, tol=-1.0)
    if r < p:
        R[r:p, r:p] = 0.0
    if root:
        rp = _inv_perm(piv)
        E = R[:, rp] * d[None, :]
    if r < p:
        R = R[:r, :r]
        piv = piv[:r]
    dS1 = np.zeros(m)
    dS2 = np.zeros((m, m))
    RrS = []
    for i in range(m):
        RrSi = _fsolveT(R, rS[i][piv, :] / d[piv][:, None])
        dS1[i] = float(np.sum(RrSi ** 2)) * lam[i]
        if deriv == 2:
            RrSi = RrSi @ RrSi.T
        RrS.append(RrSi)
        if deriv == 2:
            for j in range(i + 1):
                v = -float(np.sum(RrS[i] * RrS[j])) * lam[i] * lam[j]
                dS2[i, j] = dS2[j, i] = v
            dS2[i, i] += dS1[i]
    det = 2 * float(np.sum(np.log(np.diag(R)) + np.log(d[piv])))
    return {"det": det, "det1": dS1, "det2": dS2, "E": E}


def ginv1(a):
    """mgcv ``ginv1``: Cholesky generalized inverse and (half) log determinant."""
    a = np.asarray(a, dtype=float)
    eps = _norm1(a) * _EPS ** 0.8
    da = np.diag(a + eps) ** -0.5
    B = da[:, None] * a * da[None, :]
    R, piv, _ = pchol(B, tol=-1.0)
    r = Rrank(R)
    b = np.zeros_like(a)
    E = np.zeros((r, a.shape[1]))
    E[:, piv] = R[:r, :]
    E = E / da[None, :]
    pivr = piv[:r]
    b[np.ix_(pivr, pivr)] = _chol2inv(R[:r, :r])
    b = da[:, None] * b * da[None, :]
    ldet = float(np.sum(np.log(np.diag(R)[:r]))) - float(np.sum(np.log(da)))
    return {"inv": b, "ldet": ldet, "E": E}


def ldetSt(S, lam, deriv=0, repara=True):
    """mgcv ``ldetSt``: Cholesky based stable log determinant of an additive block."""
    S = [np.array(s, dtype=float, copy=True) for s in S]
    lam = np.asarray(lam, dtype=float)
    Rldet0 = 0.0
    m = len(S)
    nD = list(range(m))
    a = 0
    p = S[0].shape[1]
    T = np.eye(p)
    Ti = np.eye(p)
    while repara and len(nD) > 1 and a < p:
        nos = np.array([_norm1(S[i][a:p, a:p]) * lam[i] for i in nD])
        j = np.flatnonzero(nos > np.max(nos) * 1e-5)
        Dset = [nD[i] for i in j]
        nD = [nD[i] for i in range(len(nD)) if i not in set(j.tolist())]
        k = p - a
        Sd = np.zeros((k, k))
        for i in Dset:
            Sd = Sd + lam[i] * S[i][a:p, a:p]
        R, piv, crank = pchol(Sd, tol=-1.0)
        rank = min(Rrank(R), crank)
        Sp = Sd[np.ix_(piv, piv)]
        normS = _norm1(Sp)
        while rank > 1 and np.max(np.abs(R[: rank - 1, rank - 1:k].T @ R[: rank - 1, rank - 1:k]
                                         - Sp[rank - 1:k, rank - 1:k])) < _EPS ** 0.75 * normS:
            rank -= 1
        if rank < k:
            R[rank:k, rank:k] = np.eye(k - rank)
        for i in Dset + nD:
            Si = S[i]
            Si[:, a:p] = _fsolveT(R, Si[:, a:p][:, piv].T).T
            Si[a:p, :] = _fsolveT(R, Si[a:p, :][piv, :])
            if i in Dset and rank < k:
                sub = Si[a:p, a:p]
                sub[rank:, :] = 0.0
                sub[:, rank:] = 0.0
        Rldet0 += float(np.sum(np.log(np.diag(R))))
        Ti[:, a:p] = _fsolveT(R, Ti[:, a:p][:, piv].T).T
        T[a:p, :] = R @ T[a:p, :][piv, :]
        a += rank
    St = np.zeros((p, p))
    for i in range(m):
        St = St + lam[i] * S[i]
    gi = None
    if repara:
        E = R1 = chol(St)
        Rldet = float(np.sum(np.log(np.diag(R1))))
    else:
        gi = ginv1(St)
        E = gi["E"]
        Rldet = gi["ldet"]
    det1 = det2 = None
    if deriv > 0:
        R1i = _chol2inv(R1) if repara else gi["inv"]
        det1 = np.array([float(np.sum(R1i * S[i] * lam[i])) for i in range(m)])
    if deriv > 1:
        SiS = [R1i @ S[i] for i in range(m)]
        det2 = np.zeros((m, m))
        for i in range(m):
            for j in range(i + 1):
                v = -float(np.sum(SiS[i] * SiS[j].T)) * lam[i] * lam[j]
                det2[i, j] = det2[j, i] = v
            det2[i, i] += det1[i]
    return {"det": 2 * Rldet, "det0": 2 * Rldet0, "T": T, "S": S, "Ti": Ti, "det1": det1,
            "det2": det2, "St": St, "E": E, "kappa": _kappa(St)}


def ldetS(Sl, rho, fixed, np_, root=False, Stot=False, repara=True, nt=1, deriv=2, sparse=False):
    """Port of mgcv ``ldetS``: log generalized determinant of S stored in Sl.

    Returns a dict with ``ldetS, ldet1, ldet2, Sl`` (a modified copy), ``rp``
    (list of reparameterization dicts with 0-based ``ind``), ``E`` and ``S``.
    """
    if sparse:
        raise NotImplementedError("sparse ldetS is not supported")
    rho = np.asarray(rho, dtype=float)
    fixed = np.asarray(fixed, dtype=bool)
    Sl = Sl.copy()
    n_deriv = int(np.sum(~fixed))
    k_deriv = 0
    k_sp = 0
    ldS = 0.0
    d1 = np.zeros(n_deriv)
    d2 = np.zeros((n_deriv, n_deriv))
    cholesky = Sl.cholesky
    rp = []
    E = np.zeros((np_, np_)) if root else None
    S = np.zeros((np_, np_)) if Stot else None
    for b, blk in enumerate(Sl):
        if not blk.linear:
            raise NotImplementedError("non-linear penalty blocks are not supported")
        if len(blk.S) == 1:
            nl = blk.get("nl_reg")
            ldS += blk.ldet
            if nl is None:
                ldS += rho[k_sp] * blk.rank
            else:
                ldS += float(np.sum(np.log(np.exp(rho[k_sp]) * blk.ev + nl)))
            if not fixed[k_sp]:
                if nl is None:
                    d1[k_deriv] = blk.rank
                else:
                    er = np.exp(rho[k_sp]) * blk.ev
                    d1[k_deriv] = float(np.sum(er / (er + nl)))
                k_deriv += 1
            s0 = blk.start - 1
            if root:
                if blk.repara:
                    gi = blk.gind()
                    E[gi, gi] = np.exp(rho[k_sp] * 0.5)
                else:
                    if nl is None:
                        Dm = blk.Di[: blk.rank, :] * np.exp(rho[k_sp] * 0.5)
                    else:
                        Dm = np.sqrt(blk.ev * np.exp(rho[k_sp]) + nl)[:, None] * blk.U.T
                    E[s0:s0 + Dm.shape[0], s0:s0 + Dm.shape[1]] = Dm
            if Stot:
                if blk.repara:
                    gi = blk.gind()
                    S[gi, gi] = np.exp(rho[k_sp])
                elif blk.get("Di") is None and blk.get("ev") is None:
                    Dd = 1 / blk.D[blk.ind] ** 2 * np.exp(rho[k_sp])
                    gi = blk.gind()
                    S[gi, gi] = Dd
                else:
                    if nl is None:
                        Dm = (blk.Di[: blk.rank, :].T @ blk.Di[: blk.rank, :]) * np.exp(rho[k_sp])
                    else:
                        Dm = blk.U @ ((blk.ev * np.exp(rho[k_sp]) + nl)[:, None] * blk.U.T)
                    S[s0:s0 + Dm.shape[0], s0:s0 + Dm.shape[1]] = Dm
            blk["lambda"] = float(np.exp(rho[k_sp]))
            k_sp += 1
        else:
            ldS += blk.ldet
            m = len(blk.S)
            ind = np.arange(k_sp, k_sp + m)
            if cholesky:
                grp = ldetSt(blk.S if blk.repara else blk.rS, lam=np.exp(rho[ind]), deriv=deriv,
                             repara=repara)
            else:
                if repara:
                    g = gam_reparam(blk.rS, rho[ind], deriv)
                    grp = dict(g)
                    grp["St"] = g["S"]
                else:
                    grp = ldetS_block(blk.rS, rho[ind], deriv=deriv, root=root, nt=nt)
                    grp["St"] = grp["E"]
                grp["det0"] = 0.0
            blk["lambda"] = np.exp(rho[ind])
            ldS += grp["det"] + (0.0 if blk.repara else grp["det0"])
            nf = ~fixed[ind]
            gd1 = np.asarray(grp["det1"])[nf]
            gd2 = np.asarray(grp["det2"])[np.ix_(nf, nf)] if deriv > 1 else 0.0
            nd = gd1.shape[0]
            if nd > 0:
                dind = np.arange(k_deriv, k_deriv + nd)
                d1[dind] = gd1
                d2[np.ix_(dind, dind)] = gd2
                k_deriv += nd
            if repara:
                if cholesky:
                    rp.append(dict(block=b, ind=blk.gind(), T=grp["T"], Ti=grp["Ti"], Qs=None,
                                   repara=blk.repara))
                    blk.Srp = [blk["lambda"][i] * grp["S"][i] for i in range(m)]
                else:
                    rp.append(dict(block=b, ind=blk.gind(), Qs=grp["Qs"], T=None, Ti=None,
                                   repara=blk.repara))
                    blk.Srp = [blk["lambda"][i] * (grp["rS"][i] @ grp["rS"][i].T) for i in range(m)]
            k_sp += m
            s0 = blk.start - 1
            if blk.repara:
                if root:
                    gE = grp["E"]
                    E[s0:s0 + gE.shape[0], s0:s0 + gE.shape[1]] = gE
                blk.St = grp["St"]
                if Stot:
                    gS = grp["St"]
                    S[s0:s0 + gS.shape[0], s0:s0 + gS.shape[1]] = gS
            else:
                St = blk["lambda"][0] * blk.S[0]
                for i in range(1, m):
                    St = St + blk["lambda"][i] * blk.S[i]
                blk.St = St
                if Stot:
                    S[s0:s0 + St.shape[0], s0:s0 + St.shape[1]] = St
                if root:
                    Eb = mroot(St, rank=blk.rank).T
                    E[s0:s0 + Eb.shape[0], s0:s0 + Eb.shape[1]] = Eb
    if root:
        E = E[np.sum(np.abs(E), axis=1) != 0, :]
    return {"ldetS": ldS, "ldet1": d1, "ldet2": d2, "Sl": Sl, "rp": rp, "E": E, "S": S}


# ---------------------------------------------------------- penalty arithmetic


def sl_addS(Sl, A, rho):
    """mgcv ``Sl.addS``: add the total penalty to A (initial repara applied)."""
    A = np.array(A, dtype=float, copy=True)
    rho = np.asarray(rho, dtype=float)
    k = 0
    for blk in Sl:
        gi = blk.gind()
        if len(blk.S) == 1:
            A[gi, gi] += np.exp(rho[k])
            k += 1
        else:
            for j in range(len(blk.S)):
                A[np.ix_(gi, gi)] += np.exp(rho[k]) * blk.S[j]
                k += 1
    return A


sl_addS0 = sl_addS  # mgcv's prototype Sl.addS0 computes the same thing


def _rp_mat(r, code):
    if r.get("Qs") is None:
        if code < 0:
            return r["Ti"].T if code == -2 else r["Ti"]
        return r["T"].T if code == 2 else r["T"]
    if code < 0:
        return r["Qs"].T if code == -2 else r["Qs"]
    return r["Qs"] if code == 2 else r["Qs"].T


def sl_repa(rp, X, l=0, r=0):
    """mgcv ``Sl.repa``: apply ldetS reparameterization info rp to X."""
    if len(rp) == 0:
        return X
    X = np.array(X, dtype=float, copy=True)
    for rr in rp:
        if not rr["repara"]:
            continue
        ind = rr["ind"]
        if l:
            T = _rp_mat(rr, l)
            if X.ndim == 2:
                X[ind, :] = T @ X[ind, :]
            else:
                X[ind] = T @ X[ind]
        if r:
            T = _rp_mat(rr, r)
            if X.ndim == 2:
                X[:, ind] = X[:, ind] @ T
            else:
                X[ind] = X[ind] @ T
    return X


def sl_repara(rp, X, inverse=False, both_sides=True):
    """mgcv ``Sl.repara``: apply (inverse) ldetS reparameterization blockwise."""
    if len(rp) == 0:
        return X
    X = np.array(X, dtype=float, copy=True)
    if inverse:
        if X.ndim == 2:
            for rr in rp:
                if not rr["repara"]:
                    continue
                ind = rr["ind"]
                M = rr["Ti"] if rr.get("Qs") is None else rr["Qs"]
                if both_sides:
                    X[ind, :] = M @ X[ind, :]
                X[:, ind] = X[:, ind] @ M.T
        else:
            for rr in rp:
                if not rr["repara"]:
                    continue
                ind = rr["ind"]
                M = rr["Ti"] if rr.get("Qs") is None else rr["Qs"]
                X[ind] = M @ X[ind]
    else:
        if X.ndim == 2:
            for rr in rp:
                if not rr["repara"]:
                    continue
                ind = rr["ind"]
                M = rr["Ti"] if rr.get("Qs") is None else rr["Qs"]
                X[:, ind] = X[:, ind] @ M
        else:
            for rr in rp:
                if not rr["repara"]:
                    continue
                ind = rr["ind"]
                X[ind] = (rr["T"] @ X[ind]) if rr.get("Qs") is None else (rr["Qs"].T @ X[ind])
    return X


def sl_mult(Sl, A, k=0, full=True):
    """mgcv ``Sl.mult``: S A (k<=0) or S_k A (k>0, 1-based k as in mgcv)."""
    A = np.asarray(A, dtype=float)
    nb = len(Sl)
    if nb == 0:
        return A * 0
    if k <= 0:
        B = np.zeros_like(A)
        for blk in Sl:
            ind = blk.gall()
            if not blk.linear:
                raise NotImplementedError("non-linear penalty blocks are not supported")
            if len(blk.S) == 1:
                if blk.repara:
                    ind = ind[blk.ind]
                    B[ind] = blk["lambda"] * A[ind]
                else:
                    v = blk["lambda"] * (blk.S[0] @ A[ind])
                    if blk.get("nl_reg") is not None:
                        v = v + blk.nl_reg * A[ind]
                    B[ind] = v
            else:
                if blk.repara:
                    ind = ind[blk.ind]
                B[ind] = blk.St @ A[ind]
        return B
    j = 0
    for blk in Sl:
        for i in range(len(blk.S)):
            j += 1
            if j != k:
                continue
            if len(blk.S) == 1:
                ind = blk.gall()
                if blk.repara:
                    ind = ind[blk.ind]
                    if full:
                        B = np.zeros_like(A)
                        B[ind] = blk["lambda"] * A[ind]
                        return B
                    return blk["lambda"] * A[ind]
                v = blk["lambda"] * (blk.S[0] @ A[ind])
                if blk.get("nl_reg") is not None:
                    v = v + blk.nl_reg * A[ind]
                if full:
                    B = np.zeros_like(A)
                    B[ind] = v
                    return B
                return v
            ind = blk.gind() if blk.repara else blk.gall()
            if blk.get("Srp") is None or not blk.repara:
                v = blk["lambda"][i] * (blk.S[i] @ A[ind])
            else:
                v = blk.Srp[i] @ A[ind]
            if full:
                B = np.zeros_like(A)
                B[ind] = v
                return B
            return v
    return A


def sl_termMult(Sl, A, full=False, nt=1):
    """mgcv ``Sl.termMult``: derivatives of the penalty times A, per parameter.

    Returns ``(SA, inds, nli)``: the list of products, the list of 0-based
    row index arrays (mgcv's "ind" attributes; ``None`` when ``full``) and the
    2 x len(SA) ``nli`` array (all zero for linear blocks).
    """
    A = np.asarray(A, dtype=float)
    SA = []
    inds = []
    for blk in Sl:
        if not blk.linear:
            raise NotImplementedError("non-linear penalty blocks are not supported")
        if len(blk.S) == 1:
            ind = blk.gall()
            if blk.repara:
                ind = ind[blk.ind]
                v = blk["lambda"] * A[ind]
            else:
                v = blk["lambda"] * (blk.S[0] @ A[ind])
            if full:
                B = np.zeros_like(A)
                B[ind] = v
                SA.append(B)
                inds.append(None)
            else:
                SA.append(v)
                inds.append(ind)
        else:
            ind = blk.gind() if blk.repara else blk.gall()
            for i in range(len(blk.S)):
                if blk.get("Srp") is None or not blk.repara:
                    v = blk["lambda"][i] * (blk.S[i] @ A[ind])
                else:
                    v = blk.Srp[i] @ A[ind]
                if full:
                    B = np.zeros_like(A)
                    B[ind] = v
                    SA.append(B)
                    inds.append(None)
                else:
                    SA.append(v)
                    inds.append(ind)
    nli = np.zeros((2, len(SA)), dtype=np.int64)
    return SA, inds, nli


def d_detXXS(Sl, PP, nt=1, deriv=2, SPP=False):
    """mgcv ``d.detXXS``: derivatives of log|X'X+S| given PP' (unpivoted)."""
    SPPl, inds, nli = sl_termMult(Sl, PP, full=False, nt=nt)
    nd = len(SPPl)
    d1 = np.zeros(nd)
    d2 = np.zeros((nd, nd))
    for i in range(nd):
        indi = inds[i]
        d1[i] = float(np.trace(SPPl[i][:, indi]))
        if deriv == 2:
            for j in range(i, nd):
                indj = inds[j]
                xx = -float(np.sum(SPPl[i][:, indj].T * SPPl[j][:, indi]))
                d2[i, j] = d2[j, i] = xx
            if nli[1, i] == 0:
                d2[i, i] += d1[i]
    return {"d1": d1, "d2": d2, "SPP": SPPl if SPP else None}


# ------------------------------------------------------- implicit derivatives


def sl_ift(Sl, R, X, y, beta, piv, rp):
    """mgcv ``Sl.ift``: IFT derivatives of beta, b'Sb and the RSS (QR based).

    ``piv``/``rp`` are the 0-based pivot and inverse pivot of the QR giving R.
    """
    beta = np.asarray(beta, dtype=float)[rp]
    Sb = sl_mult(Sl, beta, k=0)
    Skb, _, _ = sl_termMult(Sl, beta, full=True)
    rsd = X @ beta - y
    nd = len(Skb)
    np_ = beta.shape[0]
    db = np.zeros((np_, nd))
    rss1 = np.zeros(nd)
    bSb1 = np.zeros(nd)
    for i in range(nd):
        db[:, i] = -_bsolve(R, _fsolveT(R, Skb[i][piv]))[rp]
        bSb1[i] = float(np.sum(beta * Skb[i]))
    XXdb = X.T @ (X @ db)
    Sdb = sl_mult(Sl, db, k=0)
    rss2 = np.zeros((nd, nd))
    bSb2 = np.zeros((nd, nd))
    for k in range(nd):
        for j in range(k, nd):
            rss2[j, k] = rss2[k, j] = 2 * float(np.sum(db[:, j] * XXdb[:, k]))
            v = (float(np.sum(beta * Skb[k])) if k == j else 0.0) + 2 * (
                float(np.sum(db[:, k] * (Skb[j] + Sdb[:, j]))) + float(np.sum(db[:, j] * Skb[k])))
            bSb2[j, k] = bSb2[k, j] = v
    return {"bSb": float(np.sum(beta * Sb)), "bSb1": bSb1, "bSb2": bSb2, "d1b": db,
            "rss": float(np.sum(rsd ** 2)), "rss1": rss1, "rss2": rss2}


def sl_iftChol(Sl, XX, R, d, beta, piv, nt=1):
    """mgcv ``Sl.iftChol``: IFT derivatives using the pivoted Cholesky factor.

    ``piv`` is the 0-based pivot (possibly truncated to the rank) of R.
    """
    beta = np.asarray(beta, dtype=float)
    Sb = sl_mult(Sl, beta, k=0)
    Skb, _, nli = sl_termMult(Sl, beta, full=True)
    nd = len(Skb)
    np_ = beta.shape[0]
    db = np.zeros((np_, nd))
    rss1 = np.zeros(nd)
    if nd == 0:
        return {"bSb": 0.0, "bSb1": np.zeros(0), "bSb2": np.zeros(0), "d1b": db, "rss1": rss1,
                "rss2": rss1}
    D = np.column_stack(Skb)
    bSb1 = beta @ D
    D1 = _fsolveT(R, D[piv, :] / d[piv][:, None])
    db[piv, :] = -_bsolve(R, D1) / d[piv][:, None]
    Sdb = sl_mult(Sl, db, k=0)
    bSb2 = np.diag(bSb1 * (nli[0, :] == 0))
    bSb2 = bSb2 + 2 * (db.T @ (D + Sdb) + D.T @ db)
    if XX is None:
        return {"bSb2": bSb2, "bSb1": bSb1, "db": db, "S1b": D}
    XXdb = XX @ db
    rss2 = 2 * (db.T @ XXdb)
    return {"bSb": float(np.sum(beta * Sb)), "bSb1": bSb1, "bSb2": bSb2, "d1b": db,
            "rss1": rss1, "rss2": rss2, "S1b": D}


# ----------------------------------------------------------------- fitting


def sl_fitChol(Sl, XX, f, rho, yy=0.0, L=None, rho0=0.0, log_phi=0.0, phi_fixed=True, nobs=0,
               Mp=0, nt=(1, 1), tol=0.0, gamma=1.0):
    """Port of mgcv ``Sl.fitChol``: penalized LS from X'WX and X'Wy plus a REML
    Newton step (used by discrete ``bam``)."""
    tol = float(tol)
    rho = np.atleast_1d(np.asarray(rho, dtype=float))
    rho0 = np.atleast_1d(np.asarray(rho0, dtype=float))
    rho = rho + rho0 if L is None else L @ rho + rho0
    if rho.shape[0] < rho0.shape[0]:
        rho = rho0
    fixed = np.zeros(rho.shape[0], dtype=bool)
    XX = np.asarray(XX, dtype=float)
    f = np.asarray(f, dtype=float)
    ldS = ldetS(Sl, rho, fixed, XX.shape[1], root=False, repara=False, nt=nt[0])
    XXp = sl_addS(Sl, XX, rho)
    d = np.diag(XXp).copy()
    ind = d <= 0
    d[ind] = 1.0
    d[~ind] = np.sqrt(d[~ind])
    R, piv, crank = pchol(XXp / d[:, None] / d[None, :], tol=-1.0)
    r = min(crank, Rrank(R))
    p = XXp.shape[1]
    if r < p:
        R = R[:r, :r]
        piv = piv[:r]
    beta = np.zeros(p)
    beta[piv] = _bsolve(R, _fsolveT(R, f[piv] / d[piv])) / d[piv]
    dift = sl_iftChol(ldS["Sl"], XX, R, d, beta, piv, nt=nt[0])
    PP = np.zeros((p, p))
    PP[np.ix_(piv, piv)] = _chol2inv(R)
    PP = PP / d[:, None] / d[None, :]
    ldetXXS = 2 * float(np.sum(np.log(np.diag(R)) + np.log(d[piv])))
    dXXS = d_detXXS(ldS["Sl"], PP, nt=nt[0])
    phi = float(np.exp(log_phi))
    nrho = rho.shape[0]
    if nrho == 0:
        reml1 = np.zeros(0)
        reml2 = np.zeros((0, 0))
    else:
        reml1 = (dXXS["d1"][~fixed] - ldS["ldet1"] + (dift["rss1"][~fixed] + dift["bSb1"][~fixed])
                 / (phi * gamma)) / 2
        reml2 = (dXXS["d2"][np.ix_(~fixed, ~fixed)] - ldS["ldet2"]
                 + (dift["rss2"][np.ix_(~fixed, ~fixed)] + dift["bSb2"][np.ix_(~fixed, ~fixed)])
                 / (phi * gamma)) / 2
    if nrho == 0 and phi_fixed:
        return {"beta": beta, "grad": 0.0, "step": 0.0, "db": dift["d1b"], "PP": PP, "R": R,
                "piv": piv, "rank": r, "hess": reml2, "ldetS": ldS["ldetS"], "ldetXXS": ldetXXS}
    if not phi_fixed:
        n = reml1.shape[0]
        rss_bSb = yy - float(np.sum(beta * f))
        reml1 = np.concatenate([reml1, [(-rss_bSb / (phi * gamma) + nobs / gamma - Mp) / 2]])
        dd = np.concatenate([-(dift["rss1"][~fixed] + dift["bSb1"][~fixed]), [rss_bSb]]) / (2 * phi * gamma)
        if n > 0:
            reml2 = np.vstack([np.hstack([reml2, dd[:n, None]]), dd[None, :]])
        else:
            reml2 = dd.reshape(1, 1)
        if L is not None:
            L = np.block([[L, np.zeros((L.shape[0], 1))],
                          [np.zeros((1, L.shape[1])), np.ones((1, 1))]])
    if L is not None:
        reml1 = L.T @ reml1
        reml2 = L.T @ reml2 @ L
    uconv = (np.abs(reml1) > tol) | (np.abs(np.diag(reml2)) > tol)
    hess = reml2
    grad = reml1
    if grad.shape[0] > 0 and np.sum(uconv) > 0:
        r1 = reml1
        r2 = reml2
        if np.sum(uconv) != reml2.shape[1]:
            r1 = reml1[uconv]
            r2 = reml2[np.ix_(uconv, uconv)]
        vals, vecs = r_eigen(r2)
        vals = np.abs(vals)
        me = np.max(vals) * _EPS ** 0.5
        vals[vals < me] = me
        step = np.zeros(uconv.shape[0])
        step[uconv] = -(vecs @ ((vecs.T @ r1) / vals))
        ms = np.max(np.abs(step))
        if ms > 4:
            step = 4 * step / ms
    else:
        step = 0.0
    return {"beta": beta, "grad": grad, "step": step, "db": dift["d1b"], "PP": PP, "R": R,
            "piv": piv, "rank": r, "hess": hess, "ldetS": ldS["ldetS"], "ldetXXS": ldetXXS}


def sl_fit(Sl, X, y, rho, fixed, log_phi=0.0, phi_fixed=True, rss_extra=0.0, nobs=None, Mp=0,
           nt=1, gamma=1.0):
    """Port of mgcv ``Sl.fit``: REML score, gradient and Hessian at log sp rho."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    np_ = X.shape[1]
    n = X.shape[0]
    phi = float(np.exp(log_phi))
    if nobs is None:
        nobs = n
    fixed = np.asarray(fixed, dtype=bool)
    ldS = ldetS(Sl, rho, fixed, np_, root=True, nt=nt)
    X = sl_repara(ldS["rp"], X)
    Eaug = ldS["E"]
    qr, tau, piv = pqr(np.vstack([X, Eaug]))
    rp = _inv_perm(piv)
    R = qr_R(qr, rows=min(qr.shape))
    Rsq = np.triu(R[:np_, :np_])
    Qty0 = qr_qy(qr, tau, np.concatenate([y, np.zeros(Eaug.shape[0])]), transpose=True)
    beta = _bsolve(Rsq, Qty0[:np_])
    rss_bSb = float(np.sum(Qty0[np_:] ** 2)) + rss_extra
    dift = sl_ift(ldS["Sl"], Rsq, X, y, beta, piv, rp)
    P = _bsolve(Rsq, np.eye(np_))
    PP = (P @ P.T)[np.ix_(rp, rp)]
    ldetXXS = 2 * float(np.sum(np.log(np.abs(np.diag(Rsq)))))
    dXXS = d_detXXS(ldS["Sl"], PP, nt=nt)
    reml = (rss_bSb / (phi * gamma) + (nobs / gamma - Mp) * np.log(2 * np.pi * phi)
            + Mp * np.log(gamma) + ldetXXS - ldS["ldetS"]) / 2
    reml_pen = (dift["bSb"] / (phi * gamma) - Mp * np.log(2 * np.pi * phi) + Mp * np.log(gamma)
                + ldetXXS - ldS["ldetS"]) / 2
    reml1 = (dXXS["d1"][~fixed] - ldS["ldet1"] + (dift["rss1"][~fixed] + dift["bSb1"][~fixed])
             / (phi * gamma)) / 2
    reml2 = (dXXS["d2"][np.ix_(~fixed, ~fixed)] - ldS["ldet2"]
             + (dift["rss2"][np.ix_(~fixed, ~fixed)] + dift["bSb2"][np.ix_(~fixed, ~fixed)])
             / (phi * gamma)) / 2
    if not phi_fixed:
        nn = reml1.shape[0]
        reml1 = np.concatenate([reml1, [(-rss_bSb / (phi * gamma) + nobs / gamma - Mp) / 2]])
        dd = np.concatenate([-(dift["rss1"][~fixed] + dift["bSb1"][~fixed]), [rss_bSb]]) / (2 * phi * gamma)
        reml2 = np.vstack([np.hstack([reml2, dd[:nn, None]]), dd[None, :]])
    return {"reml": float(reml), "reml1": reml1, "reml2": reml2, "beta": beta[rp], "PP": PP,
            "rp": ldS["rp"], "rss": dift["rss"] + rss_extra, "nobs": nobs, "d1b": dift["d1b"],
            "reml_pen": float(reml_pen)}


def fast_REML_fit(Sl, X, y, rho, L=None, rho_0=None, log_phi=0.0, phi_fixed=True, rss_extra=0.0,
                  nobs=None, Mp=0, conv_tol=_EPS ** 0.5, nt=1, gamma=1.0):
    """Port of mgcv ``fast.REML.fit``: Newton optimization of (fast) REML.

    ``X`` must already have the Sl initial reparameterization applied and any
    unidentifiable coefficients dropped (see :func:`sl_Xprep`).
    """
    maxNstep = 5
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    rho = np.atleast_1d(np.asarray(rho, dtype=float))
    if nobs is None:
        nobs = X.shape[0]
    np_ = X.shape[1]
    if X.shape[0] > np_:
        qr, tau, piv = pqr(X)
        rp = _inv_perm(piv)
        X = np.triu(qr_R(qr, rows=np_))[:, rp]
        yq = qr_qy(qr, tau, y, transpose=True)
        rss_extra = rss_extra + float(np.sum(yq[np_:] ** 2))
        y = yq[:np_]
    if L is None:
        L = np.eye(rho.shape[0])
        if rho_0 is None:
            rho_0 = np.zeros(L.shape[0])
    else:
        L = np.asarray(L, dtype=float)
        if rho_0 is None:
            rho_0 = np.zeros(L.shape[0])
        rho = LinpackQR(L).coef(rho - np.asarray(rho_0, dtype=float))
    rho_0 = np.asarray(rho_0, dtype=float)
    fixed = np.zeros(L.shape[0], dtype=bool)
    best = sl_fit(Sl, X, y, L @ rho + rho_0, fixed, log_phi, phi_fixed, rss_extra, nobs, Mp, nt=nt,
                  gamma=gamma)
    reml_scale = abs(best["reml"]) + best["rss"] / best["nobs"]
    nr = rho_0.shape[0]
    if not phi_fixed:
        rho = np.concatenate([rho, [log_phi]])
        rho_0 = np.concatenate([rho_0, [0.0]])
        L = np.block([[L, np.zeros((L.shape[0], 1))],
                      [np.zeros((1, L.shape[1])), np.ones((1, 1))]])
    grad = L.T @ best["reml1"]
    hess = L.T @ best["reml2"] @ L
    grad2 = np.diag(hess)
    uconv = (np.abs(grad) > reml_scale * conv_tol * 0.1) | (np.abs(grad2) > reml_scale * conv_tol * 0.1)
    if not np.any(uconv):
        warnings.warn("Possible divergence detected in fast.REML.fit")
        uconv = np.ones(grad.shape[0], dtype=bool)
    step_failed = False
    it = 0
    for it in range(1, 201):  # noqa: B007 - it is read after the loop
        hess_u = (L.T @ best["reml2"] @ L)[np.ix_(uconv, uconv)]
        grad_u = (L.T @ best["reml1"])[uconv]
        vals, vecs = r_eigen(hess_u)
        ind = vals < 0
        vals[ind] = -vals[ind]
        thresh = np.max(np.abs(vals)) * _EPS ** 0.5
        vals[vals < thresh] = thresh
        uc_step = -(vecs @ ((vecs.T @ grad_u) / vals))
        ms = np.max(np.abs(uc_step))
        if ms > maxNstep:
            uc_step = maxNstep * uc_step / ms
        step = np.zeros(uconv.shape[0])
        step[uconv] = uc_step
        rho1 = L @ (rho + step) + rho_0
        if not phi_fixed:
            log_phi = rho1[nr]
        trial = sl_fit(Sl, X, y, rho1[:nr], fixed, log_phi, phi_fixed, rss_extra, nobs, Mp, nt=nt,
                       gamma=gamma)
        k = 0
        not_moved = 0
        while trial["reml"] > best["reml"]:
            if trial["reml"] - best["reml"] < conv_tol * reml_scale:
                not_moved += 1
            else:
                not_moved = 0
            if k == 25 or np.sum(rho != rho + step) == 0 or not_moved > 3:
                step_failed = True
                break
            step = step / 2
            k += 1
            rho1 = L @ (rho + step) + rho_0
            if not phi_fixed:
                log_phi = rho1[nr]
            trial = sl_fit(Sl, X, y, rho1[:nr], fixed, log_phi, phi_fixed, rss_extra, nobs, Mp,
                           nt=nt, gamma=gamma)
        if step_failed:
            break
        converged = True
        grad = L.T @ trial["reml1"]
        hess = L.T @ trial["reml2"] @ L
        grad2 = np.diag(hess)
        uconv = (np.abs(grad) > reml_scale * conv_tol * 0.1) | (np.abs(grad2) > reml_scale * conv_tol * 0.1)
        if np.sum(np.abs(grad) > reml_scale * conv_tol):
            converged = False
        if abs(best["reml"] - trial["reml"]) > reml_scale * conv_tol:
            if converged:
                uconv[:] = True
            converged = False
        best = trial
        rho = rho + step
        if converged:
            break
        reml_scale = abs(best["reml"]) + best["rss"] / best["nobs"]
    if it == 200:
        warnings.warn("fast REML optimizer reached iteration limit")
    if step_failed:
        best["conv"] = "step failed"
    elif it == 200:
        best["conv"] = "no convergence in 200 iterations"
    else:
        best["conv"] = "full convergence"
    best["iter"] = it
    best["outer_info"] = {"conv": best["conv"], "iter": it, "grad": grad, "hess": hess}
    best["rho"] = rho
    best["rho_full"] = L @ rho + rho_0
    return best


# ------------------------------------------------------- identifiability


def ident_test(X, E, nt=1):
    """mgcv ``ident.test``: structurally unidentifiable coefficients (0-based)."""
    X = np.asarray(X, dtype=float)
    Xnorm = float(np.linalg.norm(X, "fro"))
    qr, tau, piv = pqr(np.vstack([X / Xnorm, E]))
    R = qr_R(qr, rows=min(qr.shape))
    rank = Rrank(R, tol=_EPS ** 0.75)
    drop = piv[rank:].copy()
    undrop = np.arange(X.shape[1])
    if drop.shape[0] > 0:
        undrop = np.setdiff1d(undrop, drop)
    return {"drop": drop, "undrop": undrop}


def sl_drop(Sl, drop, np_):
    """mgcv ``Sl.drop``: drop coefficients (0-based ``drop``) from Sl."""
    drop = np.asarray(drop, dtype=np.int64)
    if drop.shape[0] == 0:
        return Sl
    Sl = Sl.copy()
    keep_all = np.ones(np_, dtype=bool)
    keep_all[drop] = False
    cholesky = Sl.cholesky
    new_loc = np.cumsum(keep_all)
    dropped_blocks = False
    for blk in Sl:
        ind0 = np.arange(blk.start - 1, blk.stop)
        bdrop = np.isin(ind0, drop)
        if len(blk.S) == 1:
            npd = int(np.sum(bdrop[blk.ind]))
            blk.ind = blk.ind[~bdrop]
            blk.rank = blk.rank - npd
            if blk.rank <= 0:
                dropped_blocks = True
            blk.start = int(new_loc[blk.start - 1])
            blk.stop = int(new_loc[blk.stop - 1])
        else:
            keep = ~bdrop[blk.ind]
            npd = int(np.sum(~keep))
            blk.ind = blk.ind[~bdrop]
            blk.rank = blk.rank - npd
            if blk.rank <= 0:
                dropped_blocks = True
            if blk.get("rS"):
                blk.rS = [r[np.ix_(keep, keep)] if cholesky else r[keep, :] for r in blk.rS]
            blk.S = [s[np.ix_(keep, keep)] for s in blk.S]
            blk.start = int(new_loc[blk.start - 1])
            blk.stop = int(new_loc[blk.stop - 1])
    if dropped_blocks:
        # (sic) faithful to mgcv: uses the last block index b, not i
        b = len(Sl) - 1
        new_b = 0
        for _ in range(len(Sl)):
            if Sl[b].rank > 0:
                Sl[new_b] = Sl[b]
                new_b += 1
    Sl.drop = drop
    return Sl


def sl_Xprep(Sl, X, nt=1):
    """mgcv ``Sl.Xprep``: initial reparameterization of X and dropping of
    unidentifiable coefficients. Returns dict(X, Sl, undrop (0-based), rank, Mp)."""
    X = sl_initial_repara(Sl, X, inverse=False, both_sides=False, cov=False, nt=nt)
    idt = ident_test(X, Sl.E, nt=nt)
    if idt["drop"].shape[0] > 0:
        Sl = sl_drop(Sl, idt["drop"], X.shape[1])
        X = np.delete(X, idt["drop"], axis=1)
    rank = 0
    for blk in Sl:
        rank += blk.rank
    return {"X": X, "Sl": Sl, "undrop": idt["undrop"], "rank": rank, "Mp": X.shape[1] - rank}


def sl_postproc(Sl, fit, undrop, X0, cov=False, scale=-1.0, L=None, nt=1):
    """mgcv ``Sl.postproc``: undo the fitting reparameterizations; with
    ``cov=True`` also Vp, Vc, Ve, edf, edf1, edf2, hat and F."""
    X0 = np.asarray(X0, dtype=float)
    np_ = X0.shape[1]
    undrop = np.asarray(undrop, dtype=np.int64)
    beta = np.zeros(np_)
    beta[undrop] = sl_repara(fit["rp"], fit["beta"], inverse=True)
    beta = sl_initial_repara(Sl, beta, inverse=True, both_sides=True, cov=True, nt=nt)
    if not cov:
        return {"beta": beta}
    d1b = np.zeros((np_, fit["d1b"].shape[1]))
    d1b[undrop, :] = sl_repara(fit["rp"], fit["d1b"].T, inverse=True, both_sides=False).T
    for i in range(d1b.shape[1]):
        d1b[:, i] = sl_initial_repara(Sl, d1b[:, i], inverse=True, both_sides=True, cov=True, nt=nt)
    PP = np.zeros((np_, np_))
    PP[np.ix_(undrop, undrop)] = sl_repara(fit["rp"], fit["PP"], inverse=True)
    PP = sl_initial_repara(Sl, PP, inverse=True, both_sides=True, cov=True, nt=nt)
    XPP = X0 @ PP
    hat = np.sum(XPP * X0, axis=1)
    F = XPP.T @ X0
    edf = np.diag(F).copy()
    edf1 = 2 * edf - np.sum(F.T * F, axis=1)
    if scale <= 0:
        scale = fit["rss"] / (fit["nobs"] - float(np.sum(edf)))
    Vp = PP * scale
    if L is not None:
        d1b = d1b @ L
    M = d1b.shape[1]
    vals, vecs = r_eigen(fit["outer_info"]["hess"])
    ind = vals <= 0
    vals = vals.copy()
    vals[ind] = 0
    vals[~ind] = 1 / np.sqrt(vals[~ind])
    rV = (vals[:, None] * vecs.T)[:, :M]
    V_sp = rV.T @ rV
    Vc = (rV @ d1b.T).T @ (rV @ d1b.T)
    Vc = Vp + Vc
    edf2 = np.sum(Vc * (X0.T @ X0), axis=1) / scale
    return {"beta": beta, "Vp": Vp, "Vc": Vc, "Ve": F @ Vp, "V_sp": V_sp, "edf": edf, "edf1": edf1,
            "edf2": edf2, "hat": hat, "F": F, "scale": scale}
