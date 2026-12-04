"""Model setup: port of mgcv ``gam.setup``, ``initial.spg`` and
``get.null.coef`` (``mgcv.r``).

``gam_setup`` assembles the parametric model matrix, constructs and
side-constrains the smooths, builds the penalty list, the matrix L mapping
working log smoothing parameters to the log smoothing parameters multiplying
each penalty, any fixed log smoothing parameters (``lsp0``), and coefficient
names. The result corresponds to mgcv's ``G`` list.
"""

from __future__ import annotations

import math

import numpy as np

from ..formula.design import model_matrix
from ..formula.evaluate import Factor
from ..formula.gamformula import SplitGamFormula
from ..linalg.linpack import LinpackQR
from ..smooths.side import gam_side
from ..smooths.smoothcon import get_var, smooth_con

__all__ = ["GamSetup", "gam_setup", "initial_spg", "get_null_coef", "initial_sp"]

_EPS = np.finfo(float).eps


class GamSetup(dict):
    """mgcv's ``G`` object: a dict with attribute access."""

    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e

    def __setattr__(self, k, v):
        self[k] = v


def _model_offset(mf, pterms):
    off = None
    for j in pterms.offset:
        lab = pterms.var_labels[j]
        v = np.asarray(mf[lab], dtype=np.float64)
        off = v.copy() if off is None else off + v
    if mf.offset is not None:
        off = mf.offset.copy() if off is None else off + mf.offset
    return off


def gam_setup(split: SplitGamFormula, mf, knots=None, sp=None, min_sp=None, H=None,
              absorb_cons=True, sparse_cons=0, select=False, idLinksBases=True,
              scale_penalty=True, paraPen=None, drop_intercept=False, apply_by=True,
              mod_con=0, env=None, contrasts=None) -> GamSetup:
    """Port of mgcv ``gam.setup`` (single linear predictor)."""
    m = len(split.smooth_specs)
    if m == 0 and not split.pfok:
        raise ValueError("You've got no model....")
    G = GamSetup(m=m, min_sp=min_sp, H=H, pearson_extra=0.0, dev_extra=0.0, n_true=-1,
                 pterms=split.pterms)
    pterms = split.pterms
    G.intercept = pterms.intercept
    offset = _model_offset(mf, pterms)
    G.offset = None if offset is None else np.asarray(offset, dtype=np.float64)
    if drop_intercept and not pterms.intercept:
        pterms.intercept = True
    X, dspec = model_matrix(pterms, mf, contrasts=contrasts)
    if drop_intercept:
        keep = dspec.assign > 0
        X = X[:, keep]
        dspec.colnames = [c for c, k in zip(dspec.colnames, keep, strict=True) if k]
        dspec.assign = dspec.assign[keep]
        G.intercept = False
    G.design = dspec
    G.nsdf = X.shape[1]
    G.assign = dspec.assign
    G.xlevels = dspec.xlevels
    G.contrasts = dspec.contrasts
    PP = parametric_penalty(pterms, dspec.assign, paraPen, sp) if paraPen else None
    if PP is not None:
        nind = len(PP["sp"])
        if sp is not None:
            sp = np.atleast_1d(np.asarray(sp, dtype=float))[nind:]
        if min_sp is not None:
            min_sp = np.atleast_1d(np.asarray(min_sp, dtype=float))
            PP["min_sp"] = min_sp[:nind]
            min_sp = min_sp[nind:]
    specs = [s.copy() for s in split.smooth_specs]
    id_list: dict = {}
    if m > 0 and idLinksBases:
        for i in range(m):
            sid = specs[i].id
            if sid is None:
                continue
            if sid in id_list:
                base = specs[id_list[sid]["sm_i"][0]]
                specs[i] = _clone_smooth_spec(base, specs[i])
                id_list[sid]["sm_i"].append(i)
                for j, t in enumerate(specs[i].term):
                    v = get_var(t, mf, env)
                    id_list[sid]["data"][j] = _cat(id_list[sid]["data"][j], v)
            else:
                id_list[sid] = {"sm_i": [i], "data": [get_var(t, mf, env) for t in specs[i].term]}
    sm = []
    for i in range(m):
        sid = specs[i].id
        if sid is None or not idLinksBases:
            sml = smooth_con(specs[i], mf, knots, absorb_cons, scale_penalty=scale_penalty,
                             null_space_penalty=select, sparse_cons=sparse_cons,
                             apply_by=apply_by, mod_con=mod_con, env=env)
        else:
            iddata = dict(zip(specs[i].term, id_list[sid]["data"], strict=True))
            if specs[i].by != "NA":
                byv = get_var(specs[i].by, mf, env)
                if byv is not None:
                    iddata[specs[i].by] = byv
            sml = smooth_con(specs[i], iddata, knots, absorb_cons, n=mf.n, dataX=mf,
                             scale_penalty=scale_penalty, null_space_penalty=select,
                             sparse_cons=sparse_cons, apply_by=apply_by, mod_con=mod_con, env=env)
        sm.extend(sml)
    m = len(sm)
    G.m = m
    if m > 0:
        sm = gam_side(sm, X, tol=_EPS ** 0.5)
    # ---- L matrix and sp names -------------------------------------------------
    idx: dict = {}
    Lrows: list = []
    Lcols = 0
    Lblocks = []  # (row_start, col_start, matrix)
    lsp_names: list[str] = []
    sp_names: list[str] = []
    nrowL = 0
    for s in sm:
        length_S = len(s.S)
        Li = np.eye(length_S) if s.L is None else np.asarray(s.L, dtype=float)
        if length_S > 0:
            if length_S == 1:
                lspn = [s.label]
            else:
                lspn = [f"{s.label}{k + 1}" for k in range(length_S)]
            spn = lspn[: Li.shape[1]]
        if s.id is None or s.id not in idx:
            if s.id is not None:
                idx[s.id] = {"c": Lcols, "nc": Li.shape[1]}
            Lblocks.append((nrowL, Lcols, Li))
            nrowL += Li.shape[0]
            Lcols += Li.shape[1]
            if length_S > 0:
                sp_names.extend(spn)
                lsp_names.extend(lspn)
        else:
            if Li.shape[1] > idx[s.id]["nc"]:
                raise ValueError("Later terms sharing an `id' can not have more smoothing "
                                 "parameters than the first such term")
            Lblocks.append((nrowL, idx[s.id]["c"], Li))
            nrowL += Li.shape[0]
            if length_S > 0:
                lsp_names.extend(lspn)
    L = np.zeros((nrowL, Lcols))
    for r0, c0, Li in Lblocks:
        L[r0:r0 + Li.shape[0], c0:c0 + Li.shape[1]] = Li
    _ = Lrows
    # ---- model matrix ---------------------------------------------------------
    first_para = G.nsdf + 1
    Xs = [X]
    for s in sm:
        n_para = s.X.shape[1]
        s.first_para = first_para
        first_para += n_para
        s.last_para = first_para - 1
        Xs.append(s.X)
        s.X = None
    X = np.asfortranarray(np.hstack(Xs)) if len(Xs) > 1 else np.asfortranarray(X)
    G.smooth = sm
    G.cmX = X.mean(axis=0)
    G.X = X
    n_p = X.shape[1]
    # ---- smoothing parameters -------------------------------------------------
    ok = sp is not None
    if ok:
        sp = np.atleast_1d(np.asarray(sp, dtype=float))
        if sp.shape[0] < L.shape[1]:
            import warnings

            warnings.warn("Supplied smoothing parameter vector is too short - ignored.")
            ok = False
        elif np.any(np.isnan(sp)):
            import warnings

            warnings.warn("NA's in supplied smoothing parameter vector - ignoring.")
            ok = False
        elif sp.shape[0] == 0:
            ok = False
    G.sp = sp[: L.shape[1]].copy() if ok else -np.ones(L.shape[1])
    G.sp_names = sp_names
    k = 0
    for s in sm:
        Li = np.eye(len(s.S)) if s.L is None else s.L
        if s.id is None:
            if s.sp is not None:
                spi = np.atleast_1d(s.sp)
                if spi.shape[0] != Li.shape[1]:
                    raise ValueError("incorrect number of smoothing parameters supplied for a smooth term")
                G.sp[k:k + Li.shape[1]] = spi
            k += Li.shape[1]
        else:
            if not idx[s.id].get("sp_done"):
                if s.sp is not None:
                    spi = np.atleast_1d(s.sp)
                    if spi.shape[0] != Li.shape[1]:
                        raise ValueError("incorrect number of smoothing parameters supplied for a smooth term")
                    c = idx[s.id]["c"]
                    G.sp[c:c + idx[s.id]["nc"]] = spi
                idx[s.id]["sp_done"] = True
                k += idx[s.id]["nc"]
    k = 0
    for v in idx.values():
        v["sp_done"] = False
    for s in sm:
        if s.id is not None:
            if idx[s.id]["nc"] > 0:
                c = idx[s.id]["c"]
                s.sp = G.sp[c:c + idx[s.id]["nc"]].copy()
            if not idx[s.id]["sp_done"]:
                idx[s.id]["sp_done"] = True
                k += idx[s.id]["nc"]
        else:
            nc = len(s.S) if s.L is None else s.L.shape[1]
            if nc > 0:
                s.sp = G.sp[k:k + nc].copy()
            k += nc
    if min_sp is not None:
        min_sp = np.atleast_1d(np.asarray(min_sp, dtype=float))
        if min_sp.shape[0] < L.shape[0]:
            raise ValueError("length of min.sp is wrong.")
        min_sp = min_sp[: L.shape[0]]
        if np.any(np.isnan(min_sp)):
            raise ValueError("NA's in min.sp.")
        if np.any(min_sp < 0):
            raise ValueError("elements of min.sp must be non negative.")
    k_sp = 0
    G.rank = []
    G.S = []
    G.off = []
    for s in sm:
        for j, Sj in enumerate(s.S):
            G.off.append(s.first_para)
            G.S.append(Sj)
            G.rank.append(s.rank[j])
            if min_sp is not None:
                if H is None:
                    H = np.zeros((n_p, n_p))
                sl = slice(s.first_para - 1, s.last_para)
                H[sl, sl] += min_sp[k_sp] * Sj
            k_sp += 1
    G.n_paraPen = 0
    if PP is not None:
        PL = PP["L"]
        L = np.block([[L, np.zeros((L.shape[0], PL.shape[1]))],
                      [np.zeros((PL.shape[0], L.shape[1])), PL]])
        G.off = list(PP["off"]) + G.off
        G.S = list(PP["S"]) + G.S
        G.rank = list(PP["rank"]) + G.rank
        G.sp = np.concatenate([PP["sp"], G.sp])
        lsp_names = list(PP["full_sp_names"]) + lsp_names
        sp_names = list(PP["sp_names"]) + sp_names
        G.sp_names = sp_names
        G.n_paraPen = len(PP["off"])
        if PP.get("min_sp") is not None:
            if H is None:
                H = np.zeros((n_p, n_p))
            for i, Si in enumerate(PP["S"]):
                ind = slice(PP["off"][i] - 1, PP["off"][i] - 1 + Si.shape[1])
                H[ind, ind] += PP["min_sp"][i] * Si
    fix_ind = G.sp >= 0
    if np.any(fix_ind):
        lsp0 = G.sp[fix_ind].copy()
        zero = lsp0 == 0
        ef0 = np.zeros(lsp0.shape[0])
        for i in np.flatnonzero(zero):
            ii = slice(G.off[i] - 1, G.off[i] - 1 + G.S[i].shape[1])
            ef0[i] = np.linalg.norm(G.X[:, ii], "fro") ** 2 / np.linalg.norm(G.S[i], "fro") * _EPS * 0.1
        lsp0[~zero] = np.log(lsp0[~zero])
        lsp0[zero] = np.log(ef0[zero])
        lsp0 = L[:, fix_ind] @ lsp0
        L = L[:, ~fix_ind]
        G.sp = G.sp[~fix_ind]
        G.sp_names = [nm for nm, f in zip(sp_names, fix_ind, strict=True) if not f]
    else:
        lsp0 = np.zeros(L.shape[0])
    G.H = H
    if L.shape[0] == L.shape[1] and np.array_equal(L, np.eye(L.shape[1])):
        L = None
    G.L = L
    G.lsp0 = lsp0
    G.lsp_names = lsp_names
    if not absorb_cons:
        raise NotImplementedError("absorb_cons=False is not supported yet")
    resp = split.response_label
    y = mf[resp] if resp is not None else None
    if isinstance(y, np.ndarray) and y.ndim == 2 and y.shape[1] == 1:
        y = y[:, 0]
    G.y = y
    G.n = mf.n
    G.w = np.ones(mf.n) if mf.weights is None else mf.weights
    term_names = list(dspec.colnames[: G.nsdf])
    n_sp0 = 0
    for s in sm:
        if s.df > 0:
            term_names.extend(f"{s.label}.{k + 1}" for k in range(s.last_para - s.first_para + 1))
        n_sp = len(s.S)
        if n_sp:
            s.first_sp = n_sp0 + 1
            n_sp0 = s.last_sp = n_sp0 + n_sp
    G.term_names = term_names
    G.pP = None
    return G


def parametric_penalty(pterms, assign, paraPen, sp0):
    """mgcv ``parametricPenalty``: penalties on parametric terms.

    ``paraPen`` maps term labels to either a list of penalty matrices or a dict
    with optional keys ``L``, ``rank``, ``sp`` and ``S`` (list of matrices).
    """
    S, off, rank, sp, full_names, sp_names = [], [], [], [], [], []
    Lblocks = []
    tind = list(dict.fromkeys(int(a) for a in assign))
    for t in tind:
        if t <= 0:
            continue
        label = pterms.term_labels[t - 1]
        P = paraPen.get(label)
        if P is None:
            continue
        if isinstance(P, dict):
            Li = P.get("L")
            spi = P.get("sp")
            ranki = P.get("rank")
            mats = P.get("S", [v for k, v in P.items() if k not in ("L", "sp", "rank")])
        else:
            Li = spi = ranki = None
            mats = list(P) if isinstance(P, (list, tuple)) else [P]
        mats = [np.atleast_2d(np.asarray(Mi, dtype=float)) for Mi in mats]
        ind = np.flatnonzero(np.asarray(assign) == t)
        np_ = len(mats)
        if ranki is not None and len(np.atleast_1d(ranki)) != np_:
            raise ValueError("`rank' has wrong length in `paraPen'")
        for i, Mi in enumerate(mats):
            if Mi.shape[0] != Mi.shape[1] or Mi.shape[0] != ind.shape[0]:
                raise ValueError(" a parametric penalty has wrong dimension")
            S.append(Mi)
            off.append(int(ind.min()) + 1)
            if ranki is None:
                ev = np.linalg.eigvalsh(Mi)
                rank.append(int(np.sum(ev > ev.max() * _EPS * 10)))
            else:
                rank.append(int(np.atleast_1d(ranki)[i]))
        if np_:
            Li = np.eye(np_) if Li is None else np.atleast_2d(np.asarray(Li, dtype=float))
            if Li.shape[0] != np_:
                raise ValueError("L has wrong dimension in `paraPen'")
            Lblocks.append(Li)
            nc = Li.shape[1]
            if spi is None:
                sp.extend([-1.0] * nc)
            else:
                spi = np.atleast_1d(np.asarray(spi, dtype=float))
                if spi.shape[0] != nc:
                    raise ValueError("`sp' dimension wrong in `paraPen'")
                sp.extend(spi.tolist())
            sp_names.extend([f"{label}{k + 1}" for k in range(nc)] if nc > 1 else [label])
            full_names.extend([f"{label}{k + 1}" for k in range(np_)] if np_ > 1 else [label])
    if not S:
        return None
    nr = sum(b.shape[0] for b in Lblocks)
    nc = sum(b.shape[1] for b in Lblocks)
    L = np.zeros((nr, nc))
    r0 = c0 = 0
    for b in Lblocks:
        L[r0:r0 + b.shape[0], c0:c0 + b.shape[1]] = b
        r0 += b.shape[0]
        c0 += b.shape[1]
    sp = np.asarray(sp, dtype=float)
    if sp0 is not None:
        sp0 = np.atleast_1d(np.asarray(sp0, dtype=float))
        if sp0.shape[0] < sp.shape[0]:
            raise ValueError("`sp' too short")
        sp0 = sp0[: sp.shape[0]]
        sp = np.where(sp < 0, sp0, sp)
    return dict(S=S, off=off, sp=sp, L=L, rank=rank, full_sp_names=full_names, sp_names=sp_names)


def _cat(a, b):
    if isinstance(a, Factor) or isinstance(b, Factor):
        raise NotImplementedError("id linked factor variables are not supported yet")
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if b.ndim == 1:
        b = b[:, None]
    return np.hstack([a, b]).ravel(order="F")


def _clone_smooth_spec(specb, spec):
    """mgcv ``clone.smooth.spec``."""
    if specb.dim != spec.dim:
        raise ValueError("`id' linked smooths must have same number of arguments")
    out = specb.copy()
    out.term = list(spec.term)
    out.label = spec.label
    out.by = spec.by
    if hasattr(out, "margin"):
        k = 0
        for i, mg in enumerate(out.margin):
            if getattr(spec, "margin", None) is None:
                for j in range(len(mg.term)):
                    mg.term[j] = spec.term[k]
                    k += 1
                mg.label = ""
            else:
                mg.term = list(spec.margin[i].term)
                mg.label = spec.margin[i].label
                mg.xt = spec.margin[i].xt
    else:
        out.xt = spec.xt
    return out


# -------------------------------------------------------------- initial sp


def initial_sp(X, S, off, expensive=False, XX=False):
    """mgcv ``initial.sp`` (cheap default path)."""
    try:
        from .magic import initial_sp as _isp  # exact port lives with magic
        return _isp(X, S, off, expensive=expensive, XX=XX)
    except (ImportError, AttributeError):
        pass
    n_p = len(S)
    def_sp = np.zeros(n_p)
    if n_p == 0:
        return def_sp
    ldxx = np.diag(X).copy() if XX else np.sum(X * X, axis=0)
    ldss = np.zeros_like(ldxx)
    pen = np.zeros(ldxx.shape[0], dtype=bool)
    for i in range(n_p):
        Si = S[i]
        maS = np.max(np.abs(Si))
        rsS = np.mean(np.abs(Si), axis=1)
        csS = np.mean(np.abs(Si), axis=0)
        dS = np.abs(np.diag(Si))
        thresh = _EPS ** 0.8 * maS
        ind = (rsS > thresh) & (csS > thresh) & (dS > thresh)
        ss = np.diag(Si)[ind]
        start = off[i] - 1
        finish = start + Si.shape[1]
        xx = ldxx[start:finish][ind]
        pen[start:finish] |= ind
        sizeXX = np.mean(xx)
        sizeS = np.mean(ss)
        if sizeS <= 0:
            raise ValueError(f"S[[{i + 1}]] matrix is not +ve definite.")
        def_sp[i] = sizeXX / sizeS
        ldss[start:finish] += def_sp[i] * np.diag(Si)
    ind = (ldss > 0) & pen & (ldxx > 0)
    ldxx = ldxx[ind]
    ldss = ldss[ind]
    while np.mean(ldxx / (ldxx + ldss)) > 0.4:
        def_sp *= 10
        ldss *= 10
    while np.mean(ldxx / (ldxx + ldss)) < 0.4:
        def_sp /= 10
        ldss /= 10
    return def_sp


def initial_spg(x, y, weights, family, S, rank, off, offset=None, L=None, lsp0=None, type_=1,
                start=None, mustart=None, etastart=None, E=None):
    """mgcv ``initial.spg`` for exponential and extended families."""
    if len(S) == 0:
        return np.zeros(0)
    ini = family.initialize(y, weights)
    if mustart is None:
        if start is not None:
            etastart = x @ start
        if etastart is not None:
            mustart = family.linkinv(etastart)
        else:
            mustart = ini.mustart
    weights = ini.weights
    if family.is_extended:
        Ddo = family.Dd(ini.y, mustart, family.get_theta(), weights)
        mu_eta2 = family.mu_eta(family.linkfun(mustart)) ** 2
        w = 0.5 * Ddo["Dmu2"] * mu_eta2
        if np.any(w < 0):
            w = 0.5 * Ddo["EDmu2"] * mu_eta2
    else:
        w = weights * family.mu_eta(family.linkfun(mustart)) ** 2 / family.variance(mustart)
    w = np.sqrt(w)
    if type_ == 1:
        lam = initial_sp(w[:, None] * x, S, off)
    else:
        csX = np.sum((w[:, None] * x) ** 2, axis=0)
        lam = np.zeros(len(S))
        for i in range(len(S)):
            ind = slice(off[i] - 1, off[i] - 1 + S[i].shape[1])
            lam[i] = np.sum(csX[ind]) / np.sqrt(np.sum(S[i] ** 2))
    if L is not None:
        lsp = np.log(lam)
        if lsp0 is None:
            lsp0 = np.zeros(L.shape[0])
        coef = LinpackQR(L).coef(lsp - lsp0)
        coef = np.where(np.isnan(coef), 0.0, coef)
        lam = np.exp(coef)
    return lam


def get_null_coef(G, start=None, etastart=None, mustart=None):
    """mgcv ``get.null.coef``: coefficients of the null (constant mean) model."""
    family = G.family
    ini = family.initialize(G.y, G.w)
    y = ini.y
    mum = np.full_like(y, float(np.mean(y)), dtype=np.float64)
    etam = family.linkfun(mum)
    null_coef = LinpackQR(G.X).coef(etam)
    null_coef[np.isnan(null_coef)] = 0.0
    null_scale = float(np.sum(family.dev_resids(y, mum, ini.weights))) / G.X.shape[0]
    return null_coef, null_scale


_ = math
