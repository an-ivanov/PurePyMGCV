"""Smooth construction wrapper and prediction matrices: ports of mgcv
``smoothCon``, ``PredictMat``, ``ExtractData``, ``get.var``,
``smooth.construct3`` and ``Predict.matrix3`` (``smooth.r``).

``smooth_con`` builds the basis, applies ``by`` variables (numeric
multiplication or one copy per factor level), rescales penalties, absorbs the
identifiability constraints into the parameterization (via R's LINPACK QR, as
mgcv) and optionally adds null space penalties (``select=TRUE``).
``predict_mat`` repeats exactly the same steps on new data.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np

from .._threads import single_blas_thread
from ..formula.evaluate import Factor, evaluate, get_column, r_colmeans
from ..formula.frame import ModelFrame
from ..formula.parser import parse
from ..linalg.lapack import pchol, r_eigen
from ..linalg.linpack import LinpackQR
from .registry import Smooth, get_smooth_class
from .spec import SmoothSpec, TensorSmoothSpec

__all__ = ["smooth_con", "predict_mat", "get_var", "extract_data"]

_EPS = np.finfo(float).eps


# ------------------------------------------------------------------- get.var


def get_var(txt: str, data, env=None):
    """mgcv ``get.var``: a variable by name or by evaluating ``txt`` on data.

    Returns a float array, a :class:`Factor`, or ``None`` if unavailable.
    """
    if txt is None or txt == "NA" or data is None:
        return None
    if isinstance(data, ModelFrame):
        if txt in data.vars:
            return data.vars[txt]
        src = data.vars
    else:
        src = data
    try:
        x = get_column(src, txt)
    except (KeyError, TypeError):
        x = None
    if x is None:
        try:
            x = evaluate(parse(txt), src, env)
        except Exception:
            return None
    if isinstance(x, Factor):
        return x
    if isinstance(x, (list, tuple)):
        x = np.asarray(x)
    if not isinstance(x, np.ndarray):
        return None
    if x.dtype.kind == "b":
        x = x.astype(np.float64)
    if x.dtype.kind not in "fiu":
        return None
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    return x


@dataclass(frozen=True)
class SweepDrop:
    """mgcv "sweepDrop" constraint: column ``drop`` (1-based) is deleted and the
    remaining columns have ``constants`` (C[-drop]) swept out."""

    drop: int
    constants: np.ndarray


class _Extracted:
    __slots__ = ("data", "knots", "index")

    def __init__(self, data, knots, index):
        self.data = data
        self.knots = knots
        self.index = index


def extract_data(obj, data, knots, env=None) -> _Extracted:
    """mgcv ``ExtractData``: the term variables (and by variable) of a smooth."""
    dat = {}
    knt = {}
    for t in obj.term:
        v = get_var(t, data, env)
        if v is None:
            raise ValueError(f"variable '{t}' required by smooth {obj.label} not found")
        if isinstance(v, np.ndarray) and v.ndim == 2:
            raise NotImplementedError(
                "smooths of matrix arguments (linear functional terms) are not supported yet")
        dat[t] = v
        if knots is not None and t in knots and knots[t] is not None:
            knt[t] = np.asarray(knots[t], dtype=np.float64)
    if obj.by != "NA":
        by = get_var(obj.by, data, env)
        if by is not None:
            dat[obj.by] = by
    return _Extracted(dat, knt if knt else None, None)


def _construct(spec, data, knots):
    if isinstance(spec, TensorSmoothSpec):
        cls = get_smooth_class("tensor.inter" if spec.inter else "tensor")
    else:
        cls = get_smooth_class(spec.bs)
    return cls.construct(spec, data, knots)


def smooth_construct3(spec, data, knots, env=None) -> Smooth:
    dk = extract_data(spec, data, knots, env)
    sm = _construct(spec, dk.data, dk.knots)
    sm.ind = dk.index
    if sm.point_con is not None:
        pc = sm.point_con
        if isinstance(pc, list):
            raise NotImplementedError("general linear constraints via pc are not supported yet")
        pdata = {k: np.atleast_1d(np.asarray(v, dtype=np.float64)) for k, v in pc.items()}
        sm.C = np.atleast_2d(sm.predict_matrix(pdata))
        sm.always_apply = True
    return sm


def predict_matrix3(sm: Smooth, data, env=None):
    dk = extract_data(sm, data, None, env)
    X = sm.predict_matrix(dk.data)
    return X, dk.index


# ------------------------------------------------------------------ helpers


def _norm_I(X):  # R norm(X, "I"): max absolute row sum
    return float(np.max(np.sum(np.abs(X), axis=1))) if X.size else 0.0


def _norm_O(X):  # R norm(X) default "O": max absolute column sum
    return float(np.max(np.sum(np.abs(X), axis=0))) if X.size else 0.0


def _r_sd(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n < 2:
        return float("nan")
    m = np.mean(x)
    return math.sqrt(np.sum((x - m) ** 2) / (n - 1))


def _absorb_rows(qrc: LinpackQR, A: np.ndarray, j: int) -> np.ndarray:
    """t(qr.qty(qrc, t(A))[(j+1):k, ]) : A Z for the constraint null space Z."""
    return np.asfortranarray(qrc.qty(np.asarray(A).T)[j:, :].T)


# ----------------------------------------------------------------- smoothCon


@single_blas_thread  # eigen bases depend on BLAS rounding: see _threads
def smooth_con(spec, data, knots=None, absorb_cons=False, scale_penalty=True, n=None,
               dataX=None, null_space_penalty=False, sparse_cons=0, diagonal_penalty=False,
               apply_by=True, mod_con=0, env=None) -> list[Smooth]:
    """Port of mgcv ``smoothCon``; returns a list of constructed smooths."""
    sm = smooth_construct3(spec, data, knots, env)
    if n is None:
        n = data.n if isinstance(data, ModelFrame) else sm.X.shape[0]
    if mod_con == 1:
        sm.C = sm.Cp = None
    drop = -1
    if sm.C is None:
        if sparse_cons <= 0:
            sm.C = r_colmeans(sm.X).reshape(1, -1)
            if sparse_cons == -1:
                vcol = np.var(sm.X, axis=0, ddof=1)
                drop = int(np.flatnonzero(vcol == vcol.min())[0]) + 1
        else:  # sparse constraints for sparse terms
            if sparse_cons == 1:
                X = np.asarray(sm.X)
                xsd = np.std(X, axis=0, ddof=1) if X.shape[0] > 1 else np.zeros(X.shape[1])
                if np.sum(xsd == 0):
                    sm.C = int(np.flatnonzero(xsd == 0)[0]) + 1  # index of coef to set to zero
                else:
                    xz = np.sum(X == 0, axis=0)
                    sm.C = int(np.flatnonzero(xz == xz.min())[0]) + 1
            elif sparse_cons == 2:
                sm.C = -1  # params sum to zero
            else:
                raise ValueError("unimplemented sparse constraint type requested")
        always_con = False
    else:
        if mod_con == 2 and sm.Cp is not None:
            sm.C = sm.Cp
        if mod_con >= 3:
            sm.Cp = None
        always_con = bool(sm.always_apply)
    if sm.df is None:
        sm.df = sm.bs_dim
    if getattr(spec, "fixed", False):
        sm.S = []
    sm.S_scale = [1.0] * len(sm.S)
    if scale_penalty and len(sm.S) > 0 and not sm.no_rescale:
        maXX = _norm_I(sm.X) ** 2
        for i in range(len(sm.S)):
            maS = _norm_O(sm.S[i]) / maXX
            sm.S[i] = sm.S[i] / maS
            sm.S_scale[i] = maS
    if dataX is not None:
        X, ind = predict_matrix3(sm, dataX, env)
        sm.X = X
        sm.ind = ind
    matrix_arg = (sm.ind is None and sm.X.shape[0] != n) or (sm.ind is not None and len(sm.ind) != n)
    if matrix_arg:
        raise NotImplementedError("summation convention (matrix arguments) not supported yet")
    if sm.ind is not None:
        sm.X = sm.X[sm.ind]
    by = None
    if spec.by != "NA" and not sm.by_done:
        by = get_var(spec.by, data if dataX is None else dataX, env)
        if by is None:
            raise ValueError("Can't find by variable")
        if not isinstance(by, Factor) and not always_con:
            if _r_sd(by) > r_mean_fast(by) * _EPS * 1000:
                sm.C = np.zeros((0, 1))
                sm.Cp = None
    if absorb_cons and drop > 0 and isinstance(sm.C, np.ndarray) and sm.C.ndim == 2 and sm.C.shape[0] > 0:
        # sweep and drop constraints have to be applied before by variables
        if sm.by_done:
            warnings.warn("sweep and drop constraints unlikely to work well with self handling of by vars")
        cvec = np.asarray(sm.C, dtype=np.float64).ravel(order="F")
        qrc = SweepDrop(drop, np.delete(cvec, drop - 1))
        sm.X = np.asfortranarray(np.delete(sm.X, drop - 1, axis=1) - qrc.constants[None, :])
        D_exists = isinstance(sm.D, list) and len(sm.D) == len(sm.S)
        sm.S = [np.delete(np.delete(Sl, drop - 1, axis=0), drop - 1, axis=1) for Sl in sm.S]
        if D_exists:
            sm.D = [np.delete(Dl, drop - 1, axis=1) for Dl in sm.D]
        sm.qrc = qrc
        sm.n_cons = 1
        sm.Cp = None
        sm.C = 0
        sm.rank = _pmin(sm.rank, sm.X.shape[1])
        sm.df = sm.df - 1
        sm.null_space_dim = max(0, sm.null_space_dim - 1)

    # ---- by variables -------------------------------------------------------
    if spec.by != "NA" and not sm.by_done:
        if isinstance(by, Factor):
            sml = []
            lev = list(by.levels)
            if by.ordered and len(lev) > 1:
                lev = lev[1:]
            bys = by.as_strings()
            for lv in lev:
                smj = sm.clone()
                dum = (bys == lv).astype(np.float64)
                smj.X = dum[:, None] * sm.X
                smj.by_level = lv
                smj.label = f"{sm.label}:{spec.by}{lv}"
                sml.append(smj)
        else:
            sm1 = sm.clone()
            if by.shape[0] != sm.X.shape[0]:
                raise ValueError("`by' variable must be same dimension as smooth arguments")
            sm1.X = by[:, None] * sm.X
            sm1.label = f"{sm.label}:{spec.by}"
            sml = [sm1]
    else:
        sml = [sm]

    # ---- absorb constraints -------------------------------------------------
    if absorb_cons:
        k = sm.X.shape[1]
        if sm.Cp is not None and isinstance(sm.Cp, np.ndarray) and sm.Cp.ndim == 2:
            raise NotImplementedError("separate prediction constraints (Cp) not supported yet")
        C = sm.C
        if isinstance(C, np.ndarray) and C.ndim == 2:
            j = C.shape[0]
            if j > 0:
                indi = np.flatnonzero(np.sum(C, axis=0) != 0)
                nx = indi.shape[0]
                if nx < C.shape[1] and drop < 0:
                    nc = j
                    nz = nx - nc
                    qrc = LinpackQR(C[:, indi].T)
                    for smi in sml:
                        newS = []
                        for Sl in sm.S:
                            ZSZ = Sl.copy()
                            if nz > 0:
                                ZSZ[indi[:nz], :] = qrc.qty(Sl[indi, :])[nc:nx, :]
                            ZSZ = np.delete(ZSZ, indi[nz:nx], axis=0)
                            if nz > 0:
                                ZSZ[:, indi[:nz]] = qrc.qty(ZSZ[:, indi].T)[nc:nx, :].T
                            newS.append(np.delete(ZSZ, indi[nz:nx], axis=1))
                        smi.S = newS
                        Xi = smi.X.copy()
                        if nz > 0:
                            Xi[:, indi[:nz]] = qrc.qty(smi.X[:, indi].T)[nc:nx, :].T
                        smi.X = np.asfortranarray(np.delete(Xi, indi[nz:nx], axis=1))
                        smi.qrc = qrc
                        smi.n_cons = j
                        smi.indi = indi
                        smi.C = None
                        smi.rank = _pmin(sm.rank, k - j)
                        smi.df = smi.df - j
                        smi.null_space_dim = max(0, smi.null_space_dim - j)
                else:
                    qrc = LinpackQR(C.T)
                    for smi in sml:
                        newS = []
                        for Sl in sm.S:
                            ZSZ = qrc.qty(Sl)[j:k, :]
                            newS.append(qrc.qty(ZSZ.T)[j:k, :].T.copy())
                        smi.S = newS
                        smi.X = _absorb_rows(qrc, smi.X, j)
                    for smi in sml:
                        smi.qrc = qrc
                        smi.n_cons = j
                        smi.C = None
                        smi.rank = _pmin(sm.rank, k - j)
                        smi.df = smi.df - j
                        smi.null_space_dim = max(0, smi.null_space_dim - j)
            else:
                for smi in sml:
                    smi.qrc = "no constraints"
                    smi.n_cons = 0
        elif isinstance(C, (list, tuple, np.ndarray)) and np.size(C) > 1:
            # Kronecker product of sum-to-zero contrasts (first element unused)
            from .tensor import xzkr

            mk = [int(v) for v in np.atleast_1d(C)[1:]]
            for smi in sml:
                smi.S = [xzkr(xzkr(Sl, mk), mk) for Sl in smi.S]
                p = smi.X.shape[1]
                smi.X = np.asfortranarray(xzkr(smi.X, mk).T)
                nc = p - int(np.prod([v - 1 for v in mk]) * p / np.prod(mk))
                smi.n_cons = nc
                smi.qrc = ("XZKr", mk, nc)
                smi.C = None
        elif np.ndim(C) == 0 and int(C) > 0:  # set to zero constraint
            ci = int(C) - 1
            for smi in sml:
                smi.S = [np.delete(np.delete(Sl, ci, axis=0), ci, axis=1) for Sl in smi.S]
                if smi.D is not None and isinstance(smi.D, list):
                    smi.D = [np.delete(Dl, ci, axis=1) for Dl in smi.D]
                smi.X = np.asfortranarray(np.delete(smi.X, ci, axis=1))
                smi.qrc = int(C)
                smi.n_cons = 1
                smi.C = None
                smi.rank = _pmin(sm.rank, k - 1)
                smi.df = smi.df - 1
                smi.null_space_dim = max(smi.null_space_dim - 1, 0)
        elif np.ndim(C) == 0 and int(C) < 0:  # parameters sum to zero
            for smi in sml:
                smi.S = [np.diff(np.diff(Sl, axis=0).T, axis=0) for Sl in smi.S]
                if smi.D is not None and isinstance(smi.D, list):
                    smi.D = [np.diff(Dl, axis=1) for Dl in smi.D]
                smi.X = np.asfortranarray(np.diff(smi.X, axis=1))
                smi.qrc = int(C)
                smi.n_cons = 1
                smi.C = None
                smi.rank = _pmin(sm.rank, k - 1)
                smi.df = smi.df - 1
                smi.null_space_dim = max(smi.null_space_dim - 1, 0)
        elif np.ndim(C) == 0 and int(C) == 0:
            pass  # sweep and drop constraint already absorbed (qrc set above)
        else:
            raise NotImplementedError(f"constraint type {C!r} not supported")
    else:
        for smi in sml:
            smi.qrc = None

    # ---- diagonal penalty (gamm style), not used by gam/bam -----------------
    if diagonal_penalty and len(sml[0].S) == 1:
        raise NotImplementedError("diagonal.penalty is not supported yet")

    # ---- null space penalty (select=TRUE) ----------------------------------
    if null_space_penalty:
        nsm = len(sml[0].S)
        need_full = nsm > 0
        if nsm == 1:
            S0 = sml[0].S[0]
            S11 = S0[0, 0]
            rank = _first(sml[0].rank)
            p = sml[0].X.shape[1]
            target = np.diag(np.concatenate([np.full(rank, S11), np.zeros(p - rank)])) \
                if rank is not None else None
            if rank is None or np.max(np.abs(S0 - target)) > abs(S11) * _EPS ** 0.8:
                need_full = True
            else:
                need_full = False
                if p > rank:
                    for smi in sml:
                        smi.S = list(smi.S) + [np.diag(np.concatenate([np.zeros(rank), np.ones(p - rank)]))]
                        smi.rank = _as_list(smi.rank) + [p - rank]
                        smi.S_scale = list(smi.S_scale) + [1.0]
                        smi.null_space_dim = 0
        if need_full:
            St = sml[0].S[0].copy()
            if len(sml[0].S) > 1:
                for Si in sml[0].S:
                    St = St + Si
            vals, vecs = r_eigen(St)
            ind = vals < vals.max() * _EPS ** 0.66
            if ind.any():
                U = vecs[:, ind]
                Sf = U @ U.T
                for smi in sml:
                    smi.S = list(smi.S) + [Sf]
                    smi.rank = _as_list(smi.rank) + [int(ind.sum())]
                    smi.S_scale = list(smi.S_scale) + [1.0]
                    smi.null_space_dim = 0

    if not apply_by:
        for smi in sml:
            if smi.by != "NA":
                by_name = smi.by
                smi.by = "NA"
                smi.X0 = predict_mat(smi, data, env=env)
                smi.by = by_name
    for smi in sml:
        smi.rank = _as_list(smi.rank)
    return sml


def r_mean_fast(x) -> float:
    return float(np.mean(x))


def _as_list(r):
    if r is None:
        return []
    return [int(v) for v in np.atleast_1d(r)]


def _first(r):
    lst = _as_list(r)
    return lst[0] if lst else None


def _pmin(rank, val):
    return [min(int(r), int(val)) for r in np.atleast_1d(rank)] if rank is not None else None


# ---------------------------------------------------------------- PredictMat


def predict_mat(sm: Smooth, data, n: int | None = None, env=None) -> np.ndarray:
    """Port of mgcv ``PredictMat``: prediction matrix with by variables,
    absorbed constraints and side-constraint deletions applied."""
    X, ind = predict_matrix3(sm, data, env)
    qrc = sm.qrc
    if isinstance(qrc, SweepDrop):  # needs dealing with first (mgcv PredictMat)
        deriv = bool(getattr(sm, "deriv", 0) or 0)
        if not deriv and getattr(sm, "margin", None) is not None:
            for mg in sm.margin:
                if getattr(mg, "deriv", 0):
                    deriv = True
        X = np.delete(X, qrc.drop - 1, axis=1)
        if not deriv:
            X = X - qrc.constants[None, :]
    if n is None:
        n = X.shape[0] if ind is None else len(ind)
    if ind is not None and len(ind) != n:
        raise NotImplementedError("summation convention (matrix arguments) not supported yet")
    if ind is not None:
        X = X[ind]
    if not sm.by_done and sm.by != "NA":
        by = get_var(sm.by, data, env)
        if by is None:
            raise ValueError("Can't find by variable")
        if isinstance(by, Factor):
            bys = by.as_strings()
            dum = np.where(by.codes < 0, np.nan, (bys == sm.by_level).astype(np.float64))
            X = dum[:, None] * X
        else:
            if by.shape[0] != X.shape[0]:
                raise ValueError("`by' variable must be same dimension as smooth arguments")
            X = by[:, None] * X
    if n != X.shape[0]:
        raise NotImplementedError("summation convention (matrix arguments) not supported yet")
    if qrc is not None and sm.n_cons > 0:
        j = sm.n_cons
        if isinstance(qrc, SweepDrop):
            pass  # handled before by variables (above)
        elif isinstance(qrc, LinpackQR):
            nanrow = np.isnan(X).any(axis=1)
            Xok = X[~nanrow] if nanrow.any() else X
            if sm.indi is None:
                X1 = _absorb_rows(qrc, Xok, j)
            else:
                indi = sm.indi
                nx = indi.shape[0]
                nc = j
                nz = nx - nc
                Xw = np.array(Xok, copy=True)
                if nz > 0:
                    Xw[:, indi[:nz]] = qrc.qty(Xok[:, indi].T)[nc:nx, :].T
                X1 = np.delete(Xw, indi[nz:nx], axis=1)
            if nanrow.any():
                Xf = np.full((X.shape[0], X1.shape[1]), np.nan)
                Xf[~nanrow] = X1
                X = Xf
            else:
                X = X1
        elif isinstance(qrc, (int, np.integer)) and not isinstance(qrc, bool):
            if qrc > 0:
                X = np.delete(X, qrc - 1, axis=1)
            elif qrc < 0:
                X = np.diff(X, axis=1)
        elif isinstance(qrc, tuple) and qrc and qrc[0] == "XZKr":
            from .tensor import xzkr
            m = qrc[1]
            if len(m) > 0:
                X = xzkr(X, m).T
        else:
            raise NotImplementedError(f"constraint type {qrc!r} not supported")
    if sm.diagRP is not None:
        X = X @ sm.diagRP
    if sm.del_index is not None and len(sm.del_index) > 0:
        X = np.delete(X, np.asarray(sm.del_index), axis=1)
    return np.asfortranarray(X)


_ = (SmoothSpec, pchol)
