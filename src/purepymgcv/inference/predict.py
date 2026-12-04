"""Prediction from fitted GAMs: port of mgcv ``predict.gam`` (``mgcv.r``).

Supports ``type`` in ``{"link", "response", "terms", "iterms", "lpmatrix"}``,
standard errors (``se_fit``), ``terms``/``exclude`` selection, offsets given
in the formula, unconditional (smoothing parameter corrected) covariance, and
block-wise processing of large ``newdata`` so the full prediction matrix is
never held in memory (except for ``"lpmatrix"``).
"""

from __future__ import annotations

import warnings

import numpy as np

from ..formula.design import model_matrix
from ..formula.frame import model_frame
from ..smooths.smoothcon import predict_mat

__all__ = ["predict_gam", "PredictResult", "formula_offset"]


class PredictResult(dict):
    def __getattr__(self, k):
        try:
            return self[k]
        except KeyError as e:
            raise AttributeError(k) from e


_SE_ROWS = 2048  # rows per piece of X V X' (a multiple of BLAS kernels' row unrolling)


def _getse(X, V, ii=None, pool=None):
    """sqrt(diag(X V X')), mgcv's ``sqrt(pmax(0, rowSums((X %*% V) * X)))``, for the
    columns ``ii`` of X. Rows are taken in pieces of ``_SE_ROWS``, run on ``pool`` if
    given (with one BLAS thread each): the pieces do not depend on the pool, so neither
    does the result."""
    if ii is not None:
        X = X[:, ii]
        V = V[np.ix_(ii, ii)]
    n = X.shape[0]
    if n <= _SE_ROWS:
        return np.sqrt(np.maximum(0, np.sum((X @ V) * X, axis=1)))
    out = np.empty(n)

    def piece(s):
        Xs = X[s:s + _SE_ROWS]
        out[s:s + _SE_ROWS] = np.sum((Xs @ V) * Xs, axis=1)

    starts = range(0, n, _SE_ROWS)
    if pool is None:
        for s in starts:
            piece(s)
    else:
        list(pool.map(piece, starts))
    return np.sqrt(np.maximum(0, out))


def _pred_frame(obj, newdata, na_action):
    """Evaluate the variables needed for prediction on newdata (a model frame)."""
    labels = []
    pt = obj.pterms
    for j, lab in enumerate(pt.var_labels):
        if pt.has_response and j == 0:
            continue
        labels.append(lab)
    for sm in obj.smooth:
        for t in sm.term:
            if t not in labels:
                labels.append(t)
        if sm.by != "NA" and sm.by not in labels:
            labels.append(sm.by)
    na = {"pass": "pass", "omit": "omit", "exclude": "exclude"}.get(na_action, "pass")
    mf = model_frame(labels, newdata, env=obj.env, na_action=na, drop_unused_levels=False,
                     state=dict(obj.frame_state))
    return mf


def formula_offset(pterms, mf, n: int) -> np.ndarray:
    """Sum of the ``offset()`` terms of the formula over the rows of ``mf`` (what
    ``predict.gam`` adds to the linear predictor)."""
    offs = np.zeros(n)
    for j in pterms.offset:
        offs = offs + np.asarray(mf[pterms.var_labels[j]], dtype=float)
    return offs


def predict_gam(obj, newdata=None, type="link", se_fit=False, terms=None, exclude=None,
                block_size=None, newdata_guaranteed=False, na_action="pass", unconditional=False,
                iterms_type=None, nthreads=None, discrete=True):
    """Port of mgcv ``predict.gam`` for single linear predictor models.

    ``nthreads`` is the number of threads to use, by default all cores (see
    :func:`purepymgcv._threads.max_threads`). Basis functions are evaluated row by row
    in parallel, and standard errors in fixed pieces of rows, all with one BLAS thread,
    so the results are the same for any ``nthreads``. A ``bam(discrete=True)`` fit is
    predicted by discrete methods (mgcv ``predict.bamd``) unless ``discrete=False``
    (mgcv ``predict.bam``'s argument), which uses the full model matrix."""
    from .._threads import blas_threads, max_threads, numba_threads, thread_count, worker_pool

    nthreads = max_threads() if nthreads is None else thread_count(nthreads)
    # Multithreaded BLAS made prediction slower (it competes with the Numba threads) and
    # changed the last digits of the fit and standard errors with the BLAS thread count.
    with blas_threads(1), numba_threads(nthreads) as nt:
        if discrete and getattr(obj, "dinfo", None) is not None:  # mgcv predict.bamd
            from ..bamfit.discrete_fit import predict_bamd

            return predict_bamd(obj, newdata, type=type, se_fit=se_fit, terms=terms,
                                exclude=exclude, block_size=block_size,
                                newdata_guaranteed=newdata_guaranteed, na_action=na_action,
                                unconditional=unconditional, iterms_type=iterms_type,
                                nthreads=nt)
        args = (obj, newdata, type, se_fit, terms, exclude, block_size, na_action, unconditional,
                iterms_type)
        if nt == 1:
            return _predict_gam(*args, None)
        with worker_pool(nt) as pool:  # threads start only if se is needed
            return _predict_gam(*args, pool)


def _predict_gam(obj, newdata, type, se_fit, terms, exclude, block_size, na_action, unconditional,
                 iterms_type, pool):
    Vp = obj.Vp
    if unconditional:
        if obj.Vc is None:
            warnings.warn("Smoothness uncertainty corrected covariance not available")
        else:
            Vp = obj.Vc
    if type not in ("link", "terms", "iterms", "response", "lpmatrix"):
        warnings.warn("Unknown type, reset to terms.")
        type = "terms"
    get_ci = False
    alpha = z_alpha = None
    if isinstance(se_fit, (int, float)) and not isinstance(se_fit, bool):
        if se_fit >= 1:
            se_fit = True
        elif se_fit <= 0:
            se_fit = False
        else:
            from scipy.stats import norm

            alpha = (1 - se_fit) / 2
            z_alpha = -norm.ppf(alpha)
            get_ci = True
            se_fit = False
    if newdata is None:
        mf = obj.model
        np_ = mf.n
        if block_size is None:
            block_size = np_
    else:
        mf = _pred_frame(obj, newdata, na_action)
        np_ = mf.n
        if block_size is None:
            block_size = 50000
    if type == "lpmatrix" or block_size < 1:
        block_size = np_
    nb = obj.coefficients.shape[0]
    n_smooth = len(obj.smooth)
    pterms = obj.pterms
    tlabels = list(pterms.term_labels)
    n_pterms = len(tlabels)
    if type == "lpmatrix":
        H = np.zeros((np_, nb), order="F")
    elif type in ("terms", "iterms"):
        fit = np.zeros((np_, n_pterms + n_smooth))
        se = np.zeros_like(fit) if se_fit else None
        ll = np.zeros_like(fit) if get_ci else None
        ul = np.zeros_like(fit) if get_ci else None
        colnames = tlabels + [s.label for s in obj.smooth]
    else:
        fit = np.zeros(np_)
        se = np.zeros(np_) if se_fit else None
        ll = np.zeros(np_) if get_ci else None
        ul = np.zeros(np_) if get_ci else None
    coef = obj.coefficients
    assign = obj.assign
    offs_all = formula_offset(pterms, mf, np_)
    fit1 = se1 = None  # response predictions that a family returns as a matrix (ocat)
    start = 0
    while start < np_:
        stop = min(start + block_size, np_)
        rows = slice(start, stop)
        sub = mf if (start == 0 and stop == np_) else _subframe(mf, rows)
        nrow = stop - start
        X = np.zeros((nrow, nb), order="F")
        if obj.nsdf > 0:
            Xp, _ = model_matrix(_noresp(pterms), sub, spec=obj.design, n=nrow)
            if terms is not None or exclude is not None:
                if np.min(assign) == 0 and (("(Intercept)" in (exclude or []))
                                            or (terms is not None and "(Intercept)" not in terms)):
                    Xp[:, assign == 0] = 0
                for t_i, tl in enumerate(tlabels):
                    if (exclude is not None and tl in exclude) or (terms is not None and tl not in terms):
                        Xp[:, assign == t_i + 1] = 0
            X[:, : obj.nsdf] = Xp
        for sm in obj.smooth:
            klab = sm.label
            if (terms is None or klab in terms) and (exclude is None or klab not in exclude):
                X[:, sm.first_para - 1: sm.last_para] = predict_mat(sm, sub, env=obj.env)
        offs = offs_all[rows]
        if type == "lpmatrix":
            H[rows] = X
        elif type in ("terms", "iterms"):
            k = 0
            if len(assign):
                for i in range(1, int(np.max(assign)) + 1 if len(assign) else 1):
                    ii = np.flatnonzero(assign == i)
                    fit[rows, k] = X[:, ii] @ coef[ii]
                    if se_fit or get_ci:
                        se0 = _getse(X, Vp, ii, pool)
                        if se_fit:
                            se[rows, k] = se0
                        if get_ci:
                            ll[rows, k] = fit[rows, k] - z_alpha * se0
                            ul[rows, k] = fit[rows, k] + z_alpha * se0
                    k += 1
            for kk, sm in enumerate(obj.smooth):
                first, last = sm.first_para - 1, sm.last_para
                ii = np.arange(first, last)
                fit[rows, n_pterms + kk] = X[:, first:last] @ coef[first:last]
                if se_fit or get_ci:
                    if type == "iterms" and sm.n_cons > 0:
                        cmX = obj.cmX.copy()
                        if iterms_type == 2:
                            cmX[obj.nsdf:] = 0
                        X1 = np.tile(cmX, (nrow, 1))
                        X1[:, first:last] = X[:, first:last]
                        se0 = _getse(X1, Vp, pool=pool)
                    else:
                        se0 = _getse(X, Vp, ii, pool)
                    if se_fit:
                        se[rows, n_pterms + kk] = se0
                    if get_ci:
                        ll[rows, n_pterms + kk] = fit[rows, n_pterms + kk] - z_alpha * se0
                        ul[rows, n_pterms + kk] = fit[rows, n_pterms + kk] + z_alpha * se0
        else:
            fit[rows] = X @ coef + offs
            if se_fit or get_ci:
                se0 = _getse(X, Vp, pool=pool)
                if se_fit:
                    se[rows] = se0
                if get_ci:
                    ll[rows] = fit[rows] - z_alpha * se0
                    ul[rows] = fit[rows] + z_alpha * se0
            if type == "response":
                fam = obj.family
                fpred = getattr(fam, "predict_response", None) if fam.is_extended else None
                if fpred is None:
                    if se_fit:
                        se[rows] = se[rows] * np.abs(fam.mu_eta(fit[rows]))
                    if get_ci:
                        ll[rows] = fam.linkinv(ll[rows])
                        ul[rows] = fam.linkinv(ul[rows])
                    fit[rows] = fam.linkinv(fit[rows])
                else:  # the family's own response prediction
                    f0, s0 = fpred(se_fit or get_ci, X=X, beta=coef, off=offs, Vb=Vp)
                    if fit1 is None and np.ndim(f0) == 2:
                        fit1 = np.zeros((np_, f0.shape[1]))
                        if se_fit:
                            se1 = np.zeros_like(fit1)
                    if fit1 is None:
                        fit[rows] = f0
                        if se_fit:
                            se[rows] = s0
                        if get_ci:
                            ll[rows] = fit[rows] - z_alpha * s0
                            ul[rows] = fit[rows] + z_alpha * s0
                    else:
                        fit1[rows] = f0
                        if se_fit:
                            se1[rows] = s0
        start = stop
    if type == "response" and fit1 is not None:
        fit = fit1
        if se_fit:
            se = se1
    na = mf.na_action if newdata is not None else obj.na_action
    pad = (lambda a: na.pad(a)) if (na is not None and na.kind == "exclude") else (lambda a: a)
    if type == "lpmatrix":
        return pad(H)
    if type in ("terms", "iterms"):
        sel = list(range(len(colnames)))
        if terms is not None:
            missing = [t for t in terms if t not in colnames]
            if missing:
                warnings.warn("non-existent terms requested - ignoring")
            else:
                sel = [colnames.index(t) for t in terms]
        if exclude is not None:
            missing = [t for t in exclude if t not in colnames]
            if missing:
                warnings.warn("non-existent exclude terms requested - ignoring")
            else:
                sel = [i for i in sel if colnames[i] not in exclude]
        names = [colnames[i] for i in sel]
        res = PredictResult(fit=pad(fit[:, sel]), names=names)
        if se_fit:
            res["se_fit"] = pad(se[:, sel])
        if get_ci:
            res["lower"] = pad(ll[:, sel])
            res["upper"] = pad(ul[:, sel])
        if not se_fit and not get_ci:
            return res
        return res
    if se_fit or get_ci:
        res = PredictResult(fit=pad(fit))
        if se_fit:
            res["se_fit"] = pad(se)
        if get_ci:
            res["lower"] = pad(ll)
            res["upper"] = pad(ul)
        return res
    return pad(fit)


def _noresp(pterms):
    import copy

    if not pterms.has_response:
        return pterms
    t = copy.copy(pterms)
    return t


def _subframe(mf, rows):
    from ..formula.frame import ModelFrame

    vals = {}
    for k, v in mf.vars.items():
        vals[k] = v.take(np.arange(rows.start, rows.stop)) if hasattr(v, "take") and not isinstance(
            v, np.ndarray) else v[rows]
    return ModelFrame(vars=vals, nodes=mf.nodes, n=rows.stop - rows.start, state=mf.state)
