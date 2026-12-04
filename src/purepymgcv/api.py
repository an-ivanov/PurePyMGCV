"""The ``gam()`` function: port of mgcv's ``gam`` (``mgcv.r``)."""

from __future__ import annotations

import copy
import inspect

import numpy as np

from ._options import get_option
from ._threads import blas_threads, numba_threads
from .control import GamControl, gam_control
from .families.extended import CensoredResponse
from .families.glm import Family, get_family
from .fitting.estimate import estimate_gam
from .fitting.setup import gam_setup
from .formula.frame import model_frame
from .formula.gamformula import interpret_gam
from .inference.model import GAM

__all__ = ["gam"]


def _model_y(y):
    """The fitted object's response: a censored response keeps its censoring."""
    return y if isinstance(y, CensoredResponse) else np.asarray(y)


def _caller_env(depth: int = 2) -> dict:
    frame = inspect.currentframe()
    try:
        for _ in range(depth):
            frame = frame.f_back
        env = dict(frame.f_globals)
        env.update(frame.f_locals)
        return env
    finally:
        del frame


def gam(formula, family="gaussian", data=None, weights=None, subset=None, na_action="omit",
        offset=None, method=None, optimizer=None, control=None, scale=0.0, select=False,
        knots=None, sp=None, min_sp=None, H=None, gamma=1.0, fit=True, paraPen=None, G=None,
        in_out=None, drop_unused_levels=True, drop_intercept=None, contrasts=None, env=None,
        nthreads=None):
    """Fit a generalized additive model (port of mgcv ``gam``).

    Parameters follow mgcv: ``formula`` is an R-style formula string such as
    ``"y ~ s(x0) + s(x1, bs='cr') + te(x2, x3) + fac"``; ``family`` is a
    family object, class or name; ``method`` is one of ``"GCV.Cp"`` (default),
    ``"GACV.Cp"``, ``"REML"``, ``"P-REML"``, ``"ML"``, ``"P-ML"``. ``weights``
    and ``offset`` may be arrays or column names of ``data``. Variables and
    functions not found in ``data`` are looked up in ``env`` (default: the
    caller's namespace). ``nthreads`` (or ``control.nthreads``, default 1 as in mgcv)
    is the number of threads the parallel Numba kernels use and the number of BLAS
    threads in the fitting stage. ``predict()`` on the result uses all cores unless
    given ``nthreads``.
    """
    from ._options import get_option as _go

    if env is None:
        env = _caller_env()
    if control is None:
        control = gam_control(nthreads=nthreads if nthreads is not None else _go("nthreads", 1))
    elif isinstance(control, dict):
        control = gam_control(**control)
    # One BLAS thread outside the fitting stage (which uses control.nthreads, see _gam): eigen
    # bases (tp, fs, ...) depend on BLAS rounding, so this keeps them independent of the core count.
    with blas_threads(1), numba_threads(control.nthreads):
        return _gam(formula, family, data, weights, subset, na_action, offset, method, optimizer,
                    control, scale, select, knots, sp, min_sp, H, gamma, fit, paraPen, G, in_out,
                    drop_unused_levels, drop_intercept, contrasts, env)


def _gam(formula, family="gaussian", data=None, weights=None, subset=None, na_action="omit",
        offset=None, method=None, optimizer=None, control=None, scale=0.0, select=False,
        knots=None, sp=None, min_sp=None, H=None, gamma=1.0, fit=True, paraPen=None, G=None,
        in_out=None, drop_unused_levels=True, drop_intercept=None, contrasts=None, env=None):
    """Fit a generalized additive model (port of mgcv ``gam``).

    Parameters follow mgcv: ``formula`` is an R-style formula string such as
    ``"y ~ s(x0) + s(x1, bs='cr') + te(x2, x3) + fac"``; ``family`` is a
    family object, class or name; ``method`` is one of ``"GCV.Cp"`` (default),
    ``"GACV.Cp"``, ``"REML"``, ``"P-REML"``, ``"ML"``, ``"P-ML"``. ``weights``
    and ``offset`` may be arrays or column names of ``data``. Variables and
    functions not found in ``data`` are looked up in ``env`` (default: the
    caller's namespace).
    """
    if env is None:
        env = _caller_env()
    if method is None:
        method = get_option("gam_method", "GCV.Cp")
    if optimizer is None:
        optimizer = get_option("gam_optimizer", ("outer", "newton"))
    if isinstance(optimizer, str):
        optimizer = (optimizer,)
    optimizer = tuple(optimizer)
    if len(optimizer) == 1:
        optimizer = (optimizer[0], "newton")
    if control is None:
        control = gam_control()
    elif isinstance(control, dict):
        control = gam_control(**control)
    elif not isinstance(control, GamControl):
        raise TypeError("control must be a dict or GamControl")
    if G is None:
        gp = interpret_gam(formula, env=env,
                           data_names=list(getattr(data, "columns", [])) if data is not None else None)
        mf = model_frame(gp.model_frame_variables, data, env=env, weights=weights, offset=offset,
                         subset=subset, na_action=na_action, drop_unused_levels=drop_unused_levels)
        if mf.n < 2:
            raise ValueError("Not enough (non-NA) data to do anything meaningful")
        family = get_family(family)
        if family.is_extended:  # fitting updates theta in place: work on a copy
            family = copy.deepcopy(family)
        am = family.family == "gaussian" and family.link == "identity"
        if drop_intercept is None:
            drop_intercept = False
        G = gam_setup(gp, mf, knots=knots, sp=sp, min_sp=min_sp, H=H, absorb_cons=True,
                      sparse_cons=0, select=select, idLinksBases=control.idLinksBases,
                      scale_penalty=control.scalePenalty, paraPen=paraPen,
                      drop_intercept=drop_intercept, env=env, contrasts=contrasts)
        G.family = family
        G.am = am
        G.mf = mf
        G.formula = str(formula)
        G.split = gp
        G.env = env
        if G.offset is None:
            G.offset = np.zeros(G.n)
        G.min_edf = G.nsdf + sum(s.null_space_dim for s in G.smooth)
    else:
        if sp is not None and np.any(np.asarray(sp) >= 0):
            sp = np.asarray(sp, dtype=float)
            if G.L is None:
                G.L = np.eye(len(G.sp))
            if len(sp) != G.L.shape[1]:
                raise ValueError("length of sp must be number of free smoothing parameters in original model")
            ind = sp >= 0
            spind = np.log(sp[ind])
            spind[~np.isfinite(spind)] = -30
            G.lsp0 = G.lsp0 + G.L[:, ind] @ spind
            G.L = G.L[:, ~ind]
            G.sp = -np.ones(G.L.shape[1])
    if not fit:
        return G
    G.conv_tol = control.mgcv_tol
    G.max_half = control.mgcv_half
    from ._threads import fit_threads

    with fit_threads(control.nthreads):
        obj = estimate_gam(G, method, optimizer, control, in_out, scale, gamma)
    sp_est = np.asarray(obj["sp"], dtype=float)
    if G.L is not None:
        full_sp = np.exp(G.L @ np.log(sp_est) + G.lsp0) if len(sp_est) else np.exp(G.lsp0)
    else:
        full_sp = np.exp(np.log(sp_est) + G.lsp0) if len(sp_est) else np.exp(G.lsp0)
    edf = np.asarray(obj["edf"])
    optimizer_used = "magic" if (G.am and method not in ("REML", "ML", "P-ML", "P-REML")) else optimizer
    model = GAM(
        coefficients=np.asarray(obj["coefficients"]), coef_names=list(G.term_names),
        Vp=obj["Vp"], Ve=obj["Ve"], Vc=obj.get("Vc"), edf=edf, edf1=obj.get("edf1"),
        edf2=obj.get("edf2"), sp=sp_est, sp_names=list(G.sp_names), full_sp=full_sp,
        full_sp_names=list(G.lsp_names), scale=obj["scale"], sig2=obj["sig2"],
        scale_estimated=bool(obj["scale_estimated"]), fitted_values=np.asarray(obj["fitted_values"]),
        linear_predictors=np.asarray(obj["linear_predictors"]), working_residuals=obj["residuals"],
        deviance=obj["deviance"], null_deviance=obj["null_deviance"], df_null=obj["df_null"],
        aic=obj["aic"], rank=obj["rank"], gcv_ubre=obj["gcv_ubre"], method=obj["method"],
        optimizer=optimizer_used, outer_info=obj.get("outer_info"), mgcv_conv=obj.get("mgcv_conv"),
        iter=obj.get("iter"), converged=obj.get("converged"), weights=obj["weights"],
        prior_weights=obj["prior_weights"], y=_model_y(obj["y"]), family=obj["family"],
        formula=G.formula, smooth=G.smooth, nsdf=G.nsdf, pterms=G.pterms, assign=G.assign,
        design=G.design, xlevels=G.xlevels, contrasts=G.contrasts, cmX=G.cmX, offset=G.offset,
        model=G.mf, na_action=G.mf.na_action, R=obj.get("R"), F=obj.get("F"), hat=obj.get("hat"),
        boundary=obj.get("boundary"), control=control, min_edf=G.min_edf, n=G.n,
        frame_state=G.mf.state, env=G.env, V_sp=obj.get("V_sp"), reml_scale=obj.get("reml_scale"),
        db_drho=obj.get("db_drho"), dw_drho=obj.get("dw_drho"), L=G.L, lsp0=G.lsp0, S=G.S,
        off=G.off, split=G.split,
    )
    return model


_ = (Family,)
