"""Plotting fitted GAMs: port of mgcv ``plot.gam``, ``plot.mgcv.smooth`` (1-D and
2-D smooths), ``plot.random.effect`` (QQ plots) and ``exclude.too.far``
(``plots.r``).

:func:`plot_gam_data` computes exactly the plot data mgcv's ``plot.gam``
returns (grid, fitted smooth, standard errors scaled by the confidence
multiplier, lower/upper limits, partial residuals); :func:`plot_gam` draws it
with matplotlib, which is imported only when plotting.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

from ..formula.evaluate import Factor, r_seq_len_out
from ..formula.parser import format_r_number
from ..smooths.smoothcon import predict_mat

__all__ = ["plot_gam", "plot_gam_data", "exclude_too_far"]


def _sub_edf(lab: str, edf: float) -> str:
    """mgcv ``sub.edf``: put the term's edf into its label, e.g. ``s(x,7.38)``."""
    e = format_r_number(float(np.round(edf, 2)))
    pos = lab.find(":")
    if pos < 0:
        return lab[: len(lab) - 1] + "," + e + ")"
    return lab[: pos - 1] + "," + e + lab[pos - 1:]


def exclude_too_far(g1, g2, d1, d2, dist: float) -> np.ndarray:
    """mgcv ``exclude.too.far``: grid nodes further than ``dist`` (on the unit
    square the grid is scaled into) from any data point."""
    g1 = np.asarray(g1, dtype=float)
    g2 = np.asarray(g2, dtype=float)
    d1 = np.asarray(d1, dtype=float)
    d2 = np.asarray(d2, dtype=float)
    if g1.shape[0] != g2.shape[0]:
        raise ValueError("grid vectors are different lengths")
    if d1.shape[0] != d2.shape[0]:
        raise ValueError("data vectors are of different lengths")
    if dist < 0:
        raise ValueError("supplied dist negative")
    mig = g1.min()
    d1 = d1 - mig
    g1 = g1 - mig
    mag = g1.max()
    d1 = d1 / mag
    g1 = g1 / mag
    mig = g2.min()
    d2 = d2 - mig
    g2 = g2 - mig
    mag = g2.max()
    d2 = d2 / mag
    g2 = g2 / mag
    tree = cKDTree(np.column_stack([d1, d2]))
    distance, _ = tree.query(np.column_stack([g1, g2]))
    return distance > dist


def _raw(model, term):
    v = model.model[term] if term in model.model else None
    if isinstance(v, Factor):
        return v
    return None if v is None else np.asarray(v, dtype=float)


def _is_random_effect(sm) -> bool:
    return bool(getattr(sm, "random", False))


def plot_gam_data(model, residuals=False, se=True, seWithMean=False, unconditional=False,
                  n=100, n2=40, too_far=0.1, xlim=None, ylim=None, xlab=None, ylab=None,
                  main=None, scheme=0):
    """Plot data for each smooth, as returned (invisibly) by mgcv's ``plot.gam``.

    Returns a list with one dict per smooth: ``plot_me``, ``kind`` ("1d",
    "2d", "re"), ``x`` (and ``y`` for 2-D) grids, ``fit``, ``se`` (standard
    error times the CI multiplier), ``ll``/``ul`` limits, ``se_mult``,
    ``clev``, ``raw`` data, ``exclude`` (2-D), ``p_resid``, labels and
    ``scale`` (whether the term enters a common y scale).
    """
    Vp = model.Vp
    if unconditional:
        if getattr(model, "Vc", None) is None:
            warnings.warn("Smoothness uncertainty corrected covariance not available")
        else:
            Vp = model.Vc
    w_resid = None
    if isinstance(residuals, (np.ndarray, list, tuple)):
        r = np.asarray(residuals, dtype=float)
        if r.shape[0] == len(model.y):
            w_resid = r
        else:
            warnings.warn("residuals argument to plot.gam is wrong length: ignored")
        partial = True
    else:
        partial = bool(residuals)
    if isinstance(se, (int, float)) and not isinstance(se, bool):
        se_num = float(se)
        se = bool(se_num > 0) if se_num >= 1 or se_num <= 0 else se_num
    fv_terms = None
    if partial:
        if w_resid is None:
            if getattr(model, "working_residuals", None) is None or model.weights is None:
                partial = False
            else:
                w_resid = np.asarray(model.working_residuals, dtype=float) * np.sqrt(model.weights)
        if partial:
            fv_terms = model.predict(type="terms")["fit"]
    n_pterms = len(model.pterms.term_labels)
    pd_ = []
    for i, sm in enumerate(model.smooth):
        first, last = sm.first_para - 1, sm.last_para
        edf = float(np.sum(model.edf[first:last]))
        term_lab = _sub_edf(sm.label, edf)
        p = model.coefficients[first:last]
        if not getattr(sm, "plot_me", True):
            pd_.append({"plot_me": False})
            continue
        P = {"plot_me": True}
        if _is_random_effect(sm):
            X = np.eye(last - first)
            P.update(kind="re", X=X, scale=False, se=False, raw=_raw(model, sm.term[0]),
                     xlab="Gaussian quantiles" if xlab is None else xlab,
                     ylab="effects" if ylab is None else ylab,
                     main=term_lab if main is None else main)
        elif type(sm).__name__ == "FactorSmooth":
            warnings.warn(f"plotting of factor smooth interaction {sm.label} not supported yet")
            pd_.append({"plot_me": False})
            continue
        elif sm.dim == 1:
            raw = _raw(model, sm.term[0])
            xx = r_seq_len_out(float(np.min(raw)), float(np.max(raw)), n) if xlim is None else \
                r_seq_len_out(float(xlim[0]), float(xlim[1]), n)
            dat = {sm.term[0]: xx}
            if sm.by != "NA":
                dat[sm.by] = np.ones(n)
            X = predict_mat(sm, dat)
            clev = float(se) if isinstance(se, float) else 0.95
            if scheme == 2:
                clev = [clev, 0.68]
            P.update(kind="1d", X=X, x=xx, scale=True, se=bool(se), raw=raw,
                     xlab=sm.term[0] if xlab is None else xlab,
                     ylab=term_lab if ylab is None else ylab, main=main, clev=clev,
                     xlim=(xx[0], xx[-1]) if xlim is None else tuple(xlim))
        elif sm.dim == 2:
            xterm, yterm = sm.term[0], sm.term[1]
            rx = np.asarray(_raw(model, xterm), dtype=float)
            ry = np.asarray(_raw(model, yterm), dtype=float)
            m2 = max(10, n2)
            xm = r_seq_len_out(rx.min(), rx.max(), m2) if xlim is None else \
                r_seq_len_out(float(xlim[0]), float(xlim[1]), m2)
            ym = r_seq_len_out(ry.min(), ry.max(), m2) if ylim is None else \
                r_seq_len_out(float(ylim[0]), float(ylim[1]), m2)
            xx = np.tile(xm, m2)
            yy = np.repeat(ym, m2)
            exclude = exclude_too_far(xx, yy, rx, ry, too_far) if too_far > 0 else \
                np.zeros(m2 * m2, dtype=bool)
            dat = {xterm: xx, yterm: yy}
            if sm.by != "NA":
                dat[sm.by] = np.ones(m2 * m2)
            X = predict_mat(sm, dat)
            clev = float(se) if isinstance(se, float) else 0.68
            P.update(kind="2d", X=X, x=xm, y=ym, n2=m2, scale=False, se=True,
                     raw={"x": rx, "y": ry}, xlab=xterm if xlab is None else xlab,
                     ylab=yterm if ylab is None else ylab, main=term_lab if main is None else main,
                     clev=clev, exclude=exclude, xlim=(xm[0], xm[-1]), ylim=(ym[0], ym[-1]))
        else:
            warnings.warn(f"no automatic plotting for smooth {sm.label} of more than two variables")
            pd_.append({"plot_me": False})
            continue
        X = P.pop("X")
        fit = X @ p
        excl = P.get("exclude")
        if excl is not None:
            fit = fit.copy()
            fit[excl] = np.nan
        P["fit"] = fit
        if se and P["se"]:
            if seWithMean and sm.n_cons > 0:
                cmX = np.array(model.cmX, dtype=float)
                if cmX.shape[0] < Vp.shape[1]:
                    cmX = np.concatenate([cmX, np.zeros(Vp.shape[1] - cmX.shape[0])])
                if seWithMean == 2:
                    cmX[model.nsdf:] = 0
                X1 = np.tile(cmX, (X.shape[0], 1))
                meanL1 = getattr(sm, "meanL1", None)
                if meanL1 is not None:
                    X1 = X1 / meanL1
                X1[:, first:last] = X
                se_fit = np.sqrt(np.maximum(0, np.sum((X1 @ Vp) * X1, axis=1)))
            else:
                Vb = Vp[first:last, first:last]
                se_fit = np.sqrt(np.maximum(0, np.sum((X @ Vb) * X, axis=1)))
            if excl is not None:
                se_fit[excl] = np.nan
            clevs = np.atleast_1d(P["clev"])
            se_mult = -stats.norm.ppf((1 - clevs) / 2)
            ll = np.column_stack([fit - se_fit * m for m in se_mult])
            ul = np.column_stack([fit + se_fit * m for m in se_mult])
            P.update(ll=ll[:, 0], ul=ul[:, 0], ll_all=ll, ul_all=ul, se_mult=se_mult,
                     se=se_fit * se_mult[0], plot_ci=True)
        else:
            P["plot_ci"] = False
            P["se"] = None
        if partial:
            P["p_resid"] = fv_terms[:, n_pterms + i] + w_resid
        pd_.append(P)
    return pd_


# ------------------------------------------------------------------ drawing


def _layout(n_plots, pages):
    if pages > n_plots:
        pages = n_plots
    if pages < 0:
        pages = 0
    if pages == 0:
        return 0, 1, 1, 1
    ppp = n_plots // pages
    if n_plots % pages != 0:
        ppp += 1
        while ppp * (pages - 1) >= n_plots:
            pages -= 1
    c = r = int(math.trunc(math.sqrt(ppp)))
    if c < 1:
        r = c = 1
    if c * r < ppp:
        c += 1
    if c * r < ppp:
        r += 1
    return pages, ppp, r, c


def _rug(ax, x):
    x = np.asarray(x, dtype=float)
    ax.plot(x, np.zeros_like(x), "|", color="k", markersize=8, alpha=0.6,
            transform=ax.get_xaxis_transform(), clip_on=False)


def _ppoints(n):
    a = 3 / 8 if n <= 10 else 1 / 2
    return (np.arange(1, n + 1) - a) / (n + 1 - 2 * a)


def _draw_1d(ax, P, partial, rug, shade, shade_col, ylimit, shift, trans, scheme):
    x = P["x"]
    fit = trans(P["fit"] + shift)
    if P["plot_ci"]:
        ll = trans(P["ll"] + shift)
        ul = trans(P["ul"] + shift)
        if shade or scheme in (1, 2):
            if scheme == 2 and P["ll_all"].shape[1] > 1:
                ax.fill_between(x, ll, ul, color=(0, 0.2, 0.8, 0.5), linewidth=0)
                ax.fill_between(x, trans(P["ll_all"][:, 1] + shift), trans(P["ul_all"][:, 1] + shift),
                                color="blue", linewidth=0)
            else:
                ax.fill_between(x, ll, ul, color=shade_col, linewidth=0)
            ax.plot(x, fit, color="k")
        else:
            ax.plot(x, fit, color="k")
            ax.plot(x, ul, "k--", linewidth=1)
            ax.plot(x, ll, "k--", linewidth=1)
    else:
        ax.plot(x, fit, color="k")
    if partial and P.get("p_resid") is not None:
        raw = P["raw"]
        if raw is not None and len(raw) == len(P["p_resid"]):
            ax.plot(raw, trans(P["p_resid"] + shift), ".", color="k", markersize=1.5)
    if rug and P.get("raw") is not None:
        _rug(ax, P["raw"])
    if ylimit is not None:
        ax.set_ylim(ylimit)
    ax.set_xlim(P["xlim"])
    ax.set_xlabel(P["xlab"])
    ax.set_ylabel(P["ylab"])
    if P.get("main"):
        ax.set_title(P["main"])


def _draw_2d(ax, P, rug, shift, trans):
    from matplotlib.ticker import MaxNLocator

    m = P["n2"]
    Z = trans(np.asarray(P["fit"]).reshape(m, m) + shift)  # rows index y, columns x
    if P["plot_ci"]:
        ll = trans(np.asarray(P["ll"]).reshape(m, m) + shift)
        ul = trans(np.asarray(P["ul"]).reshape(m, m) + shift)
        gap = np.nanmedian((P["ul"] - P["ll"]) / 2)
        zr = np.nanmax(ul) - np.nanmin(ll)
        nlev = 10
        while nlev > 1 and zr / nlev < 2.5 * gap:
            nlev -= 1
        levels = MaxNLocator(nbins=nlev).tick_values(np.nanmin(ll), np.nanmax(ul))
        cs = ax.contour(P["x"], P["y"], Z, levels=levels, colors="k", linewidths=2,
                        negative_linestyles="solid")
        ax.clabel(cs, fontsize=7)
        ax.contour(P["x"], P["y"], ll, levels=levels, colors="red", linestyles="dashed", linewidths=1)
        ax.contour(P["x"], P["y"], ul, levels=levels, colors="blue", linestyles="dotted", linewidths=1)
    else:
        cs = ax.contour(P["x"], P["y"], Z, colors="k", negative_linestyles="solid")
        ax.clabel(cs, fontsize=7)
    if rug:
        ax.plot(P["raw"]["x"], P["raw"]["y"], ".", color="k", markersize=1)
    ax.set_xlim(P["xlim"])
    ax.set_ylim(P["ylim"])
    ax.set_xlabel(P["xlab"])
    ax.set_ylabel(P["ylab"])
    if P.get("main"):
        ax.set_title(P["main"])


def _draw_re(ax, P, shift, trans):
    b = np.asarray(trans(P["fit"] + shift), dtype=float)
    nb = b.shape[0]
    q = stats.norm.ppf(_ppoints(nb))
    order = np.argsort(np.argsort(b, kind="stable"), kind="stable")
    ax.plot(q[order], b, "o", markerfacecolor="none", color="k")
    yq = np.quantile(b, [0.25, 0.75])
    xq = stats.norm.ppf([0.25, 0.75])
    slope = (yq[1] - yq[0]) / (xq[1] - xq[0])
    inter = yq[0] - slope * xq[0]
    xs = np.array([q.min(), q.max()])
    ax.plot(xs, inter + slope * xs, color="k")
    ax.set_xlabel(P["xlab"])
    ax.set_ylabel(P["ylab"])
    if P.get("main"):
        ax.set_title(P["main"])


def plot_gam(model, select=None, pages=0, rug=None, se=True, shade=False, residuals=False,
             seWithMean=False, scale=-1, n=100, n2=40, too_far=0.1, xlab=None, ylab=None,
             main=None, ylim=None, xlim=None, shade_col="0.8", shift=0.0, trans=None,
             unconditional=False, scheme=0, figsize=None):
    """Plot the smooth terms of a fitted GAM (port of mgcv ``plot.gam``).

    ``select`` is the 1-based index of a single smooth to plot (as mgcv).
    ``pages`` > 0 arranges the plots on that many figures (grid layout as
    mgcv); ``pages=0`` gives one figure per term. ``rug=None`` means a rug
    unless n > 10000 (mgcv's default). ``shade=True`` draws the confidence band
    as a shaded region (mgcv's ``scheme=1`` for 1-D terms). Returns the figure,
    or a list of figures when several are produced; each carries the computed
    plot data (see :func:`plot_gam_data`) as ``fig.plot_data``.
    """
    import matplotlib.pyplot as plt

    if trans is None:
        def trans(v):
            return v
    if rug is None:
        rug = model.n <= 10000
    pdata = plot_gam_data(model, residuals=residuals, se=se, seWithMean=seWithMean,
                          unconditional=unconditional, n=n, n2=n2, too_far=too_far, xlim=xlim,
                          ylim=None, xlab=xlab, ylab=ylab, main=main, scheme=scheme)
    partial = not (residuals is False or residuals is None)
    idx = [i for i, P in enumerate(pdata) if P["plot_me"]]
    if select is not None:
        if select < 1 or select > len(pdata) or not pdata[select - 1]["plot_me"]:
            raise ValueError("select does not refer to a plottable smooth term")
        idx = [select - 1]
    if len(idx) == 0:
        raise ValueError("No terms to plot - nothing for plot.gam() to do.")
    ylimit = ylim
    if scale == -1 and ylim is None:
        lo = hi = None
        for i in idx:
            P = pdata[i]
            if not P.get("scale"):
                continue
            if P["plot_ci"]:
                a, b = np.nanmin(P["ll"]), np.nanmax(P["ul"])
            else:
                a, b = np.nanmin(P["fit"]), np.nanmax(P["fit"])
            if partial and P.get("p_resid") is not None:
                a = min(a, np.nanmin(P["p_resid"]))
                b = max(b, np.nanmax(P["p_resid"]))
            lo = a if lo is None else min(lo, a)
            hi = b if hi is None else max(hi, b)
        if lo is not None:
            ylimit = (trans(lo + shift), trans(hi + shift))
    n_plots = len(idx)
    pages_eff, ppp, r, c = _layout(n_plots, pages if select is None else 1)
    figs = []
    if pages_eff == 0:
        groups = [[i] for i in idx]
        r = c = 1
    else:
        groups = [idx[k: k + ppp] for k in range(0, n_plots, ppp)]
    for grp in groups:
        fs = figsize if figsize is not None else (4.0 * c, 3.6 * r)
        fig, axes = plt.subplots(r, c, figsize=fs, squeeze=False)
        for ax in axes.ravel()[len(grp):]:
            ax.set_visible(False)
        for ax, i in zip(axes.ravel(), grp, strict=False):
            P = pdata[i]
            if P["kind"] == "1d":
                yl = ylimit
                if scale == 0 and ylim is None:
                    if P["plot_ci"]:
                        a, b = np.nanmin(P["ll"]), np.nanmax(P["ul"])
                    else:
                        a, b = np.nanmin(P["fit"]), np.nanmax(P["fit"])
                    if partial and P.get("p_resid") is not None:
                        a = min(a, np.nanmin(P["p_resid"]))
                        b = max(b, np.nanmax(P["p_resid"]))
                    yl = (trans(a + shift), trans(b + shift))
                _draw_1d(ax, P, partial, rug, shade, shade_col, yl, shift, trans, scheme)
            elif P["kind"] == "2d":
                _draw_2d(ax, P, rug, shift, trans)
            else:
                _draw_re(ax, P, shift, trans)
        fig.tight_layout()
        fig.plot_data = pdata
        figs.append(fig)
    return figs[0] if len(figs) == 1 else figs
