"""Model summaries: port of mgcv ``summary.gam`` and ``print.summary.gam``.

Parametric coefficients get t (estimated scale) or z tests; multi-coefficient
parametric terms get Wald chi-square/F tests; smooth terms get the Wood (2013)
tests of ``testStat`` (or ``reTest`` for fully penalized random effect like
terms). The model matrix used for the smooth tests is the R factor of the QR
decomposition of sqrt(W)X, exactly as mgcv does (cheap for any n).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from ..linalg.lapack import r_eigen

__all__ = ["GamSummary", "summary_gam"]

_EPS = np.finfo(float).eps


def _pinv(V, M, rank_tol=1e-6):
    vals, vecs = r_eigen(V)
    M1 = int(np.sum(vals > rank_tol * vals[0]))
    if M > M1:
        M = M1
    d = vals.copy()
    d[M:] = 1.0
    d = 1 / d
    d[M:] = 0.0
    return (vecs * d) @ vecs.T, M


@dataclass
class GamSummary:
    p_table: pd.DataFrame | None
    pTerms_table: pd.DataFrame | None
    s_table: pd.DataFrame | None
    r_sq: float | None
    dev_expl: float
    scale: float
    n: int
    method: str
    sp_criterion: float
    residual_df: float
    est_disp: bool
    family: object
    formula: str
    rank: int
    np: int
    cov_scaled: np.ndarray
    cov_unscaled: np.ndarray

    @property
    def dispersion(self) -> float:
        """The scale parameter used (R's ``summary.gam(...)$dispersion``, equal to ``scale``)."""
        return self.scale

    def __str__(self):
        out = ["", f"Family: {self.family.family} ", f"Link function: {self.family.link} ", "",
               "Formula:", self.formula]
        if self.p_table is not None and len(self.p_table):
            out += ["", "Parametric coefficients:", _coef_table(self.p_table, 4)]
        if self.pTerms_table is not None and len(self.pTerms_table) and False:
            out += ["", _coef_table(self.pTerms_table, 3)]
        if self.s_table is not None and len(self.s_table):
            out += ["", "Approximate significance of smooth terms:", _coef_table(self.s_table, 4)]
        if self.p_table is not None or self.s_table is not None:
            out += ["---", "Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1"]
        if self.rank < self.np:
            out.append(f"\nRank: {self.rank}/{self.np}")
        line = ""
        if self.r_sq is not None:
            line = f"R-sq.(adj) = {_signif(self.r_sq, 3)}   "
        line += f"Deviance explained = {_signif(100 * self.dev_expl, 3)}%"
        out += ["", line]
        crit = self.method
        if crit in ("REML", "ML"):
            crit = "-" + crit
        out.append(f"{crit} = {_signif(self.sp_criterion, 5)}  Scale est. = {_signif(self.scale, 5)}"
                   f"    n = {self.n}")
        return "\n".join(out)

    __repr__ = __str__


def _signif(x, d):
    if x == 0 or not np.isfinite(x):
        return f"{x}"
    return f"{x:.{d}g}"


def _stars(p):
    if not np.isfinite(p):
        return ""
    if p < 0.001:
        return "***"
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    if p < 0.1:
        return "."
    return " "


def _fmt_p(p):
    if not np.isfinite(p):
        return "NA"
    if p < 2e-16:
        return "<2e-16"
    return f"{p:.3g}" if p >= 1e-4 else f"{p:.2e}"


def _coef_table(df: pd.DataFrame, digits: int) -> str:
    cols = list(df.columns)
    pcol = cols[-1]
    rows = []
    for idx, r in df.iterrows():
        cells = [f"{v:.{digits}g}" for v in r.iloc[:-1]]
        cells.append(_fmt_p(r[pcol]))
        cells.append(_stars(r[pcol]))
        rows.append([str(idx)] + cells)
    header = [""] + cols + [""]
    widths = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
    lines = ["  ".join(str(h).rjust(w) if i else str(h).ljust(w) for i, (h, w) in enumerate(zip(header, widths, strict=True)))]
    for r in rows:
        lines.append("  ".join(str(c).rjust(w) if i else str(c).ljust(w) for i, (c, w) in enumerate(zip(r, widths, strict=True))))
    return "\n".join(lines)


def _r_var(x):
    x = np.asarray(x, dtype=float)
    return float(np.var(x, ddof=1))


def summary_gam(obj, dispersion=None, freq=False, re_test=True) -> GamSummary:
    """Port of mgcv ``summary.gam`` (dense, single linear predictor)."""
    covmat = obj.Ve if freq else obj.Vp
    name = obj.coef_names
    est_disp = obj.scale_estimated
    useR = obj.R is not None
    covmat_unscaled = covmat / obj.sig2
    Vp = obj.Vp
    Ve = obj.Ve
    if dispersion is not None:
        covmat = dispersion * covmat_unscaled
        Vp = obj.Vp * dispersion / obj.sig2
        Ve = obj.Ve * dispersion / obj.sig2
        est_disp = False
    else:
        dispersion = obj.sig2
    residual_df = obj.y.shape[0] - float(np.sum(obj.edf))
    se = np.sqrt(np.diag(covmat))
    p_table = None
    if obj.nsdf > 0:
        ind = np.arange(obj.nsdf)
        p_coeff = obj.coefficients[ind]
        p_se = se[ind]
        p_t = p_coeff / p_se
        if not est_disp:
            p_pv = 2 * stats.norm.sf(np.abs(p_t))
            cols = ["Estimate", "Std. Error", "z value", "Pr(>|z|)"]
        else:
            p_pv = 2 * stats.t.sf(np.abs(p_t), df=residual_df)
            cols = ["Estimate", "Std. Error", "t value", "Pr(>|t|)"]
        p_table = pd.DataFrame(np.column_stack([p_coeff, p_se, p_t, p_pv]),
                               index=[name[i] for i in ind], columns=cols)
    pterms = obj.pterms
    tl = list(pterms.term_labels)
    pTerms_table = None
    if len(tl):
        np_ = len(obj.assign)
        ind = np.arange(np_)
        Vb = covmat[np.ix_(ind, ind)]
        bp = obj.coefficients[ind]
        dfs = np.zeros(len(tl))
        chi = np.zeros(len(tl))
        pv = np.zeros(len(tl))
        for i in range(len(tl)):
            sel = obj.assign == (i + 1)
            b = bp[sel]
            V = Vb[np.ix_(sel, sel)]
            if b.shape[0] == 1:
                dfs[i] = nb = 1
                chi[i] = float(b[0] * b[0] / V[0, 0])
            else:
                Vi, nb = _pinv(V, b.shape[0], rank_tol=_EPS ** 0.5)
                dfs[i] = nb
                chi[i] = float(b @ Vi @ b)
            if not est_disp:
                pv[i] = stats.chi2.sf(chi[i], df=nb)
            else:
                pv[i] = stats.f.sf(chi[i] / nb, dfn=nb, dfd=residual_df)
        if not est_disp:
            pTerms_table = pd.DataFrame({"df": dfs, "Chi.sq": chi, "p-value": pv}, index=tl)
        else:
            pTerms_table = pd.DataFrame({"df": dfs, "F": chi / dfs, "p-value": pv}, index=tl)
    s_table = None
    m = len(obj.smooth)
    if m > 0:
        from . import teststat as ts

        if useR:
            X = obj.R
        else:
            X = _model_matrix_sample(obj, ts)
        rows = []
        labels = []
        for i, sm in enumerate(obj.smooth):
            start, stop = sm.first_para - 1, sm.last_para
            p = obj.coefficients[start:stop]
            edfi = edf1i = float(np.sum(obj.edf[start:stop]))
            if obj.edf1 is not None:
                edf1i = float(np.sum(obj.edf1[start:stop]))
            Xt = X[:, start:stop]
            V = Vp[start:stop, start:stop]
            fx = bool(all(getattr(sm, "fx", [sm.fixed]))) if hasattr(sm, "fx") and sm.fx is not None else sm.fixed
            if (not fx) and sm.null_space_dim == 0 and obj.R is not None:
                res = ts.re_test(i, obj.coefficients, obj.R, Vp, Ve, obj.sig2, obj.smooth,
                                 obj.full_sp, est_disp, obj.df_residual) if re_test else None
            else:
                rdf = residual_df if est_disp else -1
                res = ts.test_stat(p, Xt, V, min(Xt.shape[1], edf1i), type=0, res_df=rdf)
            if res is not None:
                rows.append((edfi, res.rank, res.stat, res.pval))
                labels.append(sm.label)
        if rows:
            arr = np.array(rows, dtype=float)
            if not est_disp:
                s_table = pd.DataFrame(arr, index=labels, columns=["edf", "Ref.df", "Chi.sq", "p-value"])
            else:
                arr[:, 2] = arr[:, 2] / arr[:, 1]
                s_table = pd.DataFrame(arr, index=labels, columns=["edf", "Ref.df", "F", "p-value"])
    w = np.asarray(obj.prior_weights, dtype=float)
    y = np.asarray(obj.y, dtype=float)
    mean_y = float(np.sum(w * y) / np.sum(w))
    w = np.sqrt(w)
    nobs = obj.n
    if obj.family.is_extended and obj.family.no_r_sq:  # e.g. ziP, ocat
        r_sq = None
    else:
        r_sq = 1 - _r_var(w * (y - obj.fitted_values)) * (nobs - 1) / (_r_var(w * (y - mean_y)) * residual_df)
    dev_expl = (obj.null_deviance - obj.deviance) / obj.null_deviance
    return GamSummary(p_table=p_table, pTerms_table=pTerms_table, s_table=s_table, r_sq=r_sq,
                      dev_expl=dev_expl, scale=dispersion, n=nobs, method=obj.method,
                      sp_criterion=float(obj.gcv_ubre), residual_df=residual_df, est_disp=est_disp,
                      family=obj.family, formula=obj.formula, rank=int(obj.rank),
                      np=len(obj.coefficients), cov_scaled=covmat, cov_unscaled=covmat_unscaled)


def _model_matrix_sample(obj, ts):
    idx = ts.summary_subsample(obj.n, len(obj.coefficients))
    if idx is not None:
        from ..formula.frame import ModelFrame

        mf = obj.model
        vals = {k: (v.take(idx) if hasattr(v, "take") and not isinstance(v, np.ndarray) else v[idx])
                for k, v in mf.vars.items()}
        sub = ModelFrame(vars=vals, nodes=mf.nodes, n=len(idx), state=mf.state)
        from .predict import predict_gam

        tmp = _ModelProxy(obj, sub)
        X = predict_gam(tmp, None, type="lpmatrix")
    else:
        from .predict import predict_gam

        X = predict_gam(obj, None, type="lpmatrix")
    return X[~np.isnan(X.sum(axis=1))]


class _ModelProxy:
    def __init__(self, obj, mf):
        self.__dict__.update(obj.__dict__)
        self.model = mf
        self.na_action = None


_ = math
