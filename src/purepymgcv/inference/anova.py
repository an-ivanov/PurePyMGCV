"""Analysis of deviance for GAMs: port of mgcv ``anova.gam`` and
``print.anova.gam`` (``mgcv.r``), with the multi-model comparison done as in
R's ``anova.glmlist``/``stat.anova`` (R 4.5).

* One model: Wald tests of the parametric terms (whole terms) and the Wood
  (2013) smooth term tests, i.e. the term tables of ``summary.gam``.
* Several models: an analysis of deviance table. As mgcv, each model's
  residual degrees of freedom are reset to ``n - sum(edf1) - (sum(edf2) -
  sum(edf))`` before comparison. The default test follows R 4.5: F for
  families with an estimated dispersion, Chisq when it is known (or when
  ``dispersion`` is supplied).
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats

__all__ = ["anova_gam", "AnovaGam", "AnovaTable"]


# ------------------------------------------------------------------ formatting


def _fmt_num(v, digits):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "NA" if (v is None or np.isnan(v)) else ("Inf" if v > 0 else "-Inf")
    if v == 0:
        return "0"
    s = f"{v:.{digits}g}"
    return s


def _fmt_p(p, digits=3):
    if p is None or not np.isfinite(p):
        return "NA"
    if p < 2.2e-16:
        return "<2e-16"
    if p < 10 ** -(digits + 1):
        return f"{p:.{max(1, digits - 1)}e}"
    return f"{p:.{digits}g}"


def _stars(p):
    if p is None or not np.isfinite(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "." if p < 0.1 else " "


def _table_str(df: pd.DataFrame, digits: int, pcol: str | None, stars: bool,
               na_print: str = "NA") -> str:
    rows = []
    for idx, r in df.iterrows():
        cells = []
        for c in df.columns:
            v = r[c]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                cells.append(na_print)
            elif c == pcol:
                cells.append(_fmt_p(v))
            else:
                cells.append(_fmt_num(float(v), digits))
        if stars and pcol is not None:
            cells.append(_stars(r[pcol]))
        rows.append([str(idx)] + cells)
    header = [""] + list(df.columns) + ([""] if stars and pcol is not None else [])
    widths = [max(len(str(row[i])) for row in rows + [header]) for i in range(len(header))]
    out = []
    for row in [header] + rows:
        out.append(" ".join(str(c).ljust(w) if i == 0 else str(c).rjust(w)
                            for i, (c, w) in enumerate(zip(row, widths, strict=True))).rstrip())
    return "\n".join(out)


# -------------------------------------------------------------- single model


@dataclass
class AnovaGam:
    """Single model ``anova.gam`` result (the term tables of ``summary.gam``)."""

    family: object
    formula: str
    pTerms_table: pd.DataFrame | None
    s_table: pd.DataFrame | None
    summary: object = field(repr=False, default=None)

    def __str__(self):
        out = ["", f"Family: {self.family.family} ", f"Link function: {self.family.link} ", "",
               "Formula:", str(self.formula)]
        if self.pTerms_table is not None and len(self.pTerms_table):
            out += ["", "Parametric Terms:", _table_str(self.pTerms_table, 4, "p-value", False)]
        out.append("")
        if self.s_table is not None and len(self.s_table):
            out += ["Approximate significance of smooth terms:",
                    _table_str(self.s_table, 4, "p-value", False)]
        return "\n".join(out)

    __repr__ = __str__


# ------------------------------------------------------------ several models


@dataclass
class AnovaTable:
    """Analysis of deviance table comparing several fitted GAMs."""

    table: pd.DataFrame
    heading: list
    test: object = None

    def __str__(self):
        pcol = next((c for c in self.table.columns if c.startswith("Pr(")), None)
        # R's printCoefmat: stars and legend only if some p-value is below 0.1
        stars = pcol is not None and bool(np.any(self.table[pcol].to_numpy(float) < 0.1))
        out = list(self.heading) + [_table_str(self.table, 5, pcol, stars, na_print="")]
        if stars:
            out += ["---", "Signif. codes:  0 '***' 0.001 '**' 0.01 '*' 0.05 '.' 0.1 ' ' 1"]
        return "\n".join(out)

    __repr__ = __str__


def _response_label(model) -> str:
    try:
        from ..formula.parser import deparse, parse_formula

        lhs, _ = parse_formula(model.formula)
        return deparse(lhs) if lhs is not None else ""
    except Exception:
        return str(model.formula).split("~")[0].strip()


def _is_extended(fam) -> bool:
    return bool(getattr(fam, "is_extended", False))


def _family_dispersion(fam):
    """R's ``family$dispersion``: NaN (estimated), a number (known), or None."""
    d = getattr(fam, "dispersion", None)
    if d is not None and not callable(d):
        return float(d)
    if _is_extended(fam):
        return None
    sc = getattr(fam, "scale", -1.0)
    return float(sc) if sc is not None and sc > 0 else float("nan")


@dataclass
class _ModelStats:
    model: object
    df_residual: float
    deviance: float


def _anova_glmlist(entries, dispersion, test):
    """Port of R ``anova.glmlist`` (R 4.5) operating on (model, df.residual, deviance)."""
    responses = [_response_label(e.model) for e in entries]
    same = [r == responses[0] for r in responses]
    if not all(same):
        dropped = [r for r, s in zip(responses, same, strict=True) if not s]
        warnings.warn(f"models with response {dropped!r} removed because response differs from model 1")
        entries = [e for e, s in zip(entries, same, strict=True) if s]
    ns = [len(e.model.y) for e in entries]
    if any(n != ns[0] for n in ns):
        raise ValueError("models were not all fitted to the same size of dataset")
    nmodels = len(entries)
    if nmodels == 1:
        warnings.warn("only one model left to compare: returning single model anova")
        return anova_gam(entries[0].model, dispersion=dispersion)
    resdf = np.array([e.df_residual for e in entries], dtype=float)
    resdev = np.array([e.deviance for e in entries], dtype=float)
    table = pd.DataFrame({
        "Resid. Df": resdf, "Resid. Dev": resdev,
        "Df": np.concatenate([[np.nan], -np.diff(resdf)]),
        "Deviance": np.concatenate([[np.nan], -np.diff(resdev)]),
    }, index=[str(i + 1) for i in range(nmodels)])
    title = "Analysis of Deviance Table\n"
    w = len(str(nmodels))
    topnote = "\n".join(f"Model {str(i + 1).rjust(w)}: {e.model.formula}" for i, e in enumerate(entries))
    big = entries[int(np.argsort(resdf, kind="stable")[0])]
    bigmodel = big.model
    bigdispersion = _family_dispersion(bigmodel.family)
    if test is None:
        if dispersion is not None:
            test = "Chisq"
        elif bigdispersion is not None:
            test = "F" if np.isnan(bigdispersion) else "Chisq"
        else:
            test = False
    df_dispersion = None
    if test is not False:
        if dispersion is None:
            dispersion = float(bigmodel.sig2)
        if bigdispersion is not None:
            df_dispersion = big.df_residual if np.isnan(bigdispersion) else math.inf
        else:
            df_dispersion = math.inf if dispersion == 1 else float(np.min(resdf))
        if test == "F" and df_dispersion == 0:
            test = False
    if test is not False:
        if test == "F" and df_dispersion == math.inf:
            fam = bigmodel.family.family
            if fam in ("binomial", "poisson"):
                warnings.warn(f"using F test with a '{fam}' family is inappropriate")
            else:
                warnings.warn("using F test with a fixed dispersion is inappropriate")
        table = _stat_anova(table, test, dispersion, df_dispersion)
    return AnovaTable(table=table, heading=[title, topnote], test=test)


def _stat_anova(table, test, scale, df_scale):
    """Port of R ``stat.anova`` for the Chisq/LRT and F tests."""
    dfs = table["Df"].to_numpy(dtype=float)
    dev = table["Deviance"].to_numpy(dtype=float)
    table = table.copy()
    if test in ("Chisq", "LRT"):
        with np.errstate(invalid="ignore"):
            vals = dev / scale * np.sign(dfs)
        vals[dfs == 0] = np.nan
        vals[np.isfinite(vals) & (vals < 0)] = np.nan
        with np.errstate(invalid="ignore"):
            table["Pr(>Chi)"] = stats.chi2.sf(vals, np.abs(dfs))
        return table
    if test == "F":
        with np.errstate(invalid="ignore", divide="ignore"):
            Fv = (dev / dfs) / scale
        Fv[dfs == 0] = np.nan
        Fv[np.isfinite(Fv) & (Fv < 0)] = np.nan
        with np.errstate(invalid="ignore"):
            if math.isinf(df_scale):
                pv = stats.chi2.sf(Fv * np.abs(dfs), np.abs(dfs))
            else:
                pv = stats.f.sf(Fv, np.abs(dfs), df_scale)
        table["F"] = Fv
        table["Pr(>F)"] = pv
        return table
    raise ValueError(f"unsupported test {test!r}")


# -------------------------------------------------------------- entry point


def anova_gam(*models, dispersion=None, test=None, freq=False):
    """Port of mgcv ``anova.gam``.

    ``anova_gam(m)`` gives the parametric and smooth term tests of a single
    model (an :class:`AnovaGam`); ``anova_gam(m0, m1, ...)`` compares nested
    models by analysis of deviance (an :class:`AnovaTable`; ``test`` may be
    ``"Chisq"``, ``"LRT"`` or ``"F"``, default as R 4.5).
    """
    if len(models) == 0:
        raise TypeError("anova_gam needs at least one fitted model")
    obj = models[0]
    others = [m for m in models[1:] if hasattr(m, "deviance") and hasattr(m, "edf")]
    if len(others) < len(models) - 1:
        warnings.warn("non-GAM arguments to anova_gam were dropped")
    if others:
        if test is not None and test not in ("Chisq", "LRT", "F"):
            raise ValueError("un-supported test")
        n = len(obj.y)

        def resdf(m):
            dfc = 0.0 if getattr(m, "edf2", None) is None else float(np.sum(m.edf2) - np.sum(m.edf))
            edf1 = m.edf1 if getattr(m, "edf1", None) is not None else m.edf
            return n - float(np.sum(edf1)) - dfc

        entries = [_ModelStats(obj, resdf(obj), float(obj.deviance))]
        ext = _is_extended(obj.family)
        disp = None
        if ext:
            min_df = entries[0].df_residual
            disp = obj.sig2 if dispersion is None else dispersion
            entries[0].deviance = -2 * float(obj.logLik())
            if test is not None:
                test = "Chisq"
        for m in others:
            e = _ModelStats(m, resdf(m), float(m.deviance))
            if _is_extended(m.family):
                if entries[0].df_residual < min_df:  # (sic) mgcv compares model 1's df
                    min_df = entries[0].df_residual
                    disp = m.sig2 if dispersion is None else dispersion
                e.deviance = -2 * float(m.logLik())
            entries.append(e)
        if ext:
            for e in entries:
                e.deviance = e.deviance * disp
        return _anova_glmlist(entries, dispersion, test)
    if test is not None:
        warnings.warn("test argument ignored")
    from .summary import summary_gam

    sg = summary_gam(obj, dispersion=dispersion, freq=freq)
    return AnovaGam(family=obj.family, formula=obj.formula, pTerms_table=sg.pTerms_table,
                    s_table=sg.s_table, summary=sg)
