"""Fitted GAM objects (mgcv ``gamObject``) and their methods."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd

__all__ = ["GAM"]


class GAM:
    """A fitted generalized additive model (the result of :func:`purepymgcv.gam`).

    Attribute names follow mgcv's ``gamObject`` with dots replaced by
    underscores: ``coefficients``, ``Vp`` (Bayesian posterior covariance),
    ``Ve`` (frequentist covariance), ``Vc`` (smoothing parameter uncertainty
    corrected covariance), ``edf``/``edf1``/``edf2``, ``sp``, ``full_sp``,
    ``scale``, ``sig2``, ``fitted_values``, ``linear_predictors``,
    ``deviance``, ``null_deviance``, ``aic``, ``gcv_ubre``, ``method``,
    ``smooth`` (list of smooth objects), ``nsdf``, ``R``, ``F``, ``hat``...
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)

    # ------------------------------------------------------------- basic access
    @property
    def coef(self) -> pd.Series:
        return pd.Series(self.coefficients, index=self.coef_names)

    @property
    def fitted(self) -> np.ndarray:
        return self.fitted_values

    def vcov(self, sandwich: bool = False, freq: bool = False, dispersion=None,
             unconditional: bool = False) -> pd.DataFrame:
        """mgcv ``vcov.gam``."""
        if sandwich:
            raise NotImplementedError("sandwich covariance not supported yet")
        if freq:
            V = self.Ve
        elif unconditional and self.Vc is not None:
            V = self.Vc
        else:
            V = self.Vp
        if dispersion is not None:
            V = V * dispersion / self.sig2
        return pd.DataFrame(V, index=self.coef_names, columns=self.coef_names)

    # --------------------------------------------------------------- residuals
    def residuals(self, type: str = "deviance") -> np.ndarray:
        """mgcv ``residuals.gam``: deviance, pearson, scaled.pearson, working, response."""
        fam = self.family
        if fam.is_extended and hasattr(fam, "residuals"):  # the family's own residuals
            res = np.asarray(fam.residuals(self, type), dtype=float)
            if self.na_action is not None and self.na_action.kind == "exclude":
                res = self.na_action.pad(res)
            return res
        y = self.y
        mu = self.fitted_values
        wts = self.prior_weights
        if type in ("pearson", "scaled.pearson") and getattr(fam, "variance", None) is None:
            warnings.warn("Pearson residuals not available for this family - returning deviance "
                          "residuals", stacklevel=2)
            return self.residuals()
        if type == "working":
            res = self.working_residuals
        elif type == "response":
            res = y - mu
        elif type in ("pearson", "scaled.pearson"):
            res = (y - mu) * np.sqrt(wts) / np.sqrt(fam.variance(mu))
            if type == "scaled.pearson":
                res = res / math.sqrt(self.sig2)
        elif type == "deviance":
            d = fam.dev_resids(y, mu, wts)
            sgn = fam.dev_resids_sign(y, mu) if hasattr(fam, "dev_resids_sign") else np.sign(y - mu)
            res = sgn * np.sqrt(np.maximum(d, 0))
        else:
            raise ValueError(f"unknown residual type {type!r}")
        if self.na_action is not None and self.na_action.kind == "exclude":
            res = self.na_action.pad(res)
        return res

    # ---------------------------------------------------------------- inference
    def logLik(self) -> float:
        """mgcv ``logLik.gam`` (value; degrees of freedom in :attr:`logLik_df`)."""
        sc_p = 1 if self.scale_estimated else 0
        p = float(np.sum(self.edf)) + sc_p
        val = p - self.aic / 2
        if self.edf2 is not None:  # smoothing parameter uncertainty corrected df
            p = float(np.sum(self.edf2)) + sc_p
        np_ = len(self.coefficients) + sc_p
        if p > np_:
            p = np_
        if self.family.is_extended:  # the family's own estimated parameters
            p += self.family.n_theta
        self.logLik_df = p
        return val

    def AIC(self) -> float:
        ll = self.logLik()
        return -2 * ll + 2 * self.logLik_df

    def BIC(self) -> float:
        ll = self.logLik()
        n = int(np.sum(self.prior_weights != 0))
        return -2 * ll + math.log(n) * self.logLik_df

    @property
    def df_residual(self) -> float:
        return self.n - float(np.sum(self.edf))

    def predict(self, newdata=None, type: str = "link", se_fit=False, terms=None, exclude=None,
                block_size=None, newdata_guaranteed=False, na_action="pass", unconditional=False,
                iterms_type=None, nthreads=None, discrete=True):
        """mgcv ``predict.gam`` (see :func:`purepymgcv.inference.predict.predict_gam`).

        ``nthreads`` is the number of threads to use, by default all cores; the
        results are the same for any value. ``discrete`` (mgcv ``predict.bam``): for a
        ``bam(discrete=True)`` fit, predict by discrete methods (``False``: from the
        full model matrix, as ``predict.gam`` does)."""
        from .predict import predict_gam

        return predict_gam(self, newdata, type=type, se_fit=se_fit, terms=terms, exclude=exclude,
                           block_size=block_size, newdata_guaranteed=newdata_guaranteed,
                           na_action=na_action, unconditional=unconditional,
                           iterms_type=iterms_type, nthreads=nthreads, discrete=discrete)

    def summary(self, dispersion=None, freq: bool = False, re_test: bool = True):
        """mgcv ``summary.gam``."""
        from .summary import summary_gam

        return summary_gam(self, dispersion=dispersion, freq=freq, re_test=re_test)

    # ------------------------------------------------------------------ display
    def __repr__(self):
        lines = ["", f"Family: {self.family.family} ", f"Link function: {self.family.link} ", "",
                 "Formula:", self.formula, ""]
        if len(self.smooth):
            edf_terms = []
            for sm in self.smooth:
                edf_terms.append(float(np.sum(self.edf[sm.first_para - 1: sm.last_para])))
            lines.append("Estimated degrees of freedom:")
            lines.append("  ".join(f"{e:.4g}" for e in edf_terms) + f"  total = {np.sum(self.edf):.4g} ")
            lines.append("")
        lines.append(f"{self.method} score: {self.gcv_ubre:.8g}     ")
        return "\n".join(lines)

    # ---------------------------------------------------------- anova / plot
    def anova(self, *others, dispersion=None, test=None, freq: bool = False):
        """mgcv ``anova.gam`` (see :func:`purepymgcv.inference.anova.anova_gam`)."""
        from .anova import anova_gam

        return anova_gam(self, *others, dispersion=dispersion, test=test, freq=freq)

    def plot(self, *args, **kw):
        """mgcv ``plot.gam`` (see :func:`purepymgcv.inference.plot.plot_gam`)."""
        from .plot import plot_gam

        return plot_gam(self, *args, **kw)
