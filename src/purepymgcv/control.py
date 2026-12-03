"""Fitting control parameters, a port of mgcv ``gam.control`` (``mgcv.r``)."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field

import numpy as np

__all__ = ["GamControl", "gam_control"]

_EPS = np.finfo(float).eps


@dataclass
class GamControl:
    nthreads: int = 1
    ncv_threads: int = 1
    irls_reg: float = 0.0
    epsilon: float = 1e-7
    maxit: int = 200
    mgcv_tol: float = 1e-7
    mgcv_half: int = 15
    trace: bool = False
    rank_tol: float = _EPS ** 0.5
    nlm: dict = field(default_factory=dict)
    optim: dict = field(default_factory=dict)
    newton: dict = field(default_factory=dict)
    idLinksBases: bool = True
    scalePenalty: bool = True
    efs_lspmax: float = 15.0
    efs_tol: float = 0.1
    keepData: bool = False
    scale_est: str = "fletcher"
    edge_correct: bool | float = False

    def __post_init__(self):
        if self.scale_est not in ("fletcher", "pearson", "deviance"):
            raise ValueError("scale_est must be one of 'fletcher', 'pearson', 'deviance'")
        if not isinstance(self.edge_correct, bool) and (
                not isinstance(self.edge_correct, (int, float)) or self.edge_correct < 0):
            raise ValueError("edge.correct must be logical or a positive number")
        if self.nthreads < 1:
            raise ValueError("nthreads must be a positive integer")
        if self.irls_reg < 0:
            raise ValueError("IRLS regularizing parameter must be a non-negative number.")
        if self.epsilon <= 0:
            raise ValueError("value of epsilon must be > 0")
        if self.maxit <= 0:
            raise ValueError("maximum number of iterations must be > 0")
        if self.rank_tol < 0 or self.rank_tol > 1:
            self.rank_tol = _EPS ** 0.5
            warnings.warn("silly value supplied for rank.tol: reset to square root of machine precision.")
        nlm = dict(self.nlm)
        if nlm.get("ndigit") is None or nlm["ndigit"] < 2:
            nlm["ndigit"] = max(2, math.ceil(-math.log10(self.epsilon)))
        nlm["ndigit"] = min(round(nlm["ndigit"]), math.floor(-math.log10(_EPS)))
        nlm.setdefault("gradtol", self.epsilon * 10)
        if not nlm.get("stepmax"):
            nlm["stepmax"] = 2
        nlm.setdefault("steptol", 1e-4)
        nlm.setdefault("iterlim", 200)
        nlm.setdefault("check_analyticals", False)
        self.nlm = nlm
        nt = dict(self.newton)
        nt.setdefault("conv_tol", 1e-6)
        nt.setdefault("maxNstep", 5)
        nt.setdefault("maxSstep", 2)
        nt.setdefault("maxHalf", 30)
        nt.setdefault("use_svd", False)
        self.newton = nt
        op = dict(self.optim)
        op.setdefault("factr", 1e7)
        self.optim = op
        if self.efs_tol <= 0:
            self.efs_tol = 0.1
        self.nthreads = round(self.nthreads)


def gam_control(**kw) -> GamControl:
    """Python equivalent of ``gam.control(...)``; dotted names may use underscores."""
    kw = {k.replace(".", "_"): v for k, v in kw.items()}
    return GamControl(**kw)
