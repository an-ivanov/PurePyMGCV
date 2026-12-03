"""Registry of smooth classes, replacing mgcv's S3 dispatch on
``smooth.construct.xx.smooth.spec`` / ``Predict.matrix.xx.smooth``.

A smooth class is registered under one or more ``bs`` codes::

    @register_smooth("cr")
    class CubicRegressionSpline(Smooth):
        @classmethod
        def construct(cls, spec, data, knots): ...
        def predict_matrix(self, data): ...

User defined bases can be added the same way.
"""

from __future__ import annotations

import copy

import numpy as np

__all__ = ["Smooth", "register_smooth", "get_smooth_class"]

_REGISTRY: dict[str, type] = {}


def register_smooth(*codes: str):
    def deco(cls):
        for c in codes:
            _REGISTRY[c] = cls
        if not getattr(cls, "bs_codes", None):
            cls.bs_codes = codes
        return cls
    return deco


def get_smooth_class(code: str, missing_ok: bool = False):
    # importing the basis modules registers them
    from . import _load_all  # noqa: F401

    cls = _REGISTRY.get(code)
    if cls is None and not missing_ok:
        raise ValueError(f"unknown smooth class bs=\"{code}\" (available: {sorted(_REGISTRY)})")
    return cls


class Smooth:
    """A constructed smooth term (an mgcv ``xx.smooth`` object).

    Common attributes (mgcv names with dots replaced by underscores):
    ``term, dim, bs_dim, fixed, p_order, by, label, xt, id, sp, point_con`` from
    the spec; ``X`` (model matrix, only during setup), ``S`` (penalty list),
    ``rank``, ``null_space_dim``, ``df``, ``S_scale``, ``C`` (constraint
    matrix), constraint absorption state (``qrc``, ``n_cons``, ``indi``),
    ``del_index``, ``first_para``/``last_para``, ``by_level``.
    """

    bs_codes: tuple = ()
    #: whether the basis may be re-parameterized inside te() (mgcv 'noterp' is the negation)
    noterp: bool = False

    def __init__(self, spec):
        self.spec_bs = spec.bs
        self.term = list(spec.term)
        self.dim = spec.dim
        self.bs_dim = getattr(spec, "bs_dim", None)
        self.fixed = getattr(spec, "fixed", False)
        self.p_order = getattr(spec, "p_order", None)
        self.by = spec.by
        self.label = spec.label
        self.xt = getattr(spec, "xt", None)
        self.id = spec.id
        self.sp = spec.sp
        self.point_con = getattr(spec, "point_con", None)
        self.X = None
        self.S: list[np.ndarray] = []
        self.rank = None
        self.null_space_dim = 0
        self.df = None
        self.S_scale: list[float] = []
        self.C = None
        self.Cp = None
        self.always_apply = False
        self.plot_me = True
        self.side_constrain = True
        self.repara = True
        self.qrc = None
        self.n_cons = 0
        self.indi = None
        self.del_index = None
        self.by_level = None
        self.first_para = None
        self.last_para = None
        self.first_sp = None
        self.last_sp = None
        self.ind = None
        self.L = None
        self.diagRP = None
        self.D = None
        self.no_rescale = False
        self.by_done = False
        self.X0 = None
        self.Xp = None
        self.Sp = None
        self.cmX = None

    # -- interface ------------------------------------------------------------
    @classmethod
    def construct(cls, spec, data: dict, knots: dict | None) -> Smooth:
        raise NotImplementedError

    def predict_matrix(self, data: dict) -> np.ndarray:
        raise NotImplementedError

    # -- helpers --------------------------------------------------------------
    def clone(self) -> Smooth:
        X = self.X
        self.X = None
        out = copy.deepcopy(self)
        self.X = X
        out.X = X
        return out

    @property
    def n_coef(self) -> int:
        return self.last_para - self.first_para + 1

    @property
    def coef_slice(self) -> slice:
        return slice(self.first_para - 1, self.last_para)

    def __repr__(self):
        return f"<{type(self).__name__} {self.label}>"
