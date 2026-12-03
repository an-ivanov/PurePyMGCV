"""Smooth term specifications: ports of mgcv's ``s()``, ``te()`` and ``ti()``
(``smooth.r``).

Inside a formula string ``s(x0, x1, k = 20, bs = "tp", by = fac)`` is turned
into a :class:`SmoothSpec`; ``te()``/``ti()`` give a :class:`TensorSmoothSpec`
holding one marginal :class:`SmoothSpec` per basis. The covariates are kept as
their deparsed R expressions (``"x0"``, ``"log(x1)"``) and labels are built
exactly as mgcv does (``"s(x0,x1)"``, ``"te(x,z)"``, ``"ti(x,z)"``).

The spec objects can also be created directly from Python, e.g.
``SmoothSpec.make("x0", k=20)``.
"""

from __future__ import annotations

import copy
import warnings
from dataclasses import dataclass, field

import numpy as np

from .._options import get_option
from ..formula.evaluate import evaluate
from ..formula.parser import Call, Const, Name, Node, call_args, deparse, parse
from ..formula.terms import terms_formula

__all__ = ["SmoothSpec", "TensorSmoothSpec", "smooth_spec_from_call", "SMOOTH_FUNCTIONS"]


def _na(v) -> bool:
    if v is None:
        return True
    a = np.atleast_1d(np.asarray(v, dtype=object))
    return any(x is None or (isinstance(x, float) and np.isnan(x)) for x in a)


def _norm_term(txt: str) -> str:
    # mgcv: attr(terms(reformulate(term)), "term.labels")
    return terms_formula("~" + txt).term_labels[0]


@dataclass
class SmoothSpec:
    """Specification of a smooth term (an mgcv ``xx.smooth.spec`` object)."""

    term: list[str]
    bs: str = "tp"
    bs_dim: int = -1  # k
    fixed: bool = False  # fx
    dim: int = 1
    p_order: object = None  # m (None = NA)
    by: str = "NA"
    label: str = ""
    xt: object = None
    id: str | None = None
    sp: object = None
    point_con: object = None
    extra: dict = field(default_factory=dict)  # class specific (smooth.info, attributes)

    @classmethod
    def make(cls, *terms, k=-1, fx=False, bs=None, m=None, by=None, xt=None, id=None, sp=None,
             pc=None) -> SmoothSpec:
        """Python equivalent of ``s(...)``."""
        term = [_norm_term(t) for t in terms]
        d = len(term)
        if bs is None:
            bs = get_option("s_bs", "tp")
        if isinstance(bs, (list, tuple)) and len(bs) > 1:
            bs = bs[1] if d > 1 else bs[0]
        elif isinstance(bs, (list, tuple)):
            bs = bs[0]
        knew = int(round(float(k)))
        if knew != k:
            warnings.warn("argument k of s() should be integer and has been rounded")
        if len(set(term)) != d:
            raise ValueError("Repeated variables as arguments of a smooth are not permitted")
        if any(t == "." for t in term):
            raise ValueError("s(.) not supported.")
        by_var = "NA" if by is None else str(by)
        if by_var == ".":
            raise ValueError("by=. not allowed")
        label = "s(" + ",".join(term) + ")"
        if id is not None:
            if isinstance(id, (list, tuple, np.ndarray)) and len(id) > 1:
                warnings.warn("only first element of `id' used")
                id = id[0]
            if isinstance(id, (list, tuple, np.ndarray)):
                id = id[0]
            id = _id_str(id)
        if xt is None:
            xt = get_option("xt")
        spec = cls(term=term, bs=str(bs), bs_dim=knew, fixed=bool(fx), dim=d,
                   p_order=None if _na(m) else m, by=by_var, label=label, xt=xt, id=id,
                   sp=None if sp is None else np.atleast_1d(np.asarray(sp, dtype=float)))
        if pc is not None:
            spec.point_con = _point_con(pc, term, d)
        return smooth_info(spec)

    def copy(self) -> SmoothSpec:
        return copy.deepcopy(self)


def _id_str(id) -> str:
    if isinstance(id, float) and id == int(id):
        return str(int(id))
    return str(id)


def _point_con(pc, term, d):
    if isinstance(pc, dict) or (isinstance(pc, list) and pc and isinstance(pc[0], (list, dict))):
        return pc
    vals = list(np.atleast_1d(pc))
    if len(vals) < d:
        raise ValueError("supply a value for each variable for a point constraint")
    return dict(zip(term, vals, strict=False))


@dataclass
class TensorSmoothSpec:
    """Specification of a ``te()``/``ti()`` tensor product smooth."""

    margin: list[SmoothSpec]
    term: list[str]
    by: str = "NA"
    fx: list[bool] = field(default_factory=list)
    label: str = ""
    dim: int = 1
    np: bool = True
    id: str | None = None
    sp: object = None
    inter: bool = False
    mc: object = None
    sparse_cons: object = None
    point_con: object = None
    bs: str = "tensor"
    extra: dict = field(default_factory=dict)

    @property
    def fixed(self) -> bool:
        return bool(all(self.fx))

    def copy(self) -> TensorSmoothSpec:
        return copy.deepcopy(self)


def make_te(*terms, k=None, bs=None, m=None, d=None, by=None, fx=False, np_=None, xt=None,
            id=None, sp=None, pc=None) -> TensorSmoothSpec:
    """Python equivalent of ``te(...)``."""
    term = [_norm_term(t) for t in terms]
    dim = len(term)
    by_var = "NA" if by is None else str(by)
    if bs is None:
        bs = get_option("te_bs", "cr")
    if np_ is None:
        np_ = get_option("te_np", True)
    if d is None or _na(d):
        n_bases = dim
        d = np.ones(dim, dtype=int)
    else:
        d = np.round(np.atleast_1d(np.asarray(d, dtype=float))).astype(int)
        if np.any(d <= 0) or d.sum() != dim:
            warnings.warn("something wrong with argument d.")
            n_bases = dim
            d = np.ones(dim, dtype=int)
        else:
            n_bases = len(d)
    if k is None or _na(k):
        k = 5 ** d
    else:
        k = np.round(np.atleast_1d(np.asarray(k, dtype=float))).astype(int)
        ok = True
        if np.any(k < 3):
            ok = False
            warnings.warn("one or more supplied k too small - reset to default")
        if len(k) == 1 and ok:
            k = np.repeat(k, n_bases)
        elif len(k) != n_bases:
            ok = False
        if not ok:
            k = 5 ** d
    if fx is None or _na(fx):
        fx = [False] * n_bases
    else:
        fxa = list(np.atleast_1d(fx))
        if len(fxa) == 1:
            fx = [bool(fxa[0])] * n_bases
        elif len(fxa) != n_bases:
            warnings.warn("dimension of fx is wrong")
            fx = [False] * n_bases
        else:
            fx = [bool(v) for v in fxa]
    if xt is None:
        xt = get_option("xt")
    if xt is None or (not isinstance(xt, list)) or len(xt) == 1:
        xtra = [xt] * n_bases
    elif len(xt) == n_bases:
        xtra = list(xt)
    else:
        raise ValueError("xt argument is faulty.")
    bs = list(np.atleast_1d(bs)) if not isinstance(bs, str) else [bs]
    if len(bs) == 1:
        bs = bs * n_bases
    if len(bs) != n_bases:
        warnings.warn("bs wrong length and ignored.")
        bs = ["cr"] * n_bases
    bs = [("tp" if (d[i] > 1 and b in ("cr", "cs", "ps", "cp")) else b) for i, b in enumerate(bs)]
    if isinstance(m, list) and len(m) == n_bases and any(isinstance(mi, (list, tuple, np.ndarray)) for mi in m):
        mlist = m
    else:
        ma = [None] if m is None else list(np.atleast_1d(m))
        if len(ma) == 1:
            ma = ma * n_bases
        if len(ma) != n_bases:
            warnings.warn("m wrong length and ignored.")
            ma = [0] * n_bases
        mlist = [None if _na(v) else max(v, 0) for v in ma]
    if len(set(term)) != dim:
        raise ValueError("Repeated variables as arguments of a smooth are not permitted")
    margin = []
    j = 0
    for i in range(n_bases):
        j1 = j + d[i]
        mm = mlist[i]
        margin.append(SmoothSpec.make(*term[j:j1], k=int(k[i]), bs=bs[i],
                                      m=mm if mm is not None else None, xt=xtra[i]))
        j = j1
    label = "te(" + ",".join(term) + ")"
    if id is not None:
        if isinstance(id, (list, tuple, np.ndarray)):
            if len(id) > 1:
                warnings.warn("only first element of `id' used")
            id = id[0]
        id = _id_str(id)
    spec = TensorSmoothSpec(margin=margin, term=term, by=by_var, fx=fx, label=label, dim=dim,
                            np=bool(np_), id=id,
                            sp=None if sp is None else np.atleast_1d(np.asarray(sp, dtype=float)),
                            inter=False)
    if pc is not None:
        spec.point_con = _point_con(pc, term, dim)
    return spec


def make_ti(*terms, k=None, bs=None, m=None, d=None, by=None, fx=False, np_=None, xt=None,
            id=None, sp=None, mc=None, pc=None) -> TensorSmoothSpec:
    """Python equivalent of ``ti(...)``."""
    spec = make_te(*terms, k=k, bs=bs, m=m, d=d, fx=fx, np_=np_, xt=xt, id=id, sp=sp, pc=pc)
    nm = len(spec.margin)
    if mc is None:
        mc = get_option("ti_mc")
    if mc is not None:
        mc = list(np.atleast_1d(mc))
        if len(mc) != nm:
            mc = [mc[0]] * nm
    spec.inter = True
    spec.by = "NA" if by is None else str(by)
    if mc is not None and any(v > 1 for v in mc):
        spec.sparse_cons = [max(0, v - 1) for v in mc]
        mc = [bool(v) for v in mc]
    spec.mc = None if mc is None else [bool(v) for v in mc]
    spec.label = "ti" + spec.label[2:]
    return spec


def smooth_info(spec: SmoothSpec) -> SmoothSpec:
    """``smooth.info`` S3 generic: class specific additions to a spec."""
    from .registry import get_smooth_class

    cls = get_smooth_class(spec.bs, missing_ok=True)
    if cls is not None and hasattr(cls, "smooth_info"):
        return cls.smooth_info(spec)
    return spec


# ----------------------------------------------------------- formula interface

_S_ARGS = ("k", "fx", "bs", "m", "by", "xt", "id", "sp", "pc")
_TE_ARGS = ("k", "bs", "m", "d", "by", "fx", "np", "xt", "id", "sp", "pc")
_TI_ARGS = _TE_ARGS + ("mc",)


def _match_args(named: dict, allowed, fname):
    out = {}
    for k, v in named.items():
        if k in allowed:
            out[k] = v
            continue
        cand = [a for a in allowed if a.startswith(k)]
        if len(cand) == 1:
            out[cand[0]] = v
        else:
            raise TypeError(f"unused argument ({k} = ...) in {fname}()")
    return out


def smooth_spec_from_call(call: Call, env=None):
    """Turn a formula call ``s(...)``/``te(...)``/``ti(...)`` into a spec."""
    fname = call.fname
    pos, named = call_args(call)
    terms = [deparse(p) for p in pos]
    allowed = {"s": _S_ARGS, "te": _TE_ARGS, "ti": _TI_ARGS}[fname]
    named = _match_args(named, allowed, fname)
    kw = {}
    for k, v in named.items():
        if k == "by":
            if isinstance(v, Const) and v.kind == "NA":
                kw["by"] = None
            else:
                kw["by"] = deparse(v)
        else:
            kw[k] = evaluate(v, None, env)
    if fname == "s":
        return SmoothSpec.make(*terms, **kw)
    if "np" in kw:
        kw["np_"] = kw.pop("np")
    if fname == "te":
        return make_te(*terms, **kw)
    return make_ti(*terms, **kw)


SMOOTH_FUNCTIONS = ("s", "te", "ti", "t2")


def s(*terms, **kw) -> SmoothSpec:
    """Python-side ``s()`` (terms given as strings)."""
    return SmoothSpec.make(*terms, **kw)


def te(*terms, **kw) -> TensorSmoothSpec:
    if "np" in kw:
        kw["np_"] = kw.pop("np")
    return make_te(*terms, **kw)


def ti(*terms, **kw) -> TensorSmoothSpec:
    if "np" in kw:
        kw["np_"] = kw.pop("np")
    return make_ti(*terms, **kw)


_ = (Name, Node, parse)
