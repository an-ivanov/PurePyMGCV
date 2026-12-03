"""Model frames: the evaluated variables a model needs, with NA handling.

Mirrors R's ``model.frame``: each formula variable (``x``, ``log(z)``, ...) is
evaluated once on the data, ``subset`` is applied, rows with any missing value
are dropped (``na.omit``) or remembered for padding (``na.exclude``), and
unused factor levels are dropped. Only the variables referenced by the model
are pulled from the data; float64 columns without missing values are
zero-copy views.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .evaluate import EvalError, Factor, evaluate, get_column, is_na
from .parser import Node, deparse, parse

__all__ = ["ModelFrame", "model_frame", "NAAction"]


@dataclass
class NAAction:
    kind: str  # "omit" or "exclude"
    omitted: np.ndarray  # 0-based row indices (in the subsetted data) that were dropped
    n_full: int

    def pad(self, x: np.ndarray) -> np.ndarray:
        """``napredict``/``naresid`` for na.exclude: re-insert NA rows."""
        if self.kind != "exclude" or self.omitted.size == 0:
            return x
        keep = np.ones(self.n_full, dtype=bool)
        keep[self.omitted] = False
        out = np.full((self.n_full,) + x.shape[1:], np.nan)
        out[keep] = x
        return out


@dataclass
class ModelFrame:
    vars: dict = field(default_factory=dict)  # label -> value
    nodes: dict = field(default_factory=dict)  # label -> AST
    n: int = 0
    weights: np.ndarray | None = None
    offset: np.ndarray | None = None  # from the offset= argument
    na_action: NAAction | None = None
    state: dict = field(default_factory=dict)  # stateful transform state (poly, scale)
    row_index: np.ndarray | None = None  # rows of the original data kept
    extras: dict = field(default_factory=dict)  # other row-aligned vectors, e.g. "(AR.start)"

    def __getitem__(self, label: str):
        return self.vars[label]

    def __contains__(self, label: str) -> bool:
        return label in self.vars

    def get(self, label: str, default=None):
        return self.vars.get(label, default)


def _length(v) -> int | None:
    if isinstance(v, Factor):
        return len(v)
    if isinstance(v, np.ndarray) and v.ndim >= 1:
        return v.shape[0]
    return None


def _take(v, idx):
    if isinstance(v, Factor):
        return v.take(idx)
    out = v[idx]
    cn = getattr(v, "colnames", None)
    if cn is not None:
        try:
            out.colnames = cn
        except AttributeError:
            pass
    return out


def _data_nrow(data) -> int | None:
    if data is None:
        return None
    if hasattr(data, "shape") and len(getattr(data, "shape", ())) == 2:
        return int(data.shape[0])
    if hasattr(data, "height"):
        return int(data.height)
    if isinstance(data, dict):
        for v in data.values():
            try:
                return len(v)
            except TypeError:
                continue
    return None


def _as_vector(x, data, name: str):
    if x is None:
        return None
    if isinstance(x, str):
        v = get_column(data, x)
    else:
        v = np.asarray(x)
    if isinstance(v, Factor):
        raise EvalError(f"{name} must be numeric")
    return np.asarray(v, dtype=np.float64)


def model_frame(variables, data=None, env=None, weights=None, offset=None, subset=None,
                na_action: str = "omit", drop_unused_levels: bool = True,
                state: dict | None = None, extras: dict | None = None) -> ModelFrame:
    """Evaluate ``variables`` (labels or ASTs) on ``data`` and build a model frame."""
    nodes: dict[str, Node] = {}
    for v in variables:
        node = parse(v) if isinstance(v, str) else v
        lab = deparse(node)
        if lab not in nodes:
            nodes[lab] = node
    state = {} if state is None else state
    vals: dict = {}
    n = _data_nrow(data)
    for lab, node in nodes.items():
        val = evaluate(node, data, env, state)
        if isinstance(val, (list, tuple)):
            val = np.asarray(val)
        if isinstance(val, (int, float, bool, np.floating, np.integer, np.bool_)):
            if n is None:
                raise EvalError(f"variable {lab} is a scalar")
            val = np.full(n, float(val))
        ln = _length(val)
        if ln is None:
            raise EvalError(f"variable {lab} could not be evaluated to a vector")
        if n is None:
            n = ln
        elif ln != n:
            raise EvalError(f"variable lengths differ (found for '{lab}': {ln} vs {n})")
        vals[lab] = val
    w = _as_vector(weights, data, "weights")
    off = _as_vector(offset, data, "offset")
    if n is None:
        n = len(w) if w is not None else (len(off) if off is not None else 0)
    for nm, arr in (("weights", w), ("offset", off)):
        if arr is not None and arr.shape[0] != n:
            raise EvalError(f"variable lengths differ (found for '({nm})')")
    ex = {}
    for nm, arr in (extras or {}).items():
        if arr is None:
            continue
        arr = get_column(data, arr) if isinstance(arr, str) else np.asarray(arr)
        if arr.shape[0] != n:
            raise EvalError(f"variable lengths differ (found for '{nm}')")
        ex[nm] = arr

    row_index = None
    if subset is not None:
        sub = np.asarray(subset)
        if sub.dtype == bool:
            idx = np.flatnonzero(sub)
        else:
            idx = sub.astype(np.int64)
        vals = {k: _take(v, idx) for k, v in vals.items()}
        if w is not None:
            w = w[idx]
        if off is not None:
            off = off[idx]
        ex = {k: v[idx] for k, v in ex.items()}
        row_index = idx
        n = idx.shape[0]

    na = np.zeros(n, dtype=bool)
    for v in vals.values():
        na |= is_na(v)
    if w is not None:
        na |= np.isnan(w)
    if off is not None:
        na |= np.isnan(off)
    na_obj = None
    if na.any():
        if na_action in ("fail",):
            raise EvalError("missing values in object")
        if na_action not in ("omit", "exclude", "pass"):
            raise ValueError(f"unknown na_action {na_action!r}")
        if na_action != "pass":
            keep = np.flatnonzero(~na)
            vals = {k: _take(v, keep) for k, v in vals.items()}
            if w is not None:
                w = w[keep]
            if off is not None:
                off = off[keep]
            ex = {k: v[keep] for k, v in ex.items()}
            na_obj = NAAction(na_action, np.flatnonzero(na), n)
            row_index = keep if row_index is None else row_index[keep]
            n = keep.shape[0]
    if drop_unused_levels:
        for k, v in vals.items():
            if isinstance(v, Factor):
                vals[k] = v.drop_unused_levels()
    return ModelFrame(vars=vals, nodes=nodes, n=n, weights=w, offset=off, na_action=na_obj,
                      state=state, row_index=row_index, extras=ex)
