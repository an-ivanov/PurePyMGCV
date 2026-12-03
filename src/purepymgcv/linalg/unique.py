"""Unique rows of a covariate matrix, a port of mgcv ``uniquecombs`` (``smooth.r``).

``uniquecombs(x)`` returns the unique rows of ``x`` and an index such that
``xu[index]`` reconstructs ``x``. As in mgcv:

* ``ordered=False``: unique rows in order of first appearance;
* ``ordered=True``: one column -> numeric sort; several columns -> rows sorted
  by the C-locale order of their text keys ``paste0(x1, "*", x2, ...)`` built
  with R's 15 significant digit ``as.character`` (this determines which rows
  ``sample()`` picks for thin plate knots, so it is reproduced exactly).

The first-appearance path is O(n) using a hash of the row bytes.
"""

from __future__ import annotations

import numpy as np

from ..formula.parser import format_r_number

__all__ = ["uniquecombs"]


def _first_appearance_unique(x: np.ndarray):
    n, d = x.shape
    if d == 1:
        u, idx, inv = np.unique(x[:, 0], return_index=True, return_inverse=True)
        order = np.argsort(idx, kind="stable")
        rank = np.empty_like(order)
        rank[order] = np.arange(order.shape[0])
        return x[np.sort(idx)], rank[inv.ravel()]
    xc = np.ascontiguousarray(x)
    # treat -0.0 as 0.0 so byte keys agree with numeric equality
    xc = xc + 0.0
    keys = xc.view(np.dtype((np.void, xc.dtype.itemsize * d))).ravel()
    u, idx, inv = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(idx, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.shape[0])
    return x[np.sort(idx)], rank[inv.ravel()]


def _text_keys(x: np.ndarray) -> np.ndarray:
    n, d = x.shape
    cols = []
    for j in range(d):
        col = x[:, j]
        uv, inv = np.unique(col, return_inverse=True)
        txt = np.array([format_r_number(float(v)) for v in uv], dtype=object)
        cols.append(txt[inv.ravel()])
    keys = cols[0].copy()
    for j in range(1, d):
        keys = keys + "*" + cols[j]
    return keys


def uniquecombs(x, ordered: bool = False):
    """Return ``(xu, index)`` with ``xu[index] == x`` (row-wise)."""
    x = np.asarray(x, dtype=np.float64)
    vec = x.ndim == 1
    if vec:
        x = x.reshape(-1, 1)
    n, d = x.shape
    if d == 1:
        if ordered:
            u, inv = np.unique(x[:, 0], return_inverse=True)
            xu = u.reshape(-1, 1)
            index = inv.ravel()
        else:
            xu, index = _first_appearance_unique(x)
    else:
        keys = _text_keys(x)
        uk, first, inv = np.unique(keys, return_index=True, return_inverse=True)
        inv = inv.ravel()
        if ordered:
            # np.unique sorts python strings by code point == C locale ordering
            xu = x[first]
            index = inv
        else:
            order = np.argsort(first, kind="stable")
            rank = np.empty_like(order)
            rank[order] = np.arange(order.shape[0])
            xu = x[np.sort(first)]
            index = rank[inv]
    xu = np.asfortranarray(xu)
    return (xu[:, 0] if vec else xu), index.astype(np.int64)
