"""Evaluation of R expressions (from formulae) against a data set.

Variables in a model formula may be expressions such as ``log(x)``,
``I(x^2)``, ``factor(g)`` or ``poly(x, 2)``. They are evaluated here with NumPy
following R semantics. Columns are taken from ``data`` (a pandas or polars
DataFrame, or a mapping of arrays) and missing names are looked up in ``env``
(a dict, typically the caller's namespace).

Values are numpy arrays (float64, bool or 2-D float matrices), :class:`Factor`
objects for categorical data, Python scalars, strings, or lists (for ``list()``).

Stateful transforms (``poly``, ``scale``) record their fitted state in a
``state`` dict keyed by the deparsed call so that prediction on new data
re-uses it (R's ``makepredictcall``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from .parser import (
    Arg,
    BinOp,
    Call,
    Const,
    Index,
    Name,
    Node,
    Num,
    Paren,
    Str,
    UnaryOp,
    call_args,
    deparse,
    format_r_number,
)

__all__ = ["Factor", "evaluate", "as_factor", "get_column", "is_na", "EvalError", "r_mean"]


class EvalError(ValueError):
    pass


# ----------------------------------------------------------------------- Factor


class Factor:
    """An R factor: int32 codes (-1 for NA) and a list of string levels."""

    __slots__ = ("codes", "levels", "ordered", "contrasts")

    def __init__(self, codes, levels, ordered: bool = False, contrasts=None):
        self.codes = np.asarray(codes, dtype=np.int32)
        self.levels = [str(lv) for lv in levels]
        self.ordered = bool(ordered)
        self.contrasts = contrasts

    def __len__(self):
        return self.codes.shape[0]

    @property
    def nlevels(self) -> int:
        return len(self.levels)

    def take(self, idx) -> Factor:
        return Factor(self.codes[idx], self.levels, self.ordered, self.contrasts)

    def isna(self) -> np.ndarray:
        return self.codes < 0

    def drop_unused_levels(self) -> Factor:
        used = np.zeros(len(self.levels), dtype=bool)
        c = self.codes[self.codes >= 0]
        used[np.unique(c)] = True
        if used.all():
            return self
        newcode = np.cumsum(used) - 1
        codes = np.where(self.codes >= 0, newcode[np.maximum(self.codes, 0)], -1)
        levels = [lv for lv, u in zip(self.levels, used, strict=True) if u]
        return Factor(codes.astype(np.int32), levels, self.ordered, self.contrasts)

    def as_strings(self) -> np.ndarray:
        lv = np.array(self.levels + [None], dtype=object)
        return lv[np.where(self.codes >= 0, self.codes, len(self.levels))]

    def recode(self, levels) -> Factor:
        """Re-express this factor in terms of another level set (unknown -> NA)."""
        levels = [str(x) for x in levels]
        if levels == self.levels:
            return self
        pos = {lv: i for i, lv in enumerate(levels)}
        mapping = np.array([pos.get(lv, -1) for lv in self.levels] + [-1], dtype=np.int32)
        codes = mapping[np.where(self.codes >= 0, self.codes, len(self.levels))]
        return Factor(codes, levels, self.ordered, self.contrasts)

    def __repr__(self):
        return f"Factor(n={len(self)}, levels={self.levels!r}, ordered={self.ordered})"


def _r_level_strings(vals: np.ndarray) -> list[str]:
    if vals.dtype.kind in "fc":
        return [format_r_number(float(v)) for v in vals]
    if vals.dtype.kind in "iu":
        return [str(int(v)) for v in vals]
    if vals.dtype.kind == "b":
        return ["TRUE" if v else "FALSE" for v in vals]
    return [str(v) for v in vals]


def as_factor(x, levels=None, ordered: bool = False) -> Factor:
    """R ``factor(x, levels)``: levels default to the sorted unique values."""
    if isinstance(x, Factor):
        if levels is None:
            return Factor(x.codes, x.levels, ordered or x.ordered, x.contrasts)
        return x.recode(levels)
    try:
        import pandas as pd

        if isinstance(x, (pd.Series, pd.Categorical)) and isinstance(
                getattr(x, "dtype", None), pd.CategoricalDtype):
            cat = pd.Categorical(x)
            f = Factor(cat.codes, [str(c) for c in cat.categories], bool(cat.ordered) or ordered)
            return f if levels is None else f.recode(levels)
    except ImportError:  # pragma: no cover
        pass
    arr = np.asarray(x)
    if arr.dtype.kind == "O" or arr.dtype.kind in "US":
        mask = np.array([v is None or (isinstance(v, float) and math.isnan(v)) for v in arr.ravel()],
                        dtype=bool) if arr.dtype.kind == "O" else np.zeros(arr.shape, dtype=bool)
        sval = np.array([str(v) for v in arr.ravel()], dtype=object)
        if levels is None:
            levels = sorted(set(sval[~mask].tolist()))
        pos = {str(lv): i for i, lv in enumerate(levels)}
        codes = np.array([-1 if m else pos.get(s, -1) for s, m in zip(sval, mask, strict=True)],
                         dtype=np.int32)
        return Factor(codes, levels, ordered)
    # numeric / logical
    if arr.dtype.kind == "f":
        mask = np.isnan(arr)
    else:
        mask = np.zeros(arr.shape, dtype=bool)
    if levels is None:
        uv = np.unique(arr[~mask])
        lev_str = _r_level_strings(uv)
        idx = np.searchsorted(uv, arr)
        idx = np.clip(idx, 0, max(len(uv) - 1, 0))
        codes = np.where(mask, -1, idx).astype(np.int32)
        return Factor(codes, lev_str, ordered)
    s = _r_level_strings(arr.ravel())
    pos = {str(lv): i for i, lv in enumerate(levels)}
    codes = np.array([-1 if m else pos.get(v, -1) for v, m in zip(s, mask.ravel(), strict=True)],
                     dtype=np.int32)
    return Factor(codes, levels, ordered)


# ------------------------------------------------------------------ data access


def _is_polars(data) -> bool:
    return type(data).__module__.startswith("polars")


def get_column(data, name: str):
    """Fetch a column from data as a numpy array / Factor, or raise KeyError."""
    if data is None:
        raise KeyError(name)
    try:
        import pandas as pd
    except ImportError:  # pragma: no cover
        pd = None
    if pd is not None and isinstance(data, pd.DataFrame):
        if name not in data.columns:
            raise KeyError(name)
        s = data[name]
        return _convert_pandas(s)
    if _is_polars(data):
        if name not in data.columns:
            raise KeyError(name)
        s = data.get_column(name)
        dt = str(s.dtype)
        if dt.startswith(("Categorical", "Enum")):
            cats = s.cat.get_categories().to_list()
            codes = s.to_physical().fill_null(-1).to_numpy().astype(np.int32)
            return Factor(codes, cats, False)
        if dt in ("String", "Utf8"):
            return as_factor(np.asarray(s.to_list(), dtype=object))
        if dt == "Boolean":
            if s.null_count():
                return as_factor(np.asarray(s.to_list(), dtype=object))
            return s.to_numpy()
        return _numeric(s.to_numpy())
    if isinstance(data, Mapping):
        if name not in data:
            raise KeyError(name)
        v = data[name]
        if pd is not None and isinstance(v, pd.Series):
            return _convert_pandas(v)
        if isinstance(v, Factor):
            return v
        if pd is not None and isinstance(v, pd.Categorical):
            return as_factor(v)
        arr = np.asarray(v)
        if arr.dtype.kind in "OUS":
            return as_factor(arr)
        if arr.dtype.kind == "b":
            return arr
        return _numeric(arr)
    raise TypeError(f"unsupported data type {type(data)!r}")


def _numeric(arr: np.ndarray):
    if arr.dtype == np.float64:
        return arr
    if arr.dtype.kind in "iuf":
        return arr.astype(np.float64)
    if arr.dtype.kind == "b":
        return arr
    if arr.dtype.kind == "M":
        raise EvalError("datetime columns must be converted to numbers before use in a model")
    return np.asarray(arr, dtype=np.float64)


def _convert_pandas(s):
    import pandas as pd

    dt = s.dtype
    if isinstance(dt, pd.CategoricalDtype):
        return as_factor(s)
    if dt is np.dtype(object) or pd.api.types.is_string_dtype(dt):
        return as_factor(s.to_numpy(dtype=object, na_value=None))
    if pd.api.types.is_bool_dtype(dt):
        if s.isna().any():
            return as_factor(s.to_numpy(dtype=object, na_value=None))
        return s.to_numpy(dtype=bool)
    if pd.api.types.is_numeric_dtype(dt):
        if isinstance(dt, pd.api.extensions.ExtensionDtype):
            return s.to_numpy(dtype=np.float64, na_value=np.nan)
        return _numeric(s.to_numpy())
    raise EvalError(f"unsupported column dtype {dt} for {s.name!r}")


# ------------------------------------------------------------------------- misc


def is_na(v) -> np.ndarray | bool:
    """Row-wise NA indicator for a variable."""
    if isinstance(v, Factor):
        return v.isna()
    if isinstance(v, np.ndarray):
        if v.dtype.kind == "f":
            return np.isnan(v) if v.ndim == 1 else np.isnan(v).any(axis=1)
        return np.zeros(v.shape[0], dtype=bool)
    return False


def r_mean(x) -> float:
    """R's ``mean()`` for a double vector: long double accumulation plus a
    correction pass, so results agree with R to the last bit in most cases."""
    x = np.asarray(x, dtype=np.float64)
    n = x.shape[0]
    if n == 0:
        return float("nan")
    s = np.sum(x, dtype=np.longdouble) / n
    if np.isfinite(s):
        t = np.sum(x.astype(np.longdouble) - s)
        s = s + t / n
    return float(s)


def r_colmeans(X) -> np.ndarray:
    """R ``colMeans`` (long double accumulation, single pass)."""
    X = np.asarray(X, dtype=np.float64)
    return (np.sum(X, axis=0, dtype=np.longdouble) / X.shape[0]).astype(np.float64)


def r_quantile7(x, probs) -> np.ndarray:
    """R ``quantile(x, probs, type = 7)`` (default)."""
    x = np.sort(np.asarray(x, dtype=np.float64))
    n = x.shape[0]
    probs = np.asarray(probs, dtype=np.float64)
    index = 1 + max(n - 1, 0) * probs
    lo = np.floor(index).astype(np.int64)
    hi = np.ceil(index).astype(np.int64)
    qs = x[lo - 1].copy()
    i = (index > lo) & (x[hi - 1] != qs)
    h = (index - lo)[i]
    qs[i] = (1 - h) * qs[i] + h * x[hi[i] - 1]
    return qs


def r_seq_len_out(frm: float, to: float, n: int) -> np.ndarray:
    """R ``seq(from, to, length.out = n)``."""
    if n == 1:
        return np.array([frm])
    if n == 2:
        return np.array([frm, to])
    if frm == to:
        return np.full(n, frm)
    n1 = n - 1
    by = (to - frm) / n1
    return np.concatenate([[frm], frm + np.arange(1, n1) * by, [to]])


# -------------------------------------------------------------------- evaluator

_CONSTS = {"TRUE": True, "FALSE": False, "NULL": None, "NA": np.nan, "Inf": np.inf,
           "NaN": np.nan, "MISSING": None}
_BASE_VARS = {"pi": math.pi, "T": True, "F": False, "LETTERS": [chr(65 + i) for i in range(26)],
              "letters": [chr(97 + i) for i in range(26)]}


def evaluate(node: Node, data=None, env=None, state=None, n: int | None = None):
    """Evaluate an R expression AST on ``data`` (with fallback to ``env``)."""
    ev = _Evaluator(data, env, state)
    return ev.eval(node)


class _Evaluator:
    def __init__(self, data, env, state):
        self.data = data
        self.env = env if env is not None else {}
        self.state = state if state is not None else {}

    def lookup(self, name: str):
        try:
            return get_column(self.data, name)
        except KeyError:
            pass
        if name in self.env:
            v = self.env[name]
            return v
        if name in _BASE_VARS:
            return _BASE_VARS[name]
        raise EvalError(f"object '{name}' not found")

    def eval(self, node: Node):
        if isinstance(node, Num):
            return int(node.value) if node.is_int else node.value
        if isinstance(node, Str):
            return node.value
        if isinstance(node, Const):
            return _CONSTS[node.kind]
        if isinstance(node, Name):
            return self.lookup(node.id)
        if isinstance(node, Paren):
            return self.eval(node.expr)
        if isinstance(node, UnaryOp):
            v = self.eval(node.operand)
            if node.op == "-":
                return -_num(v)
            if node.op == "+":
                return _num(v)
            if node.op == "!":
                return np.logical_not(_logical(v))
            raise EvalError(f"unsupported unary operator {node.op}")
        if isinstance(node, BinOp):
            return self.binop(node)
        if isinstance(node, Call):
            return self.call(node)
        if isinstance(node, Index):
            obj = self.eval(node.obj)
            if node.double or len(node.args) != 1:
                key = self.eval(node.args[0].value)
                return obj[key]
            key = self.eval(node.args[0].value)
            if isinstance(key, (int, float)) and not isinstance(key, bool):
                key = int(key) - 1
            elif isinstance(key, np.ndarray) and key.dtype.kind in "if":
                key = key.astype(np.int64) - 1
            return np.asarray(obj)[key]
        raise EvalError(f"cannot evaluate {deparse(node)}")

    def binop(self, node: BinOp):
        op = node.op
        if op == "$":
            obj = self.eval(node.left)
            key = node.right.id if isinstance(node.right, Name) else self.eval(node.right)
            return get_column(obj, key) if not isinstance(obj, dict) else obj[key]
        if op in ("::", ":::"):
            return self.eval(node.right)
        a = self.eval(node.left)
        b = self.eval(node.right)
        if op in ("&", "&&"):
            return np.logical_and(_logical(a), _logical(b))
        if op in ("|", "||"):
            return np.logical_or(_logical(a), _logical(b))
        if op in ("==", "!="):
            if isinstance(a, Factor) or isinstance(b, Factor):
                a = a.as_strings() if isinstance(a, Factor) else a
                b = b.as_strings() if isinstance(b, Factor) else b
                res = np.asarray(a == b if op == "==" else a != b, dtype=bool)
                return res
            a, b = _num(a), _num(b)
            return a == b if op == "==" else a != b
        a, b = _num(a), _num(b)
        if op == "+":
            return a + b
        if op == "-":
            return a - b
        if op == "*":
            return a * b
        if op == "/":
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.true_divide(a, b)
        if op == "^":
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                return np.power(np.asarray(a, dtype=float), b)
        if op == "<":
            return a < b
        if op == ">":
            return a > b
        if op == "<=":
            return a <= b
        if op == ">=":
            return a >= b
        if op == "%%":
            return np.mod(a, b)
        if op == "%/%":
            return np.floor_divide(a, b)
        if op == ":":
            a0, b0 = float(np.asarray(a).ravel()[0]), float(np.asarray(b).ravel()[0])
            step = 1.0 if b0 >= a0 else -1.0
            return np.arange(a0, b0 + step * 0.5, step)
        raise EvalError(f"unsupported operator {op} in {deparse(node)}")

    def call(self, node: Call):
        fname = node.fname
        if fname is None:
            fn = self.eval(node.fn)
            pos, named = call_args(node)
            return fn(*[self.eval(a) for a in pos], **{k: self.eval(v) for k, v in named.items()})
        # user supplied callables take precedence over built ins (as R lexical scoping)
        if fname in self.env and callable(self.env[fname]):
            pos, named = call_args(node)
            return self.env[fname](*[self.eval(a) for a in pos],
                                   **{k: self.eval(v) for k, v in named.items()})
        impl = _FUNCS.get(fname)
        if impl is None:
            raise EvalError(f"could not find function \"{fname}\"")
        return impl(self, node)


def _num(v):
    if isinstance(v, Factor):
        raise EvalError("arithmetic on a factor is not meaningful")
    if isinstance(v, (list, tuple)):
        return np.asarray(v, dtype=float)
    if isinstance(v, np.ndarray) and v.dtype.kind == "b":
        return v.astype(np.float64)
    if isinstance(v, bool):
        return float(v)
    return v


def _logical(v):
    if isinstance(v, np.ndarray):
        return v.astype(bool)
    return bool(v)


# -------------------------------------------------------------- function table


def _args(ev: _Evaluator, node: Call, names=()):
    """Match R-style arguments to ``names`` (positional then by name)."""
    pos, named = call_args(node)
    out = {}
    pi = 0
    for nm in names:
        if nm in named:
            out[nm] = ev.eval(named.pop(nm))
        elif pi < len(pos):
            out[nm] = ev.eval(pos[pi])
            pi += 1
    for k, v in named.items():  # partial matching of remaining names
        cand = [nm for nm in names if nm.startswith(k) and nm not in out]
        if len(cand) == 1:
            out[cand[0]] = ev.eval(v)
        else:
            out[k] = ev.eval(v)
    extra = [ev.eval(p) for p in pos[pi:]]
    return out, extra


def _unary_math(f):
    def impl(ev, node):
        a, _ = _args(ev, node, ("x",))
        with np.errstate(divide="ignore", invalid="ignore"):
            return f(_num(a["x"]))
    return impl


def _f_log(ev, node):
    a, _ = _args(ev, node, ("x", "base"))
    x = _num(a["x"])
    with np.errstate(divide="ignore", invalid="ignore"):
        if "base" in a and a["base"] is not None:
            return np.log(x) / np.log(a["base"])
        return np.log(x)


def _f_identity(ev, node):
    pos, named = call_args(node)
    return ev.eval(pos[0] if pos else next(iter(named.values())))


def _f_c(ev, node):
    pos, named = call_args(node)
    vals = [ev.eval(p) for p in pos] + [ev.eval(v) for v in named.values()]
    if not vals:
        return None
    if all(isinstance(v, str) for v in vals):
        return list(vals)
    if any(isinstance(v, (list, dict)) for v in vals):
        out = []
        for v in vals:
            out.extend(v if isinstance(v, list) else [v])
        return out
    if all(v is None or isinstance(v, (bool, np.bool_)) for v in vals):
        return np.array([bool(v) for v in vals])
    parts = []
    for v in vals:
        if v is None:
            continue
        parts.append(np.atleast_1d(np.asarray(_num(v), dtype=float)).ravel())
    return np.concatenate(parts) if parts else np.zeros(0)


def _f_list(ev, node):
    pos, named = call_args(node)
    if named and not pos:
        return {k: ev.eval(v) for k, v in named.items()}
    if not named:
        return [ev.eval(p) for p in pos]
    out = {}
    i = 0
    for a in node.args:
        if a.name is None:
            out[i] = ev.eval(a.value)
            i += 1
        else:
            out[a.name] = ev.eval(a.value)
    return out


def _f_factor(ev, node):
    a, _ = _args(ev, node, ("x", "levels", "labels", "exclude", "ordered"))
    levels = a.get("levels")
    if levels is not None:
        levels = [str(v) if not isinstance(v, float) else format_r_number(v)
                  for v in np.atleast_1d(levels).tolist()]
    f = as_factor(a["x"], levels=levels, ordered=bool(a.get("ordered", False)))
    labels = a.get("labels")
    if labels is not None:
        labels = [str(v) for v in np.atleast_1d(labels).tolist()]
        f = Factor(f.codes, labels, f.ordered)
    return f


def _f_ordered(ev, node):
    a, _ = _args(ev, node, ("x", "levels"))
    levels = a.get("levels")
    if levels is not None:
        levels = [str(v) for v in np.atleast_1d(levels).tolist()]
    return as_factor(a["x"], levels=levels, ordered=True)


def _f_as_numeric(ev, node):
    a, _ = _args(ev, node, ("x",))
    x = a["x"]
    if isinstance(x, Factor):
        out = x.codes.astype(np.float64) + 1.0
        out[x.codes < 0] = np.nan
        return out
    return np.asarray(_num(x), dtype=np.float64)


def _f_as_logical(ev, node):
    a, _ = _args(ev, node, ("x",))
    return np.asarray(a["x"], dtype=bool)


def _f_pminmax(f):
    def impl(ev, node):
        pos, named = call_args(node)
        vals = [_num(ev.eval(p)) for p in pos]
        out = vals[0]
        for v in vals[1:]:
            out = f(out, v)
        return out
    return impl


def _f_ifelse(ev, node):
    a, _ = _args(ev, node, ("test", "yes", "no"))
    return np.where(_logical(a["test"]), _num(a["yes"]), _num(a["no"]))


def _f_is_na(ev, node):
    a, _ = _args(ev, node, ("x",))
    return is_na(a["x"])


def _f_round(ev, node):
    a, _ = _args(ev, node, ("x", "digits"))
    return np.round(_num(a["x"]), int(a.get("digits", 0)))


def _f_rep(ev, node):
    a, _ = _args(ev, node, ("x", "times", "each", "length.out"))
    x = a["x"]
    if isinstance(x, list):
        x = np.asarray(x, dtype=object)
    x = np.atleast_1d(np.asarray(x))
    if "each" in a:
        x = np.repeat(x, int(a["each"]))
    if "times" in a:
        t = np.atleast_1d(a["times"])
        x = np.tile(x, int(t[0])) if t.size == 1 else np.repeat(x, t.astype(int))
    if "length.out" in a:
        lo = int(a["length.out"])
        x = np.resize(x, lo)
    return x


def _f_seq(ev, node):
    a, _ = _args(ev, node, ("from", "to", "by", "length.out"))
    frm = float(a.get("from", 1.0))
    if "length.out" in a and "to" in a:
        return r_seq_len_out(frm, float(a["to"]), int(a["length.out"]))
    to = float(a.get("to", 1.0))
    by = float(a.get("by", 1.0 if to >= frm else -1.0))
    n = int(math.floor((to - frm) / by + 1e-10)) + 1
    return frm + np.arange(n) * by


def _f_cbind(ev, node):
    pos, named = call_args(node)
    cols = []
    for p in list(pos) + list(named.values()):
        v = np.asarray(_num(ev.eval(p)), dtype=np.float64)
        cols.append(v.reshape(v.shape[0], -1))
    return np.column_stack(cols)


def _f_scalar(f):
    def impl(ev, node):
        a, extra = _args(ev, node, ("x",))
        vals = [np.asarray(_num(a["x"]), dtype=float).ravel()] + \
               [np.asarray(_num(e), dtype=float).ravel() for e in extra]
        return float(f(np.concatenate(vals)))
    return impl


def _f_poly(ev, node):
    """stats::poly (orthogonal by default); stateful for prediction."""
    a, extra = _args(ev, node, ("x", "degree", "coefs", "raw", "simple"))
    if extra:
        raise EvalError("poly() with several variables is not supported")
    x = np.asarray(_num(a["x"]), dtype=np.float64)
    degree = int(a.get("degree", 1))
    raw = bool(a.get("raw", False))
    key = deparse(node)
    if raw:
        Z = np.column_stack([x ** d for d in range(1, degree + 1)])
        return _named_matrix(Z, [str(d) for d in range(1, degree + 1)])
    coefs = ev.state.get(("poly", key))
    if coefs is None:
        from ..linalg.linpack import LinpackQR

        if degree >= len(np.unique(x[~np.isnan(x)])):
            raise EvalError("'degree' must be less than number of unique points")
        xbar = r_mean(x)
        xc = x - xbar
        X = np.column_stack([xc ** d for d in range(degree + 1)])
        qr = LinpackQR(X)
        if qr.rank < degree:
            raise EvalError("'degree' must be less than number of unique points")
        z = np.zeros_like(qr.qr)
        d = np.arange(min(z.shape))
        z[d, d] = qr.qr[d, d]
        Z = qr.qy(z)
        norm2 = np.sum(Z * Z, axis=0)
        alpha = (np.sum(xc[:, None] * Z * Z, axis=0) / norm2 + xbar)[:degree]
        norm2 = np.concatenate([[1.0], norm2])
        Z = Z / np.sqrt(norm2[1:])
        ev.state[("poly", key)] = (alpha, norm2)
        return _named_matrix(Z[:, 1:], [str(d) for d in range(1, degree + 1)])
    alpha, norm2 = coefs
    n = x.shape[0]
    Z = np.ones((n, degree + 1))
    Z[:, 1] = x - alpha[0]
    for i in range(1, degree):
        Z[:, i + 1] = (x - alpha[i]) * Z[:, i] - (norm2[i + 1] / norm2[i]) * Z[:, i - 1]
    Z = Z / np.sqrt(norm2[1:])
    return _named_matrix(Z[:, 1:], [str(d) for d in range(1, degree + 1)])


def _f_scale(ev, node):
    a, _ = _args(ev, node, ("x", "center", "scale"))
    x = np.asarray(_num(a["x"]), dtype=np.float64)
    key = ("scale", deparse(node))
    st = ev.state.get(key)
    if st is None:
        center = a.get("center", True)
        scale = a.get("scale", True)
        c = r_mean(x) if center is True else (0.0 if center is False else float(center))
        xc = x - c
        if scale is True:
            s = math.sqrt(np.sum(xc * xc) / max(len(xc) - 1, 1))
        elif scale is False:
            s = 1.0
        else:
            s = float(scale)
        st = (c, s)
        ev.state[key] = st
    c, s = st
    return (x - c) / s


class _NamedMatrix(np.ndarray):
    """ndarray carrying R-style column names (used for model matrix naming)."""

    colnames: list[str]

    def __array_finalize__(self, obj):
        self.colnames = getattr(obj, "colnames", None)


def _named_matrix(Z: np.ndarray, colnames) -> np.ndarray:
    out = np.asarray(Z, dtype=np.float64).view(_NamedMatrix)
    out.colnames = list(colnames)
    return out


def _f_interaction(ev, node):
    pos, _ = call_args(node)
    fs = [as_factor(ev.eval(p)) for p in pos]
    n = len(fs[0])
    codes = np.zeros(n, dtype=np.int64)
    levels = [""]
    mult = 1
    na = np.zeros(n, dtype=bool)
    lev_lists = [f.levels for f in fs]
    for f in fs:
        na |= f.codes < 0
    # R: levels vary fastest in the first factor
    for f in reversed(fs):
        codes = codes * f.nlevels + np.maximum(f.codes, 0)
        mult *= f.nlevels
    import itertools

    combos = list(itertools.product(*[range(len(lv)) for lv in reversed(lev_lists)]))
    levels = [".".join(lev_lists[k][c[len(fs) - 1 - k]] for k in range(len(fs))) for c in combos]
    codes = np.where(na, -1, codes).astype(np.int32)
    return Factor(codes, levels, False).drop_unused_levels()


_FUNCS = {
    "I": _f_identity, "offset": _f_identity, "(": _f_identity, "identity": _f_identity,
    "log": _f_log, "log10": _unary_math(np.log10), "log2": _unary_math(np.log2),
    "log1p": _unary_math(np.log1p), "exp": _unary_math(np.exp), "expm1": _unary_math(np.expm1),
    "sqrt": _unary_math(np.sqrt), "abs": _unary_math(np.abs), "sin": _unary_math(np.sin),
    "cos": _unary_math(np.cos), "tan": _unary_math(np.tan), "asin": _unary_math(np.arcsin),
    "acos": _unary_math(np.arccos), "atan": _unary_math(np.arctan), "sinh": _unary_math(np.sinh),
    "cosh": _unary_math(np.cosh), "tanh": _unary_math(np.tanh), "floor": _unary_math(np.floor),
    "ceiling": _unary_math(np.ceil), "trunc": _unary_math(np.trunc), "sign": _unary_math(np.sign),
    "round": _f_round, "pmin": _f_pminmax(np.minimum), "pmax": _f_pminmax(np.maximum),
    "c": _f_c, "list": _f_list, "factor": _f_factor, "as.factor": _f_factor,
    "ordered": _f_ordered, "as.ordered": _f_ordered, "as.numeric": _f_as_numeric,
    "as.double": _f_as_numeric, "as.integer": _f_as_numeric, "as.logical": _f_as_logical,
    "ifelse": _f_ifelse, "is.na": _f_is_na, "rep": _f_rep, "seq": _f_seq, "cbind": _f_cbind,
    "poly": _f_poly, "scale": _f_scale, "interaction": _f_interaction,
    "mean": _f_scalar(np.mean), "sum": _f_scalar(np.sum), "min": _f_scalar(np.min),
    "max": _f_scalar(np.max), "length": _f_scalar(len), "sd": _f_scalar(lambda v: np.std(v, ddof=1)),
}


def register_function(name: str, impl) -> None:
    """Make an extra function available inside formulae.

    ``impl(*args, **kwargs)`` receives evaluated arguments.
    """

    def wrapper(ev, node):
        pos, named = call_args(node)
        return impl(*[ev.eval(p) for p in pos], **{k: ev.eval(v) for k, v in named.items()})

    _FUNCS[name] = wrapper


# re-export for typing convenience
_ = Arg
