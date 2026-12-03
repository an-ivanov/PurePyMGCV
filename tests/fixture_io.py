"""Load parity fixtures written by scripts/r/fixture_utils.R."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def _decode(x):
    if isinstance(x, dict):
        if x.get("__matrix__"):
            dim = x["dim"]
            data = np.array([np.nan if v is None else v for v in x["data"]], dtype=float)
            return data.reshape(dim, order="F")
        if x.get("__factor__"):
            return pd.Categorical.from_codes(np.atleast_1d(x["codes"]), categories=x["levels"],
                                             ordered=bool(x["ordered"]))
        return {k: _decode(v) for k, v in x.items()}
    if isinstance(x, list):
        if all(isinstance(v, (int, float)) or v is None for v in x):
            return np.array([np.nan if v is None else v for v in x], dtype=float)
        return [_decode(v) for v in x]
    return x


def load_fixture(name: str):
    with open(FIXTURE_DIR / f"{name}.json") as f:
        return _decode(json.load(f))


def as_frame(d: dict) -> pd.DataFrame:
    cols = {}
    for k, v in d.items():
        cols[k] = v if isinstance(v, pd.Categorical) else np.atleast_1d(np.asarray(v, dtype=float))
    return pd.DataFrame(cols)
