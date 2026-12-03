"""Parity of smoothCon/PredictMat for tp, cr, cs, cc, ts and factor-by smooths
against R mgcv 1.9-5 (fixture: scripts/r fixture smoothcon_basic)."""

import numpy as np
import pytest
from fixture_io import as_frame, load_fixture

from purepymgcv.smooths.smoothcon import predict_mat, smooth_con
from purepymgcv.smooths.spec import SmoothSpec

pytestmark = pytest.mark.parity

RTOL = 1e-10

SPECS = {
    "tp": lambda: SmoothSpec.make("x", k=10),
    "tp2": lambda: SmoothSpec.make("x", "z", k=20),
    "cr": lambda: SmoothSpec.make("x", bs="cr", k=8),
    "cs": lambda: SmoothSpec.make("x", bs="cs"),
    "cc": lambda: SmoothSpec.make("x", bs="cc", k=7),
    "ts": lambda: SmoothSpec.make("x", bs="ts", k=6),
    "byfac": lambda: SmoothSpec.make("x", by="fac", bs="cr", k=6),
}


@pytest.fixture(scope="module")
def fx():
    return load_fixture("smoothcon_basic")


def _rel(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    assert a.shape == b.shape, (a.shape, b.shape)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def _as_list(v):
    return v if isinstance(v, list) else [v]


@pytest.mark.parametrize("name", list(SPECS))
def test_smoothcon_basic(fx, name):
    dat = as_frame(fx["data"])
    nd = as_frame(fx["newdata"])
    sml = smooth_con(SPECS[name](), dat, absorb_cons=True)
    refs = _as_list(fx[name])
    assert len(sml) == len(refs)
    for s, r in zip(sml, refs, strict=False):
        assert s.label == r["label"]
        assert _rel(s.X, r["X"]) < RTOL
        S_ref = _as_list(r["S"])
        assert len(s.S) == len(S_ref)
        for a, b in zip(s.S, S_ref, strict=False):
            assert _rel(a, b) < RTOL
        assert list(s.rank) == [int(v) for v in np.atleast_1d(r["rank"])]
        assert s.null_space_dim == int(np.atleast_1d(r["null_space_dim"])[0])
        assert s.df == int(np.atleast_1d(r["df"])[0])
        np.testing.assert_allclose(s.S_scale, np.atleast_1d(r["S_scale"]), rtol=1e-10)
        assert _rel(predict_mat(s, nd), r["P"]) < RTOL
