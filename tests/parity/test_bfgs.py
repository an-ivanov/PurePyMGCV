"""Parity of the bfgs outer optimizer with R mgcv 1.9-5
(fixture: scripts/r/make_fixtures_bfgs.R)."""

import warnings

import numpy as np
import pytest
from fixture_io import as_frame, load_fixture

from purepymgcv.api import gam
from purepymgcv.families.glm import Gamma, binomial, poisson

pytestmark = pytest.mark.parity

F = "y ~ s(x0) + s(x1) + s(x2) + s(x3)"
FID = "y ~ s(x0, id = 1) + s(x1, id = 1) + s(x2)"

CASES = {
    "gauss_reml": (F, "data_gauss", "gaussian", "REML", None),
    "gauss_ml": (F, "data_gauss", "gaussian", "ML", None),
    "pois_reml": (F, "data_pois", poisson, "REML", None),
    "bin_ubre": (F, "data_bin", binomial, "GCV.Cp", None),
    "gamma_gcv": (F, "data_gauss", lambda: Gamma(link="log"), "GCV.Cp", "exp4"),
    "gauss_idlink": (FID, "data_gauss", "gaussian", "REML", None),
}


@pytest.fixture(scope="module")
def fx():
    return load_fixture("bfgs")


def rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


@pytest.mark.parametrize("name", list(CASES))
def test_bfgs_matches_mgcv(fx, name):
    form, dname, fam, method, tr = CASES[name]
    d = as_frame(fx[dname])
    if tr == "exp4":
        d = d.copy()
        d["y"] = np.exp(d["y"] / 4)
    family = fam() if callable(fam) else fam
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = gam(form, data=d, family=family, method=method, optimizer=("outer", "bfgs"))
    r = fx[name]
    oi = m.outer_info
    assert oi["iter"] == int(r["iter"])
    assert oi["conv"] == r["conv"]
    np.testing.assert_allclose(oi["score_hist"], np.atleast_1d(r["score_hist"]), rtol=1e-8)
    assert rel(m.coefficients, r["coefficients"]) < 1e-6
    assert rel(m.fitted_values, r["fitted"]) < 1e-6
    np.testing.assert_allclose(np.log(m.sp), np.log(np.atleast_1d(r["sp"])), atol=1e-4, rtol=0)
    assert abs(m.gcv_ubre - r["gcv_ubre"]) <= 1e-8 * abs(r["gcv_ubre"])
    np.testing.assert_allclose(m.edf, r["edf"], atol=1e-6, rtol=0)
    assert abs(m.scale - r["scale"]) <= 1e-6 * abs(r["scale"])
    assert rel(m.Vp, r["Vp"]) < 1e-6
    assert rel(oi["hess"], r["hess"]) < 1e-5
    if r.get("Vc") is not None:
        assert m.Vc is not None
        assert rel(m.Vc, r["Vc"]) < 1e-5
    if r.get("edf2") is not None:
        np.testing.assert_allclose(m.edf2, r["edf2"], atol=1e-5, rtol=0)
