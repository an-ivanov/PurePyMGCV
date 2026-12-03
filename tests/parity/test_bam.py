"""Parity of bam() with R mgcv 1.9-5 (fixture: scripts/r/make_fixtures_bam.R)."""

import warnings

import numpy as np
import pytest
from fixture_io import as_frame, load_fixture

from purepymgcv import bam
from purepymgcv.families.glm import poisson

pytestmark = pytest.mark.parity

F = "y ~ s(x0) + s(x1) + s(x2, bs='cr') + s(x3)"

CASES = {
    "g_gcv": ("data_gauss", "gaussian", "GCV.Cp", 0.0, False),
    "g_reml": ("data_gauss", "gaussian", "REML", 0.0, False),
    "g_ml": ("data_gauss", "gaussian", "ML", 0.0, False),
    "p_ubre": ("data_pois", poisson, "GCV.Cp", 0.0, False),
    "p_reml": ("data_pois", poisson, "REML", 0.0, False),
    "g_freml": ("data_gauss", "gaussian", "fREML", 0.0, False),
    "g_freml_ar": ("data_gauss", "gaussian", "fREML", 0.6, False),
    "p_freml": ("data_pois", poisson, "fREML", 0.0, False),
    "g_freml_disc": ("data_gauss", "gaussian", "fREML", 0.0, True),
    "p_freml_disc": ("data_pois", poisson, "fREML", 0.0, True),
}


@pytest.fixture(scope="module")
def fx():
    return load_fixture("bam_gamsim1")


def rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


@pytest.mark.parametrize("name", list(CASES))
def test_bam_matches_mgcv(fx, name):
    dname, fam, method, rho, disc = CASES[name]
    if method == "fREML":
        pytest.importorskip("purepymgcv.fitting.fast_reml")
    if disc:
        pytest.importorskip("purepymgcv.bamfit.discrete_fit")
    d = as_frame(fx[dname])
    nd = as_frame(fx["newdata"])
    family = fam() if callable(fam) else fam
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = bam(F, data=d, family=family, method=method, rho=rho, discrete=disc,
                chunk_size=10000 if disc else 5000)
    r = fx[name]
    tol = 1e-6 if not disc else 1e-5
    assert rel(m.coefficients, r["coefficients"]) < tol
    assert np.max(np.abs(np.log(m.sp) - np.log(r["sp"]))) < 1e-5
    assert np.max(np.abs(m.edf - r["edf"])) < 1e-5
    assert abs(m.gcv_ubre - r["gcv_ubre"]) <= 1e-7 * abs(r["gcv_ubre"])
    assert abs(m.scale - r["scale"]) <= 1e-7 * abs(r["scale"])
    assert rel(m.Vp, r["Vp"]) < 1e-5
    assert rel(m.linear_predictors, r["linear_predictors"]) < 1e-7
    p = m.predict(nd, se_fit=True)
    assert rel(p["fit"], r["pred_link"]) < 1e-7
    assert rel(p["se_fit"], r["pred_se"]) < 1e-5
    assert abs(m.deviance - r["deviance"]) <= 1e-8 * abs(r["deviance"])
    assert abs(m.aic - r["aic"]) <= 1e-8 * abs(r["aic"])
    sm = m.summary()
    assert rel(sm.s_table.to_numpy(), r["s_table"]) < 1e-4
