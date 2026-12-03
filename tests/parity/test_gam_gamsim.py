"""Parity of gam() with R mgcv 1.9-5 on gamSim(1) data (fixture: make_fixtures_gam.R)."""

import warnings

import numpy as np
import pytest
from fixture_io import as_frame, load_fixture

from purepymgcv.api import gam
from purepymgcv.families.glm import Gamma, binomial, poisson

pytestmark = pytest.mark.parity

F = "y ~ s(x0) + s(x1) + s(x2) + s(x3)"
FC = "y ~ s(x0, bs='cr') + s(x1, bs='cr') + s(x2, bs='cr') + s(x3, bs='cr')"


@pytest.fixture(scope="module")
def fx():
    return load_fixture("gam_gamsim1")


def _data(fx, which):
    d = as_frame(fx[which])
    return d


CASES = {
    "gauss_reml": (F, "data_gauss", "gaussian", "REML", None),
    "gauss_ml": (F, "data_gauss", "gaussian", "ML", None),
    "gauss_gcv": (F, "data_gauss", "gaussian", "GCV.Cp", None),
    "gauss_cr_reml": (FC, "data_gauss", "gaussian", "REML", None),
    "gauss_preml": (F, "data_gauss", "gaussian", "P-REML", None),
    "pois_reml": (F, "data_pois", poisson, "REML", None),
    "pois_ubre": (F, "data_pois", poisson, "GCV.Cp", None),
    "bin_reml": (F, "data_bin", binomial, "REML", None),
    "bin_ubre": (F, "data_bin", binomial, "GCV.Cp", None),
    "gamma_reml": (F, "data_gauss", lambda: Gamma(link="log"), "REML", "exp4"),
    "gamma_gcv": (F, "data_gauss", lambda: Gamma(link="log"), "GCV.Cp", "exp4"),
    "pois_gacv": (F, "data_pois", poisson, "GACV.Cp", None),
    "gauss_gacv": (F, "data_gauss", "gaussian", "GACV.Cp", None),
}


def rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


@pytest.mark.parametrize("name", list(CASES))
def test_gam_matches_mgcv(fx, name):
    form, dname, fam, method, tr = CASES[name]
    d = _data(fx, dname)
    if tr == "exp4":
        d = d.copy()
        d["y"] = np.exp(d["y"] / 4)
    if method == "GCV.Cp" and fam == "gaussian":
        pytest.importorskip("purepymgcv.fitting.magic")
    family = fam() if callable(fam) else fam
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = gam(form, data=d, family=family, method=method)
    r = fx[name]
    nd = as_frame(fx["newdata"])
    assert rel(m.fitted_values, r["fitted"]) < 1e-8
    assert rel(m.coefficients, r["coefficients"]) < 1e-7
    assert np.max(np.abs(np.log(m.sp) - np.log(r["sp"]))) < 1e-6
    assert np.max(np.abs(m.edf - r["edf"])) < 1e-7
    assert abs(m.gcv_ubre - r["gcv_ubre"]) <= 1e-8 * abs(r["gcv_ubre"])
    assert abs(m.sig2 - r["sig2"]) <= 1e-8 * abs(r["sig2"])
    if not isinstance(r["scale"], bool):  # R: b$scale partially matches scale.estimated on the magic path
        assert abs(m.scale - r["scale"]) <= 1e-8 * abs(r["scale"])
    assert rel(m.Vp, r["Vp"]) < 1e-7
    assert rel(m.Ve, r["Ve"]) < 1e-7
    assert abs(m.aic - r["aic"]) <= 1e-8 * abs(r["aic"])
    assert abs(m.deviance - r["deviance"]) <= 1e-8 * abs(r["deviance"])
    assert abs(m.null_deviance - r["null_deviance"]) <= 1e-8 * abs(r["null_deviance"])
    if r.get("Vc") is not None and m.Vc is not None:
        assert rel(m.Vc, r["Vc"]) < 1e-6
    if r.get("edf2") is not None and m.edf2 is not None:
        assert np.max(np.abs(m.edf2 - r["edf2"])) < 1e-6
    p = m.predict(nd, se_fit=True)
    assert rel(p["fit"], r["pred_link"]) < 1e-8
    assert rel(p["se_fit"], r["pred_se"]) < 1e-7
    assert rel(m.predict(nd, type="response"), r["pred_resp"]) < 1e-8
    pt = m.predict(nd, type="terms", se_fit=True)
    assert rel(pt["fit"], r["pred_terms"]) < 1e-7
    assert rel(pt["se_fit"], r["pred_terms_se"]) < 1e-7
    assert rel(m.hat, r["hat"]) < 1e-7
    assert rel(m.residuals("deviance"), r["residuals_dev"]) < 1e-7
    assert abs(m.logLik() - r["logLik"]) <= 1e-8 * abs(r["logLik"])
    assert abs(m.AIC() - r["AIC"]) <= 1e-8 * abs(r["AIC"])
    sm = m.summary()
    assert rel(sm.s_table.to_numpy(), r["s_table"]) < 1e-6
    assert rel(sm.p_table.to_numpy(), r["p_table"]) < 1e-7
    assert abs(sm.r_sq - r["r_sq"]) < 1e-9
    assert abs(sm.dev_expl - r["dev_expl"]) < 1e-9
    assert "Approximate significance of smooth terms" in str(sm)


def test_fit_independent_of_caller_blas_threads(fx):
    """gam() builds bases with one BLAS thread, so the caller's BLAS thread count cannot flip
    tp coefficient signs (it does in R: s(x1).3/.4 of this binomial model flip between 1 and
    24 OpenBLAS threads)."""
    from threadpoolctl import threadpool_limits

    d = _data(fx, "data_bin")
    fits = []
    for n in (1, 2, None):  # None: the process default (one thread per core)
        with threadpool_limits(limits=n, user_api="blas"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits.append(gam(F, data=d, family=binomial(), method="REML"))
    for m in fits[1:]:
        np.testing.assert_array_equal(m.coefficients, fits[0].coefficients)
