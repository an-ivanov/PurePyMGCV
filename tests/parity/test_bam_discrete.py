"""Parity of bam(discrete=TRUE) with R mgcv 1.9-5
(fixture: scripts/r/make_fixtures_bam_discrete.R)."""

import warnings

import numpy as np
import pytest
from fixture_io import as_frame, load_fixture

from purepymgcv import bam
from purepymgcv.families.glm import binomial, poisson

pytestmark = pytest.mark.parity

# name: (formula, family, extra bam arguments)
CASES = {
    "te": ("y ~ te(x0, x1, k = c(8, 5)) + s(x2)", "gaussian", {}),
    "te_side": ("y ~ s(x0) + s(x1) + te(x0, x1)", "gaussian", {}),
    "ti": ("y ~ s(x0) + s(x1) + ti(x0, x1)", "gaussian", {}),
    "re": ("y ~ s(x0) + s(g, bs = 're')", "gaussian", {}),
    "by": ("y ~ fac + s(x1, by = fac) + s(x2)", "gaussian", {}),
    "para": ("yp ~ fac + x3 + x4 + s(x0) + s(x1) + offset(off)", poisson, {"weights": "wt"}),
    "offarg": ("y ~ s(x0) + s(x1)", "gaussian", {"offset": "off"}),
    "ar": ("yar ~ s(x0) + s(x1)", "gaussian", {"rho": 0.6, "AR_start": "start"}),
    "s2d": ("y ~ s(x0, x1) + s(x2)", "gaussian", {}),
    "numby": ("y ~ s(x0, by = x3) + s(x1)", "gaussian", {}),
    "binom": ("yb ~ s(x0) + s(x1) + fac", binomial, {}),
    "disc_m": ("y ~ s(x0) + s(x1) + s(x2)", "gaussian", {"discrete": 50}),
    "fs": ("y ~ s(x0, g, bs = 'fs', k = 5) + s(x1)", "gaussian", {}),
    "re2": ("y ~ s(x0) + s(g, fac, bs = 're')", "gaussian", {}),
    "threads": ("y ~ te(x0, x1) + s(x2) + s(g, bs = 're')", "gaussian", {"nthreads": 4}),
}


@pytest.fixture(scope="module")
def fx():
    return load_fixture("bam_discrete")


@pytest.fixture(scope="module")
def data(fx):
    d = as_frame(fx["data"])
    d["start"] = d["start"].astype(bool)
    return d, as_frame(fx["newdata"])


def rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


_FITS = {}


def fit(name, data, **over):
    key = (name, tuple(sorted(over.items())))
    if key not in _FITS:
        f, fam, extra = CASES[name]
        d, _ = data
        kw = dict(extra)
        kw.update(over)
        if "AR_start" in kw:
            kw["AR_start"] = d[kw["AR_start"]].to_numpy()
        kw.setdefault("discrete", True)
        family = fam() if callable(fam) else fam
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _FITS[key] = bam(f, data=d, family=family, **kw)
    return _FITS[key]


@pytest.mark.parametrize("name", list(CASES))
def test_bam_discrete_matches_mgcv(fx, data, name):
    m = fit(name, data)
    r = fx[name]
    _, nd = data
    assert list(m.coef_names) == list(r["coef_names"])
    assert [s.label for s in m.smooth] == list(np.atleast_1d(r["smooth_labels"]))
    assert m.method == r["method"]
    assert rel(m.coefficients, r["coefficients"]) < 1e-5
    assert np.max(np.abs(np.log(m.sp) - np.log(r["sp"]))) < 1e-5
    assert np.max(np.abs(m.edf - r["edf"])) < 1e-5
    assert abs(m.gcv_ubre - r["gcv_ubre"]) <= 1e-7 * abs(r["gcv_ubre"])
    assert abs(m.scale - r["scale"]) <= 1e-7 * abs(r["scale"])
    assert rel(m.Vp, r["Vp"]) < 1e-5
    assert rel(m.linear_predictors[::25], r["lp_sub"]) < 1e-7
    assert abs(m.deviance - r["deviance"]) <= 1e-8 * abs(r["deviance"])
    assert abs(m.aic - r["aic"]) <= 1e-8 * abs(r["aic"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = m.predict(nd, se_fit=True)
        sm = m.summary()
    assert rel(p["fit"], r["pred_link"]) < 1e-7
    assert rel(p["se_fit"], r["pred_se"]) < 1e-5
    assert rel(sm.s_table.to_numpy(), r["s_table"]) < 1e-4


@pytest.mark.parametrize("name", ["te", "re", "by", "para"])
def test_predict_terms(fx, data, name):
    m = fit(name, data)
    r = fx[name]
    _, nd = data
    p = m.predict(nd, type="terms", se_fit=True)
    assert list(p["names"]) == list(np.atleast_1d(r["terms_names"]))
    assert rel(p["fit"], r["terms_fit"]) < 1e-7
    assert rel(p["se_fit"], r["terms_se"]) < 1e-5


def test_predict_lpmatrix(fx, data):
    m = fit("para", data)
    _, nd = data
    X = m.predict(nd, type="lpmatrix")
    assert rel(X, fx["para"]["lpmatrix"]) < 1e-10
    # link prediction = lpmatrix %*% coef + formula offset
    p = m.predict(nd)
    assert rel(p, X @ m.coefficients + nd["off"].to_numpy()) < 1e-12


def test_predict_without_newdata_matches_fit(data):
    # same discretization as the fit; the only difference is construct-time vs
    # prediction-time evaluation of the tp basis (~1e-9, as in mgcv itself)
    m = fit("by", data)
    p = m.predict()
    assert rel(p, m.linear_predictors) < 1e-8
    pr = m.predict(type="response")
    assert rel(pr, m.fitted_values) < 1e-8


def test_threads_give_same_fit(data):
    m1 = fit("threads", data, nthreads=1)
    m4 = fit("threads", data)
    assert rel(m4.coefficients, m1.coefficients) < 1e-10
    assert abs(m4.gcv_ubre - m1.gcv_ubre) <= 1e-12 * abs(m1.gcv_ubre)
    assert rel(m4.Vp, m1.Vp) < 1e-10
    assert rel(m4.linear_predictors, m1.linear_predictors) < 1e-12


def test_newdata_na_rows_are_padded(data):
    m = fit("re", data)
    _, nd = data
    nd2 = nd.copy()
    nd2.loc[2, "x0"] = np.nan
    p = m.predict(nd2, se_fit=True)
    assert np.isnan(p["fit"][2]) and np.isnan(p["se_fit"][2])
    keep = [0, 1, 3, 4, 5]
    p0 = m.predict(nd.iloc[keep].reset_index(drop=True), se_fit=True)
    assert rel(p["fit"][keep], p0["fit"]) < 1e-12


def test_fs_fit_independent_of_caller_blas_threads(data):
    """bam() builds bases with one BLAS thread. An fs smooth's fitted model depends on BLAS
    rounding (in R its smoothing parameters differ between 1, 2 and 24 OpenBLAS threads), so
    the caller's BLAS thread count must not reach basis construction."""
    from threadpoolctl import threadpool_limits

    f, _, _ = CASES["fs"]
    d, _ = data
    fits = []
    for n in (2, None):  # None: the process default (one thread per core)
        with threadpool_limits(limits=n, user_api="blas"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits.append(bam(f, data=d, discrete=True))
    np.testing.assert_array_equal(fits[1].coefficients, fits[0].coefficients)
    np.testing.assert_array_equal(fits[1].sp, fits[0].sp)
