"""Parity of gam() options with R mgcv 1.9-5 (fixture: make_fixtures_gam.R, gam_options)."""

import warnings

import numpy as np
import pytest
from fixture_io import as_frame, load_fixture

from purepymgcv.api import gam

pytestmark = pytest.mark.parity


@pytest.fixture(scope="module")
def fx():
    return load_fixture("gam_options")


def rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


CASES = {
    "parapen": dict(formula="y ~ fac + s(x0) + s(x2)", method="REML", paraPen={"fac": [np.eye(3)]}),
    "select": dict(formula="y ~ s(x0) + s(x1) + s(x2) + s(x3)", method="REML", select=True),
    "fixsp": dict(formula="y ~ s(x0) + s(x2)", method="REML", sp=[0.5, -1]),
    "idlink": dict(formula="y ~ s(x0, id = 1) + s(x1, id = 1) + s(x2)", method="REML"),
    "facby": dict(formula="y ~ fac + s(x2, by = fac, bs = 'cr')", method="REML"),
    "weights": dict(formula="y ~ s(x0) + s(x2)", method="REML", weights=np.tile([1.0, 2.0, 0.5], 100)),
    "offset": dict(formula="y ~ s(x0) + s(x2) + offset(x3)", method="GCV.Cp"),
    "knots": dict(formula="y ~ s(x2, bs = 'cr', k = 6)", knots={"x2": [0, .1, .3, .5, .8, 1]}),
}


@pytest.mark.parametrize("name", list(CASES))
def test_option_matches_mgcv(fx, name):
    kw = dict(CASES[name])
    d = as_frame(fx["data_opts"])
    nd = as_frame(fx["newdata"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = gam(data=d, **kw)
    r = fx[name]
    assert rel(m.coefficients, r["coefficients"]) < 1e-6
    assert rel(m.fitted_values, r["fitted"]) < 1e-8
    assert np.max(np.abs(np.log(m.full_sp) - np.log(r["full_sp"]))) < 1e-5
    assert np.max(np.abs(m.edf - r["edf"])) < 1e-6
    assert abs(m.gcv_ubre - r["gcv_ubre"]) <= 1e-7 * abs(r["gcv_ubre"])
    assert rel(m.Vp, r["Vp"]) < 1e-6
    p = m.predict(nd, se_fit=True)
    assert rel(p["fit"], r["pred_link"]) < 1e-7
    assert rel(p["se_fit"], r["pred_se"]) < 1e-6
    sm = m.summary()
    assert rel(sm.s_table.to_numpy(), r["s_table"]) < 1e-5
