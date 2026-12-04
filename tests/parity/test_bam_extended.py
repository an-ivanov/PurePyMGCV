"""Parity of bam() with extended families (bgam.fit / bgam.fitd with estimate.theta) with R
mgcv 1.9-5 (fixture: make_fixtures_bam_extended.R)."""

import warnings

import numpy as np
import pytest
from fixture_io import as_frame, load_fixture

import purepymgcv as mg

pytestmark = pytest.mark.parity

F = "y ~ s(x0) + s(x1) + s(x2) + s(x3)"
FX = "y ~ fac + te(x0, x1) + s(x2, by=fac, bs='cr') + s(x3)"
W = np.tile([1, 2, 0.5, 1], 100)
DISC = {"discrete": True}


@pytest.fixture(scope="module")
def fx():
    return load_fixture("bam_extended")


def rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.shape == b.shape
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


CASES = {  # formula, family, bam() arguments, data
    "nb_chunked": (F, lambda: mg.nb(), {}, "data_nb"),
    "nb_discrete": (F, lambda: mg.nb(), DISC, "data_nb"),
    "nb_reml": (F, lambda: mg.nb(), {"method": "REML"}, "data_nb"),
    "nb_gcv": (F, lambda: mg.nb(), {"method": "GCV.Cp"}, "data_nb"),
    "nb_fixed": (F, lambda: mg.nb(theta=3), {}, "data_nb"),
    "nb_fixed_discrete": (F, lambda: mg.nb(theta=3), DISC, "data_nb"),
    "nb_sqrt": (F, lambda: mg.nb(link="sqrt"), {}, "data_nb"),
    "nb_wt_off": ("y ~ s(x0) + s(x2) + offset(off)", lambda: mg.nb(), {"weights": W}, "data_nb"),
    "nb_wt_off_discrete": ("y ~ s(x0) + s(x2) + offset(off)", lambda: mg.nb(),
                           {"weights": W, **DISC}, "data_nb"),
    "nb_chunk100": (F, lambda: mg.nb(), {"chunk_size": 100}, "data_nb"),
    "nb_ar_discrete": (F, lambda: mg.nb(), {"rho": 0.3, **DISC}, "data_nb"),  # Fisher weights
    "tw_chunked": (F, lambda: mg.tw(), {}, "data_tw"),
    "tw_discrete": (F, lambda: mg.tw(), DISC, "data_tw"),
    "tw_ml": (F, lambda: mg.tw(), {"method": "ML"}, "data_tw"),
    # reference values from mgcv patched as described in test_bam_tw_fixed_p_scale
    "tw_fixed_chunked": (F, lambda: mg.tw(theta=1.3), {}, "data_tw"),
    "tw_fixed_discrete": (F, lambda: mg.tw(theta=1.3), DISC, "data_tw"),
    "betar_chunked": (F, lambda: mg.betar(link="logit"), {}, "data_betar"),
    "betar_discrete": (F, lambda: mg.betar(link="logit"), DISC, "data_betar"),
    "scat_chunked": (F, lambda: mg.scat(), {}, "data_scat"),
    "scat_discrete": (F, lambda: mg.scat(), DISC, "data_scat"),
    "zip_chunked": (F, lambda: mg.ziP(), {}, "data_zip"),
    "zip_discrete": (F, lambda: mg.ziP(), DISC, "data_zip"),
    "ocat_chunked": (F, lambda: mg.ocat(R=4), {}, "data_ocat"),
    "ocat_discrete": (F, lambda: mg.ocat(R=4), DISC, "data_ocat"),
    "nb_te_by_chunked": (FX, lambda: mg.nb(), {}, "data_x"),
    "nb_te_by_discrete": (FX, lambda: mg.nb(), DISC, "data_x"),
}
NEWDATA = {"data_x": "newdata_x"}
# Chunked fits halve a coefficient step when the penalized deviance rises, computing the
# penalty from fast REML's coefficients, which are in its stable reparameterization, but
# with the penalties of the initial one (mgcv's bgam.fit does so). The two agree for one
# penalty per block; for multi-penalty blocks (te) the check then depends on an eigenbasis
# of repeated eigenvalues, which differs from R's at rounding level, so the step decisions
# and hence the iterates differ: results agree to the convergence tolerance (~1e-6).
LOOSE = {"nb_te_by_chunked": 1000.0}


@pytest.mark.parametrize("name", list(CASES))
def test_extended_bam_matches_mgcv(fx, name):
    form, fam, kw, dname = CASES[name]
    d = as_frame(fx[dname])
    nd = as_frame(fx[NEWDATA.get(dname, "newdata")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = mg.bam(form, data=d, family=fam(), **kw)
    r = fx[name]
    t = LOOSE.get(name, 1.0)
    assert m.family.family == r["family"]
    assert m.iter == r["iter"]
    assert m.method == r["method"]
    assert m.scale_estimated == r["scale_estimated"]  # TRUE as in mgcv's bam(), even for nb
    assert rel(m.family.get_theta(trans=True), np.atleast_1d(r["theta"])) < 1e-8 * t
    assert rel(m.coefficients, r["coefficients"]) < 1e-7 * t
    assert rel(m.fitted_values, r["fitted"]) < 1e-8 * t
    assert rel(m.linear_predictors, r["linear_predictors"]) < 1e-8 * t
    rlsp = np.log(np.atleast_1d(r["sp"]))
    flat = rlsp > 10  # effectively infinite smoothing parameters: the criterion is flat
    assert np.all(np.abs(np.log(m.sp) - rlsp) < np.where(flat, 1e-4, 1e-6 * t))
    assert np.max(np.abs(m.edf - r["edf"])) < 1e-7 * t
    assert np.max(np.abs(m.edf1 - r["edf1"])) < 1e-7 * t
    if r.get("edf2") is None:  # GCV.Cp fits (magic)
        assert m.edf2 is None and m.Vc is None
    else:
        assert np.max(np.abs(m.edf2 - r["edf2"])) < 1e-6 * t
        assert rel(m.Vc, r["Vc"]) < 1e-6 * t
    assert abs(m.sig2 - r["sig2"]) <= 1e-8 * t * r["sig2"]
    assert abs(m.gcv_ubre - r["gcv_ubre"]) <= 1e-8 * t * abs(r["gcv_ubre"])
    assert abs(m.deviance - r["deviance"]) <= 1e-8 * t * abs(r["deviance"])
    assert abs(m.null_deviance - r["null_deviance"]) <= 1e-8 * t * abs(r["null_deviance"])
    assert abs(m.aic - r["aic"]) <= 1e-8 * t * abs(r["aic"])
    assert rel(m.Vp, r["Vp"]) < 1e-7 * t
    assert rel(m.Ve, r["Ve"]) < 1e-7 * t
    if r.get("hat") is None:  # discrete fits
        assert m.hat is None
    else:
        assert rel(m.hat, r["hat"]) < 1e-7 * t
    p = m.predict(nd, se_fit=True)
    assert rel(p["fit"], r["pred_link"]) < 1e-8 * t
    assert rel(p["se_fit"], r["pred_se"]) < 1e-7 * t
    pr = m.predict(nd, type="response", se_fit=True)
    assert rel(pr["fit"], r["pred_resp"]) < 1e-8 * t
    assert rel(pr["se_fit"], r["pred_resp_se"]) < 1e-7 * t
    pt = m.predict(nd, type="terms", se_fit=True)
    assert rel(pt["fit"], r["pred_terms"]) < 1e-7 * t
    assert rel(pt["se_fit"], r["pred_terms_se"]) < 1e-7 * t
    for rtype, key in (("deviance", "residuals_dev"), ("pearson", "residuals_pearson"),
                       ("working", "residuals_working"), ("response", "residuals_response")):
        if r[key] is None:  # not available for this family in mgcv either
            with pytest.raises(ValueError):
                m.residuals(rtype)
        else:
            assert rel(m.residuals(rtype), r[key]) < 1e-7 * t, rtype
    assert abs(m.logLik() - r["logLik"]) <= 1e-8 * t * abs(r["logLik"])
    assert abs(m.logLik_df - r["logLik_df"]) <= 1e-7 * t * abs(r["logLik_df"])
    assert abs(m.AIC() - r["AIC"]) <= 1e-8 * t * abs(r["AIC"])
    sm = m.summary()
    assert rel(sm.s_table.to_numpy(), r["s_table"]) < 1e-6 * t
    assert rel(sm.p_table.to_numpy(), np.atleast_2d(r["p_table"])) < 1e-7 * t
    if r.get("r_sq") is None:  # families without an r^2 (ziP, ocat)
        assert sm.r_sq is None
    else:
        assert abs(sm.r_sq - r["r_sq"]) < 1e-9 * t
    assert abs(sm.dev_expl - r["dev_expl"]) < 1e-9 * t
    assert abs(sm.dispersion - r["dispersion"]) <= 1e-8 * t * abs(r["dispersion"])
    assert abs(sm.residual_df - r["residual_df"]) <= 1e-7 * t * abs(r["residual_df"])
    assert f"Family: {r['family']}" in str(sm)


def test_bam_tw_fixed_p_scale(fx):
    """Deliberate deviation: mgcv 1.9-5's bam() takes the Tweedie scale from
    theta[n.theta+1] after estimate.theta, which with a fixed p (n.theta = 0) is p's own
    parameter, so phi = (p - a)/(b - p) whatever the data. We use the estimated log scale
    (the last element), as mgcv does when p is estimated; the parity cases tw_fixed_* use
    mgcv patched likewise."""
    assert fx["tw_fixed_mgcv_sig2"] == pytest.approx((1.3 - 1.01) / (1.99 - 1.3), rel=1e-12)
    d = as_frame(fx["data_tw"])
    m = mg.bam(F, data=d, family=mg.tw(theta=1.3))
    assert abs(m.sig2 - fx["tw_fixed_chunked"]["sig2"]) <= 1e-8 * m.sig2
    assert abs(m.sig2 - fx["tw_fixed_mgcv_sig2"]) > 0.01


@pytest.mark.parametrize("discrete", [False, True])
def test_bam_family_object_not_modified(fx, discrete):
    """bam() estimates theta on a copy: the family object passed in keeps its theta."""
    d = as_frame(fx["data_nb"])
    fam = mg.nb()
    m = mg.bam(F, data=d, family=fam, discrete=discrete)
    assert fam.get_theta()[0] == 0.0 and fam.family == "negative binomial"
    assert m.family.get_theta()[0] != 0.0 and m.family is not fam


@pytest.mark.parametrize("name", ["nb_chunked", "nb_discrete"])
def test_bam_extended_threads(fx, name):
    """nthreads > 1: chunked fits split the rows between threads and combine the QR
    factors (as mgcv with a cluster), discrete ones split the X'WX work; same results."""
    form, fam, kw, dname = CASES[name]
    d = as_frame(fx[dname])
    m = mg.bam(form, data=d, family=fam(), nthreads=2, **kw)
    r = fx[name]
    assert m.iter == r["iter"]
    assert rel(m.coefficients, r["coefficients"]) < 1e-7
    assert rel(m.family.get_theta(trans=True), np.atleast_1d(r["theta"])) < 1e-8


def test_bam_discrete_predict_dense(fx):
    """predict(discrete=False) on a discrete fit uses the full model matrix (mgcv
    predict.bam's discrete argument): ziP's response residuals use it, as in mgcv."""
    d = as_frame(fx["data_zip"])
    m = mg.bam(F, data=d, family=mg.ziP(), discrete=True)
    pd_ = m.predict(type="response")
    pf = m.predict(type="response", discrete=False)
    assert rel(pd_, pf) < 1e-10  # n = 400: covariates not rounded by the discretization
    assert rel(m.residuals("response"), d["y"].to_numpy() - pf) < 1e-12


def test_anova_bam_extended_matches_mgcv(fx):
    d = as_frame(fx["data_x"])
    b = mg.bam("y ~ fac + s(x0) + s(x1) + s(x2)", data=d, family=mg.nb())
    a = b.anova()
    r = fx["anova_single"]
    assert rel(a.pTerms_table.to_numpy(dtype=float), np.atleast_2d(r["pterms"])) < 1e-7
    assert rel(a.s_table.to_numpy(dtype=float), np.atleast_2d(r["s_table"])) < 1e-6
