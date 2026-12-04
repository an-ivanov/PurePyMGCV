"""Parity of gam() with extended families (gam.fit4) with R mgcv 1.9-5
(fixture: make_fixtures_extended.R)."""

import warnings

import numpy as np
import pytest
from fixture_io import as_frame, load_fixture

import purepymgcv as mg

pytestmark = pytest.mark.parity

F = "y ~ s(x0) + s(x1) + s(x2) + s(x3)"


@pytest.fixture(scope="module")
def fx():
    return load_fixture("gam_extended")


def rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


NB_WEIGHTS = np.tile([1, 2, 0.5, 1], 100)

CASES = {  # formula, family, method, gam() arguments, data
    "nb_reml": (F, lambda: mg.nb(), "REML", {}, "data_nb"),
    "nb_ml": (F, lambda: mg.nb(), "ML", {}, "data_nb"),
    "nb_default": (F, lambda: mg.nb(), "GCV.Cp", {}, "data_nb"),
    "nb_fixed": (F, lambda: mg.nb(theta=3), "REML", {}, "data_nb"),
    "nb_start": (F, lambda: mg.nb(theta=-10), "REML", {}, "data_nb"),
    "nb_sqrt": (F, lambda: mg.nb(link="sqrt"), "REML", {}, "data_nb"),
    "nb_wt_off": ("y ~ s(x0) + s(x2) + offset(off)", lambda: mg.nb(), "REML",
                  {"weights": NB_WEIGHTS}, "data_nb"),
    "tw_reml": (F, lambda: mg.tw(), "REML", {}, "data_tw"),
    "tw_ml": (F, lambda: mg.tw(), "ML", {}, "data_tw"),
    "tw_fixed": (F, lambda: mg.tw(theta=1.5), "REML", {}, "data_tw"),
    "tw_sqrt": (F, lambda: mg.tw(link="sqrt"), "REML", {}, "data_tw"),
    "betar_reml": (F, lambda: mg.betar(link="logit"), "REML", {}, "data_betar"),
    "betar_ml": (F, lambda: mg.betar(link="probit"), "ML", {}, "data_betar"),
    "betar_fixed": (F, lambda: mg.betar(theta=2), "REML", {}, "data_betar"),
    "scat_reml": (F, lambda: mg.scat(), "REML", {}, "data_scat"),
    "scat_ml": (F, lambda: mg.scat(), "ML", {}, "data_scat"),
    "scat_fixed": (F, lambda: mg.scat(theta=[5, 1.4]), "REML", {}, "data_scat"),
    "zip_reml": (F, lambda: mg.ziP(), "REML", {}, "data_zip"),
    "zip_ml": (F, lambda: mg.ziP(), "ML", {}, "data_zip"),
    "zip_fixed": (F, lambda: mg.ziP(theta=[-1.8, 0.2]), "REML", {}, "data_zip"),
    "ocat_reml": (F, lambda: mg.ocat(R=4), "REML", {}, "data_ocat"),
    "ocat_ml": (F, lambda: mg.ocat(R=4), "ML", {}, "data_ocat"),
    "ocat_fixed": (F, lambda: mg.ocat(theta=[1, 4.5]), "REML", {}, "data_ocat"),
    "nb_te_by": ("y ~ fac + te(x0, x1) + s(x2, by=fac, bs='cr') + s(x3)", lambda: mg.nb(), "REML",
                 {}, "data_x"),
    "tw_ti": ("y ~ s(x0, bs='cr') + ti(x1) + ti(x2) + ti(x1, x2)", lambda: mg.tw(), "REML", {},
              "data_tw"),
}
NEWDATA = {"data_x": "newdata_x"}


@pytest.mark.parametrize("name", list(CASES))
def test_extended_gam_matches_mgcv(fx, name):
    form, fam, method, kw, dname = CASES[name]
    d = as_frame(fx[dname])
    nd = as_frame(fx[NEWDATA.get(dname, "newdata")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = mg.gam(form, data=d, family=fam(), method=method, **kw)
    r = fx[name]
    assert m.family.family == r["family"]
    assert rel(m.family.get_theta(trans=True), r["theta"]) < 1e-7
    assert rel(m.fitted_values, r["fitted"]) < 1e-8
    assert rel(m.coefficients, r["coefficients"]) < 1e-7
    assert np.max(np.abs(np.log(m.sp) - np.log(r["sp"]))) < 1e-6
    assert np.max(np.abs(m.edf - r["edf"])) < 1e-7
    assert np.max(np.abs(m.edf1 - r["edf1"])) < 1e-7
    assert m.method == r["method"]
    assert abs(m.gcv_ubre - r["gcv_ubre"]) <= 1e-8 * abs(r["gcv_ubre"])
    assert abs(m.scale - r["scale"]) <= 1e-8 * abs(r["scale"])
    assert abs(m.sig2 - r["sig2"]) <= 1e-8 * abs(r["sig2"])
    assert m.outer_info["iter"] == r["iter"]
    assert rel(m.Vp, r["Vp"]) < 1e-7
    assert rel(m.Ve, r["Ve"]) < 1e-7
    if r.get("Vc") is not None:
        assert rel(m.Vc, r["Vc"]) < 1e-6
        assert np.max(np.abs(m.edf2 - r["edf2"])) < 1e-6
    assert abs(m.aic - r["aic"]) <= 1e-8 * abs(r["aic"])
    assert abs(m.deviance - r["deviance"]) <= 1e-8 * abs(r["deviance"])
    assert abs(m.null_deviance - r["null_deviance"]) <= 1e-8 * abs(r["null_deviance"])
    p = m.predict(nd, se_fit=True)
    assert rel(p["fit"], r["pred_link"]) < 1e-8
    assert rel(p["se_fit"], r["pred_se"]) < 1e-7
    pr = m.predict(nd, type="response", se_fit=True)
    assert rel(pr["fit"], r["pred_resp"]) < 1e-8
    assert rel(pr["se_fit"], r["pred_resp_se"]) < 1e-7
    pt = m.predict(nd, type="terms", se_fit=True)
    assert rel(pt["fit"], r["pred_terms"]) < 1e-7
    assert rel(pt["se_fit"], r["pred_terms_se"]) < 1e-7
    assert rel(m.hat, r["hat"]) < 1e-7
    for rtype, key in (("deviance", "residuals_dev"), ("pearson", "residuals_pearson"),
                       ("working", "residuals_working"), ("response", "residuals_response")):
        if r[key] is None:  # not available for this family in mgcv either
            with pytest.raises(ValueError):
                m.residuals(rtype)
        else:
            assert rel(m.residuals(rtype), r[key]) < 1e-7, rtype
    assert abs(m.logLik() - r["logLik"]) <= 1e-8 * abs(r["logLik"])
    assert abs(m.logLik_df - r["logLik_df"]) <= 1e-8 * abs(r["logLik_df"])
    assert abs(m.AIC() - r["AIC"]) <= 1e-8 * abs(r["AIC"])
    sm = m.summary()
    assert rel(sm.s_table.to_numpy(), r["s_table"]) < 1e-6
    assert rel(sm.p_table.to_numpy(), r["p_table"]) < 1e-7
    if r.get("r_sq") is None:  # families without an r^2 (ziP, ocat)
        assert sm.r_sq is None
    else:
        assert abs(sm.r_sq - r["r_sq"]) < 1e-9
    assert abs(sm.dev_expl - r["dev_expl"]) < 1e-9
    assert abs(sm.dispersion - r["dispersion"]) <= 1e-8 * abs(r["dispersion"])
    assert abs(sm.residual_df - r["residual_df"]) <= 1e-8 * abs(r["residual_df"])
    assert f"Family: {r['family']}" in str(sm)


def test_family_object_not_modified(fx):
    """gam() estimates theta on a copy: the family object passed in keeps its theta."""
    d = as_frame(fx["data_nb"])
    fam = mg.nb()
    m = mg.gam(F, data=d, family=fam, method="REML")
    assert fam.get_theta()[0] == 0.0 and fam.family == "negative binomial"
    assert m.family.get_theta()[0] != 0.0


def test_anova_extended_matches_mgcv(fx):
    """anova.gam with an extended family: Wald tests for one model, and a likelihood ratio
    (Chisq) test between nested models based on -2 logLik."""
    d = as_frame(fx["data_x"])
    b1 = mg.gam("y ~ fac + s(x0) + s(x2)", data=d, family=mg.nb(), method="REML")
    b2 = mg.gam("y ~ fac + s(x0) + s(x1) + s(x2)", data=d, family=mg.nb(), method="REML")
    a = b2.anova()
    r = fx["anova_single"]
    assert rel(a.pTerms_table.to_numpy(dtype=float), np.atleast_2d(r["pterms"])) < 1e-7
    assert rel(a.s_table.to_numpy(dtype=float), np.atleast_2d(r["s_table"])) < 1e-6
    c = b1.anova(b2, test="Chisq")
    rc = fx["anova_cmp"]
    assert list(c.table.columns) == list(rc["cols"])
    got = c.table.to_numpy(dtype=float)
    exp = np.atleast_2d(rc["table"])
    assert np.array_equal(np.isnan(got), np.isnan(exp))
    assert rel(got[~np.isnan(got)], exp[~np.isnan(exp)]) < 1e-7


@pytest.mark.parametrize("family", ["nb", "nb_name", "tw", "betar", "scat", "ziP", "ocat"])
@pytest.mark.parametrize("discrete", [False, True])
def test_bam_rejects_extended_families(fx, family, discrete):
    """bam() has no extended family support yet (mgcv's bgam.fit/bgam.fitd efam branches are
    not ported): it must refuse them in both modes rather than fit with theta left at its
    starting value (the chunked path used to do that, with an estimated scale, silently)."""
    d = as_frame(fx["data_nb"])
    fam = {"nb": mg.nb(), "nb_name": "nb", "tw": mg.tw(), "betar": mg.betar(), "scat": mg.scat(),
           "ziP": mg.ziP(), "ocat": mg.ocat(R=4)}[family]
    with pytest.raises(NotImplementedError, match=r"bam\(\) does not support extended families"):
        mg.bam("y ~ s(x0) + s(x2)", data=d, family=fam, discrete=discrete)
