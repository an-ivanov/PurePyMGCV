"""Parity of the censored families cpois, cnorm, bcg and clog with R mgcv 1.9-5, in gam()
and bam() (fixture: make_fixtures_censored.R).

The reference values come from mgcv with PurePyMGCV's deliberate deviations applied: the
AIC of cnorm, bcg and clog replaced by -2 log likelihood (sum of the deviance residuals less
twice the saturated log likelihood), bcg's fixed theta stored as c(lambda, log(sigma)), clog's
log1pexp correct for 33.3 < x <= 37, and cpois using the prior weights and positive Fisher
weights for zero counts (see test_censored_aic_is_minus_twice_log_likelihood,
test_bcg_fixed_theta, test_clog_log1pexp, test_cpois_weights and test_cpois_fisher_weights)."""

import warnings

import numpy as np
import pandas as pd
import pytest
from fixture_io import load_fixture

import purepymgcv as mg

pytestmark = pytest.mark.parity

F = "cbind(y0, y1) ~ s(x0) + s(x1) + s(x2) + s(x3)"
FC = "cbind(y0, y1) ~ s(x0, bs='cr') + s(x1, bs='cr') + s(x2, bs='cr') + s(x3, bs='cr')"
FV = "yv ~ s(x0) + s(x1) + s(x2) + s(x3)"
FVC = "yv ~ s(x0, bs='cr') + s(x1, bs='cr') + s(x2, bs='cr') + s(x3, bs='cr')"
FOFF = "cbind(y0, y1) ~ s(x0) + s(x1) + s(x2) + s(x3) + offset(off)"
FX = "cbind(y0, y1) ~ fac + te(x0, x1) + s(x2, by=fac, bs='cr') + s(x3)"
W = np.tile([1, 2, 0.5, 1], 100)
W600 = np.tile([1, 2, 0.5, 1], 150)  # data_cpois
DISC = {"discrete": True}


@pytest.fixture(scope="module")
def fx():
    return load_fixture("censored")


def cdata(fx, name) -> pd.DataFrame:
    """A fixture data set with the response's second column restored (JSON has no Inf)."""
    d = fx[name]
    cols = {}
    for k, v in d.items():
        cols[k] = v if isinstance(v, pd.Categorical) else np.atleast_1d(np.asarray(v, dtype=float))
    df = pd.DataFrame(cols)
    df["y1"] = np.where(df["yinf"] == 0, df["y1"], df["yinf"] * np.inf)
    return df


def newdata(fx) -> pd.DataFrame:
    d = fx["newdata"]
    return pd.DataFrame({k: (v if isinstance(v, pd.Categorical) else np.asarray(v, dtype=float))
                         for k, v in d.items()})


def rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    assert a.shape == b.shape
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


GAM_CASES = {  # formula, family, gam() arguments, data
    "cnorm_tobit": (F, lambda: mg.cnorm(), {"method": "REML"}, "data_tobit"),
    "cnorm_tobit_ml": (F, lambda: mg.cnorm(), {"method": "ML"}, "data_tobit"),
    "cnorm_tobit_default": (F, lambda: mg.cnorm(), {}, "data_tobit"),
    "cnorm_fixed": (F, lambda: mg.cnorm(theta=2.5), {"method": "REML"}, "data_tobit"),
    "cnorm_start": (F, lambda: mg.cnorm(theta=-3), {"method": "REML"}, "data_tobit"),
    "cnorm_round": (F, lambda: mg.cnorm(), {"method": "REML"}, "data_round"),
    "cnorm_vector": (FV, lambda: mg.cnorm(), {"method": "REML"}, "data_round"),
    "cnorm_mixed": (FOFF, lambda: mg.cnorm(), {"method": "REML", "weights": W}, "data_mixed"),
    "cnorm_log": (F, lambda: mg.cnorm(link="log"), {"method": "REML"}, "data_mixed"),
    "cnorm_te_by": (FX, lambda: mg.cnorm(), {"method": "REML"}, "data_mixed"),
    "clog_mixed": (F, lambda: mg.clog(), {"method": "REML"}, "data_clog"),
    "clog_ml": (F, lambda: mg.clog(), {"method": "ML"}, "data_clog"),
    "clog_fixed": (F, lambda: mg.clog(theta=1.2), {"method": "REML"}, "data_clog"),
    "clog_start": (F, lambda: mg.clog(theta=-2), {"method": "REML"}, "data_clog"),
    "clog_wt": (F, lambda: mg.clog(), {"method": "REML", "weights": W}, "data_clog"),
    "clog_outlier": (F, lambda: mg.clog(), {"method": "REML"}, "data_clog_outlier"),
    "clog_scaled": (F, lambda: mg.clog(), {"method": "REML"}, "data_clog_scaled"),
    "cpois_cens": (FC, lambda: mg.cpois(), {"method": "REML"}, "data_cpois"),
    "cpois_ml": (FC, lambda: mg.cpois(), {"method": "ML"}, "data_cpois"),
    "cpois_sqrt": (FC, lambda: mg.cpois(link="sqrt"), {"method": "REML"}, "data_cpois"),
    "cpois_vector": (FVC, lambda: mg.cpois(), {"method": "REML"}, "data_cpois"),
    "cpois_wt": (FC, lambda: mg.cpois(), {"method": "REML", "weights": W600}, "data_cpois"),
    "bcg_vector": (FV, lambda: mg.bcg(), {}, "data_bcg"),
    "bcg_cens": (F, lambda: mg.bcg(), {"method": "REML"}, "data_bcg"),
    "bcg_ml": (F, lambda: mg.bcg(), {"method": "ML"}, "data_bcg"),
    "bcg_start": (F, lambda: mg.bcg(theta=[0.5, -3]), {"method": "REML"}, "data_bcg"),
    "bcg_fixed": (F, lambda: mg.bcg(theta=[0.3, 0.9]), {"method": "REML"}, "data_bcg"),
}
BAM_CASES = {
    "bam_cnorm_chunked": (F, lambda: mg.cnorm(), {}, "data_mixed"),
    "bam_cnorm_discrete": (F, lambda: mg.cnorm(), DISC, "data_mixed"),
    "bam_cnorm_wt_off": ("cbind(y0, y1) ~ s(x0) + s(x2) + offset(off)", lambda: mg.cnorm(),
                         {"weights": W}, "data_mixed"),
    "bam_cnorm_wt_off_discrete": ("cbind(y0, y1) ~ s(x0) + s(x2) + offset(off)", lambda: mg.cnorm(),
                                  {"weights": W, **DISC}, "data_mixed"),
    "bam_cnorm_chunk100": (F, lambda: mg.cnorm(), {"chunk_size": 100}, "data_mixed"),
    "bam_clog_chunked": (F, lambda: mg.clog(), {}, "data_clog"),
    "bam_clog_discrete": (F, lambda: mg.clog(), DISC, "data_clog"),
    "bam_clog_outlier_discrete": (F, lambda: mg.clog(), DISC, "data_clog_outlier"),
    "bam_clog_scaled_discrete": (F, lambda: mg.clog(), DISC, "data_clog_scaled"),
    "bam_cpois_chunked": (FC, lambda: mg.cpois(), {}, "data_cpois"),
    "bam_cpois_discrete": (FC, lambda: mg.cpois(), DISC, "data_cpois"),
    "bam_cpois_wt_chunked": (FC, lambda: mg.cpois(), {"weights": W600}, "data_cpois"),
    "bam_cpois_wt_discrete": (FC, lambda: mg.cpois(), {"weights": W600, **DISC}, "data_cpois"),
    "bam_bcg_chunked": (F, lambda: mg.bcg(), {}, "data_bcg"),
    "bam_bcg_discrete": (F, lambda: mg.bcg(), DISC, "data_bcg"),
}
# bcg_ml meets a zero working weight at its first outer iteration, where mgcv's ML
# derivatives are wrong (see test_ml_gradient_with_zero_weight_matches_finite_differences):
# its Newton path differs from ours, and the fits agree to the convergence tolerance, with
# s(x3)'s smoothing parameter on a flat part of the criterion (log sp 10.7) differing by 1e-3.
LOOSE: dict[str, float] = {"bcg_ml": 100.0}


def _fit(fx, cases, name):
    form, fam, kw, dname = cases[name]
    d = cdata(fx, dname)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cases is BAM_CASES:
            return mg.bam(form, data=d, family=fam(), **kw)
        return mg.gam(form, data=d, family=fam(), **kw)


@pytest.mark.parametrize("name", list(GAM_CASES) + list(BAM_CASES))
def test_censored_matches_mgcv(fx, name):
    is_bam = name in BAM_CASES
    m = _fit(fx, BAM_CASES if is_bam else GAM_CASES, name)
    r = fx[name]
    nd = newdata(fx)
    t = LOOSE.get(name, 1.0)
    assert m.family.family == r["family"]
    assert (m.iter if is_bam else m.outer_info["iter"]) == r["iter"]
    assert m.method == r["method"]
    assert m.scale_estimated == r["scale_estimated"]
    if r["theta"] is None:  # cpois: no family parameters
        assert m.family.get_theta(trans=True).shape == (0,)
    else:
        assert rel(m.family.get_theta(trans=True), np.atleast_1d(r["theta"])) < 1e-7 * t
    assert rel(m.coefficients, r["coefficients"]) < 1e-7 * t
    assert rel(m.fitted_values, r["fitted"]) < 1e-8 * t
    assert rel(m.linear_predictors, r["linear_predictors"]) < 1e-8 * t
    rlsp = np.log(np.atleast_1d(r["sp"]))
    flat = rlsp > 10  # effectively infinite smoothing parameters: the criterion is flat
    assert np.all(np.abs(np.log(m.sp) - rlsp) < np.where(flat, 1e-4 * t, 1e-6 * t))
    assert np.max(np.abs(m.edf - r["edf"])) < 1e-7 * t
    assert np.max(np.abs(m.edf1 - r["edf1"])) < 1e-7 * t
    if r.get("edf2") is not None:
        assert np.max(np.abs(m.edf2 - r["edf2"])) < 1e-6 * t
        assert rel(m.Vc, r["Vc"]) < 1e-6 * t
    assert abs(m.sig2 - r["sig2"]) <= 1e-8 * t * abs(r["sig2"])
    assert abs(m.gcv_ubre - r["gcv_ubre"]) <= 1e-8 * t * abs(r["gcv_ubre"])
    assert abs(m.deviance - r["deviance"]) <= 1e-8 * t * abs(r["deviance"])
    assert abs(m.null_deviance - r["null_deviance"]) <= 1e-8 * t * abs(r["null_deviance"])
    assert abs(m.aic - r["aic"]) <= 1e-8 * t * abs(r["aic"])
    assert rel(m.Vp, r["Vp"]) < 1e-7 * t
    assert rel(m.Ve, r["Ve"]) < 1e-7 * t
    if r.get("hat") is None:  # discrete bam fits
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
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for rtype, key in (("deviance", "residuals_dev"), ("pearson", "residuals_pearson"),
                           ("working", "residuals_working"), ("response", "residuals_response")):
            assert rel(m.residuals(rtype), r[key]) < 1e-7 * t, rtype
    assert abs(m.logLik() - r["logLik"]) <= 1e-8 * t * abs(r["logLik"])
    assert abs(m.logLik_df - r["logLik_df"]) <= 1e-7 * t * abs(r["logLik_df"])
    assert abs(m.AIC() - r["AIC"]) <= 1e-8 * t * abs(r["AIC"])
    sm = m.summary()
    assert rel(sm.s_table.to_numpy(), r["s_table"]) < 1e-6 * t
    assert rel(sm.p_table.to_numpy(), np.atleast_2d(r["p_table"])) < 1e-7 * t
    assert abs(sm.r_sq - r["r_sq"]) < 1e-9 * t
    assert abs(sm.dev_expl - r["dev_expl"]) < 1e-9 * t
    assert abs(sm.dispersion - r["dispersion"]) <= 1e-8 * t * abs(r["dispersion"])
    assert abs(sm.residual_df - r["residual_df"]) <= 1e-7 * t * abs(r["residual_df"])
    assert f"Family: {r['family']}" in str(sm)


def test_censored_response_array():
    """mgcv's y with attr(y, "censor"): indexing rows subsets the censoring (family$subsety),
    arithmetic and np.asarray give plain arrays; pickling and copies keep it."""
    import copy
    import pickle

    y = mg.CensoredResponse([1.0, 2.0, 3.0], [1.0, -np.inf, 5.0])
    for idx, cens in (([0, 2], [1.0, 5.0]), (slice(1, None), [-np.inf, 5.0]),
                      (np.array([True, False, True]), [1.0, 5.0])):
        s = y[idx]
        assert isinstance(s, mg.CensoredResponse)
        assert np.array_equal(s.censor, cens)
    assert y[1] == 2.0
    assert type(y + 1) is np.ndarray and type(2 * y) is np.ndarray
    assert type(np.asarray(y)) is np.ndarray and float(y.sum()) == 6.0
    z = pickle.loads(pickle.dumps(y))
    assert np.array_equal(z, y) and np.array_equal(z.censor, y.censor)
    c = copy.deepcopy(y)
    assert np.array_equal(c.censor, y.censor) and c.censor is not y.censor
    c2 = y.copy()
    assert np.array_equal(c2.censor, y.censor)


def test_censored_model_response(fx):
    """The fitted object's y is the first response column carrying the censoring."""
    m = _fit(fx, GAM_CASES, "cnorm_tobit")
    d = cdata(fx, "data_tobit")
    assert isinstance(m.y, mg.CensoredResponse)
    assert np.array_equal(np.asarray(m.y), d["y0"].to_numpy())
    assert np.array_equal(m.y.censor, d["y1"].to_numpy())
    assert np.allclose(m.residuals("response"), d["y0"].to_numpy() - m.fitted_values, rtol=0, atol=1e-14)
    with pytest.warns(UserWarning, match="Pearson residuals not available"):
        rp = m.residuals("pearson")
    assert np.array_equal(rp, m.residuals("deviance"))


def test_censored_aic_is_minus_twice_log_likelihood(fx):
    """Deliberate deviation: mgcv 1.9-5's cnorm and bcg AICs leave out the log sd terms of
    uncensored observations (and cnorm's treats censor values <= 0 as left censoring), and
    clog's does not depend on mu at all. Ours is -2 log likelihood: sum(deviance residuals)
    less twice the saturated log likelihood (as cpois's in mgcv)."""
    m = _fit(fx, GAM_CASES, "cnorm_tobit")
    fam = m.family
    th = fam.get_theta()
    m2ll = float(np.sum(fam.dev_resids(m.y, m.fitted_values, m.prior_weights, th))) \
        - 2 * fam.ls(m.y, m.prior_weights, th, 1.0)["ls"]
    assert m.logLik() == pytest.approx(-m2ll / 2, rel=1e-12)
    assert m.aic == pytest.approx(m2ll + 2 * np.sum(m.edf), rel=1e-12)
    assert abs(m.logLik() - fx["cnorm_tobit_mgcv"]["logLik"]) > 50  # mgcv's differs a lot
    # without censoring cnorm's log likelihood is close to the Gaussian one
    d = cdata(fx, "data_round")
    mc = mg.gam(FV, data=d, family=mg.cnorm(), method="REML")
    mgau = mg.gam(FV, data=d, method="REML")
    assert abs(mc.logLik() - mgau.logLik()) < 1
    # clog: the AIC reflects the fit
    ml = _fit(fx, GAM_CASES, "clog_mixed")
    fl = ml.family
    a0 = fl.aic(ml.y, ml.fitted_values, fl.get_theta(), ml.prior_weights, 0)
    a1 = fl.aic(ml.y, ml.fitted_values + 1, fl.get_theta(), ml.prior_weights, 0)
    assert a1 > a0 + 10


def test_bcg_fixed_theta():
    """Deliberate deviation: bcg(theta=c(lambda, sigma)), sigma > 0, fixes theta at
    (lambda, log sigma); mgcv 1.9-5 stores c(lambda, log(c(lambda, sigma))) and gam() fails
    (subscript out of bounds)."""
    f = mg.bcg(theta=[0.3, 0.9])
    assert f.n_theta == 0
    assert np.allclose(f.get_theta(), [0.3, np.log(0.9)])
    assert np.allclose(f.get_theta(trans=True), [0.3, 0.9])
    assert mg.cnorm(theta=2).n_theta == 0 and mg.clog(theta=2).n_theta == 0


def test_negative_theta_start():
    """Deliberate deviation: a negative theta given to cnorm (sigma, to bcg) is minus the
    initial standard deviation, as ?cnorm documents and as clog does; mgcv 1.9-5's cnorm
    and bcg use it as the initial log sd itself (cnorm(theta = -2) starts at sd 0.14, not
    2). The parity cases cnorm_start and bcg_start use mgcv patched likewise. A theta of 0
    starts at log sd 0, as in mgcv."""
    for fam, th in ((mg.cnorm(theta=-2), [np.log(2)]), (mg.clog(theta=-2), [np.log(2)]),
                    (mg.bcg(theta=[0.5, -2]), [0.5, np.log(2)]), (mg.cnorm(theta=0), [0.0]),
                    (mg.bcg(theta=[0.5, 0]), [0.5, 0.0])):
        assert fam.n_theta == len(th)
        assert np.array_equal(fam.get_theta(), th)


def test_clog_log1pexp(fx, monkeypatch):
    """Deliberate deviation: clog's log1pexp(x) is log(1 + e^x) for every x. mgcv 1.9-5's
    first case is x <= 37 instead of x <= -37, which leaves e^x for 33.3 < x <= 37, so an
    uncensored observation 34 scale units below its fitted value has deviance 2.3e15, not
    65.2. Fits start at scale 1, so for data on a larger scale the first iterations meet
    that range: on data_clog_scaled (logistic, scale 20) mgcv 1.9-5's gam() fails ("inner
    loop 3; can't correct step size") and its discrete bam() returns deviance 2.9e16 with
    the scale left at 1; on data_clog_outlier (ten outliers 30 to 42 units below the curve)
    likewise. The parity cases on these data use mgcv with the fix."""
    import purepymgcv.families.censored as cens

    x = np.concatenate([np.linspace(-60, 60, 2401), [-37, 18, 33.3, 34, 36, 37]])
    assert np.allclose(cens._log1pexp(x), np.logaddexp(0, x), rtol=1e-15, atol=0)
    mu = np.array([20.0, 30, 34, 36, 40])
    d = mg.clog().dev_resids(np.zeros(5), mu, np.ones(5), 0.0)  # scale e^0 = 1
    assert np.allclose(d, 2 * (-2 * np.log(2) - mu + 2 * (mu + np.log1p(np.exp(-mu)))), rtol=1e-14)
    # the fit passes through the range mgcv 1.9-5 gets wrong
    seen = []
    orig = cens._log1pexp

    def spy(v):
        v = np.asarray(v, dtype=float)
        seen.append(int(np.sum((v > 33.3) & (v <= 37))))
        return orig(v)

    monkeypatch.setattr(cens, "_log1pexp", spy)
    m = _fit(fx, GAM_CASES, "clog_scaled")
    assert sum(seen) > 0
    assert rel(m.coefficients, fx["clog_scaled"]["coefficients"]) < 1e-7


def test_cpois_weights(fx):
    """Deliberate deviation: cpois uses the prior weights, as poisson does, so weights of 2
    give the fit to the duplicated data. mgcv 1.9-5's cpois ignores them (its weighted fit is
    the unweighted one); the parity cases *cpois_wt* use mgcv with the fix."""
    fam = mg.cpois()
    d1 = fam.dev_resids(np.array([3.0]), np.array([2.0]), np.array([1.0]))[0]
    assert fam.dev_resids(np.array([3.0]), np.array([2.0]), np.array([10.0]))[0] == pytest.approx(10 * d1, rel=1e-15)
    assert d1 == pytest.approx(float(mg.poisson().dev_resids(np.array([3.0]), np.array([2.0]),
                                                             np.array([1.0]))[0]), rel=1e-14)
    d = cdata(fx, "data_cpois")
    m2 = mg.gam(FC, data=d, family=mg.cpois(), weights=np.full(len(d), 2.0), method="REML")
    mdup = mg.gam(FC, data=pd.concat([d, d], ignore_index=True), family=mg.cpois(), method="REML")
    assert rel(m2.coefficients, mdup.coefficients) < 1e-9
    assert m2.deviance == pytest.approx(mdup.deviance, rel=1e-10)
    m1 = _fit(fx, GAM_CASES, "cpois_cens")  # unweighted
    assert rel(_fit(fx, GAM_CASES, "cpois_wt").coefficients, m1.coefficients) > 1e-2


def test_cpois_fisher_weights(fx):
    """Deliberate deviation: cpois's Fisher weights (EDmu2) of uncensored observations are
    the expected Poisson ones, 2 w/mu, as poisson's. mgcv 1.9-5's are the observed second
    derivatives, 0 for zero counts: its chunked bam() then drops the zero counts and does
    not converge (data_cpois: 200 iterations, deviance 657.6 against 632.1), and its gam()
    computes the edf and Vp without them. Without censoring cpois now reproduces poisson();
    the parity cases use mgcv with the fix."""
    r = mg.cpois().Dd(np.array([0.0, 3.0]), np.array([2.0, 2.0]), None, np.array([1.0, 2.0]))
    assert np.allclose(r["EDmu2"], [1.0, 2.0], rtol=1e-15)  # 2 w/mu
    assert r["Dmu2"][0] == 0.0  # observed, at y = 0
    d = cdata(fx, "data_cpois")
    bp = mg.bam(FVC, data=d, family=mg.poisson())
    bc = mg.bam(FVC, data=d, family=mg.cpois())
    assert bc.iter == bp.iter < 20
    assert bc.deviance == pytest.approx(bp.deviance, rel=1e-9)  # mgcv 1.9-5: 5% apart
    assert rel(bc.fitted_values, bp.fitted_values) < 1e-8
    gp = mg.gam(FVC, data=d, family=mg.poisson(), method="REML")
    gc = mg.gam(FVC, data=d, family=mg.cpois(), method="REML")
    nd = newdata(fx)
    assert np.sum(gc.edf) == pytest.approx(np.sum(gp.edf), rel=1e-4)  # mgcv 1.9-5: 5e-3
    assert rel(gc.predict(nd, se_fit=True)["se_fit"], gp.predict(nd, se_fit=True)["se_fit"]) < 1e-4


@pytest.mark.parametrize("fit", ["gam", "bam", "bam_discrete"])
def test_censored_family_object_not_modified(fx, fit):
    d = cdata(fx, "data_mixed")
    fam = mg.cnorm()
    if fit == "gam":
        m = mg.gam(F, data=d, family=fam, method="REML")
    else:
        m = mg.bam(F, data=d, family=fam, discrete=fit == "bam_discrete")
    assert fam.get_theta()[0] == 0.0 and fam.family == "cnorm"
    assert m.family.get_theta()[0] != 0.0 and m.family is not fam


@pytest.mark.parametrize("name,kw", [("bam_cnorm_chunk100", {}), ("bam_cnorm_discrete", {}),
                                     ("bam_cpois_discrete", {})])
def test_censored_bam_threads(fx, name, kw):
    """nthreads > 1: the threads' row blocks carry their part of the censoring."""
    form, fam, kw0, dname = BAM_CASES[name]
    d = cdata(fx, dname)
    m = mg.bam(form, data=d, family=fam(), nthreads=2, **kw0, **kw)
    r = fx[name]
    assert m.iter == r["iter"]
    assert rel(m.coefficients, r["coefficients"]) < 1e-7
    assert rel(m.fitted_values, r["fitted"]) < 1e-8


def test_anova_censored_matches_mgcv(fx):
    d = cdata(fx, "data_mixed")
    b1 = mg.gam("cbind(y0, y1) ~ fac + s(x0) + s(x2)", data=d, family=mg.cnorm(), method="REML")
    b2 = mg.gam("cbind(y0, y1) ~ fac + s(x0) + s(x1) + s(x2)", data=d, family=mg.cnorm(), method="REML")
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


def test_poisson_tail_helpers():
    """R's ppois(log.p = TRUE) and mgcv's dppois: log tail probabilities summed directly
    where the incomplete gamma function underflows."""
    from scipy import special as sc

    from purepymgcv.families.censored import _dppois, _ppois_log, _ppois_log_sum

    for k, lam in ((3.0, 5.0), (10.0, 2.5), (0.0, 7.0)):
        assert _ppois_log_sum(k, lam, True) == pytest.approx(np.log(sc.gammaincc(k + 1, lam)), rel=1e-13)
        assert _ppois_log_sum(k, lam, False) == pytest.approx(np.log(sc.gammainc(k + 1, lam)), rel=1e-13)
    lo = _ppois_log(np.array([2.0]), np.array([900.0]), True)[0]  # P(X <= 2), lam = 900
    assert np.isfinite(lo) and lo == pytest.approx(2 * np.log(900) - 900 - np.log(2), rel=1e-4)
    hi = _ppois_log(np.array([900.0]), np.array([2.0]), False)[0]  # P(X > 900), lam = 2
    assert np.isfinite(hi) and hi < -4000
    # R conventions: q < 0, lam = 0, non-integer q (floor(q + 1e-7))
    assert _ppois_log(np.array([-1.0]), np.array([3.0]), True)[0] == -np.inf
    assert _ppois_log(np.array([-1.0]), np.array([3.0]), False)[0] == 0.0
    assert _ppois_log(np.array([2.0]), np.array([0.0]), True)[0] == 0.0
    assert _ppois_log(np.array([2.5]), np.array([3.0]), True)[0] == pytest.approx(
        np.log(sc.gammaincc(3.0, 3.0)), rel=1e-14)
    p = _dppois(np.array([1.5]), np.array([5.5]), np.array([3.0]))[0]
    assert p == pytest.approx(np.log(sc.gammaincc(6.0, 3.0) - sc.gammaincc(2.0, 3.0)), rel=1e-13)


def test_ml_gradient_with_zero_weight_matches_finite_differences(fx, monkeypatch):
    """Deliberate deviation: when some working weight is exactly 0, gdi2 uses its "type 1"
    method, and mgcv 1.9-5's MLpenalty1 then forms K = X_U1 P without the column pivoting
    of the QR that P comes from, so its derivatives of the ML score disagree with the score
    (here by 174 in d/d log sigma). Ours agree with finite differences. The bcg ML fit's first
    outer iteration has such a weight: a left censored observation 51 sd into the tail."""
    import purepymgcv.fitting.outer as outer

    calls = []
    orig = outer.gam_fit3

    def capture(*a, **k):
        calls.append((a, dict(k)))
        return orig(*a, **k)

    monkeypatch.setattr(outer, "gam_fit3", capture)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mg.gam(F, data=cdata(fx, "data_bcg"), family=mg.bcg(), method="ML")
    a, k = calls[0]
    lsp = np.array(a[2], dtype=float)
    first = orig(*a, **k)
    k0 = dict(k, deriv=0)
    h = 1e-5
    fd = np.empty(lsp.size)
    for j in range(lsp.size):
        e = np.zeros(lsp.size)
        e[j] = h
        fd[j] = (orig(a[0], a[1], lsp + e, *a[3:], **k0).REML
                 - orig(a[0], a[1], lsp - e, *a[3:], **k0).REML) / (2 * h)
    assert np.max(np.abs(first.REML1 - fd) / np.abs(fd)) < 1e-6
