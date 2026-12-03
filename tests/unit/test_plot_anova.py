"""Parity tests for plot.gam plot data and anova.gam against R mgcv 1.9-5.

Fixture: tests/fixtures/plot_anova.json from scripts/r/make_fixtures_plot.R.
"""

from __future__ import annotations

import warnings

import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fixture_io import as_frame, load_fixture  # noqa: E402

import purepymgcv as mg  # noqa: E402
from purepymgcv.inference.anova import AnovaGam, AnovaTable, anova_gam  # noqa: E402
from purepymgcv.inference.plot import exclude_too_far, plot_gam, plot_gam_data  # noqa: E402

pytestmark = pytest.mark.parity

FX = load_fixture("plot_anova")
PLOT_KW = {"gauss_resid": dict(residuals=True), "gauss_swm": dict(seWithMean=True),
           "gauss_n50": dict(n=50, se=0.9), "twod": {}, "re": {}}
ANOVA_TEST = {"gauss_default": None, "gauss_F": "F", "gauss_Chisq": "Chisq", "three": "F",
              "pois_default": None, "pois_F": "F"}


@pytest.fixture(scope="module")
def models():
    data = {k: as_frame(FX[k]) for k in ("dat", "dat2", "datp")}
    out = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name, f in FX["formulas"].items():
            fam = {"gaussian": mg.gaussian(), "poisson": mg.poisson()}[FX["families"][name]]
            out[name] = mg.gam(f, family=fam, data=data[FX["datasets"][name]], method="REML")
    return out


def _close(got, ref, rtol=1e-6):
    got = np.asarray(got, dtype=float).ravel()
    ref = np.asarray(ref, dtype=float).ravel()
    np.testing.assert_array_equal(np.isfinite(got), np.isfinite(ref))
    ok = np.isfinite(ref)
    scale = np.max(np.abs(ref[ok])) if ok.any() else 1.0
    np.testing.assert_allclose(got[ok], ref[ok], rtol=rtol, atol=rtol * scale)


@pytest.mark.parametrize("pname", list(FX["plots"].keys()))
def test_plot_data_matches_r(models, pname):
    spec = FX["plots"][pname]
    pd = plot_gam_data(models[spec["model"]], **PLOT_KW[pname])
    rpd = spec["pd"] if isinstance(spec["pd"], list) else [spec["pd"]]
    assert len(pd) == len(rpd)
    for P, R in zip(pd, rpd, strict=True):
        assert P["plot_me"] == bool(R["plot_me"])
        for k in ("x", "y", "fit", "se", "ll", "ul", "p_resid"):
            if R.get(k) is None:
                assert P.get(k) is None, k
            else:
                _close(P[k], R[k])
        for k in ("main", "xlab", "ylab"):
            if R.get(k) is not None:
                assert P[k] == R[k], (k, P[k], R[k])
        if R.get("exclude") is not None:
            np.testing.assert_array_equal(P["exclude"], np.asarray(R["exclude"], dtype=bool))


@pytest.mark.parametrize("aname", list(FX["anovas"].keys()))
def test_anova_tables_match_r(models, aname):
    spec = FX["anovas"][aname]
    ms = [models[k] for k in spec["models"]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = anova_gam(*ms, test=ANOVA_TEST[aname])
    assert isinstance(a, AnovaTable)
    assert list(a.table.columns) == list(spec["cols"])
    _close(a.table.to_numpy(dtype=float), np.atleast_2d(spec["table"]))
    assert "Analysis of Deviance Table" in str(a)


def test_single_model_anova(models):
    s = models["bs"].anova()
    assert isinstance(s, AnovaGam)
    sg = FX["single"]
    _close(s.pTerms_table.to_numpy(dtype=float), np.atleast_2d(sg["pterms"]))
    _close(s.s_table.to_numpy(dtype=float), np.atleast_2d(sg["s_table"]))
    assert list(s.s_table.index) == list(np.atleast_1d(sg["s_labels"]))
    txt = str(s)
    assert "Parametric Terms:" in txt and "Approximate significance of smooth terms:" in txt


def test_anova_rejects_bad_test(models):
    with pytest.raises(ValueError):
        anova_gam(models["b0"], models["b"], test="Rao")


def test_plot_renders(models):
    import matplotlib.pyplot as plt

    fig = models["b"].plot(pages=1, residuals=True, shade=True)
    assert len([ax for ax in fig.axes if ax.get_visible()]) == 4
    assert fig.axes[0].get_ylabel() == "s(x0,3.21)"
    plt.close(fig)
    figs = plot_gam(models["b"], pages=0)
    assert isinstance(figs, list) and len(figs) == 4
    for f in figs:
        plt.close(f)
    fig = plot_gam(models["b"], select=3, se=False)
    assert len([ax for ax in fig.axes if ax.get_visible()]) == 1
    plt.close(fig)
    fig = plot_gam(models["b2"], pages=1)
    assert fig.axes[0].get_title().startswith("s(x,z,")
    plt.close(fig)
    fig = plot_gam(models["b3"], pages=1, scale=0)
    assert any(ax.get_xlabel() == "Gaussian quantiles" for ax in fig.axes)
    plt.close(fig)


def test_exclude_too_far_simple():
    g1 = np.array([0.0, 0.5, 1.0])
    g2 = np.array([0.0, 0.5, 1.0])
    ex = exclude_too_far(g1, g2, np.array([0.0, 0.5]), np.array([0.0, 0.5]), 0.1)
    np.testing.assert_array_equal(ex, [False, False, True])
