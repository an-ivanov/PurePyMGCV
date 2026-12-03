"""Parity tests for summary.gam p-value numerics against R mgcv 1.9-5.

Fixture: tests/fixtures/teststat.json from scripts/r/make_fixtures_teststat.R.
"""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from fixture_io import load_fixture

from purepymgcv.inference import teststat as T
from purepymgcv.inference.davies import davies, log1pmx

pytestmark = pytest.mark.parity

FX = load_fixture("teststat")


def a(x):
    return np.atleast_1d(np.asarray(x, dtype=float))


def m2(x):
    return np.atleast_2d(np.asarray(x, dtype=float))


def _aslist(x):
    return x if isinstance(x, list) else [x]


def assert_p(got, ref, rtol=1e-8, atol=1e-14):
    np.testing.assert_allclose(got, ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("case", range(len(FX["davies"])))
def test_davies_bit_exact(case):
    d = FX["davies"][case]
    c, trace, ifault = davies(a(d["lb"]), a(d["nc"]), a(d["n"]).astype(int), d["sigma"], d["c_in"],
                              int(d["lim"]), d["acc"])
    assert ifault == int(d["ifault"])
    np.testing.assert_allclose(c, d["c"], rtol=1e-13, atol=1e-15)
    np.testing.assert_allclose(trace, a(d["trace"]), rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("case", range(len(FX["psum"])))
def test_psum_chisq(case):
    d = FX["psum"][case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        p = T.psum_chisq(a(d["q"]), a(d["lb"]), df=a(d["df"]), nc=a(d["nc"]), sigz=d["sigz"],
                         lower_tail=bool(d["lower_tail"]))
    assert_p(p, a(d["p"]))


@pytest.mark.parametrize("case", range(len(FX["liu2"])))
def test_liu2(case):
    d = FX["liu2"][case]
    p = T.liu2(a(d["x"]), a(d["lambda"]), h=a(d["h"]), lower_tail=bool(d["lower_tail"]))
    assert_p(p, a(d["p"]), rtol=1e-12)


def test_test_stat_direct():
    for d in FX["testStat_direct"]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = T.test_stat(a(d["p"]), m2(d["X"]), m2(d["V"]), d["rank"], int(d["type"]), d["res_df"])
        np.testing.assert_allclose(r.stat, d["stat"], rtol=1e-8)
        assert_p(r.pval, d["pval"])
        assert r.rank == pytest.approx(d["rank_out"], abs=1e-12)


def _smooths(md):
    out = []
    for s in _aslist(md["smooths"]):
        out.append(SimpleNamespace(first_para=int(s["first_para"]), last_para=int(s["last_para"]),
                                   S=[m2(x) for x in _aslist(s["S"])], random=bool(s["random"]),
                                   null_space_dim=int(s["null_space_dim"]), fixed=bool(s["fixed"])))
    return out


@pytest.mark.parametrize("name", list(FX["models"].keys()))
def test_summary_smooth_tests(name):
    md = FX["models"][name]
    smooths = _smooths(md)
    st = m2(md["s_table"])
    tests = _aslist(md["tests"])
    est = bool(md["scale_estimated"])
    for i, s in enumerate(smooths):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if not s.fixed and s.null_space_dim == 0:
                r = T.re_test(i, a(md["coefficients"]), m2(md["R"]), m2(md["Vp"]), m2(md["Ve"]),
                              float(md["sig2"]), smooths, a(md["full_sp"]), est, float(md["df_residual"]))
            else:
                t = tests[i]
                r = T.test_stat(a(t["p"]), m2(t["X"]), m2(t["V"]), float(t["rank"]), 0, float(t["res_df"]))
        stat_ref = st[i, 2] * (st[i, 1] if est else 1)
        np.testing.assert_allclose(r.stat, stat_ref, rtol=1e-8)
        assert_p(r.pval, st[i, 3])
        assert r.rank == pytest.approx(st[i, 1], abs=1e-10)


@pytest.mark.parametrize("name", list(FX["models"].keys()))
def test_summary_parametric_tables(name):
    md = FX["models"][name]
    nsdf = int(md["nsdf"])
    est = bool(md["scale_estimated"])
    coef = a(md["coefficients"])[:nsdf]
    V = m2(md["Vp"])[:nsdf, :nsdf]
    t, pv, _, _ = T.coefficient_table(coef, np.sqrt(np.diag(V)), est, float(md["residual_df"]))
    pt = m2(md["p_table"])
    np.testing.assert_allclose(t, pt[:, 2], rtol=1e-10)
    assert_p(pv, pt[:, 3])
    if md.get("pterms_table") is not None:
        dfs, chi, ppv = T.parametric_term_tests(coef, V, a(md["assign"]).astype(int), est,
                                                float(md["residual_df"]))
        ptt = m2(md["pterms_table"])
        np.testing.assert_allclose(dfs, ptt[:, 0])
        np.testing.assert_allclose(chi / dfs if est else chi, ptt[:, 1], rtol=1e-10)
        assert_p(ppv, ptt[:, 2])


def test_summary_subsample_matches_r():
    ss = FX["subsample"]
    ind = T.summary_subsample(int(ss["n"]), int(ss["n_coef"]))
    np.testing.assert_array_equal(ind + 1, a(ss["ind"]).astype(int))
    assert T.summary_subsample(500, 40) is None


def test_log1pmx_accuracy():
    x = np.array([-0.79, -0.5, -1e-3, 1e-8, 1e-3, 0.009, 0.5, 1.0, 3.0])
    ref = np.log1p(x) - x
    got = np.array([log1pmx(v) for v in x])
    small = np.abs(x) < 1e-2
    # for tiny x the direct formula loses accuracy; compare against a series there
    ser = sum((-1) ** (j + 1) * x ** j / j for j in range(2, 16))
    np.testing.assert_allclose(got[small], ser[small], rtol=1e-12)
    np.testing.assert_allclose(got[~small], ref[~small], rtol=1e-12)


def test_psum_chisq_argument_checks():
    with pytest.raises(ValueError):
        T.psum_chisq(1.0, [0.0, 0.0])
    with pytest.raises(ValueError):
        T.psum_chisq(1.0, [1.0], df=[0.2])
