"""Parity of fitting/fast_reml.py with R mgcv 1.9-5 fast-REML.r.

Fixture: scripts/r/make_fixtures_fast_reml.R. The R ``G`` objects are rebuilt
directly (independently of our gam_setup) and, where possible, our own
``gam(..., fit=False)`` setup is checked to give the same ``Sl`` structure.
"""

import warnings

import numpy as np
import pytest
from fixture_io import as_frame, load_fixture

from purepymgcv.fitting import fast_reml as fr
from purepymgcv.fitting.setup import GamSetup

pytestmark = pytest.mark.parity

CASES = ["tp4", "cr_tp_fac", "te", "select", "re", "id"]


@pytest.fixture(scope="module")
def fx():
    return load_fixture("fast_reml")


class _Sm:
    pass


def _lst(x):
    return x if isinstance(x, list) else [x]


def make_G(g) -> GamSetup:
    G = GamSetup()
    G.X = np.asarray(g["X"], float)
    G.y = np.asarray(g["y"], float)
    G.n = int(g["n"])
    G.S = [np.atleast_2d(np.asarray(s, float)) for s in _lst(g["S"])]
    G.off = [int(v) for v in np.atleast_1d(g["off"])]
    G.rank = [int(v) for v in np.atleast_1d(g["rank"])]
    G.L = None if g.get("L") is None else np.atleast_2d(np.asarray(g["L"], float))
    G.lsp0 = np.atleast_1d(np.asarray(g["lsp0"], float))
    G.n_paraPen = 0
    G.smooth = []
    for s in _lst(g["smooth"]):
        sm = _Sm()
        sm.S = [np.atleast_2d(np.asarray(x, float)) for x in _lst(s["S"])]
        sm.first_para = int(s["first_para"])
        sm.last_para = int(s["last_para"])
        sm.rank = [int(v) for v in np.atleast_1d(s["rank"])]
        sm.fixed = bool(s["fixed"])
        sm.repara = bool(s["repara"])
        G.smooth.append(sm)
    return G


def d2close(a, b, d1, tol=1e-9):
    """Hessians can be exactly zero (orthogonal penalties): scale by the gradient size."""
    a = np.atleast_2d(np.asarray(a, float))
    b = np.atleast_2d(np.asarray(b, float))
    scale = max(np.max(np.abs(b)), np.max(np.abs(np.asarray(d1, float))), 1.0)
    return float(np.max(np.abs(a - b))) <= tol * scale


def rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.size == b.size and a.size > 0 and a.shape != b.shape:
        a = a.reshape(b.shape)
    assert a.shape == b.shape, (a.shape, b.shape)
    if b.size == 0:
        return 0.0
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def _check_Sl(Sl, rs, tol=1e-10):
    rb = _lst(rs["blocks"])
    assert len(Sl) == len(rb)
    for b, r in zip(Sl, rb, strict=True):
        assert b.start == int(r["start"]) and b.stop == int(r["stop"])
        assert b.rank == int(r["rank"])
        assert bool(b.repara) == bool(r["repara"])
        assert np.array_equal(b.ind, np.atleast_1d(np.asarray(r["ind"])).astype(bool))
        D = np.asarray(r["D"], float)
        if bool(r["Ddiag"]):
            assert b.D.ndim == 1
            assert rel(b.D, np.atleast_1d(D)) < tol
        else:
            assert rel(b.D, D) < tol
        S_r = [np.atleast_2d(np.asarray(s, float)) for s in _lst(r["S"])]
        assert len(b.S) == len(S_r)
        for s, sr in zip(b.S, S_r, strict=True):
            assert rel(s, sr) < tol
        assert abs(b.ldet - float(r["ldet"])) < 1e-10
    assert rel(Sl.E.T @ Sl.E, np.asarray(rs["E"]).T @ np.asarray(rs["E"])) < tol
    assert rel(Sl.S, rs["S"]) < tol
    assert rel(Sl.lambda_, np.atleast_1d(rs["lambda"])) < tol


@pytest.mark.parametrize("name", CASES)
def test_sl_setup_and_xprep(fx, name):
    c = fx[name]
    G = make_G(c["G"])
    Sl = fr.sl_setup(G)
    _check_Sl(Sl, c["Sl"])
    um = fr.sl_Xprep(Sl, G.X)
    assert rel(um["X"], c["Xprep"]["X"]) < 1e-12
    assert um["rank"] == int(c["Xprep"]["rank"])
    assert um["Mp"] == int(c["Xprep"]["Mp"])
    assert np.array_equal(um["undrop"] + 1, np.atleast_1d(c["Xprep"]["undrop"]).astype(int))
    _check_Sl(um["Sl"], c["Xprep"]["Sl"])


@pytest.mark.parametrize("name", CASES)
def test_ldetS(fx, name):
    c = fx[name]
    G = make_G(c["G"])
    um = fr.sl_Xprep(fr.sl_setup(G), G.X)
    lsp0 = np.atleast_1d(c["lsp0"])
    fixed = np.zeros(lsp0.shape[0], bool)
    np_ = um["X"].shape[1]
    ld1 = fr.ldetS(um["Sl"], lsp0 + 0.3, fixed, np_, root=True)
    r1 = c["ld1"]
    assert abs(ld1["ldetS"] - r1["ldetS"]) <= 1e-10 * max(1, abs(r1["ldetS"]))
    assert rel(ld1["ldet1"], np.atleast_1d(r1["ldet1"])) < 1e-10
    assert d2close(ld1["ldet2"], r1["ldet2"], r1["ldet1"])
    Er = np.atleast_2d(r1["E"])
    assert ld1["E"].shape == Er.shape
    # square roots are only unique up to rotation (pivot ties in dpstrf): compare E'E
    assert rel(ld1["E"].T @ ld1["E"], Er.T @ Er) < 1e-10
    ld2 = fr.ldetS(um["Sl"], lsp0 - 0.2, fixed, np_, root=False, repara=False)
    r2 = c["ld2"]
    assert abs(ld2["ldetS"] - r2["ldetS"]) <= 1e-10 * max(1, abs(r2["ldetS"]))
    assert rel(ld2["ldet1"], np.atleast_1d(r2["ldet1"])) < 1e-10
    assert d2close(ld2["ldet2"], r2["ldet2"], r2["ldet1"])


@pytest.mark.parametrize("name", CASES)
def test_fast_reml_fit_and_postproc(fx, name):
    c = fx[name]
    G = make_G(c["G"])
    Sl = fr.sl_setup(G)
    um = fr.sl_Xprep(Sl, G.X)
    lsp0 = np.atleast_1d(c["lsp0"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fr.fast_REML_fit(um["Sl"], um["X"], G.y, lsp0, L=G.L, rho_0=G.lsp0,
                               log_phi=float(c["log_phi"]), phi_fixed=False, rss_extra=0.0,
                               nobs=G.n, Mp=um["Mp"], gamma=1.0)
    rf = c["fit"]
    assert abs(fit["reml"] - rf["reml"]) <= 1e-10 * abs(rf["reml"])
    assert np.max(np.abs(fit["rho"] - np.atleast_1d(rf["rho"]))) < 1e-6
    assert rel(fit["rho_full"], np.atleast_1d(rf["rho_full"])) < 1e-6
    assert rel(fit["beta"], rf["beta"]) < 1e-8
    assert fit["iter"] == int(rf["iter"])
    assert fit["conv"] == rf["conv"]
    assert rel(fit["outer_info"]["hess"], np.atleast_2d(rf["hess"])) < 1e-6
    assert rel(fit["PP"], rf["PP"]) < 1e-8
    assert abs(fit["rss"] - rf["rss"]) <= 1e-9 * abs(rf["rss"])
    res = fr.sl_postproc(Sl, fit, um["undrop"], G.X, cov=True, scale=-1.0, L=G.L)
    rp = c["post"]
    for k in ("beta", "Vp", "Vc", "Ve", "edf", "edf1", "edf2", "hat"):
        assert rel(res[k], rp[k]) < 1e-7, k


@pytest.mark.parametrize("name", CASES)
def test_fitChol(fx, name):
    c = fx[name]
    G = make_G(c["G"])
    Sl = fr.sl_setup(G)
    um = fr.sl_Xprep(Sl, G.X)
    rhow = np.atleast_1d(c["rhow"])
    XX = np.asarray(c["XX"], float)
    f = np.asarray(c["f"], float)
    yy = float(np.sum(G.y ** 2))
    fc = fr.sl_fitChol(Sl, XX, f, rhow + 0.1, yy=yy, L=G.L, rho0=G.lsp0,
                       log_phi=float(c["log_phi"]), phi_fixed=False, nobs=G.n, Mp=um["Mp"], tol=0.0,
                       gamma=1.0)
    rc = c["fc"]
    assert rel(fc["beta"], rc["beta"]) < 1e-10
    assert rel(fc["grad"], np.atleast_1d(rc["grad"])) < 1e-9
    assert rel(fc["hess"], np.atleast_2d(rc["hess"])) < 1e-9
    assert rel(fc["step"], np.atleast_1d(rc["step"])) < 1e-8
    assert abs(fc["ldetS"] - rc["ldetS"]) < 1e-10 * max(1, abs(rc["ldetS"]))
    assert abs(fc["ldetXXS"] - rc["ldetXXS"]) < 1e-10 * max(1, abs(rc["ldetXXS"]))
    assert rel(fc["PP"], rc["PP"]) < 1e-10
    assert fc["rank"] == int(rc["rank"])
    assert rel(fc["db"], rc["db"]) < 1e-9
    fc2 = fr.sl_fitChol(Sl, XX, f, rhow - 0.1, yy=yy, L=G.L, rho0=G.lsp0,
                        log_phi=float(c["log_phi"]), phi_fixed=True, nobs=G.n, Mp=um["Mp"], tol=0.0,
                        gamma=1.0)
    rc2 = c["fc_fixed"]
    assert rel(fc2["beta"], rc2["beta"]) < 1e-10
    assert rel(fc2["grad"], np.atleast_1d(rc2["grad"])) < 1e-9
    assert rel(fc2["hess"], np.atleast_2d(rc2["hess"])) < 1e-9
    assert rel(fc2["step"], np.atleast_1d(rc2["step"])) < 1e-8


SELF_SETUP = {
    "tp4": ("y ~ s(x0) + s(x1) + s(x2) + s(x3)", False),
    "cr_tp_fac": ("y ~ s(x0, bs='cr') + s(x1) + fac", False),
    "te": ("y ~ te(x0, x1) + s(x2)", False),
    "select": ("y ~ s(x0) + s(x1)", True),
    "re": ("y ~ s(x0) + s(fac, bs='re')", False),
    "id": ("y ~ s(x0) + s(x1, id=1) + s(x2, id=1)", False),
}


@pytest.mark.parametrize("name", CASES)
def test_sl_from_our_gam_setup(fx, name):
    """Our own gam(fit=False) G gives the same Sl structure and fast REML fit as R's G.

    Eigenvector based transforms may differ in sign (G agrees with R only to
    rounding), so only rotation/sign invariant quantities are compared.
    """
    from purepymgcv.api import gam

    form, select = SELF_SETUP[name]
    d = as_frame(fx["data"])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            G = gam(form, data=d, fit=False, select=select)
    except (NotImplementedError, ValueError) as e:  # smooth class not available yet
        pytest.skip(f"setup not available: {e}")
    c = fx[name]
    Sl = fr.sl_setup(G)
    rb = _lst(c["Sl"]["blocks"])
    assert len(Sl) == len(rb)
    for b, r in zip(Sl, rb, strict=True):
        assert b.start == int(r["start"]) and b.stop == int(r["stop"])
        assert b.rank == int(r["rank"])
        assert np.array_equal(b.ind, np.atleast_1d(np.asarray(r["ind"])).astype(bool))
        assert abs(b.ldet - float(r["ldet"])) < 1e-8
    assert rel(Sl.lambda_, np.atleast_1d(c["Sl"]["lambda"])) < 1e-8
    um = fr.sl_Xprep(Sl, G.X)
    assert um["rank"] == int(c["Xprep"]["rank"]) and um["Mp"] == int(c["Xprep"]["Mp"])
    from purepymgcv.fitting.magic import initial_sp

    lsp0 = np.log(initial_sp(G.X, G.S, G.off))
    assert np.max(np.abs(lsp0 - np.atleast_1d(c["lsp0"]))) < 1e-8
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = fr.fast_REML_fit(um["Sl"], um["X"], G.y, lsp0, L=G.L, rho_0=G.lsp0,
                               log_phi=float(c["log_phi"]), phi_fixed=False, nobs=G.n,
                               Mp=um["Mp"], gamma=1.0)
    rf = c["fit"]
    assert abs(fit["reml"] - rf["reml"]) <= 1e-8 * abs(rf["reml"])
    assert np.max(np.abs(fit["rho"] - np.atleast_1d(rf["rho"]))) < 1e-5
    res = fr.sl_postproc(Sl, fit, um["undrop"], G.X, cov=True, scale=-1.0, L=G.L)
    rp = c["post"]
    for k in ("beta", "Vp", "edf", "edf2", "hat"):
        assert rel(res[k], rp[k]) < 1e-6, k


@pytest.mark.parametrize("name", CASES)
def test_cholesky_setup_path(fx, name):
    """Sl.setup(cholesky=TRUE): singleStrans / iniStrans / ldetSt branches."""
    c = fx[name]
    G = make_G(c["G"])
    Sl = fr.sl_setup(G, cholesky=True)
    rc = c["chol"]
    rb = _lst(rc["Sl"]["blocks"])
    assert len(Sl) == len(rb)
    for b, r in zip(Sl, rb, strict=True):
        assert b.rank == int(r["rank"])
        assert np.array_equal(b.ind, np.atleast_1d(np.asarray(r["ind"])).astype(bool))
        assert abs(b.ldet - float(r["ldet"])) < 1e-9 * max(1, abs(float(r["ldet"])))
        D = np.asarray(r["D"], float)
        assert rel(b.D, np.atleast_1d(D) if bool(r["Ddiag"]) else D) < 1e-9
    assert rel(Sl.S, rc["Sl"]["S"]) < 1e-9
    assert rel(Sl.lambda_, np.atleast_1d(rc["Sl"]["lambda"])) < 1e-9
    um = fr.sl_Xprep(Sl, G.X)
    assert rel(um["X"], rc["Xprep"]["X"]) < 1e-10
    assert um["rank"] == int(rc["Xprep"]["rank"]) and um["Mp"] == int(rc["Xprep"]["Mp"])
    lsp0 = np.atleast_1d(c["lsp0"])
    fixed = np.zeros(lsp0.shape[0], bool)
    ld1 = fr.ldetS(um["Sl"], lsp0 + 0.3, fixed, um["X"].shape[1], root=True)
    assert abs(ld1["ldetS"] - rc["ld1"]["ldetS"]) <= 1e-9 * max(1, abs(rc["ld1"]["ldetS"]))
    assert rel(ld1["ldet1"], np.atleast_1d(rc["ld1"]["ldet1"])) < 1e-9
    assert d2close(ld1["ldet2"], rc["ld1"]["ldet2"], rc["ld1"]["ldet1"], tol=1e-8)
    Er = np.atleast_2d(rc["ld1"]["E"])
    assert rel(ld1["E"].T @ ld1["E"], Er.T @ Er) < 1e-9
    ld2 = fr.ldetS(um["Sl"], lsp0 - 0.2, fixed, um["X"].shape[1], root=False, repara=False)
    assert abs(ld2["ldetS"] - rc["ld2"]["ldetS"]) <= 1e-9 * max(1, abs(rc["ld2"]["ldetS"]))
    assert rel(ld2["ldet1"], np.atleast_1d(rc["ld2"]["ldet1"])) < 1e-9
    assert d2close(ld2["ldet2"], rc["ld2"]["ldet2"], rc["ld2"]["ldet1"], tol=1e-8)
    XX = fr.sl_initial_repara(Sl, G.X.T @ G.X, inverse=False, both_sides=True, cov=False)
    f = fr.sl_initial_repara(Sl, G.X.T @ G.y, inverse=False, both_sides=True, cov=False)
    fc = fr.sl_fitChol(Sl, XX, f, np.atleast_1d(c["rhow"]) + 0.1, yy=float(np.sum(G.y ** 2)), L=G.L,
                       rho0=G.lsp0, log_phi=float(c["log_phi"]), phi_fixed=False, nobs=G.n,
                       Mp=um["Mp"])
    assert rel(fc["beta"], rc["fc"]["beta"]) < 1e-9
    assert rel(fc["grad"], np.atleast_1d(rc["fc"]["grad"])) < 1e-8
    assert rel(fc["hess"], np.atleast_2d(rc["fc"]["hess"])) < 1e-8


@pytest.mark.parametrize("name", CASES)
def test_penalty_products(fx, name):
    """Sl.Sb, Sl.rSb and Sl.mult (whole and k-th penalty)."""
    c = fx[name]
    G = make_G(c["G"])
    um = fr.sl_Xprep(fr.sl_setup(G), G.X)
    lsp0 = np.atleast_1d(c["lsp0"])
    np_ = um["X"].shape[1]
    b0 = np.linspace(-1, 1, np_)
    ex = c["extra"]
    assert rel(fr.sl_Sb(um["Sl"], lsp0, b0), ex["Sb"]) < 1e-11
    rSb = fr.sl_rSb(um["Sl"], lsp0, b0)
    assert rel(np.sum(rSb ** 2), np.sum(np.asarray(ex["rSb"]) ** 2)) < 1e-11
    ldS = fr.ldetS(um["Sl"], lsp0, np.zeros(lsp0.shape[0], bool), np_, root=True)
    assert rel(fr.sl_mult(ldS["Sl"], b0, k=0), ex["mult0"]) < 1e-10
    m2 = fr.sl_mult(ldS["Sl"], np.eye(np_)[:, :3], k=2, full=True)
    r2 = np.atleast_2d(ex["mult2"])
    # entries can be pure rounding noise (e.g. a negligible null space penalty): absolute floor
    floor = 1e-12 * max(1.0, float(np.max(np.abs(np.asarray(ex["mult0"])))))
    assert float(np.max(np.abs(m2 - r2))) <= max(1e-10 * float(np.max(np.abs(r2))), floor)
