"""Parity of purepymgcv.fitting.magic with R mgcv 1.9-5 ``magic`` and helpers."""

import numpy as np
import pytest
from fixture_io import load_fixture

from purepymgcv.fitting.magic import initial_sp, magic, magic_post_proc, single_sp

pytestmark = pytest.mark.parity

FX = load_fixture("magic")
CASES = sorted(FX["cases"].keys())


def _list(x):
    if x is None:
        return None
    if isinstance(x, list):
        return [np.atleast_2d(np.asarray(v, dtype=float)) for v in x]
    return [np.atleast_2d(np.asarray(x, dtype=float))]


def _arr(x):
    return None if x is None else np.atleast_1d(np.asarray(x, dtype=float))


def _design(inp):
    return FX["designs"][inp["design"]]


def _run(inp):
    D = _design(inp)
    S = _list(D["S"])
    off = _arr(D["off"]).astype(int)
    rank = None if inp.get("rank") is None else _arr(inp["rank"]).astype(int)
    L = inp.get("L")
    if L is not None:
        L = np.atleast_2d(np.asarray(L, dtype=float))
    H = inp.get("H")
    C = inp.get("C")
    return magic(_arr(D["y"]), np.asarray(D["X"], dtype=float), _arr(inp["sp"]), S, off,
                 L=L, lsp0=_arr(inp.get("lsp0")), rank=rank,
                 H=None if H is None else np.asarray(H, dtype=float),
                 C=None if C is None else np.atleast_2d(np.asarray(C, dtype=float)),
                 w=_arr(inp.get("w")), gamma=float(inp["gamma"]), scale=float(inp["scale"]),
                 gcv=bool(inp["gcv"]), ridge_parameter=inp.get("ridge"), control=inp["control"])


def _rel(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


@pytest.mark.parametrize("case", CASES)
def test_magic_case(case):
    inp = FX["cases"][case]["input"]
    ref = FX["cases"][case]["output"]
    res = _run(inp)
    info = res["gcv_info"]
    assert info["rank"] == int(ref["rank"])
    assert info["full_rank"] == int(ref["full_rank"])
    np.testing.assert_allclose(np.log(res["sp"]), np.log(_arr(ref["sp"])), atol=1e-4, rtol=0)
    np.testing.assert_allclose(res["score"], ref["score"], rtol=1e-7)
    np.testing.assert_allclose(res["scale"], ref["scale"], rtol=1e-7)
    assert _rel(res["b"], ref["b"]) < 1e-6
    assert _rel(res["rV"] @ res["rV"].T, ref["Vr"]) < 1e-6
    assert _rel(res["R"], ref["R"]) < 1e-10
    np.testing.assert_allclose(res["sp_full"], _arr(ref["sp_full"]), rtol=1e-4)
    assert bool(info["fully_converged"]) == bool(ref["fully_converged"])
    assert bool(info["hess_pos_def"]) == bool(ref["hess_pos_def"])
    assert info["iter"] == int(ref["iter"])
    assert info["score_calls"] == int(ref["score_calls"])
    if "post" in ref:
        w = _arr(inp.get("w"))
        pp = magic_post_proc(np.asarray(_design(inp)["X"], dtype=float), res,
                             w=None if w is None else w ** 2)
        for k in ("Ve", "Vb", "hat", "edf", "edf1", "F"):
            assert _rel(pp[k], ref["post"][k]) < 1e-6, k


def test_initial_sp():
    isp = FX["initial_sp"]
    D = FX["designs"]["G"]
    X = np.asarray(D["X"], dtype=float)
    S = _list(D["S"])
    off = _arr(D["off"]).astype(int)
    np.testing.assert_allclose(initial_sp(X, S, off), _arr(isp["def"]), rtol=1e-12)
    np.testing.assert_allclose(initial_sp(X.T @ X, S, off, XX=True), _arr(isp["XX"]), rtol=1e-12)
    np.testing.assert_allclose(initial_sp(X, S, off, expensive=True), _arr(isp["exp"]), rtol=1e-6)
    np.testing.assert_allclose(single_sp(X, np.asarray(isp["St"], dtype=float)), isp["single"],
                               rtol=1e-6)
