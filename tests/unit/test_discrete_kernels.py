"""Tests for the discrete-covariate kernels (port of mgcv discrete.c)."""

from __future__ import annotations

import time

import numpy as np
import pytest
from fixture_io import load_fixture

from purepymgcv.bamfit import kernels as K


def _rel(a, b):
    a = np.asarray(a)
    b = np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(np.max(np.abs(b)), 1e-300))


def _householder(a):
    v = a.copy()
    v[0] += np.sign(a[0]) * np.linalg.norm(a)
    return v * np.sqrt(2) / np.linalg.norm(v)


def _stz(m):
    return np.vstack([np.eye(m - 1), -np.ones((1, m - 1))])


def _problem(seed=0, n=600, tensor_sum=True, big=True, dense=True):
    """Random discrete structure covering all kernel code paths."""
    rng = np.random.default_rng(seed)

    def mk(m, p):
        return np.asfortranarray(rng.uniform(-0.3, 0.7, size=(m, p)))

    X = [mk(20, 4), mk(30, 5), mk(15, 3), mk(10, 4), mk(8, 3), mk(6, 4)]
    kcols = [rng.integers(0, 20, n), rng.integers(0, 30, n), rng.integers(0, 15, n),
             rng.integers(0, 10, n), rng.integers(0, 10, n), rng.integers(0, 8, n),
             rng.integers(0, 6, n)]
    ks = [(0, 1), (1, 2), (2, 3), (3, 5), (5, 6), (6, 7)]
    ts = [0, 1, 3, 4]
    dt = [1, 2, 1, 2]
    v = [None, _householder(rng.uniform(0.1, 1, 15)), None, np.array([2, 3, 4, 6.0])]
    qc = [0, 1, 0, -1]
    if dense:
        X.append(mk(n, 2))
        kcols.append(np.arange(n))
        ks.append((len(kcols) - 1, len(kcols)))
        ts.append(len(X) - 1)
        dt.append(1)
        v.append(None)
        qc.append(0)
    if tensor_sum:
        X += [mk(7, 3), mk(9, 3)]
        base = len(kcols)
        kcols += [rng.integers(0, 7, n), rng.integers(0, 7, n), rng.integers(0, 9, n),
                  rng.integers(0, 9, n)]
        ks += [(base, base + 2), (base + 2, base + 4)]
        ts.append(len(X) - 2)
        dt.append(2)
        v.append(None)
        qc.append(0)
    if big:
        X += [mk(150, 20), mk(140, 18)]
        base = len(kcols)
        kcols += [rng.integers(0, 150, n), rng.integers(0, 140, n)]
        ks += [(base, base + 1), (base + 1, base + 2)]
        ts += [len(X) - 2, len(X) - 1]
        dt += [1, 1]
        v += [None, None]
        qc += [0, 0]
    k = np.asfortranarray(np.column_stack(kcols).astype(np.int32))
    return dict(X=X, k=k, ks=np.array(ks), ts=np.array(ts), dt=np.array(dt), v=v,
                qc=np.array(qc), rng=rng, n=n)


def _dense_independent(P):
    """Dense X built without the kernel's constraint code (explicit Z matrices)."""
    X, k, ks, ts, dt, v, qc = P["X"], P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"]
    n = k.shape[0]
    cols = []
    for t in range(len(ts)):
        j0, nd = ts[t], dt[t]
        nidx = ks[j0, 1] - ks[j0, 0]
        pt = int(np.prod([X[j0 + j].shape[1] for j in range(nd)]))
        Xt = np.zeros((n, pt))
        for q in range(nidx):
            M = None
            for j in range(nd):
                Mj = X[j0 + j][k[:, ks[j0 + j, 0] + q], :]
                M = Mj if M is None else np.einsum("ia,ib->iab", M, Mj).reshape(n, -1)
            Xt += M
        if nd > 1 and qc[t] > 0:
            Z = (np.eye(pt) - np.outer(v[t], v[t]))[:, 1:]
            Xt = Xt @ Z
        elif nd > 1 and qc[t] < 0:
            M = int(v[t][0])
            Z = np.ones((1, 1))
            pp = pt
            for i in range(M):
                mi = int(v[t][i + 1])
                Z = np.kron(Z, _stz(mi))
                pp //= mi
            Z = np.kron(Z, np.eye(pp))
            Xt = Xt @ Z
        cols.append(Xt)
    return np.hstack(cols)


@pytest.fixture(scope="module")
def prob():
    P = _problem()
    P["Xf"] = _dense_independent(P)
    return P


def test_dense_builders_agree(prob):
    Xd = K.discrete_dense(prob["X"], prob["k"], prob["ks"], prob["ts"], prob["dt"], prob["v"],
                          prob["qc"])
    assert _rel(Xd, prob["Xf"]) < 1e-14


@pytest.mark.parametrize("nthreads", [1, 4])
def test_xwxd_vs_dense(prob, nthreads):
    P = prob
    w = P["rng"].uniform(0.1, 2, P["n"])
    Xf = P["Xf"]
    got = K.xwxd(P["X"], w, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], nthreads=nthreads)
    assert _rel(got, Xf.T @ (w[:, None] * Xf)) < 1e-12


def _with_intercept(P):
    """P with a leading one-row marginal (the intercept of a discrete bam fit)."""
    n = P["n"]
    k = np.asfortranarray(np.column_stack([np.zeros(n, dtype=np.int32), P["k"]]))
    return dict(P, X=[np.ones((1, 1))] + list(P["X"]), k=k, ks=np.vstack([[0, 1], P["ks"] + 1]),
                ts=np.concatenate([[0], P["ts"] + 1]), dt=np.concatenate([[1], P["dt"]]),
                v=[None] + list(P["v"]), qc=np.concatenate([[0], P["qc"]]))


@pytest.mark.parametrize("nthreads", [1, 3])
def test_xwxd_xwyd_intercept_vs_dense(nthreads):
    # diagonal blocks and intercept blocks share weight sums from one pass over the rows
    P = _with_intercept(_problem(seed=7, n=20000, big=False))
    Xf = _dense_independent(P)
    assert np.all(Xf[:, 0] == 1)
    rng = np.random.default_rng(8)
    w = rng.uniform(0.1, 2, P["n"])
    y = rng.normal(size=P["n"])
    args = (P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"])
    XWX = Xf.T @ (w[:, None] * Xf)
    assert _rel(K.xwxd(P["X"], w, *args, nthreads=nthreads), XWX) < 1e-12
    assert _rel(K.xwyd(P["X"], w, y, *args, nthreads=nthreads), Xf.T @ (w * y)) < 1e-12
    L = K._Layout(P["X"], *args)
    tci = L.term_coef_index(None)
    lt, rt = [0, 2, 3], [0, 1, 4]
    li = np.concatenate([tci[t] for t in lt])
    ri = np.concatenate([tci[t] for t in rt])
    got = K.xwxd(P["X"], w, *args, lt=lt, rt=rt, nthreads=nthreads)
    assert _rel(got, XWX[np.ix_(li, ri)]) < 1e-12


def test_xwxd_ar_vs_dense(prob):
    P = prob
    n = P["n"]
    w = P["rng"].uniform(0.1, 2, n)
    ar_start = np.zeros(n, dtype=bool)
    ar_start[[0, 200, 401]] = True
    ar = K.ar1_weights(n, 0.55, ar_start)
    # explicit root R (lower bidiagonal) from the rwMatrix description
    Rm = K.rw_matrix(ar[0], ar[1], ar[2], np.eye(n))
    Wf = np.sqrt(w)[:, None] * (Rm.T @ Rm) * np.sqrt(w)[None, :]
    Xf = P["Xf"]
    got = K.xwxd(P["X"], w, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], ar_stop=ar[0],
                 ar_row=ar[1], ar_w=ar[2])
    assert _rel(got, Xf.T @ Wf @ Xf) < 1e-12
    y = P["rng"].normal(size=n)
    got = K.xwyd(P["X"], w, y, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], ar_stop=ar[0],
                 ar_row=ar[1], ar_w=ar[2])
    assert _rel(got, Xf.T @ Wf @ y) < 1e-12


@pytest.mark.parametrize("nthreads", [1, 3])
def test_xbd_xwyd_vs_dense(prob, nthreads):
    P = prob
    Xf = P["Xf"]
    rng = P["rng"]
    beta = rng.normal(size=Xf.shape[1])
    got = K.xbd(P["X"], beta, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], nthreads=nthreads)
    assert _rel(got, Xf @ beta) < 1e-13
    B = rng.normal(size=(Xf.shape[1], 3))
    got = K.xbd(P["X"], B, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], nthreads=nthreads)
    assert _rel(got, Xf @ B) < 1e-13
    w = rng.uniform(0.1, 2, P["n"])
    y = rng.normal(size=P["n"])
    got = K.xwyd(P["X"], w, y, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], nthreads=nthreads)
    assert _rel(got, Xf.T @ (w * y)) < 1e-12
    Y = rng.normal(size=(P["n"], 2))
    got = K.xwyd(P["X"], w, Y, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], nthreads=nthreads)
    assert _rel(got, Xf.T @ (w[:, None] * Y)) < 1e-12


def test_drop_and_subsets(prob):
    P = prob
    Xf = P["Xf"]
    rng = P["rng"]
    L = K._Layout(P["X"], P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"])
    tci = L.term_coef_index(None)
    drop = np.array([0, 7, 30])
    w = rng.uniform(0.1, 2, P["n"])
    Xd = np.delete(Xf, drop, axis=1)
    got = K.xwxd(P["X"], w, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], drop=drop)
    assert _rel(got, Xd.T @ (w[:, None] * Xd)) < 1e-12
    beta = rng.normal(size=Xd.shape[1])
    got = K.xbd(P["X"], beta, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], drop=drop)
    assert _rel(got, Xd @ beta) < 1e-13
    lt, rt = [1, 3, 4], [0, 1, 5]
    Xl = Xf[:, np.concatenate([tci[t] for t in lt])]
    Xr = Xf[:, np.concatenate([tci[t] for t in rt])]
    got = K.xwxd(P["X"], w, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], lt=lt, rt=rt)
    assert _rel(got, Xl.T @ (w[:, None] * Xr)) < 1e-12
    got = K.xwxd(P["X"], w, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], lt=lt)
    assert _rel(got, Xl.T @ (w[:, None] * Xl)) < 1e-12
    p = Xf.shape[1]
    V = rng.normal(size=(p, p))
    V = V @ V.T / p
    got = K.diagxvxd(P["X"], V, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"])
    assert _rel(got, np.sum((Xf @ V) * Xf, axis=1)) < 1e-12
    lpi = np.concatenate([tci[t] for t in lt])
    rpi = np.concatenate([tci[t] for t in rt])
    got = K.diagxvxd(P["X"], V, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"], lt=lt, rt=rt)
    assert _rel(got, np.sum((Xl @ V[np.ix_(lpi, rpi)]) * Xr, axis=1)) < 1e-12
    i = rng.integers(0, P["n"], 50)
    j = rng.integers(0, P["n"], 50)
    got = K.ijxvxd(i, j, P["X"], V, P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"])
    assert _rel(got, np.sum((Xf[i] @ V) * Xf[j], axis=1)) < 1e-12


def test_design_container(prob):
    P = prob
    dd = K.DiscreteDesign(P["X"], P["k"], P["ks"], P["ts"], P["dt"], P["v"], P["qc"])
    assert dd.n == P["n"] and dd.p == P["Xf"].shape[1]
    w = np.ones(P["n"])
    assert _rel(dd.xwxd(w), P["Xf"].T @ P["Xf"]) < 1e-12
    assert _rel(dd.dense(), P["Xf"]) < 1e-14


@pytest.mark.parity
def test_mgcv_fixture():
    fx = load_fixture("discrete_kernels")
    X = fx["X"]
    k = fx["k"].astype(np.int32)
    args = (k, fx["ks"].astype(int), fx["ts"].astype(int), fx["dt"].astype(int), fx["v"],
            fx["qc"].astype(int))
    lpip = [np.asarray(a, dtype=int) for a in fx["lpip"]]
    w, y, beta, V = fx["w"], fx["y"], fx["beta"], fx["V"]
    drop = fx["drop"].astype(int)
    ar = dict(ar_stop=fx["ar_stop"].astype(int), ar_row=fx["ar_row"].astype(int), ar_w=fx["ar_w"])
    tol = 1e-12
    assert _rel(K.xwxd(X, w, *args, lpip=lpip), fx["XWX"]) < tol
    assert _rel(K.xwxd(X, w, *args, drop=drop, lpip=lpip), fx["XWX_drop"]) < tol
    assert _rel(K.xwxd(X, w, *args, lpip=lpip, **ar), fx["XWX_ar"]) < tol
    assert _rel(K.xwxd(X, w, *args, lt=[1, 3, 5], lpip=lpip), fx["XWX_lt"]) < tol
    assert _rel(K.xwxd(X, w, *args, lt=[0, 3], rt=[1, 2, 5], lpip=lpip), fx["XWX_ltrt"]) < tol
    assert _rel(K.xwyd(X, w, y, *args, lpip=lpip), fx["XWy"]) < tol
    assert _rel(K.xwyd(X, w, y, *args, drop=drop, lpip=lpip), fx["XWy_drop"]) < tol
    assert _rel(K.xwyd(X, w, y, *args, lpip=lpip, **ar), fx["XWy_ar"]) < tol
    assert _rel(K.xwyd(X, w, y, *args, lt=[1, 3], lpip=lpip), fx["XWy_lt"]) < tol
    assert _rel(K.xbd(X, beta, *args, lpip=lpip), fx["Xb"]) < tol
    assert _rel(K.xbd(X, np.delete(beta, drop), *args, drop=drop, lpip=lpip), fx["Xb_drop"]) < tol
    assert _rel(K.xbd(X, beta, *args, lt=[1, 3, 5], lpip=lpip), fx["Xb_lt"]) < tol
    assert _rel(K.diagxvxd(X, V, *args, lpip=lpip), fx["dg"]) < tol
    assert _rel(K.diagxvxd(X, V, *args, lt=[0, 1], rt=[1, 3], lpip=lpip), fx["dg_ltrt"]) < tol


def _big_problem(n, seed=1):
    rng = np.random.default_rng(seed)
    X = [rng.uniform(size=(1000, 10)), rng.uniform(size=(1000, 10)),
         rng.uniform(size=(1000, 5)), rng.uniform(size=(1000, 5)), np.eye(200)]
    k = np.asfortranarray(np.column_stack([
        rng.integers(0, 1000, n), rng.integers(0, 1000, n), rng.integers(0, 200, n)
    ]).astype(np.int32))
    ks = np.array([(0, 1), (1, 2), (0, 1), (1, 2), (2, 3)])
    ts = np.array([0, 1, 2, 4])
    dt = np.array([1, 1, 2, 1])
    v = [None, None, _householder(rng.uniform(0.1, 1, 25)), None]
    qc = np.array([0, 0, 1, 0])
    return X, k, ks, ts, dt, v, qc, rng


@pytest.mark.slow
@pytest.mark.bench
def test_timing_large(capsys):
    n = 1_000_000
    X, k, ks, ts, dt, v, qc, rng = _big_problem(n)
    w = rng.uniform(0.5, 1.5, n)
    y = rng.normal(size=n)
    L = K._Layout(X, k, ks, ts, dt, v, qc)
    p = int(L.tps[-1])
    beta = rng.normal(size=p)
    # warm up compilation
    K.xwxd(X, w[:1000], k[:1000], ks, ts, dt, v, qc)
    out = {}
    for nt in (1, 8):
        t0 = time.perf_counter()
        A = K.xwxd(X, w, k, ks, ts, dt, v, qc, nthreads=nt)
        t1 = time.perf_counter()
        b = K.xwyd(X, w, y, k, ks, ts, dt, v, qc, nthreads=nt)
        t2 = time.perf_counter()
        f = K.xbd(X, beta, k, ks, ts, dt, v, qc, nthreads=nt)
        t3 = time.perf_counter()
        out[nt] = (t1 - t0, t2 - t1, t3 - t2)
        assert A.shape == (p, p) and b.shape == (p,) and f.shape == (n,)
    with capsys.disabled():
        for nt, (a, b, c) in out.items():
            print(f"\nn=1e6 p={p} nthreads={nt}: XWXd {a:.3f}s XWyd {b:.3f}s Xbd {c:.3f}s")
