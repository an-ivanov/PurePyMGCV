"""Thread handling and the parallel kernels.

``nthreads`` sets the Numba thread count for the whole of ``gam()`` and ``bam()``;
``predict()`` uses all cores unless given ``nthreads``. Kernels whose arithmetic does not
depend on how rows are split (thin plate basis rows, family functions of n-vectors) must
give identical results for any thread count, and so must ``predict()``; chunked ``bam()``
with ``nthreads > 1`` accumulates the QR in parallel as mgcv does with a cluster, so it
must agree with the serial fit to rounding error.
"""

from __future__ import annotations

import subprocess
import sys
import threading

import numba
import numpy as np
import pandas as pd
import pytest
from threadpoolctl import threadpool_limits

import purepymgcv as mg
from purepymgcv import _threads
from purepymgcv._threads import numba_threads, thread_count
from purepymgcv.bamfit import kernels as dk
from purepymgcv.bamfit.discrete_fit import _RowChunks, _working_zw
from purepymgcv.bamfit.driver import _parallel_nodes, _thread_blocks
from purepymgcv.families import glm
from purepymgcv.smooths import tprs


def _expected_threads(n):
    return min(n, numba.config.NUMBA_NUM_THREADS)


# ------------------------------------------------------------------ thin plate kernel


def _tps_problem(d, m, n=300, nu=150, k=12, seed=0):
    rng = np.random.default_rng(seed)
    m = tprs.default_m(d, m)
    M = tprs.null_space_dimension(d, m)
    pin = tprs.tps_poly_powers(M, m, d)
    Xu = rng.uniform(-1, 1, (nu, d))
    x = rng.uniform(-1, 1, (n, d))
    x[:3] = Xu[:3]  # zero distances
    UZ = rng.normal(size=(nu + M, k))
    return x, Xu, UZ, pin, m, tprs.eta_const(m, d)


@pytest.mark.parametrize("d,m", [(1, 1), (1, 2), (1, 3), (2, 2), (3, 2)])
def test_tps_predict_independent_of_blocking_and_threads(d, m):
    x, Xu, UZ, pin, m, eta0 = _tps_problem(d, m)
    with numba_threads(1):
        X1 = tprs.tps_predict(x, Xu, UZ, pin, m, eta0)
    with numba_threads(4):
        X4 = tprs.tps_predict(x, Xu, UZ, pin, m, eta0)
    assert np.array_equal(X1, X4)
    rows = np.vstack([tprs.tps_predict(x[i:i + 1], Xu, UZ, pin, m, eta0)
                      for i in range(0, x.shape[0], 37)])
    assert np.array_equal(rows, X1[::37])
    # basis values b_j(x_i), then sum_j b_j(x_i) UZ[j, c] in the order j = 0, 1, ...
    nu = Xu.shape[0]
    for i in (0, 1, 150, 299):
        b = [tprs.fast_eta(m, d, float(np.sum((Xu[j] - x[i]) ** 2)), eta0) for j in range(nu)]
        for l in range(pin.shape[0]):
            v = 1.0
            for dd in range(d):
                for _ in range(pin[l, dd]):
                    v *= x[i, dd]
            b.append(v)
        for c in range(UZ.shape[1]):
            acc = 0.0
            for j, bj in enumerate(b):
                acc += bj * UZ[j, c]
            assert X1[i, c] == acc


def test_tps_predict_empty():
    x, Xu, UZ, pin, m, eta0 = _tps_problem(1, 2)
    assert tprs.tps_predict(x[:0], Xu, UZ, pin, m, eta0).shape == (0, UZ.shape[1])


# ------------------------------------------------------------------ nthreads semantics


def _data(n=3000, seed=1):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({"x0": rng.uniform(size=n), "x1": rng.uniform(size=n),
                      "fac": pd.Categorical(rng.integers(0, 5, n))})
    eta = np.sin(6 * d.x0) + d.x1 ** 2 + 0.2 * d.fac.cat.codes
    d["y"] = eta + rng.normal(scale=0.4, size=n)
    d["yp"] = rng.poisson(np.exp(eta / 2)).astype(float)
    return d


def test_thread_count():
    assert thread_count(None) == 1
    assert thread_count(0) == 1
    assert thread_count(3) == 3
    assert thread_count([4, 1]) == 4
    assert thread_count(float("nan")) == 1


def test_nthreads_sets_numba_threads(monkeypatch):
    seen = []
    orig = tprs.tps_predict

    def spy(*args):
        seen.append(numba.get_num_threads())
        return orig(*args)

    monkeypatch.setattr(tprs, "tps_predict", spy)
    d = _data()
    before = numba.get_num_threads()
    m1 = mg.gam("y ~ s(x0) + s(x1)", data=d, method="REML")
    assert seen and set(seen) == {1}
    seen.clear()
    m2 = mg.gam("y ~ s(x0) + s(x1)", data=d, method="REML", nthreads=2)
    assert set(seen) == {_expected_threads(2)}
    assert numba.get_num_threads() == before
    np.testing.assert_allclose(m1.coefficients, m2.coefficients, rtol=1e-8, atol=1e-10)
    seen.clear()
    m1.predict(d.head(50))  # all cores by default
    assert set(seen) == {numba.config.NUMBA_NUM_THREADS}
    seen.clear()
    m1.predict(d.head(50), nthreads=3)
    assert set(seen) == {_expected_threads(3)}
    seen.clear()
    m1.predict(d.head(50), nthreads=1)
    assert set(seen) == {1}
    seen.clear()
    # cache_mb=0: bam()'s final linear predictor comes from predict_gam, on the fit's nthreads
    b = mg.bam("y ~ s(x0) + s(x1)", data=d, nthreads=2, cache_mb=0)
    assert set(seen) == {_expected_threads(2)}
    seen.clear()
    b.predict(d.head(50))
    assert set(seen) == {numba.config.NUMBA_NUM_THREADS}
    assert numba.get_num_threads() == before


def _same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        return all(_same(a[k], b[k]) for k in a)
    return np.array_equal(np.asarray(a), np.asarray(b))


def test_predict_same_for_any_thread_count():
    d = _data(n=3000, seed=7)
    nd = _data(n=7001, seed=8)
    m = mg.gam("y ~ fac + s(x0) + s(x1, bs='cr') + te(x0, x1, k=4)", data=d, method="REML")
    b = mg.bam("y ~ s(x0) + s(x1) + s(fac, bs='re')", data=d, discrete=True)
    cases = [(m, dict(se_fit=True)), (m, dict(se_fit=True, block_size=3000)),
             (m, dict(type="terms", se_fit=True, block_size=3000)),
             (m, dict(type="iterms", se_fit=True)), (m, dict(type="response", se_fit=0.9)),
             (m, dict(type="lpmatrix")), (b, dict(se_fit=True)), (b, dict(type="terms", se_fit=True))]
    for model, kw in cases:
        with threadpool_limits(limits=1, user_api="blas"):
            ref = model.predict(nd, nthreads=1, **kw)
        with threadpool_limits(limits=4, user_api="blas"):  # predict uses one BLAS thread anyway
            for nt in (None, 3):
                assert _same(model.predict(nd, nthreads=nt, **kw), ref), (kw, nt)


# ------------------------------------------------------------------ chunked bam threads


@pytest.mark.parametrize("n,chunk,T,rho", [(100000, 10000, 8, 0.0), (100003, 7000, 3, 0.0),
                                           (100003, 7000, 3, 0.5), (25000, 10000, 4, 0.3)])
def test_thread_blocks_cover_rows(n, chunk, T, rho):
    tb = _thread_blocks(n, chunk, T, rho)
    assert len(tb) == T
    covered = np.zeros(n, dtype=np.int64)
    for i, blocks in enumerate(tb):
        for b, (s, e) in enumerate(blocks):
            assert 0 <= s < e <= n and e - s <= chunk + 1
            first_of_node = b == 0
            covered[s:e] += 1
            if rho != 0 and not (i == 0 and first_of_node):
                covered[s] -= 1  # the AR1 overlap row is dropped after the transform
    assert np.all(covered == 1)


def test_parallel_nodes():
    assert _parallel_nodes(5000, 30, 10000, 8) == 1  # one block
    assert _parallel_nodes(100000, 30, 10000, 8) == 8
    assert _parallel_nodes(20000, 5000, 10000, 8) == 4  # >= p rows per node


@pytest.mark.parametrize("kw", [
    dict(formula="y ~ fac + s(x0) + s(x1, bs='cr')"),
    dict(formula="y ~ s(x0) + s(x1)", rho=0.4, AR_start="ar"),
    dict(formula="y ~ s(x0) + s(x1, bs='cr')", use_chol=True),
    dict(formula="yp ~ fac + s(x0) + s(x1)", family=mg.poisson()),
    dict(formula="yp ~ s(x0) + s(x1)", family=mg.poisson(), cache_mb=0),
])
def test_chunked_bam_threads_match_serial(kw):
    d = _data(n=24000, seed=3)
    kw = dict(kw)
    form = kw.pop("formula")
    if kw.get("AR_start") == "ar":
        ar = np.zeros(d.shape[0], dtype=bool)
        ar[::5000] = True
        kw["AR_start"] = ar
    m1 = mg.bam(form, data=d, chunk_size=3000, nthreads=1, **kw)
    m4 = mg.bam(form, data=d, chunk_size=3000, nthreads=4, **kw)
    np.testing.assert_allclose(m4.coefficients, m1.coefficients, rtol=1e-8,
                               atol=1e-10 * np.abs(m1.coefficients).max())
    np.testing.assert_allclose(m4.linear_predictors, m1.linear_predictors, rtol=1e-9, atol=1e-10)
    assert m4.gcv_ubre == pytest.approx(m1.gcv_ubre, rel=1e-10)
    np.testing.assert_allclose(np.log(m4.sp), np.log(m1.sp), atol=1e-6)


def test_chunked_bam_cached_linear_predictor():
    d = _data(n=24000, seed=4)
    for fam, form in ((mg.gaussian(), "y ~ fac + s(x0) + s(x1)"),
                      (mg.poisson(), "yp ~ fac + s(x0) + s(x1)")):
        m = mg.bam(form, data=d, family=fam, chunk_size=3000)
        m0 = mg.bam(form, data=d, family=fam, chunk_size=3000, cache_mb=0)
        assert np.array_equal(m.coefficients, m0.coefficients)
        assert np.array_equal(m.linear_predictors, m0.linear_predictors)


# ------------------------------------------------------------------ family functions


def test_row_chunks_match_whole_vectors():
    rng = np.random.default_rng(5)
    n = 300000
    rows = _RowChunks(n, 4)
    assert len(rows.bounds) == 4
    try:
        for fam in (mg.poisson(), mg.binomial(), mg.Gamma(link="log"), mg.gaussian()):
            eta = rng.normal(size=n) * 0.5
            mu = fam.linkinv(eta)
            y = np.clip(mu + rng.normal(scale=0.1, size=n), 1e-3, None)
            if fam.family == "binomial":
                y = (rng.uniform(size=n) < mu).astype(float)
            w = rng.uniform(0.5, 2, n)
            off = rng.normal(scale=0.1, size=n)
            assert np.array_equal(rows.map(fam.linkinv, eta), fam.linkinv(eta))
            assert float(np.sum(rows.map(fam.dev_resids, y, mu, w))) == \
                float(np.sum(fam.dev_resids(y, mu, w)))
            z1, w1 = rows.map(lambda *a, f=fam: _working_zw(f, *a), eta, off, y, mu, w, nout=2)
            z0, w0 = _working_zw(fam, eta, off, y, mu, w)
            assert np.array_equal(z1, z0) and np.array_equal(w1, w0)
    finally:
        rows.close()


def _y_log_y(y, mu):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(y != 0, y * np.log(np.where(y != 0, y, 1.0) / mu), 0.0)


def test_deviance_kernels_match_vectorized_formulae():
    rng = np.random.default_rng(6)
    n = 2000
    mu = np.exp(rng.normal(size=n))
    y = rng.poisson(mu).astype(float)
    wt = rng.uniform(0, 2, n)
    mu[:4] = [0.0, np.inf, np.nan, 1e-300]
    y[:5] = [1.0, 2.0, 1.0, 3.0, np.nan]

    def pois(y, mu, wt):
        y, mu, wt = (np.asarray(a, dtype=float) for a in (y, mu, wt))
        r = mu * wt
        with np.errstate(divide="ignore", invalid="ignore"):
            r = np.where(y > 0, wt * (y * np.log(np.where(y > 0, y, 1.0) / mu) - (y - mu)), r)
        return 2 * r

    def binom(y, mu, wt):
        y, mu, wt = (np.asarray(a, dtype=float) for a in (y, mu, wt))
        return 2 * wt * (_y_log_y(y, mu) + _y_log_y(1 - y, 1 - mu))

    with np.errstate(all="ignore"):
        for args in ((y, mu, wt), (y, 2.5, wt), (y, mu, 1.0), (3.0, 2.0, 1.0)):
            got = glm._poisson_dev_resids(*args)
            assert np.array_equal(got, pois(*args), equal_nan=True)
            assert np.shape(got) == np.shape(pois(*args))
        p = 1 / (1 + np.exp(-rng.normal(size=n) * 3))
        yb = (rng.uniform(size=n) < p).astype(float)
        yb[:2] = [0.3, 1.0]
        p[:3] = [1.0, 1.0, 0.0]
        for args in ((yb, p, wt), (yb, 0.4, wt), (1.0, 0.3, 2.0),
                     (np.column_stack([yb, yb]), p[:, None], 1.0)):
            got = glm._binomial_dev_resids(*args)
            assert np.array_equal(got, binom(*args), equal_nan=True)
            assert np.shape(got) == np.shape(binom(*args))



# ------------------------------------------------------------------ BLAS limits across threads


def _blas_now():
    from threadpoolctl import threadpool_info

    return {i["num_threads"] for i in threadpool_info() if i["user_api"] == "blas"}


@pytest.fixture
def blas_base():
    """BLAS at 3 threads (or as many as allowed), with no thread holding threadpoolctl's
    control of it, as in a program that does not use threadpoolctl; restored afterwards."""
    from threadpoolctl import ThreadpoolController

    if not _blas_now():
        pytest.skip("no BLAS library threadpoolctl can control")
    limiter = ThreadpoolController().limit(limits=3, user_api="blas")
    _threads._let_go(force=False)
    try:
        if _blas_now() == {1}:
            pytest.skip("BLAS allows one thread only")
        yield _blas_now()
    finally:
        limiter.restore_original_limits()
        _threads._let_go(force=False)


def _run(*fns):
    threads = [threading.Thread(target=f) for f in fns]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)


def test_blas_limit_held_until_every_thread_is_done(blas_base):
    """OpenBLAS's thread count is process wide: one thread leaving its single-threaded
    section must not lift the limit while another thread is still inside one."""
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def a():
        with _threads.blas_threads(1):
            a_in.set()
            b_in.wait(10)
        a_out.set()

    def b():
        a_in.wait(10)
        with _threads.blas_threads(1):
            b_in.set()
            a_out.wait(10)
            seen["b, after a left"] = _blas_now()

    _run(a, b)
    assert seen["b, after a left"] == {1}
    assert _blas_now() == blas_base
    with _threads.blas_threads(1):  # nested in one thread: the innermost limit
        assert _blas_now() == {1}
        with _threads.blas_threads(2):  # as fit_threads(2) inside gam()
            assert _blas_now() == {2}
            with _threads.blas_threads(1):
                assert _blas_now() == {1}
            assert _blas_now() == {2}
        assert _blas_now() == {1}
    assert _blas_now() == blas_base


def test_blas_limit_leaves_another_threads_limit(blas_base):
    """A limit another thread holds through threadpoolctl (a library such as scikit-learn)
    stays in force during a PurePyMGCV call in another thread, a library's limit set while
    PurePyMGCV's is on is ignored (threadpoolctl obeys one thread at a time), and
    in both orders the setting from before comes back."""
    if any(c.internal_api != "openblas" for c in _threads._blas_libs()[0]):
        pytest.skip("threadpoolctl obeys one thread at a time for OpenBLAS only")
    seen = {}
    lib_in, ours_in, lib_out = threading.Event(), threading.Event(), threading.Event()

    def library():
        with threadpool_limits(limits=2, user_api="blas"):
            lib_in.set()
            ours_in.wait(10)
        lib_out.set()

    def ours():
        lib_in.wait(10)
        with _threads.blas_threads(1):
            seen["ours, library first"] = _blas_now()
            ours_in.set()
            lib_out.wait(10)

    _run(library, ours)
    assert seen["ours, library first"] == {2}
    assert _blas_now() == blas_base
    ours_in, lib_out = threading.Event(), threading.Event()

    def ours_first():
        with _threads.blas_threads(1):
            ours_in.set()
            lib_out.wait(10)
            seen["ours, after the library"] = _blas_now()

    def library_second():
        ours_in.wait(10)
        with threadpool_limits(limits=2, user_api="blas"):
            seen["library, ours first"] = _blas_now()
        lib_out.set()

    _run(ours_first, library_second)
    assert seen["library, ours first"] == {1}
    assert seen["ours, after the library"] == {1}
    assert _blas_now() == blas_base


def test_limit_blas_option(blas_base):
    from purepymgcv._options import mgcv_options

    with mgcv_options(limit_blas=False), _threads.blas_threads(1):
        assert _blas_now() == blas_base  # PurePyMGCV leaves BLAS alone
    with _threads.blas_threads(1):
        assert _blas_now() == {1}
    assert _blas_now() == blas_base


def test_blas_libs_limited_per_thread(monkeypatch):
    """threadpoolctl limits MKL (MKL_Set_Num_Threads_Local) and OpenBLAS built with OpenMP
    per thread; OpenBLAS's pthreads build (numpy's and scipy's wheels) is limited for the
    whole process."""
    from types import SimpleNamespace

    libs = [SimpleNamespace(user_api="blas", internal_api="openblas", threading_layer="pthreads"),
            SimpleNamespace(user_api="blas", internal_api="openblas", threading_layer="openmp"),
            SimpleNamespace(user_api="blas", internal_api="mkl", threading_layer="intel"),
            SimpleNamespace(user_api="openmp", internal_api="openmp", threading_layer=None)]
    monkeypatch.setattr(_threads, "_controller", lambda: SimpleNamespace(lib_controllers=libs))
    assert _threads._blas_libs.__wrapped__() == ((libs[0],), (libs[1], libs[2]))


class _PerThreadBlas:
    """Stands in for a BLAS library that threadpoolctl limits per thread (MKL, OpenBLAS
    built with OpenMP), recording who set what."""

    user_api = "blas"
    internal_api = "mkl"

    def __init__(self, default=8):
        self.default = default
        self._local = threading.local()
        self.sets = []  # (thread, limit)

    def get_num_threads(self):
        return getattr(self._local, "n", self.default)

    def set_num_threads(self, n):
        self.sets.append((threading.current_thread(), n))
        self._local.n = n


@pytest.fixture
def per_thread_blas(monkeypatch):
    lib = _PerThreadBlas()
    monkeypatch.setattr(_threads, "_blas_libs", lambda: ((), (lib,)))
    return lib


def test_per_thread_blas_limit(per_thread_blas):
    """A per-thread limit reaches only the thread that sets it: concurrent calls set and
    restore their own, and the threads of worker_pool set theirs."""
    from purepymgcv._options import mgcv_options

    lib = per_thread_blas
    a_in, b_in, a_out = threading.Event(), threading.Event(), threading.Event()
    seen = {}

    def a():
        with _threads.blas_threads(1):
            seen["a"] = lib.get_num_threads()
            a_in.set()
            b_in.wait(10)
        seen["a after"] = lib.get_num_threads()
        a_out.set()

    def b():
        a_in.wait(10)
        with _threads.blas_threads(1):
            b_in.set()
            a_out.wait(10)
            seen["b, after a left"] = lib.get_num_threads()
        seen["b after"] = lib.get_num_threads()

    _run(a, b)
    assert seen == {"a": 1, "a after": 8, "b, after a left": 1, "b after": 8}
    with _threads.blas_threads(1), _threads.worker_pool(2) as pool:
        assert set(pool.map(lambda _: lib.get_num_threads(), range(8))) == {1}
    with mgcv_options(limit_blas=False), _threads.blas_threads(1), _threads.worker_pool(2) as pool:
        assert lib.get_num_threads() == 8
        assert set(pool.map(lambda _: lib.get_num_threads(), range(8))) == {8}
    assert lib.get_num_threads() == 8


def test_pool_threads_limit_per_thread_blas(per_thread_blas):
    """predict()'s, chunked bam()'s and discrete bam()'s thread pools run BLAS, which a
    per-thread limit set by the calling thread does not reach: their threads set it."""
    lib = per_thread_blas
    me = threading.current_thread()
    d = _data(n=24000, seed=3)
    m = mg.gam("y ~ s(x0) + s(x1)", data=d.head(2000))
    runs = {
        "predict": lambda: m.predict(d, se_fit=True, nthreads=2),
        "chunked bam": lambda: mg.bam("y ~ s(x0) + s(x1)", data=d, chunk_size=3000, nthreads=2),
        "discrete bam": lambda: mg.bam("y ~ s(x0) + s(x1) + s(fac, bs='re')", data=d,
                                       discrete=True, nthreads=2),
    }
    for name, run in runs.items():
        lib.sets.clear()
        run()
        assert {n for t, n in lib.sets if t is not me} == {1}, name
        assert lib.get_num_threads() == 8


# ------------------------------------------------------------------ Numba threading layer


def test_parallel_kernel_serial_version_is_identical():
    rng = np.random.default_rng(9)
    n, mj = 50000, 37
    y = rng.normal(size=n)
    k = rng.integers(0, mj, size=(n, 2)).astype(np.int32)
    assert np.array_equal(dk._acc_single.parallel(y, k, 0, 2, mj, 8),
                          dk._acc_single.serial(y, k, 0, 2, mj, 8))
    Xu = rng.uniform(size=(300, 2))
    assert np.array_equal(tprs.tpsE.parallel(Xu, 2, 2), tprs.tpsE.serial(Xu, 2, 2))
    # Numba's on-disk cache must keep the two compilations apart: it keys them by name
    assert tprs.tpsE.serial.py_func.__qualname__ == "tpsE_serial"
    assert tprs.tpsE.parallel.py_func.__qualname__ == "tpsE"


def test_parallel_launch_rules(monkeypatch):
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("needs two Numba threads")
    with numba_threads(1), _threads.parallel_launch() as ok:
        assert not ok  # nthreads=1 never uses the threading layer

    def not_started():
        raise ValueError("Threading layer is not initialized.")

    monkeypatch.setattr(_threads, "_omp_forked", False)
    with numba_threads(2):
        monkeypatch.setattr(numba, "threading_layer", lambda: "tbb")
        with _threads.parallel_launch() as ok, _threads.parallel_launch() as ok2:
            assert ok and ok2  # thread safe: no lock
        for layer in (lambda: "workqueue", not_started):
            monkeypatch.setattr(numba, "threading_layer", layer)
            with _threads.parallel_launch() as ok:
                assert ok
                with _threads.parallel_launch() as ok2:  # as from a second thread
                    assert not ok2
            with _threads.parallel_launch() as ok:
                assert ok  # released
        monkeypatch.setattr(numba, "threading_layer", lambda: "omp")
        monkeypatch.setattr(_threads, "_omp_forked", True)
        with _threads.parallel_launch() as ok:
            assert not ok


@pytest.mark.parametrize("layer,platform,forked", [("omp", "linux", True), ("omp", "darwin", False),
                                                   ("tbb", "linux", False),
                                                   ("workqueue", "linux", False)])
def test_after_fork_flags_gnu_openmp(monkeypatch, layer, platform, forked):
    monkeypatch.setattr(_threads, "_omp_forked", False)
    monkeypatch.setattr(_threads, "_launch_lock", _threads._launch_lock)
    monkeypatch.setattr(numba, "threading_layer", lambda: layer)
    monkeypatch.setattr(sys, "platform", platform)
    _threads._after_fork_in_child()
    assert _threads._omp_forked is forked


_LAYER_SCRIPT = r"""
import os, sys
os.environ["NUMBA_THREADING_LAYER"] = sys.argv[1]
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import numpy as np, pandas as pd, numba
import purepymgcv as mg

rng = np.random.default_rng(2)
d = pd.DataFrame({"x0": rng.uniform(size=6000), "x1": rng.uniform(size=6000)})
d["y"] = np.sin(6 * d.x0) + d.x1 + rng.normal(size=6000)
nd = pd.concat([d] * 8, ignore_index=True)
m = mg.gam("y ~ s(x0) + s(x1, bs='cr') + te(x0, x1, k=4)", data=d)
b = mg.bam("y ~ s(x0) + s(x1)", data=d, discrete=True, nthreads=2)
ref = m.predict(nd, se_fit=True, nthreads=1)
refb = b.predict(nd, se_fit=True, nthreads=1)
m.predict(d, nthreads=2)  # this process now runs parallel kernels

def task(i):
    if i == 0:  # thin plate setup with nthreads=1
        return float(mg.gam("y ~ s(x0)", data=d).gcv_ubre)
    if i == 1:  # discrete kernels on 2 threads
        return float(mg.bam("y ~ s(x0) + s(x1)", data=d, discrete=True, nthreads=2).gcv_ubre)
    p, q = m.predict(nd, se_fit=True), b.predict(nd, se_fit=True)  # all cores
    return all(np.array_equal(p[k], ref[k]) and np.array_equal(q[k], refb[k])
               for k in ("fit", "se_fit"))

if __name__ == "__main__":
    if sys.argv[2] == "fork":
        expected = [task(0), task(1), True, True]
        with ProcessPoolExecutor(2, mp_context=mp.get_context("fork")) as ex:
            got = list(ex.map(task, range(4)))
    else:
        expected = [True] * 8
        with ThreadPoolExecutor(4) as ex:
            got = list(ex.map(task, [2] * 8))
    assert got == expected, (got, expected)
    print("ok", numba.threading_layer())
"""


@pytest.mark.slow
@pytest.mark.parametrize("layer,mode", [("omp", "fork"), ("workqueue", "threads")])
def test_threading_layer_without_tbb(layer, mode):
    """Without TBB, Numba ended these processes: forked workers running parallel kernels
    after GNU OpenMP had started in the parent, and threads running parallel kernels at
    once under workqueue."""
    if layer == "omp":
        if not sys.platform.startswith("linux"):
            pytest.skip("the GNU OpenMP fork problem is Linux only")
        try:
            import numba.np.ufunc.omppool  # noqa: F401
        except ImportError:
            pytest.skip("no OpenMP threading layer")
    r = subprocess.run([sys.executable, "-c", _LAYER_SCRIPT, layer, mode], capture_output=True,
                       text=True, timeout=600)
    assert r.returncode == 0 and f"ok {layer}" in r.stdout, r.stdout + r.stderr
