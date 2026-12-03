"""Thread control for BLAS and Numba (mgcv's ``nthreads``).

``nthreads`` (default 1, as in mgcv) is the number of threads a whole ``gam()``
or ``bam()`` call may use: the parallel Numba kernels (basis evaluation, discrete
cross products) run on ``nthreads`` threads everywhere (:func:`numba_threads`), so
``nthreads=1`` is single threaded. ``predict()`` (and ``summary()`` and ``plot()``,
which call it) uses all cores unless given ``nthreads`` (:func:`max_threads`); its
results are the same for any thread count.

OpenBLAS defaults to one thread per core, which badly oversubscribes the thin
(n x p, small p) factorizations that dominate GAM fitting: a pivoted QR of a
20000 x 37 matrix is ~8x slower with 24 threads than with one. Fits therefore
run inside :func:`fit_threads`, which limits BLAS to ``nthreads``.

Everything else in ``gam()`` and ``bam()``, model setup included, runs with one
BLAS thread (:func:`blas_threads`, :func:`single_blas_thread`). Eigenvector-based
bases (``tp``, ``ts``, multi-dimensional ``tp``, ``fs``) depend on BLAS rounding,
which depends on the BLAS thread count, in R as well: their columns can flip
sign or rotate, and an ``fs`` smooth penalizes its null-space directions
separately, so its fitted model can change too. One thread makes results
independent of the machine's core count; R gives the same results when run with
``OPENBLAS_NUM_THREADS=1`` (how the parity fixtures are generated).

Numba runs ``prange`` kernels through a threading layer: TBB if installed, else
OpenMP, else its own ``workqueue``. Numba ends the process if a process forked after
GNU OpenMP had started (``multiprocessing``'s default on Linux before Python 3.14)
runs a parallel kernel, or if two threads run parallel kernels at once under
``workqueue``. Every parallel kernel therefore has a serial version, run instead
whenever :func:`parallel_launch` says so, with the same results; with one Numba
thread (``nthreads=1``) no kernel uses the threading layer.
"""

from __future__ import annotations

import functools
import os
import sys
import threading
import types
from contextlib import contextmanager

import numpy as np

__all__ = ["blas_threads", "fit_threads", "max_threads", "numba_threads", "parallel_kernel",
           "parallel_launch", "single_blas_thread", "thread_count", "worker_pool"]

# BLAS limits. OpenBLAS's pthreads build (numpy's and scipy's wheels) has one thread count
# for the whole process, which this module sets while its calls run:
# * Each thread asks for the limit of its innermost ``_blas_limit``; the most restrictive
#   request of all threads is in force while any thread asks, and the setting from before
#   comes back after the last one (so one thread's exit does not lift another's limit).
# * threadpoolctl (from 3.8, hence the requirement) lets only the thread that first set
#   OpenBLAS's limit change it, until that thread lets go. A limit that the calling thread
#   itself holds is replaced during the call and restored after it; a limit that another
#   thread holds (another library's, set first) is left in force. Control passes between
#   this module's own threads, and only while the setting is still the one this module
#   applied.
# * Only settings this module changed are restored, and only if nobody changed them since.
# * Libraries that threadpoolctl limits per thread (MKL, OpenBLAS built with OpenMP): each
#   calling thread sets and restores its own limit, and the threads of ``worker_pool`` set
#   theirs.
_state = threading.local()  # the limit this thread asks for (its innermost _blas_limit)
_blas_lock = threading.Lock()
_blas_requests: dict[int, int] = {}  # limit -> number of threads asking for it
_blas_orig: dict = {}  # library -> its thread count before this module changed it
_blas_applied = None  # the limit in force for this module's threads (None: no request)
_blas_owner = None  # the thread whose setting applied it (threadpoolctl's controlling one)


@functools.cache
def _controller():
    """threadpoolctl's controller of the loaded BLAS libraries, made once: making one scans
    the process's shared libraries (~1 ms, which ``threadpool_limits`` pays on every call).
    numpy's and scipy's BLAS are loaded when this package is imported, so it has them."""
    try:
        from threadpoolctl import ThreadpoolController
    except ImportError:  # pragma: no cover
        return None
    return ThreadpoolController()


@functools.cache
def _blas_libs():
    """threadpoolctl's BLAS library controllers: (process-wide limit, per-thread limit).
    threadpoolctl limits MKL with ``MKL_Set_Num_Threads_Local``, and OpenBLAS built with
    OpenMP through the calling thread's OpenMP setting."""
    controller = _controller()
    libs = [] if controller is None else [c for c in controller.lib_controllers
                                          if c.user_api == "blas"]
    per_thread = [c for c in libs
                  if c.internal_api == "mkl"
                  or (c.internal_api == "openblas"
                      and getattr(c, "threading_layer", None) == "openmp")]
    return tuple(c for c in libs if c not in per_thread), tuple(per_thread)


def _let_go(force: bool) -> None:
    """Give up threadpoolctl's control of OpenBLAS: this thread's, or (``force``) any."""
    import threadpoolctl

    clear = getattr(getattr(threadpoolctl, "OpenBLASController", None),
                    "clear_controlling_thread", None)
    if clear is not None:
        clear(force=force)


def _take_over_from_owner() -> None:
    """If another of this module's threads holds the control for it, and the libraries are
    still at its setting, let this thread take over (else whoever holds it keeps it)."""
    owner = _blas_owner
    if (owner is not None and owner is not threading.current_thread() and owner.is_alive()
            and all(lib.get_num_threads() == _blas_applied for lib in _blas_orig)):
        _let_go(force=True)


def _blas_set(limit) -> None:
    """Put the process-wide BLAS libraries at ``limit`` threads (caller holds _blas_lock)."""
    global _blas_applied, _blas_owner
    _take_over_from_owner()
    applied = False
    for lib in _blas_libs()[0]:
        before = lib.get_num_threads()
        lib.set_num_threads(limit)  # threadpoolctl ignores it if another thread controls
        if lib.get_num_threads() == limit:
            _blas_orig.setdefault(lib, before)
            applied = True
    if applied:
        _blas_owner = threading.current_thread()
    _blas_applied = limit


def _blas_restore() -> None:
    """Back to the settings from before this module changed them (caller holds _blas_lock)."""
    global _blas_applied, _blas_owner
    _take_over_from_owner()
    for lib, orig in _blas_orig.items():
        if lib.get_num_threads() == _blas_applied:  # unless someone changed it since
            lib.set_num_threads(orig)
    import threadpoolctl

    held = getattr(getattr(threadpoolctl, "CONTROLLING_THREAD_OWNERSHIP", None), "count", 0)
    if _blas_orig and not held:  # keep the control of a threadpoolctl block of this thread
        _let_go(force=False)
    _blas_orig.clear()
    _blas_applied = _blas_owner = None


def _blas_request(old, new) -> None:
    """This thread now asks for ``new`` BLAS threads instead of ``old`` (None: no limit)."""
    with _blas_lock:
        if old is not None:
            count = _blas_requests.get(old, 0) - 1
            if count > 0:
                _blas_requests[old] = count
            else:
                _blas_requests.pop(old, None)
        if new is not None:
            _blas_requests[new] = _blas_requests.get(new, 0) + 1
        limit = min(_blas_requests) if _blas_requests else None
        if limit is None:
            if _blas_applied is not None:
                _blas_restore()
        elif limit != _blas_applied or len(_blas_orig) < len(_blas_libs()[0]):
            _blas_set(limit)  # a change, or a retry where another thread's limit was in force


def _blas_retry(n: int) -> None:
    """Apply the limit ``n`` to libraries where another thread's limit was in force, if that
    thread has let go since."""
    if n == _blas_applied and len(_blas_orig) < len(_blas_libs()[0]):
        with _blas_lock:
            if n == _blas_applied:
                _blas_set(n)


@contextmanager
def _blas_limit(n: int):
    prev = getattr(_state, "blas", None)
    if prev == n:  # an enclosing call in this thread already asked for this limit
        _blas_retry(n)
        yield
        return
    from ._options import get_option

    shared, per_thread = _blas_libs() if get_option("limit_blas", True) else ((), ())
    if not shared and not per_thread:
        yield
        return
    _state.blas = n
    saved = [(lib, lib.get_num_threads()) for lib in per_thread]
    for lib, _ in saved:
        lib.set_num_threads(n)
    if shared:
        _blas_request(prev, n)
    try:
        yield
    finally:
        if shared:
            _blas_request(n, prev)
        for lib, v in saved:
            lib.set_num_threads(v)
        _state.blas = prev


@contextmanager
def blas_threads(n: int = 1):
    """Limit BLAS threads (Numba unchanged) for a block of work."""
    with _blas_limit(max(1, int(n))):
        yield


def single_blas_thread(fn):
    """Decorator: run ``fn`` with BLAS limited to one thread."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with _blas_limit(1):
            return fn(*args, **kwargs)

    return wrapper


def worker_pool(max_workers: int, numba_threads: int | None = None):
    """A thread pool for this package's parallel work, whose threads run BLAS on one
    thread. A process-wide BLAS limit (set by the calling thread, see ``_blas_limit``)
    reaches them already; a library limited per thread (see ``_blas_libs``) is limited in
    each new thread here, unless the ``limit_blas`` option is off. ``numba_threads``, if
    given, is each thread's Numba thread count (also per thread). Both settings end with
    the threads, when the pool shuts down."""
    from concurrent.futures import ThreadPoolExecutor

    from ._options import get_option

    per_thread = _blas_libs()[1] if get_option("limit_blas", True) else ()
    if not per_thread and numba_threads is None:
        return ThreadPoolExecutor(max_workers=max_workers)

    def init():
        for lib in per_thread:
            lib.set_num_threads(1)
        if numba_threads is not None:
            import numba

            numba.set_num_threads(numba_threads)

    return ThreadPoolExecutor(max_workers=max_workers, initializer=init)


def thread_count(nthreads) -> int:
    """mgcv's ``nthreads`` argument as a thread count (its first element if a vector)."""
    if nthreads is None:
        return 1
    try:
        n = int(np.atleast_1d(nthreads)[0])
    except (TypeError, ValueError, OverflowError):
        return 1
    return max(1, n)


def max_threads() -> int:
    """Numba's thread limit: the number of CPUs this process may run on, unless the
    ``NUMBA_NUM_THREADS`` environment variable sets it (``predict()``'s default)."""
    import numba

    return int(numba.config.NUMBA_NUM_THREADS)


@contextmanager
def numba_threads(nthreads=1):
    """Run parallel Numba kernels on ``nthreads`` threads (capped at Numba's maximum)
    for a block of work; the previous setting is restored afterwards."""
    import numba

    n = min(thread_count(nthreads), numba.config.NUMBA_NUM_THREADS)
    old = numba.get_num_threads()
    numba.set_num_threads(n)
    try:
        yield n
    finally:
        numba.set_num_threads(old)


@contextmanager
def fit_threads(nthreads: int = 1, blas_threads: int | None = None):
    """Limit BLAS threads (and set Numba's thread count) for a block of work."""
    nthreads = thread_count(nthreads)
    blas_n = nthreads if blas_threads is None else max(1, int(blas_threads))
    import numba

    old_nb = numba.get_num_threads()
    numba.set_num_threads(min(nthreads, numba.config.NUMBA_NUM_THREADS))
    try:
        with _blas_limit(blas_n):
            yield
    finally:
        numba.set_num_threads(old_nb)


# ----------------------------------------------------------- Numba's threading layer

_launch_lock = threading.Lock()  # one parallel kernel at a time without a thread-safe layer
_omp_forked = False  # this process was forked after GNU OpenMP had started


def _after_fork_in_child():
    global _launch_lock, _omp_forked, _blas_lock, _blas_applied, _blas_owner
    # Other threads of the parent do not exist here: drop their locks and requests.
    _launch_lock = threading.Lock()
    _blas_lock = threading.Lock()
    _blas_requests.clear()
    _blas_orig.clear()
    _blas_applied = _blas_owner = None
    numba = sys.modules.get("numba")
    if numba is None:
        return
    try:
        layer = numba.threading_layer()
    except ValueError:  # not started in the parent: this process can start its own
        return
    # GNU OpenMP (Linux) is not fork safe: Numba ends a forked process at its first
    # parallel kernel. TBB, the other OpenMP runtimes and workqueue are fork safe.
    if layer == "omp" and sys.platform.startswith("linux"):
        _omp_forked = True


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_in_child)


@contextmanager
def parallel_launch():
    """Whether this thread may run a parallel (``prange``) Numba kernel now, else the
    kernel's serial version must run. Never with one Numba thread, nor in a process
    forked after GNU OpenMP had started. Without a thread-safe layer (``workqueue``, or
    none started yet) one kernel runs at a time: a thread that finds another thread's
    kernel running computes serially rather than wait."""
    import numba

    if _omp_forked or numba.get_num_threads() < 2:
        yield False
        return
    try:
        threadsafe = numba.threading_layer() in ("tbb", "omp")
    except ValueError:  # none yet: the first parallel kernel starts one
        threadsafe = False
    if threadsafe:
        yield True
        return
    lock = _launch_lock
    if not lock.acquire(blocking=False):
        yield False
        return
    try:
        yield True
    finally:
        lock.release()


class ParallelKernel:
    """A Numba kernel written with ``prange`` (see :func:`parallel_kernel`), compiled
    in parallel and serially. In the serial version ``prange`` runs as ``range``; it is
    compiled from a renamed copy of the function because Numba's on-disk cache tells
    functions apart by name, not by compile options. A call runs the parallel version
    when :func:`parallel_launch` allows, else the serial one: the same arithmetic on the
    same blocks, so the results are identical."""

    def __init__(self, py_func):
        import numba

        self.parallel = numba.njit(cache=True, nogil=True, parallel=True)(py_func)
        name = py_func.__name__ + "_serial"
        qualname = py_func.__qualname__ + "_serial"
        code = py_func.__code__.replace(co_name=name, co_qualname=qualname)
        serial = types.FunctionType(code, py_func.__globals__, name, py_func.__defaults__,
                                    py_func.__closure__)
        serial.__qualname__ = qualname
        serial.__module__ = py_func.__module__
        self.serial = numba.njit(cache=True, nogil=True)(serial)
        functools.update_wrapper(self, py_func)

    def __call__(self, *args):
        with parallel_launch() as ok:
            return (self.parallel if ok else self.serial)(*args)


def parallel_kernel(py_func) -> ParallelKernel:
    """Decorator for ``prange`` kernels: see :class:`ParallelKernel`."""
    return ParallelKernel(py_func)
