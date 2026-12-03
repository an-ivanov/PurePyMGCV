"""R-compatible random number generation.

Ports the parts of R's ``RNG.c`` / ``random.c`` that mgcv relies on through
``temp.seed()`` (mgcv ``misc.r``): Mersenne-Twister seeding exactly as
``set.seed()`` does it (R's initial LCG scrambling), ``unif_rand()``,
``R_unif_index()`` with ``sample.kind = "Rejection"`` (R >= 3.6.0 default), and
``sample.int()`` including the hash variant R uses when ``n > 1e7``.

mgcv draws with fixed seeds when sub-sampling thin plate knots
(``temp.seed(1)``), discretising covariates for ``bam`` (``temp.seed(8547)``)
and building ``bam``'s mini model frame (``temp.seed(66)``). Reproducing R's
stream bit-for-bit is what lets PurePyMGCV give identical bases and fits.

All state is local to an :class:`RRandom` instance; there is no global RNG.
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit

_N = 624
_M = 397
_UPPER = 0x80000000
_LOWER = 0x7FFFFFFF
_MATRIX_A = 0x9908B0DF
_MASK32 = 0xFFFFFFFF
_I2_32M1 = 2.328306437080797e-10  # 1/(2^32 - 1)


@njit(cache=True, nogil=True)
def _seed_state(seed: int) -> np.ndarray:
    """``set.seed(seed)`` for Mersenne-Twister: returns R's ``dummy[625]``.

    Element 0 is ``mti``; elements 1..624 are the MT state words. Values are
    stored in int64 but always lie in [0, 2^32).
    """
    s = seed & _MASK32
    for _ in range(50):  # initial scrambling
        s = (69069 * s + 1) & _MASK32
    state = np.empty(_N + 1, dtype=np.int64)
    for j in range(_N + 1):
        s = (69069 * s + 1) & _MASK32
        state[j] = s
    state[0] = _N  # FixupSeeds(MERSENNE_TWISTER, initial=1): dummy[0] = mti = 624
    return state


@njit(cache=True, nogil=True)
def _mt_genrand(state: np.ndarray) -> float:
    mti = state[0]
    if mti >= _N:
        # (mti == N+1, i.e. unseeded, cannot happen: states always come from _seed_state)
        for kk in range(_N - _M):
            y = (state[1 + kk] & _UPPER) | (state[2 + kk] & _LOWER)
            state[1 + kk] = state[1 + kk + _M] ^ (y >> 1) ^ (_MATRIX_A if (y & 1) else 0)
        for kk in range(_N - _M, _N - 1):
            y = (state[1 + kk] & _UPPER) | (state[2 + kk] & _LOWER)
            state[1 + kk] = state[1 + kk + (_M - _N)] ^ (y >> 1) ^ (_MATRIX_A if (y & 1) else 0)
        y = (state[_N] & _UPPER) | (state[1] & _LOWER)
        state[_N] = state[_M] ^ (y >> 1) ^ (_MATRIX_A if (y & 1) else 0)
        mti = 0
    y = state[1 + mti]
    mti += 1
    y ^= y >> 11
    y ^= (y << 7) & 0x9D2C5680
    y ^= (y << 15) & 0xEFC60000
    y ^= y >> 18
    state[0] = mti
    return y * 2.3283064365386963e-10  # [0,1)


@njit(cache=True, nogil=True)
def _unif_rand(state: np.ndarray) -> float:
    x = _mt_genrand(state)
    # fixup(): ensure 0 and 1 are never returned
    if x <= 0.0:
        return 0.5 * _I2_32M1
    if 1.0 - x <= 0.0:
        return 1.0 - 0.5 * _I2_32M1
    return x


@njit(cache=True, nogil=True)
def _rbits(state: np.ndarray, bits: int) -> float:
    v = 0
    n = 0
    while n <= bits:
        v1 = int(math.floor(_unif_rand(state) * 65536))
        v = 65536 * v + v1
        n += 16
    return float(v & ((1 << bits) - 1))


@njit(cache=True, nogil=True)
def _unif_index(state: np.ndarray, dn: float) -> float:
    """R_unif_index() with sample.kind = "Rejection"."""
    if dn <= 0:
        return 0.0
    bits = int(math.ceil(math.log2(dn)))
    dv = _rbits(state, bits)
    while dn <= dv:
        dv = _rbits(state, bits)
    return dv


@njit(cache=True, nogil=True)
def _runif(state: np.ndarray, n: int) -> np.ndarray:
    out = np.empty(n)
    for i in range(n):
        out[i] = _unif_rand(state)
    return out


@njit(cache=True, nogil=True)
def _sample_replace(state: np.ndarray, n: int, k: int) -> np.ndarray:
    out = np.empty(k, dtype=np.int64)
    dn = float(n)
    for i in range(k):
        out[i] = int(_unif_index(state, dn))
    return out


@njit(cache=True, nogil=True)
def _sample_noreplace(state: np.ndarray, n: int, k: int) -> np.ndarray:
    # do_sample(): partial Fisher-Yates using the tail element as replacement
    out = np.empty(k, dtype=np.int64)
    x = np.arange(n, dtype=np.int64)
    m = n
    for i in range(k):
        j = int(_unif_index(state, float(m)))
        out[i] = x[j]
        m -= 1
        x[j] = x[m]
    return out


@njit(cache=True, nogil=True)
def _sample_hash(state: np.ndarray, n: int, k: int) -> np.ndarray:
    # do_sample2(): rejection of duplicates (R uses a hash table; a set is equivalent)
    out = np.empty(k, dtype=np.int64)
    seen = set()
    seen.add(-1)
    dn = float(n)
    i = 0
    while i < k:
        v = int(_unif_index(state, dn))
        if v not in seen:
            seen.add(v)
            out[i] = v
            i += 1
    return out


class RRandom:
    """A private R random stream, equivalent to ``set.seed(seed)`` in R
    (``RNGkind("Mersenne-Twister", "Inversion", "Rejection")``).

    Indices returned by :meth:`sample_index` are 0-based, i.e. equal to R's
    ``sample.int(n, size, replace) - 1``.
    """

    def __init__(self, seed: int):
        self._state = _seed_state(int(seed))

    def runif(self, n: int, min: float = 0.0, max: float = 1.0) -> np.ndarray:  # noqa: A002
        u = _runif(self._state, int(n))
        if min != 0.0 or max != 1.0:
            u = min + (max - min) * u
        return u

    def sample_index(self, n: int, size: int | None = None, replace: bool = False) -> np.ndarray:
        """0-based equivalent of R ``sample.int(n, size, replace)``."""
        n = int(n)
        size = n if size is None else int(size)
        if size < 0:
            raise ValueError("invalid 'size' argument")
        if not replace and size > n:
            raise ValueError("cannot take a sample larger than the population when 'replace = FALSE'")
        if replace or size < 2:
            return _sample_replace(self._state, n, size)
        use_hash = n > 1e7 and size <= n / 2
        if use_hash:
            return _sample_hash(self._state, n, size)
        return _sample_noreplace(self._state, n, size)

    def sample(self, x, size: int | None = None, replace: bool = False):
        """R ``sample(x, size, replace)`` for a vector ``x`` (``x[sample.int(length(x), ...)]``).

        As in R, a single number ``x >= 1`` means ``1:x``; the result is then 1-based.
        """
        if np.ndim(x) == 0 and float(x) >= 1:
            return self.sample_index(int(x), size, replace) + 1
        x = np.asarray(x)
        return x[self.sample_index(len(x), size, replace)]
