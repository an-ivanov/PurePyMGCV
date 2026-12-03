"""Row-wise Kronecker (tensor) products and tensor product penalties.

Ports mgcv ``tensor.prod.model.matrix`` (C ``mgcv_tensor_mm`` in ``mat.c``)
and ``tensor.prod.penalties`` (``smooth.r``). Row i of the result is
``X[0][i,] %x% X[1][i,] %x% ...`` (last matrix varying fastest); the product
is accumulated right to left exactly as the C code does.
"""

from __future__ import annotations

import numba
import numpy as np
from numba import njit, prange

from .._threads import parallel_launch

__all__ = ["row_kron", "tensor_prod_model_matrix", "tensor_prod_penalties"]


@njit(cache=True, nogil=True)
def _row_kron_rows(A, B, out, r0, r1):
    pa = A.shape[1]
    pb = B.shape[1]
    for i in range(r0, r1):
        for j in range(pa):
            a = A[i, j]
            base = j * pb
            for k in range(pb):
                out[i, base + k] = B[i, k] * a


@njit(cache=True, nogil=True, parallel=True)
def _row_kron_par(A, B, out, nchunk):
    n = A.shape[0]
    for c in prange(nchunk):
        _row_kron_rows(A, B, out, c * n // nchunk, (c + 1) * n // nchunk)


def _row_kron2(A, B):
    """Rows of A kron rows of B, in parallel chunks of rows when
    :func:`purepymgcv._threads.parallel_launch` allows (more than one Numba thread),
    else serially (never entering Numba's threading layer)."""
    n = A.shape[0]
    out = np.empty((n, A.shape[1] * B.shape[1]))
    if n >= 2048:
        with parallel_launch() as par:
            if par:
                _row_kron_par(A, B, out, min(4 * numba.get_num_threads(), n // 512))
                return out
    _row_kron_rows(A, B, out, 0, n)
    return out


def row_kron(A, B) -> np.ndarray:
    """Row-wise Kronecker product of two matrices."""
    return _row_kron2(np.ascontiguousarray(A, dtype=np.float64),
                      np.ascontiguousarray(B, dtype=np.float64))


def tensor_prod_model_matrix(X: list) -> np.ndarray:
    """mgcv ``tensor.prod.model.matrix`` for a list of dense matrices."""
    m = len(X)
    T = np.ascontiguousarray(X[m - 1], dtype=np.float64)
    if T.ndim == 1:
        T = T.reshape(-1, 1)
    for i in range(m - 2, -1, -1):
        Xi = np.ascontiguousarray(X[i], dtype=np.float64)
        if Xi.ndim == 1:
            Xi = Xi.reshape(-1, 1)
        T = _row_kron2(Xi, T)
    return T


def tensor_prod_penalties(S: list) -> list:
    """mgcv ``tensor.prod.penalties``: S_i expanded by identities of the other margins."""
    m = len(S)
    I = [np.eye(Si.shape[1]) for Si in S]
    if m == 1:
        return [S[0]]
    TS = []
    for i in range(m):
        M0 = S[0] if i == 0 else I[0]
        for j in range(1, m):
            M1 = S[i] if i == j else I[j]
            M0 = np.kron(M0, M1)
        TS.append((M0 + M0.T) / 2 if M0.shape[0] == M0.shape[1] else M0)
    return TS
