"""Implicit ALS factors from interactions available at a single cutoff."""

import numpy as np
from numba import njit
from scipy.sparse import csr_matrix

from .config import Config
from .snapshot import Array, Snapshot

FACTORS = 4


@njit(cache=True)
def _solve(ptr: Array, index: Array, confidence: Array, fixed: Array, gram: Array) -> Array:
    """Solve (Y'Y + Y'(C-I)Y + lambda I)x = Y'C p via small Cholesky systems."""
    result = np.zeros((len(ptr) - 1, FACTORS), np.float32)
    a = np.empty((FACTORS, FACTORS), np.float64)
    b = np.empty(FACTORS, np.float64)
    for u in range(len(ptr) - 1):
        if ptr[u] == ptr[u + 1]:
            continue
        for i in range(FACTORS):
            b[i] = 0
            for j in range(i + 1):
                a[i, j] = gram[i, j]
        for p in range(ptr[u], ptr[u + 1]):
            v = index[p]
            c = confidence[p]
            for i in range(FACTORS):
                b[i] += (1 + c) * fixed[v, i]
                for j in range(i + 1):
                    a[i, j] += c * fixed[v, i] * fixed[v, j]
        for i in range(FACTORS):
            for j in range(i + 1):
                for k in range(j):
                    a[i, j] -= a[i, k] * a[j, k]
                if i == j:
                    a[i, i] = np.sqrt(a[i, i])
                else:
                    a[i, j] /= a[j, j]
                    b[i] -= a[i, j] * b[j]
            b[i] /= a[i, i]
        for i in range(FACTORS - 1, -1, -1):
            for j in range(i + 1, FACTORS):
                b[i] -= a[j, i] * result[u, j]
            result[u, i] = b[i] / a[i, i]
    return result


def als(s: Snapshot, cfg: Config) -> tuple[Array, Array]:
    """Factorize segment interactions. Cold rows remain exactly zero."""
    n = len(s.segment.items["i"])
    data = (1 + 2 * s.kind) * np.exp(-s.age / 168)
    matrix = csr_matrix((data, s.item, s.ptr), shape=(len(s.users), n), copy=True)
    # CSR canonicalization mutates its buffers. Preserve chronological item order.
    matrix.sum_duplicates()
    transpose = matrix.T.tocsr()
    rng = np.random.default_rng([cfg.seed, s.segment.key])
    items = rng.normal(0, 0.01, (n, FACTORS)).astype("f")

    def update(m: csr_matrix, fixed: Array) -> Array:
        gram = fixed.T @ fixed + np.eye(FACTORS) * 0.2
        return _solve(m.indptr, m.indices, m.data, fixed, gram)

    for _ in range(cfg.als_steps):
        users = update(matrix, items)
        items = update(transpose, users)
    if not np.isfinite(items).all() or not np.isfinite(users).all():
        raise ValueError("Nonfinite ALS factors")
    return users, items
