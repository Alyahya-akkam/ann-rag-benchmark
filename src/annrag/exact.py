"""Exact linear scan (the baseline every other method is compared with).

Algorithm per query (n points, dimension d):

1. One float32 matrix-vector product s = X @ q gives the similarities of all n
   points (for unit vectors ||x - q||^2 = 2 - 2 x.q). This is the Theta(n d)
   part and is what we count as n distance computations.
2. Candidate selection. Let s_K be the K-th largest similarity. Every point
   with s >= s_K - m is kept, where the margin m bounds the float32 rounding
   error of the dot products plus the deviation of ||x||^2 from 1 (see
   `selection_margin`). With that margin the candidate set provably contains
   the exact top-K, including every point tied with the K-th.
3. The candidates' squared distances are recomputed accurately in float64 as
   sum((x - q)^2) (difference-based, so there is no cancellation as in
   2 - 2 x.q), sorted by (distance, id), and the first K are returned.

The float64 recomputation (`sqdist64_row`) is shared with the ground-truth
script, so ExactScan and data/gt/*.npz agree bit-for-bit.
"""
from __future__ import annotations

import numpy as np
from numba import njit

from .common import ANNIndex

#: float32 unit roundoff u = 2^-24
_U32 = 2.0**-24
#: absolute slack added to the margin for float64 rounding in the recomputation
_SLACK = 1e-9


@njit(cache=True)
def sqdist64_row(X, i, q64):
    """Squared Euclidean distance between row i of X and q64, in float64.

    Sequential summation without fastmath, so the result is deterministic and
    identical wherever this function is called (exact scan, ground truth).
    """
    acc = 0.0
    for t in range(X.shape[1]):
        diff = np.float64(X[i, t]) - q64[t]
        acc += diff * diff
    return acc


@njit(cache=True)
def sqdist64_rows(X, ids, q64):
    """float64 squared distances from q64 to the rows X[ids]."""
    out = np.empty(ids.shape[0], np.float64)
    for k in range(ids.shape[0]):
        out[k] = sqdist64_row(X, ids[k], q64)
    return out


def norm_stats(X, chunk: int = 65536):
    """Return (max | ||x||^2 - 1 |, max ||x||) over the rows of X, in float64."""
    dev = 0.0
    maxnorm = 0.0
    for a in range(0, X.shape[0], chunk):
        B = np.asarray(X[a : a + chunk], dtype=np.float64)
        nx = np.einsum("ij,ij->i", B, B)
        if nx.size:
            dev = max(dev, float(np.max(np.abs(nx - 1.0))))
            maxnorm = max(maxnorm, float(np.sqrt(np.max(nx))))
    return dev, maxnorm


def dot_error_coef(d: int, maxnorm: float) -> float:
    """Coefficient c such that |fl32(x.q) - x.q| <= c * ||q|| for every row x.

    Standard bound |fl(x.q) - x.q| <= gamma_d * sum|x_i q_i| <= d u ||x|| ||q||
    (to first order); we use 2 d u for a factor-2 safety margin, which also
    covers the rounding of the inputs' products and any blocked/FMA order.
    """
    return 2.0 * d * _U32 * maxnorm


def selection_margin(coef: float, dev: float, qnorm: float) -> float:
    """Similarity margin m such that any point with s~ < s~_K - m is provably
    strictly farther than each of the K points with s~ >= s~_K.

    For points p (excluded) and c (kept):
      dist_p - dist_c = (|x_p|^2 - |x_c|^2) - 2 (s_p - s_c)
                      > -2 dev - 2 (2 e - m)  >= 0   when m >= 2 e + dev,
    with e = coef * ||q|| the dot-product error bound.
    """
    return 2.0 * coef * qnorm + dev + _SLACK


class ExactScan(ANNIndex):
    """Exact K-nearest-neighbour search by a full linear scan."""

    name = "exact"
    budget_name = "none"

    def __init__(self):
        self.X = None
        self.ndist_total = 0
        self._dev = 0.0
        self._coef = 0.0

    def build(self, X) -> None:
        X = np.asarray(X)
        if X.ndim != 2 or X.dtype != np.float32 or not X.flags.c_contiguous:
            raise ValueError("X must be a 2-D C-contiguous float32 array")
        self.X = X  # reference, no copy
        dev, maxnorm = norm_stats(X)
        self._dev = dev
        self._coef = dot_error_coef(X.shape[1], maxnorm)

    def query(self, q, K: int, budget=None):
        X = self.X
        if X is None:
            raise RuntimeError("build() must be called before query()")
        K = int(K)
        if K < 1:
            raise ValueError("K must be >= 1")
        q = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
        n = X.shape[0]

        s = X @ q  # float32 similarities of all n points (one sgemv)
        self.ndist_total += n
        q64 = q.astype(np.float64)

        if K >= n:
            cand = np.arange(n, dtype=np.int64)
        else:
            s_k = np.partition(s, n - K)[n - K]  # K-th largest similarity
            m = selection_margin(self._coef, self._dev, float(np.sqrt(q64 @ q64)))
            cand = np.flatnonzero(s >= s_k - m).astype(np.int64, copy=False)

        d64 = sqdist64_rows(X, cand, q64)
        order = np.lexsort((cand, d64))[:K]  # by distance, then smaller id
        kk = order.shape[0]
        ids = np.full(K, -1, dtype=np.int64)
        dists = np.full(K, np.inf, dtype=np.float32)
        ids[:kk] = cand[order]
        dists[:kk] = d64[order]
        return ids, dists

    def stats(self) -> dict:
        n, d = (0, 0) if self.X is None else self.X.shape
        return {"index_bytes": 0, "params": {}, "n": int(n), "d": int(d)}
