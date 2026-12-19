"""p-stable Locality-Sensitive Hashing for Euclidean distance.

Datar, Immorlica, Indyk, Mirrokni, "Locality-Sensitive Hashing Scheme Based on
p-Stable Distributions", SoCG 2004, with p = 2 (Gaussian projections).

Scheme
------
* Elementary hash   h_{a,b}(v) = floor((a.v + b) / w),  a ~ N(0, I_d),
  b ~ Uniform[0, w).
* Table key         g(v) = (h_1(v), ..., h_k(v));  L independent tables.
* Query             look up q's bucket in each probed table, take the union of
                    the points found, compute exact squared distances to the
                    distinct candidates, return the K best.

64-bit keys
-----------
As in E2LSH, each k-tuple of integers is reduced to a single 64-bit key with a
fixed random hash: key = fmix64( sum_j  h_j * R_j  mod 2^64 ), where the R_j
are independent uniform 64-bit integers drawn once at build time and fmix64 is
the (bijective) SplitMix64 finaliser.  For two DIFFERENT k-tuples h != h' the
linear part collides iff sum_j (h_j - h'_j) R_j = 0 (mod 2^64); over the random
R this happens with probability 2^-(64 - t), where 2^t is the largest power of
two dividing every difference h_j - h'_j.  The differences are small integers
(|h_j| is at most a few thousand for unit-norm data), so t <= ~12 and the
probability is <= ~2^-52 per pair.  A query compares its key with at most n
other buckets per table, so over a whole benchmark (3,452 queries x 64 tables
x 2.7M buckets ~ 2^39 comparisons) the expected number of spurious merges is
~2^-13: two different k-tuples collide only with negligible probability, and
bucket membership via the key equals membership via the full k-tuple
(tests/test_lsh.py checks this directly).  The bijective finaliser does not
change which keys collide; it only spreads the keys uniformly over 64 bits so
the top bits can index a small directory.

Storage layout (per table t)
----------------------------
* keys[t]  : (n,) uint64   the n point keys, sorted ascending
* ids[t]   : (n,) int32    point ids in the same order (ties: ascending id)
* dir[t]   : (2^b + 1,) int32 offsets: points whose key has top-b bits == c
             occupy positions dir[t, c] : dir[t, c+1]  (1 <= b <= 16)
=> 12 bytes per point per table (+ 4 * 2^b bytes per table of directory).
A query bucket is found by a binary search for q's key inside its directory
cell (a handful of steps), then the run of equal keys is scanned.

The budget knob is the number of tables probed: query(..., budget=B) uses the
FIRST B of the L built tables, so a single build with L tables serves a sweep
over every B <= L (and gives exactly the result of a build with L = B and the
same seed, because table t's random functions do not depend on L).
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

from .common import SEED, ANNIndex
from .kernel import l2, prefetch, row_lines

# Rows of X projected per chunk during build. With k*L = 768 projections this is
# a (16384, 768) float32 block = 50 MB (plus float64 temporaries in the kernel:
# none, the kernel works row by row).
_BUILD_CHUNK = 16384

# Candidate rows are software-prefetched this many candidates ahead of the
# distance computation (speed only; measured ~7% fewer ns per distance at
# n = 100k, d = 384; larger lookaheads were no better).
_PF_DIST = 1

_M1 = np.uint64(0xBF58476D1CE4E5B9)
_M2 = np.uint64(0x94D049BB133111EB)
_S30 = np.uint64(30)
_S27 = np.uint64(27)
_S31 = np.uint64(31)


# --------------------------------------------------------------------------
# numba kernels
# --------------------------------------------------------------------------
@njit(cache=True)
def _fmix64(z):
    z = (z ^ (z >> _S30)) * _M1
    z = (z ^ (z >> _S27)) * _M2
    return z ^ (z >> _S31)


@njit(cache=True)
def _keys_from_proj(P, B, w, R, n_tables, k, out, col0):
    """P: (m, k*L') float32 projections a.v; writes keys of row i for tables
    0..n_tables-1 into out[t, col0 + i].  h = floor((a.v + b) / w) in float64."""
    m = P.shape[0]
    for i in range(m):
        for t in range(n_tables):
            acc = np.uint64(0)
            base = t * k
            for j in range(k):
                h = np.int64(math.floor((np.float64(P[i, base + j]) + B[base + j]) / w))
                acc += np.uint64(h) * R[base + j]
            out[t, col0 + i] = _fmix64(acc)


@njit(cache=True)
def _lower_bound(a, lo, hi, x):
    while lo < hi:
        mid = (lo + hi) >> 1
        if a[mid] < x:
            lo = mid + 1
        else:
            hi = mid
    return lo


@njit(cache=True)
def _query_kernel(X, q, qkeys, keys, ids, dirs, shift, n_probe, K, max_cand,
                  stamp, cur, cand):
    """Collect distinct candidates from the first n_probe tables, compute exact
    squared distances (shared float32 kernel, kernel.l2) and return the top K
    by (distance, id).  Returns (ids, dists, n_candidates, n_nonempty_buckets)."""
    n = X.shape[0]
    nc = 0
    nonempty = 0
    full = False
    for t in range(n_probe):
        key = qkeys[t]
        c = np.int64(key >> shift)
        lo = np.int64(dirs[t, c])
        hi = np.int64(dirs[t, c + 1])
        pos = _lower_bound(keys[t], lo, hi, key)
        if pos < hi and keys[t, pos] == key:
            nonempty += 1
            while pos < n and keys[t, pos] == key:
                pid = ids[t, pos]
                if stamp[pid] != cur:
                    stamp[pid] = cur
                    cand[nc] = pid
                    nc += 1
                    if max_cand >= 0 and nc >= max_cand:
                        full = True
                        break
                pos += 1
        if full:
            break

    # visit candidate rows in memory order (better prefetching when X >> cache)
    cand[:nc].sort()
    dist = np.empty(nc, dtype=np.float32)
    Q = q.reshape((1, q.shape[0]))
    # whole row of the candidate _PF_DIST ahead is prefetched (kernel.prefetch)
    nlines = row_lines(X)
    for i in range(min(_PF_DIST, nc)):
        for ln in range(nlines):
            prefetch(X, cand[i], ln)
    for i in range(nc):
        if i + _PF_DIST < nc:
            for ln in range(nlines):
                prefetch(X, cand[i + _PF_DIST], ln)
        dist[i] = l2(X, cand[i], Q, 0)

    out_ids = np.full(K, -1, dtype=np.int64)
    out_d = np.full(K, np.inf, dtype=np.float32)
    if nc == 0:
        return out_ids, out_d, nc, nonempty

    if nc > K:
        thr = np.partition(dist, K - 1)[K - 1]
        m = 0
        for i in range(nc):
            if dist[i] <= thr:
                m += 1
        sel_id = np.empty(m, dtype=np.int64)
        sel_d = np.empty(m, dtype=np.float32)
        m = 0
        for i in range(nc):
            if dist[i] <= thr:
                sel_id[m] = cand[i]
                sel_d[m] = dist[i]
                m += 1
    else:
        sel_id = cand[:nc].astype(np.int64)
        sel_d = dist
    # sort by (distance, id): sel_id is already ascending (cand was sorted),
    # so a stable sort by distance breaks ties by smaller id
    o2 = np.argsort(sel_d, kind="mergesort")
    r = min(K, sel_id.shape[0])
    for i in range(r):
        out_ids[i] = sel_id[o2[i]]
        out_d[i] = sel_d[o2[i]]
    return out_ids, out_d, nc, nonempty


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def collision_probability(dist, w):
    """Probability that one p-stable (p = 2) hash h_{a,b} with bucket width w
    puts two points at Euclidean distance `dist` in the same bucket
    (Datar et al. 2004):

        p(c) = 1 - 2 Phi(-w/c) - 2 / (sqrt(2 pi) (w/c)) * (1 - exp(-(w/c)^2 / 2))

    Vectorised over `dist`; dist = 0 gives 1.
    """
    from scipy.special import ndtr

    c = np.asarray(dist, dtype=np.float64)
    out = np.ones_like(c)
    pos = c > 0
    r = w / c[pos]
    out[pos] = 1.0 - 2.0 * ndtr(-r) - 2.0 / (math.sqrt(2.0 * math.pi) * r) * (1.0 - np.exp(-r * r / 2.0))
    return out if out.ndim else float(out)


class PStableLSH(ANNIndex):
    """E2LSH-style p-stable LSH index (see module docstring)."""

    name = "lsh"
    budget_name = "tables"

    def __init__(self, k: int = 12, L: int = 32, w: float = 1.0, seed: int = SEED,
                 max_candidates: int | None = None):
        if k < 1 or L < 1 or not w > 0:
            raise ValueError("need k >= 1, L >= 1, w > 0")
        self.k = int(k)
        self.L = int(L)
        self.w = float(w)
        self.seed = int(seed)
        self.max_candidates = None if max_candidates is None else int(max_candidates)
        self.ndist_total = 0
        self.last_ndist = 0
        self.last_buckets_nonempty = 0
        self.X = None

    # ---- random functions -------------------------------------------------
    def _draw_functions(self, d: int):
        """Table t uses its own generator stream, so table t's functions do not
        depend on L (first-B-tables == build with L = B)."""
        k, L = self.k, self.L
        A = np.empty((d, k * L), dtype=np.float32)
        B = np.empty(k * L, dtype=np.float64)
        R = np.empty(k * L, dtype=np.uint64)
        ss = np.random.SeedSequence([self.seed, 0x15A])
        for t, child in enumerate(ss.spawn(L)):
            rng = np.random.default_rng(child)
            sl = slice(t * k, (t + 1) * k)
            A[:, sl] = rng.standard_normal((d, k), dtype=np.float32)
            B[sl] = rng.uniform(0.0, self.w, size=k)
            R[sl] = rng.integers(0, np.iinfo(np.uint64).max, size=k,
                                 dtype=np.uint64, endpoint=True)
        self.A, self.B, self.R = A, B, R

    def project(self, V):
        """(m, d) -> (m, k*L) float32 projections a.v (no offset, no floor)."""
        return np.asarray(V, dtype=np.float32) @ self.A

    def hash_tuples(self, V):
        """Full integer k-tuples, shape (m, L, k) int64, computed exactly as the
        index does (float32 projection, then floor((p + b) / w) in float64).
        For tests and diagnostics; not used on the hot path."""
        P = self.project(V).astype(np.float64)
        H = np.floor((P + self.B[None, :]) / self.w).astype(np.int64)
        return H.reshape(H.shape[0], self.L, self.k)

    def hash_keys(self, V, n_tables=None):
        """64-bit keys of rows of V for the first n_tables tables: (n_tables, m)."""
        nt = self.L if n_tables is None else int(n_tables)
        P = np.ascontiguousarray(self.project(V)[:, : nt * self.k])
        out = np.empty((nt, P.shape[0]), dtype=np.uint64)
        _keys_from_proj(P, self.B, self.w, self.R, nt, self.k, out, 0)
        return out

    # ---- build ------------------------------------------------------------
    def build(self, X) -> None:
        if X.dtype != np.float32 or not X.flags.c_contiguous or X.ndim != 2:
            raise ValueError("X must be a C-contiguous float32 (n, d) array")
        n, d = X.shape
        if n >= 2**31:
            raise ValueError("int32 ids require n < 2^31")
        self.X = X
        self.n, self.d = n, d
        self._draw_functions(d)
        k, L = self.k, self.L

        # keys[t] is filled chunk by chunk and later sorted in place: it is part
        # of the final index, so the only temporaries are one projection chunk
        # and one argsort permutation.
        keys = np.empty((L, n), dtype=np.uint64)
        for s in range(0, n, _BUILD_CHUNK):
            e = min(n, s + _BUILD_CHUNK)
            P = X[s:e] @ self.A
            _keys_from_proj(P, self.B, self.w, self.R, L, k, keys, s)
            del P

        self.dbits = int(max(1, min(16, math.floor(math.log2(max(n, 1))) - 3)))
        self.shift = 64 - self.dbits
        ncell = 1 << self.dbits
        ids = np.empty((L, n), dtype=np.int32)
        dirs = np.empty((L, ncell + 1), dtype=np.int32)
        for t in range(L):
            order = np.argsort(keys[t], kind="stable")  # ties keep ascending id
            ids[t] = order
            keys[t] = keys[t][order]
            del order
            cnt = np.bincount((keys[t] >> np.uint64(self.shift)).astype(np.int64),
                              minlength=ncell)
            dirs[t, 0] = 0
            np.cumsum(cnt, out=dirs[t, 1:])
        self.keys, self.ids, self.dirs = keys, ids, dirs

        # reusable per-query scratch (no O(n) allocation per query)
        self._stamp = np.zeros(n, dtype=np.int32)
        self._cur = 0
        self._cand = np.empty(n, dtype=np.int32)

    # ---- query ------------------------------------------------------------
    def query(self, q, K: int, budget=None):
        if self.X is None:
            raise RuntimeError("build() first")
        K = int(K)
        if K < 1:
            raise ValueError("K must be >= 1")
        nt = self.L if budget is None else max(0, min(int(budget), self.L))
        q = np.ascontiguousarray(q, dtype=np.float32)
        # one projection of q for all hash functions of the probed tables
        pq = (q @ self.A[:, : nt * self.k])[None, :]
        qkeys = np.empty((nt, 1), dtype=np.uint64)
        _keys_from_proj(pq, self.B, self.w, self.R, nt, self.k, qkeys, 0)

        self._cur += 1
        if self._cur >= 2**31 - 1:
            self._stamp[:] = 0
            self._cur = 1
        mc = -1 if self.max_candidates is None else self.max_candidates
        ids, dists, nc, ne = _query_kernel(
            self.X, q, qkeys[:, 0], self.keys, self.ids, self.dirs, np.uint64(self.shift),
            nt, K, mc, self._stamp, self._cur, self._cand)
        self.last_ndist = int(nc)
        self.last_buckets_nonempty = int(ne)
        self.ndist_total += int(nc)
        return ids, dists

    # ---- stats ------------------------------------------------------------
    def bucket_sizes(self, t: int):
        """Sizes of the non-empty buckets of table t."""
        kt = self.keys[t]
        if kt.shape[0] == 0:
            return np.zeros(0, dtype=np.int64)
        starts = np.flatnonzero(np.r_[True, kt[1:] != kt[:-1]])
        return np.diff(np.r_[starts, kt.shape[0]])

    def stats(self) -> dict:
        params = {"k": self.k, "L": self.L, "w": self.w, "seed": self.seed,
                  "max_candidates": self.max_candidates}
        if self.X is None:
            return {"index_bytes": 0, "params": params}
        owned = [self.keys, self.ids, self.dirs, self.A, self.B, self.R,
                 self._stamp, self._cand]
        index_bytes = int(sum(a.nbytes for a in owned))
        nb = []
        mean_sz = []
        max_sz = 0
        for t in range(self.L):
            s = self.bucket_sizes(t)
            nb.append(s.shape[0])
            mean_sz.append(s.mean() if s.shape[0] else 0.0)
            max_sz = max(max_sz, int(s.max()) if s.shape[0] else 0)
        return {
            "index_bytes": index_bytes,
            "params": params,
            "bytes_per_point_per_table": index_bytes / max(1, self.n * self.L),
            "directory_bits": self.dbits,
            "buckets_nonempty_mean": float(np.mean(nb)),
            "bucket_size_mean": float(np.mean(mean_sz)),
            "bucket_size_max": int(max_sz),
        }
