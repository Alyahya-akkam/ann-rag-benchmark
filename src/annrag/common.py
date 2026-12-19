"""Shared contract for every index in this project.

The method modules (exact.py, kdtree.py, lsh.py, hnsw.py) subclass ANNIndex.

Conventions
-----------
* Vectors are float32, unit L2 norm, C-contiguous, shape (n, d).
* Distance is SQUARED Euclidean distance. For unit vectors
  ||x - q||^2 = 2 - 2 x.q, so the ranking equals cosine / dot-product ranking.
* Point ids are row indices into the array passed to build(), dtype int64.
* A query returns exactly K ids sorted by ascending distance. Ties are broken
  by smaller id. If a method finds fewer than K candidates, the tail is padded
  with id -1 and distance +inf.
* `budget` is the method's single accuracy/speed knob:
      exact  : ignored
      kdtree : maximum number of leaves examined (over all trees together)
      lsh    : number of hash tables probed (the first `budget` of the L built)
      hnsw   : efSearch (size of the dynamic candidate list; effective value
               is max(budget, K))
  budget=None means "unlimited": the method does as much work as it can.
* Timed code is single-threaded. Call set_single_thread() BEFORE importing
  numpy / numba in any benchmark entry point.
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod

SEED = 553  # project-wide default seed


def set_single_thread() -> None:
    """Pin BLAS / OpenMP / Numba to one thread. Must run before numpy/numba import."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMBA_NUM_THREADS",
    ):
        os.environ[var] = "1"


class ANNIndex(ABC):
    """Interface every method implements."""

    #: short method name used in result files: "exact", "kdtree", "lsh", "hnsw"
    name: str = ""
    #: name of the budget knob, used in result files (e.g. "leaf_budget")
    budget_name: str = ""

    @abstractmethod
    def build(self, X) -> None:
        """Build the index over X, shape (n, d), float32, unit-norm, C-contiguous.

        The index keeps a reference to X (no copy) and may read it at query time.
        """

    @abstractmethod
    def query(self, q, K: int, budget=None):
        """Return (ids, dists) for one query vector q of shape (d,).

        ids   : (K,) int64, ascending squared distance, ties by smaller id,
                padded with -1 if fewer than K points were found.
        dists : (K,) float32 squared Euclidean distances, padded with +inf.

        Also adds the number of full d-dimensional distance computations made
        by this call to self.ndist_total.
        """

    @abstractmethod
    def stats(self) -> dict:
        """Return at least {"index_bytes": int, "params": dict}.

        index_bytes counts every array the index owns, EXCLUDING the data X.
        params holds the build parameters (JSON-serialisable).
        Method-specific extras (number of leaves, layers, buckets, ...) welcome.
        """

    #: cumulative count of full distance computations done by query() calls
    ndist_total: int = 0


def make_clustered(n: int, d: int, n_clusters: int = 20, spread: float = 0.35, seed: int = SEED):
    """Synthetic unit-norm float32 data with cluster structure, for tests.

    Returns an (n, d) C-contiguous float32 array. Deterministic in `seed`.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, d))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    assign = rng.integers(0, n_clusters, size=n)
    # noise vector has expected norm `spread` (centers have norm 1)
    X = centers[assign] + spread * rng.standard_normal((n, d)) / np.sqrt(d)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    return np.ascontiguousarray(X, dtype=np.float32)


def brute_force_topk(X, q, K: int):
    """Slow, obviously-correct reference: full sort with (distance, id) ordering.

    Uses float64 so it can serve as the oracle in tests.
    """
    import numpy as np

    diff = X.astype(np.float64) - q.astype(np.float64)[None, :]
    dist = np.einsum("ij,ij->i", diff, diff)
    order = np.lexsort((np.arange(X.shape[0]), dist))[:K]
    return order.astype(np.int64), dist[order].astype(np.float32)


def recall_at_k(found_ids, true_ids, K: int) -> float:
    """Recall@K as defined in the proposal: mean over queries of |A_K ∩ G_K| / K.

    found_ids, true_ids: (nq, >=K) integer arrays; only the first K columns are
    used. Padding ids (-1) in found_ids never match.
    """
    import numpy as np

    found = np.asarray(found_ids)[:, :K]
    true = np.asarray(true_ids)[:, :K]
    hits = 0
    for f, t in zip(found, true):
        hits += len(set(f[f >= 0].tolist()) & set(t.tolist()))
    return hits / (found.shape[0] * K)
