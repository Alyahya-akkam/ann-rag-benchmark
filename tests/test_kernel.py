"""Tests for the shared float32 distance kernel (src/annrag/kernel.py)."""
import numpy as np
import pytest
from numba import njit

from annrag import hnsw, kdtree, kernel, lsh
from annrag.common import make_clustered
from annrag.kdtree import RandomizedKDForest
from annrag.lsh import PStableLSH


@njit(cache=False)
def _scan(X, Q):
    """Full scan with the shared kernel: float32 distances of every row."""
    out = np.empty(X.shape[0], np.float32)
    for i in range(X.shape[0]):
        out[i] = kernel.l2(X, i, Q, 0)
    return out


def scan_topk(X, q, K):
    """Reference for exact search with the float32 kernel: (float32 dist, id)."""
    d = _scan(X, np.ascontiguousarray(q, np.float32).reshape(1, -1))
    order = np.lexsort((np.arange(X.shape[0]), d))[:K]
    return order.astype(np.int64), d[order]


def test_all_methods_share_one_kernel():
    assert hnsw._l2 is kernel.l2
    assert kdtree.l2 is kernel.l2
    assert lsh.l2 is kernel.l2
    assert hnsw._prefetch is kernel.prefetch
    assert not hasattr(kdtree, "_sqdist") and not hasattr(lsh, "_sqdist")


@pytest.mark.parametrize("d", [1, 7, 16, 64, 383, 384, 1000])
def test_kernel_matches_float64_reference(d):
    rng = np.random.default_rng(d)
    X = make_clustered(500, d, seed=d)
    Y = np.ascontiguousarray(np.vstack([make_clustered(20, d, seed=d + 1), X[:5]]))
    X64, Y64 = X.astype(np.float64), Y.astype(np.float64)
    bound = kernel.l2_rel_error(d)
    assert bound == pytest.approx((d + 2) * 2.0 ** -24, rel=1e-3)
    for j in range(len(Y)):
        got = _scan(X, Y[j:j + 1]).astype(np.float64)
        ref = ((X64 - Y64[j]) ** 2).sum(axis=1)
        err = np.abs(got - ref)
        assert np.all(err <= 1e-5 * ref + 1e-30)          # 1e-5 relative
        assert np.all(err <= bound * ref + 1e-30)          # rigorous bound
    # scalar calls, unaligned rows, other row of a 2-D query block
    i = int(rng.integers(0, 500))
    assert kernel.l2(X, i, X, i) == 0.0
    assert kernel.l2(X, 3, Y, 1) == kernel.l2(Y, 1, X, 3)
    assert np.float32(kernel.l2(X, 3, Y, 1)).dtype == np.float32


def test_identical_rows_tie_exactly():
    X = make_clustered(200, 384)
    X[50] = X[7]
    X[150] = X[7]
    q = make_clustered(1, 384, seed=99)
    d = _scan(X, q)
    assert d[7] == d[50] == d[150]


@pytest.mark.parametrize("d", [8, 64, 384])
def test_kdtree_exact_search_equals_float32_scan(d):
    """budget=None must return exactly the full float32 scan (ids and bits):
    the slack in the float64-bound vs float32-distance pruning never drops a
    better or tied point. Near-ties are planted on purpose."""
    X = make_clustered(4000, d, seed=3)
    rng = np.random.default_rng(4)
    for j in range(0, 200, 10):                    # duplicates and 1-ulp-ish neighbours
        X[1000 + j] = X[j]
        X[2000 + j] = X[j] + np.float32(1e-7) * rng.standard_normal(d).astype(np.float32)
    idx = RandomizedKDForest(n_trees=4, leaf_size=8, top_dims=3)
    idx.build(X)
    Q = np.vstack([make_clustered(40, d, seed=5), X[0:200:10]])
    for K in (1, 10, 50):
        for q in Q:
            ids, dists = idx.query(q, K, budget=None)
            gi, gd = scan_topk(X, q, K)
            assert np.array_equal(ids, gi)
            assert dists.dtype == np.float32 and np.array_equal(dists, gd)


def test_lsh_scan_equals_float32_scan():
    X = make_clustered(3000, 384, seed=8)
    X[2999] = X[5]
    idx = PStableLSH(k=4, L=2, w=1e6)
    idx.build(X)
    for q in np.vstack([make_clustered(20, 384, seed=9), X[5:6]]):
        ids, dists = idx.query(q, 25)
        gi, gd = scan_topk(X, q, 25)
        assert np.array_equal(ids, gi) and np.array_equal(dists, gd)
