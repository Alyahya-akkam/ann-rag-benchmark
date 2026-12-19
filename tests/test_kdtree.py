"""Acceptance tests for the randomized KD-forest (src/annrag/kdtree.py)."""
import math

import numpy as np
import pytest

from annrag.common import brute_force_topk, make_clustered, recall_at_k
from annrag.kdtree import RandomizedKDForest

N = 5000
NQ = 200


def _queries(nq, d, seed=7):
    return make_clustered(nq, d, seed=seed)


@pytest.fixture(scope="module", params=[8, 64, 384])
def built(request):
    d = request.param
    X = make_clustered(N, d)
    idx = RandomizedKDForest()
    idx.build(X)
    Q = _queries(NQ, d)
    truth = {K: [brute_force_topk(X, q, K) for q in Q] for K in (1, 10, 100)}
    return X, Q, idx, truth


def _leaf_nodes(idx, t):
    lo, hi = idx.node_offset[t], idx.node_offset[t + 1]
    nodes = np.arange(lo, hi)
    return nodes[idx.child[lo:hi] < 0]


def _depths(idx, t):
    lo, hi = int(idx.node_offset[t]), int(idx.node_offset[t + 1])
    depth = np.zeros(hi - lo, np.int64)
    for v in range(lo, hi):  # parents precede children (BFS allocation)
        p = idx.parent[v]
        if p >= 0:
            depth[v - lo] = depth[p - lo] + 1
    return depth


def _assert_oracle_ids(X, q, ids, dists, gi):
    """ids must equal the float64 oracle's gi, except for the order inside a
    run of bit-identical float32 distances (the contract orders those by id;
    the float64 oracle can still separate them). Same rule as test_hnsw.py.
    Returns True iff the order differed."""
    if np.array_equal(ids, gi):
        return False
    K = len(gi)
    assert set(ids.tolist()) == set(gi.tolist()), "different sets"
    x64 = X.astype(np.float64)
    q64 = q.astype(np.float64)
    for p in np.nonzero(ids != gi)[0]:
        tie = (p > 0 and dists[p] == dists[p - 1]) or (p + 1 < K and dists[p] == dists[p + 1])
        assert tie, f"pos {p}: order differs outside a float32 tie"
        gap = abs(((x64[ids[p]] - q64) ** 2).sum() - ((x64[gi[p]] - q64) ** 2).sum())
        assert gap < 1e-6, f"pos {p}: float64 gap {gap} is not float32-indistinguishable"
    return True


# 1. recall gate --------------------------------------------------------------
@pytest.mark.parametrize("K", [1, 10, 100])
def test_exact_with_unlimited_budget(built, K):
    X, Q, idx, truth = built
    found = []
    for q, (tid, tdist) in zip(Q, truth[K]):
        ids, dists = idx.query(q, K, budget=None)
        _assert_oracle_ids(X, q, ids, dists, tid)
        np.testing.assert_allclose(dists, tdist, rtol=1e-5, atol=1e-6)
        found.append(ids)
    assert recall_at_k(np.stack(found), np.stack([t[0] for t in truth[K]]), K) == 1.0


@pytest.mark.parametrize("K", [1, 10, 100])
def test_exact_with_budget_all_leaves(built, K):
    X, Q, idx, truth = built
    for q, (tid, _) in zip(Q, truth[K]):
        ids, dists = idx.query(q, K, budget=idx.n_leaves)
        _assert_oracle_ids(X, q, ids, dists, tid)


# 2. structure -----------------------------------------------------------------
@pytest.mark.parametrize("n,leaf_size", [(5000, 16), (1000, 7), (777, 1), (4096, 16)])
def test_structure(n, leaf_size):
    X = make_clustered(n, 32)
    idx = RandomizedKDForest(n_trees=4, leaf_size=leaf_size)
    idx.build(X)
    st = idx.stats()
    expect_depth = math.ceil(math.log2(n / leaf_size))
    assert idx.n_leaves == st["n_leaves"]
    for t in range(idx.n_trees):
        lo, hi = idx.node_offset[t], idx.node_offset[t + 1]
        leaves = _leaf_nodes(idx, t)
        sizes = idx.end[leaves] - idx.start[leaves]
        assert sizes.min() >= 1 and sizes.max() <= leaf_size
        # every point id in exactly one leaf
        ids = np.concatenate([idx.perm[idx.start[v]:idx.end[v]] for v in leaves])
        assert np.array_equal(np.sort(ids), np.arange(n))
        # leaves tile this tree's block of perm
        assert sizes.sum() == n
        # internal nodes: children sizes floor/ceil, children cover the parent
        internal = np.arange(lo, hi)[idx.child[lo:hi] >= 0]
        for v in internal:
            c = idx.child[v]
            m = idx.end[v] - idx.start[v]
            ml = idx.end[c] - idx.start[c]
            mr = idx.end[c + 1] - idx.start[c + 1]
            assert ml == m // 2 and mr == m - m // 2
            assert idx.start[c] == idx.start[v] and idx.end[c + 1] == idx.end[v]
            assert idx.parent[c] == v and idx.parent[c + 1] == v
            # split value separates the two children
            j, s = idx.split_dim[v], idx.split_val[v]
            assert X[idx.perm[idx.start[c]:idx.end[c]], j].max() <= s
            assert X[idx.perm[idx.start[c + 1]:idx.end[c + 1]], j].min() >= s
        dep = _depths(idx, t)[idx.child[lo:hi] < 0]
        assert abs(int(dep.max()) - expect_depth) <= 1
        assert abs(int(dep.min()) - expect_depth) <= 1
    assert st["depth_max"] == max(_depths(idx, t)[idx.child[idx.node_offset[t]:idx.node_offset[t + 1]] < 0].max()
                                  for t in range(idx.n_trees))
    # build work: every internal node touches m*d coordinates
    m_int = (idx.end - idx.start)[idx.child >= 0]
    assert st["build_coord_ops"] == int(m_int.sum()) * X.shape[1]
    assert st["index_bytes"] > 0 and st["params"]["n_trees"] == 4


# 3. lower-bound validity --------------------------------------------------------
@pytest.mark.parametrize("d", [4, 16, 128])
def test_lower_bound_valid(d):
    X = make_clustered(3000, d)
    idx = RandomizedKDForest(n_trees=3, leaf_size=8, top_dims=2)  # few dims -> repeated splits
    idx.build(X)
    rng = np.random.default_rng(1)
    Q = _queries(20, d, seed=3)
    for q in Q:
        diff = X.astype(np.float64) - q.astype(np.float64)
        dist = np.einsum("ij,ij->i", diff, diff)
        # random nodes
        for v in rng.integers(0, idx.n_nodes, size=100):
            lb = idx.cell_lower_bound(q, v)
            true_min = dist[idx.perm[idx.start[v]:idx.end[v]]].min()
            assert lb <= true_min + 1e-5
        # the keys actually pushed onto the heap during an exact search
        idx.query(q, 10, budget=None, _record=100000)
        nodes, keys = idx._last_rec
        assert len(nodes) > 0
        for v, key in zip(nodes, keys):
            true_min = dist[idx.perm[idx.start[v]:idx.end[v]]].min()
            assert key <= true_min + 1e-5
            assert key == pytest.approx(idx.cell_lower_bound(q, v), abs=1e-9)


# 4. recall and work rise with budget --------------------------------------------
def test_recall_and_work_rise_with_budget():
    d = 64
    X = make_clustered(N, d)
    Q = _queries(100, d)
    K = 10
    truth = np.stack([brute_force_topk(X, q, K)[0] for q in Q])
    idx = RandomizedKDForest()
    idx.build(X)
    recalls, ndists = [], []
    for b in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
        found, nd = [], []
        for q in Q:
            ids, _ = idx.query(q, K, budget=b)
            found.append(ids)
            nd.append(idx.last_ndist)
            assert idx.last_leaves <= b
        recalls.append(recall_at_k(np.stack(found), truth, K))
        ndists.append(np.mean(nd))
    for a, b in zip(recalls, recalls[1:]):
        assert b >= a - 0.01
    assert all(b >= a for a, b in zip(ndists, ndists[1:]))
    assert recalls[-1] > recalls[0] + 0.3
    assert ndists[-1] > ndists[0]


def test_ndist_total_counter():
    X = make_clustered(2000, 16)
    idx = RandomizedKDForest()
    idx.build(X)
    assert idx.ndist_total == 0
    tot = 0
    for q in _queries(5, 16):
        idx.query(q, 5, budget=10)
        tot += idx.last_ndist
        assert idx.last_ndist <= idx.last_leaves * idx.leaf_size
    assert idx.ndist_total == tot > 0


# 5. determinism -------------------------------------------------------------------
def test_determinism():
    d = 32
    X = make_clustered(3000, d)
    Q = _queries(20, d)
    a, b, c = RandomizedKDForest(seed=1), RandomizedKDForest(seed=1), RandomizedKDForest(seed=2)
    for idx in (a, b, c):
        idx.build(X)
    for name in ("split_dim", "split_val", "child", "start", "end", "parent", "perm"):
        assert np.array_equal(getattr(a, name), getattr(b, name))
    assert not np.array_equal(a.split_dim, c.split_dim)
    for q in Q:
        ia, da = a.query(q, 10, budget=20)
        ib, db = b.query(q, 10, budget=20)
        assert np.array_equal(ia, ib) and np.array_equal(da, db)


# 6. contract ------------------------------------------------------------------------
def test_ties_sorted_and_broken_by_id():
    d = 16
    X = make_clustered(2000, d)
    # plant exact duplicates of row 10 at several ids (larger and smaller)
    for j in (3, 500, 1999, 1200):
        X[j] = X[10]
    q = X[10].copy()
    idx = RandomizedKDForest(n_trees=4, leaf_size=8)
    idx.build(X)
    ids, dists = idx.query(q, 10, budget=None)
    tid, tdist = brute_force_topk(X, q, 10)
    assert np.array_equal(ids, tid)
    assert list(ids[:5]) == [3, 10, 500, 1200, 1999]
    assert np.all(dists[:5] == 0.0)
    assert ids.dtype == np.int64 and dists.dtype == np.float32
    assert np.all(np.diff(dists) >= 0)
    # perturbed queries near the duplicates: ties at nonzero distance
    rng = np.random.default_rng(0)
    for _ in range(20):
        qq = (q + 0.05 * rng.standard_normal(d)).astype(np.float32)
        ids, dists = idx.query(qq, 20, budget=None)
        assert np.array_equal(ids, brute_force_topk(X, qq, 20)[0])
        dup = [i for i in ids if i in (3, 10, 500, 1200, 1999)]
        assert dup == sorted(dup)
    # sorted under a budget too
    for b in (1, 3, 7):
        ids, dists = idx.query(qq, 20, budget=b)
        order = np.lexsort((ids, dists))
        assert np.array_equal(order, np.arange(20))


def test_padding_small_budget_and_large_K():
    d = 8
    X = make_clustered(500, d)
    idx = RandomizedKDForest(n_trees=2, leaf_size=4)
    idx.build(X)
    q = _queries(1, d)[0]
    ids, dists = idx.query(q, 50, budget=1)
    seen = idx.last_ndist
    assert 1 <= seen <= 4 and idx.last_leaves == 1
    assert np.all(ids[seen:] == -1) and np.all(np.isinf(dists[seen:]))
    assert np.all(ids[:seen] >= 0) and np.all(np.isfinite(dists[:seen]))
    ids, dists = idx.query(q, 50, budget=0)
    assert np.all(ids == -1) and np.all(np.isinf(dists)) and idx.last_ndist == 0
    # K > n
    ids, dists = idx.query(q, 600, budget=None)
    assert ids.shape == (600,) and dists.shape == (600,)
    assert np.array_equal(ids[:500], brute_force_topk(X, q, 500)[0])
    assert np.all(ids[500:] == -1) and np.all(np.isinf(dists[500:]))
    assert idx.last_ndist == 500  # every point once despite 2 trees


# 7. edge cases ------------------------------------------------------------------------
@pytest.mark.parametrize("n", [1, 2, 5, 15, 16, 17])
def test_tiny_n(n):
    d = 6
    X = make_clustered(n, d, n_clusters=2)
    idx = RandomizedKDForest(leaf_size=16)
    idx.build(X)
    if n <= 16:
        assert idx.n_leaves == idx.n_trees and idx.n_nodes == idx.n_trees
        assert idx.stats()["depth_max"] == 0
    for q in _queries(5, d):
        for K in (1, 3, 20):
            ids, dists = idx.query(q, K)
            kk = min(K, n)
            assert np.array_equal(ids[:kk], brute_force_topk(X, q, kk)[0])
            assert np.all(ids[kk:] == -1)


def test_single_tree():
    d = 64
    X = make_clustered(3000, d)
    idx = RandomizedKDForest(n_trees=1)
    idx.build(X)
    for q in _queries(30, d):
        ids, _ = idx.query(q, 10)
        assert np.array_equal(ids, brute_force_topk(X, q, 10)[0])
        idx.query(q, 10, budget=5)
        assert idx.last_leaves == 5 and idx.last_ndist <= 5 * 16
