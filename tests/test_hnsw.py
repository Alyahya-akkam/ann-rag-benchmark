"""Acceptance tests for annrag.hnsw (HNSW, Malkov and Yashunin Alg. 1-5).

Run:  .venv/bin/python -m pytest tests/test_hnsw.py -q
"""
from __future__ import annotations

import numpy as np
import pytest

from annrag.common import brute_force_topk, make_clustered, recall_at_k
from annrag.hnsw import HNSW, draw_levels

M = 16


def split(n, nq, d, seed=553):
    """n data rows and nq query rows from one make_clustered draw (same clusters)."""
    A = make_clustered(n + nq, d, seed=seed)
    return np.ascontiguousarray(A[:n]), np.ascontiguousarray(A[n:])


def exact_ids(X, Q, K):
    """Exact top-K ids (float64, ties by id) for every query row."""
    X64 = X.astype(np.float64)
    nx = np.einsum("ij,ij->i", X64, X64)
    out = np.empty((len(Q), K), np.int64)
    for i, q in enumerate(Q.astype(np.float64)):
        d = nx - 2.0 * (X64 @ q) + q @ q
        out[i] = np.lexsort((np.arange(len(X)), d))[:K]
    return out


def run(index, Q, K, budget):
    return np.stack([index.query(q, K, budget)[0] for q in Q])


# --------------------------------------------------------------------------- #
# shared builds
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module", params=[8, 64, 384], ids=lambda d: f"d{d}")
def gate(request):
    d = request.param
    X, Q = split(5000, 200, d)
    index = HNSW(M=M, ef_construction=200, seed=553)
    index.build(X)
    return d, X, Q, index


@pytest.fixture(scope="module", params=[64, 384], ids=lambda d: f"d{d}")
def big(request):
    d = request.param
    X, Q = split(20_000, 200, d)
    index = HNSW(M=M, ef_construction=200, seed=553)
    index.build(X)
    gt = exact_ids(X, Q, 10)
    return d, X, Q, index, gt


# --------------------------------------------------------------------------- #
# 1. recall gate: ef = n  ->  exactly the brute-force answer
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("K", [1, 10, 100])
def test_recall_gate_exact_with_unlimited_budget(gate, K):
    d, X, Q, index = gate
    found = np.empty((len(Q), K), np.int64)
    order_diffs = 0
    for i, q in enumerate(Q):
        ids, dists = index.query(q, K, None)
        gi, gd = brute_force_topk(X, q, K)
        found[i] = ids
        # distances are squared Euclidean, accurate to ~1e-5
        np.testing.assert_allclose(dists, gd, rtol=0, atol=1e-5)
        if not np.array_equal(ids, gi):
            # Same set; the only allowed difference is the order inside a run of
            # bit-identical float32 distances, which the contract orders by id
            # while the float64 oracle can still separate them.
            assert set(ids.tolist()) == set(gi.tolist()), f"query {i}: different sets"
            for p in np.nonzero(ids != gi)[0]:
                tie = (p > 0 and dists[p] == dists[p - 1]) or (p + 1 < K and dists[p] == dists[p + 1])
                assert tie, f"query {i} pos {p}: order differs outside a float32 tie"
                x64 = X.astype(np.float64)
                q64 = q.astype(np.float64)
                gap = abs(((x64[ids[p]] - q64) ** 2).sum() - ((x64[gi[p]] - q64) ** 2).sum())
                assert gap < 1e-6, f"query {i} pos {p}: float64 gap {gap} is not float32-indistinguishable"
            order_diffs += 1
    assert recall_at_k(found, np.stack([brute_force_topk(X, q, K)[0] for q in Q]), K) == 1.0
    print(f"\n[gate d={d} K={K}] recall 1.0; queries with float32-tie order differences: {order_diffs}/200")


def test_gate_graphs_fully_reachable(gate):
    """Every layer-0 node is reachable from the entry point (why ef = n is exact)."""
    d, X, Q, index = gate
    reach = index.reachable_layer0()
    assert reach.all(), f"d={d}: {(~reach).sum()} layer-0 nodes unreachable from the entry point"


# --------------------------------------------------------------------------- #
# 2. graph invariants
# --------------------------------------------------------------------------- #
def test_graph_invariants(big):
    d, X, Q, index, _ = big
    n = index.n
    assert n == len(X)
    lev = index.levels[:n].astype(np.int64)
    L = index.max_level
    assert lev.max() == L
    assert lev[index.entry_point] == L, "entry point must have the maximum level"
    for i in range(n):
        for layer in range(0, lev[i] + 1):
            nb = index.neighbors(i, layer)
            mmax = 2 * M if layer == 0 else M
            assert len(nb) <= mmax
            assert len(np.unique(nb)) == len(nb), f"duplicate neighbours of {i} on layer {layer}"
            assert not np.any(nb == i), f"self-loop at {i} on layer {layer}"
            assert np.all((nb >= 0) & (nb < n)), f"neighbour id out of range at {i}"
            assert np.all(lev[nb] >= layer), f"point below layer {layer} linked from {i}"
        for layer in range(lev[i] + 1, L + 1):
            assert len(index.neighbors(i, layer)) == 0
    # every point has at least one out-link on layer 0, unused slots are -1
    assert np.all(index.deg0[:n] >= 1)
    for i in range(0, n, 97):
        assert np.all(index.links0[i, index.deg0[i]:] == -1)
    # upper-layer storage exists exactly for points with level >= 1
    assert np.all((index.uoff[:n] >= 0) == (lev >= 1))
    assert index.rows == int(lev.sum())


def test_level_distribution(big):
    """P(level >= l) = M^-l: chi-square on the n = 20,000 index, plus a 2M-draw check."""
    from scipy.stats import chisquare

    d, X, Q, index, _ = big
    lev = index.levels[: index.n].astype(np.int64)
    n = len(lev)
    probs = np.array([M ** -l - M ** -(l + 1) for l in range(3)] + [M ** -3.0])
    obs = np.array([np.sum(lev == 0), np.sum(lev == 1), np.sum(lev == 2), np.sum(lev >= 3)])
    res = chisquare(obs, probs * n)
    assert res.pvalue > 1e-3, (obs, probs * n, res)
    # many more draws: tail frequencies within 5 standard errors
    big_lev = draw_levels(553, 0, 2_000_000, 1.0 / np.log(M)).astype(np.int64)
    for l in range(1, 5):
        p = M ** -l
        f = np.mean(big_lev >= l)
        se = np.sqrt(p * (1 - p) / len(big_lev))
        assert abs(f - p) < 5 * se, (l, f, p)


def test_levels_depend_only_on_seed_and_id():
    mL = 1.0 / np.log(M)
    a = draw_levels(553, 0, 50_000, mL)
    b = np.concatenate([draw_levels(553, 0, 777, mL), draw_levels(553, 777, 30_000, mL),
                        draw_levels(553, 30_000, 50_000, mL)])
    assert np.array_equal(a, b)
    assert np.array_equal(a[:1000], draw_levels(553, 0, 1000, mL))
    assert not np.array_equal(a, draw_levels(554, 0, 50_000, mL))


# --------------------------------------------------------------------------- #
# 3. SEARCH-LAYER behaviour and the ef_search knob
# --------------------------------------------------------------------------- #
def test_search_layer_sorted_and_not_worse_than_greedy(big):
    d, X, Q, index, _ = big
    for q in Q:
        ep = index.descend(q)
        g_id, g_d = index.greedy_layer(q, ep, 0)
        for ef in (1, 5, 20, 100):
            ids, ds = index.search_layer(q, [ep], ef, 0)
            assert len(ids) == min(ef, index.n)
            assert np.all(np.lexsort((ids, ds)) == np.arange(len(ids))), "W not sorted by (dist, id)"
            assert ds[0] <= g_d, f"ef={ef}: SEARCH-LAYER worse than greedy"
            if ef == 1:  # SEARCH-LAYER with ef = 1 is the greedy walk
                assert ids[0] == g_id
            true = ((X[ids].astype(np.float64) - q.astype(np.float64)) ** 2).sum(1)
            np.testing.assert_allclose(ds, true, rtol=0, atol=1e-5)


def test_recall_non_decreasing_in_ef(big):
    d, X, Q, index, gt = big
    recalls = [recall_at_k(run(index, Q, 10, ef), gt, 10) for ef in (10, 20, 40, 80, 160, 320)]
    for a, b in zip(recalls, recalls[1:]):
        assert b >= a - 0.005, recalls
    assert recalls[-1] >= 0.95, recalls


# --------------------------------------------------------------------------- #
# 4. incremental building and persistence
# --------------------------------------------------------------------------- #
GRAPH_ARRAYS = ("levels", "links0", "deg0", "uoff")


def assert_same_graph(a: HNSW, b: HNSW):
    assert a.n == b.n and a.rows == b.rows
    for name in GRAPH_ARRAYS:
        assert np.array_equal(getattr(a, name)[: a.n], getattr(b, name)[: b.n]), name
    assert np.array_equal(a.lup[: a.rows], b.lup[: b.rows])
    assert np.array_equal(a.dup[: a.rows], b.dup[: b.rows])
    assert np.array_equal(a.state[:3], b.state[:3])
    assert a.build_ndist == b.build_ndist


@pytest.fixture(scope="module")
def inc_data():
    A = make_clustered(4000, 48, seed=11)
    scratch = HNSW(M=M, ef_construction=100, seed=553)
    scratch.build(A[:3000].copy())
    return A, scratch


def test_incremental_equals_from_scratch(inc_data):
    A, scratch = inc_data
    inc = HNSW(M=M, ef_construction=100, seed=553)
    for upto in (1, 2, 1000, 1001, 1700, 3000):      # includes tiny steps (geometric growth)
        inc.add(A, upto)
    assert_same_graph(inc, scratch)
    other = HNSW(M=M, ef_construction=100, seed=553)
    other.add(A, 3000, chunk=137)                     # chunking of the Numba calls is irrelevant
    assert_same_graph(other, scratch)
    for q in A[3000:3020]:
        for budget in (10, 100, None):
            a = inc.query(q, 10, budget)
            b = scratch.query(q, 10, budget)
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_add_rejects_other_data(inc_data):
    A, _ = inc_data
    inc = HNSW(M=M, ef_construction=100)
    inc.add(A, 500)
    B = A.copy()
    B[123] = B[124]
    B[0] = B[1]
    with pytest.raises(ValueError):
        inc.add(B, 600)
    inc.add(A.copy(), 600)                             # identical content is fine


def test_save_load_roundtrip(inc_data, tmp_path):
    A, scratch = inc_data
    part = HNSW(M=M, ef_construction=100, seed=553)
    part.add(A, 1700)
    path = tmp_path / "hnsw_ckpt.npz"
    part.save(path)
    loaded = HNSW.load(path, A)
    assert_same_graph(loaded, part)
    for q in A[3000:3030]:
        for K, budget in ((10, 10), (10, 64), (50, None)):
            a = part.query(q, K, budget)
            b = loaded.query(q, K, budget)
            assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
    loaded.add(A, 3000)                                # continue after a "crash"
    assert_same_graph(loaded, scratch)
    assert loaded.stats()["params"] == scratch.stats()["params"]
    bad = A.copy()
    bad[0] += 1.0
    with pytest.raises(ValueError):
        HNSW.load(path, bad)


# --------------------------------------------------------------------------- #
# 5. reference check against faiss.IndexHNSWFlat
# --------------------------------------------------------------------------- #
def test_recall_close_to_faiss(big):
    faiss = pytest.importorskip("faiss")
    faiss.omp_set_num_threads(4)
    d, X, Q, index, gt = big
    ref = faiss.IndexHNSWFlat(d, M)
    ref.hnsw.efConstruction = 200
    ref.add(X)
    rows = []
    for ef in (10, 50, 200):
        ours = recall_at_k(run(index, Q, 10, ef), gt, 10)
        ref.hnsw.efSearch = ef
        _, I = ref.search(Q, 10)
        theirs = recall_at_k(I, gt, 10)
        rows.append((ef, ours, theirs))
    print(f"\n[faiss d={d}] (ef, ours, faiss): {rows}")
    for ef, ours, theirs in rows:
        assert abs(ours - theirs) <= 0.03, rows


# --------------------------------------------------------------------------- #
# 6. contract
# --------------------------------------------------------------------------- #
def test_results_sorted_ties_by_id_and_types(big):
    d, X, Q, index, _ = big
    for q in Q[:50]:
        for K, budget in ((1, 10), (10, 10), (10, 3), (100, 50)):
            ids, dists = index.query(q, K, budget)
            assert ids.shape == (K,) and ids.dtype == np.int64
            assert dists.shape == (K,) and dists.dtype == np.float32
            assert np.all(np.diff(dists) >= 0)
            same = dists[1:] == dists[:-1]
            assert np.all(ids[1:][same] > ids[:-1][same])
            assert len(np.unique(ids)) == K


def test_planted_duplicates_tie_break():
    X = make_clustered(3000, 16, seed=5)
    X[2500] = X[10]
    X[700] = X[10]
    X[1999] = X[3]
    X[42] = X[3]
    index = HNSW(M=M, ef_construction=100)
    index.build(X)
    for budget in (None, 50, 10):
        ids, dists = index.query(X[10], 3, budget)
        assert ids.tolist() == [10, 700, 2500] and np.all(dists == 0), (budget, ids, dists)
        ids, dists = index.query(X[3], 3, budget)
        assert ids.tolist() == [3, 42, 1999] and np.all(dists == 0), (budget, ids, dists)
    for q in (X[10], X[3], X[1000]):
        ids, dists = index.query(q, 20, None)
        gi, gd = brute_force_topk(X, q, 20)
        assert np.array_equal(ids, gi)


def test_padding_and_tiny_indexes():
    X = make_clustered(5, 8, seed=2)
    index = HNSW()
    index.build(X)
    for budget in (None, 1, 100):
        ids, dists = index.query(X[2], 10, budget)
        gi, gd = brute_force_topk(X, X[2], 5)
        assert np.array_equal(ids[:5], gi) and np.all(ids[5:] == -1)
        assert np.all(np.isinf(dists[5:])) and np.all(np.isfinite(dists[:5]))
    one = HNSW()
    one.build(X[:1].copy())
    ids, dists = one.query(X[3], 3, None)
    assert ids.tolist() == [0, -1, -1] and np.isinf(dists[1:]).all()
    two = HNSW()
    two.build(X[:2].copy())
    for q in (X[0], X[1], X[4]):
        ids, dists = two.query(q, 2, 1)
        assert np.array_equal(ids, brute_force_topk(X[:2], q, 2)[0])
    empty = HNSW()
    empty.build(np.zeros((0, 8), np.float32))
    ids, dists = empty.query(X[0], 4, None)
    assert np.all(ids == -1) and np.all(np.isinf(dists))


def test_determinism_in_seed():
    X = make_clustered(2000, 24, seed=9)
    a, b, c = HNSW(seed=1), HNSW(seed=1), HNSW(seed=2)
    for idx in (a, b, c):
        idx.build(X)
    assert_same_graph(a, b)
    # The seed drives the levels, hence the upper layers. (Layer 0 can come out
    # identical: at this size the ef_construction = 200 search is effectively
    # exact from any entry point.)
    assert not np.array_equal(a.levels[: a.n], c.levels[: c.n])
    assert a.rows != c.rows or not np.array_equal(a.lup[: a.rows], c.lup[: c.rows])


def test_counters_and_stats(big):
    d, X, Q, index, _ = big
    before = index.ndist_total
    index.query(Q[0], 10, 50)
    st = index.stats()
    assert st["last_ndist"] > 0 and st["last_hops"] > 0
    assert index.ndist_total == before + st["last_ndist"]
    assert st["n"] == len(X) and st["build_ndist"] > 0
    assert st["params"]["M"] == M and st["params"]["M0"] == 2 * M
    assert st["params"]["ef_construction"] == 200
    assert st["points_on_layer"][0] == len(X)
    assert sum(st["points_with_level"]) == len(X)
    assert st["max_level"] == len(st["points_on_layer"]) - 1
    assert 1 <= st["mean_degree0"] <= 2 * M
    assert st["index_bytes"] > len(X) * 2 * M * 4
    assert st["build_ndist_select"] + st["build_ndist_shrink"] < st["build_ndist"]
