"""Acceptance tests for the p-stable LSH index (src/annrag/lsh.py)."""
import numpy as np
import pytest

from annrag.common import brute_force_topk, make_clustered
from annrag.lsh import PStableLSH, _keys_from_proj, collision_probability

N = 5000
NQ = 200


def split(n, d, nq, seed=553):
    """Corpus and held-out queries from the same clustered distribution."""
    A = make_clustered(n + nq, d, seed=seed)
    return np.ascontiguousarray(A[:n]), np.ascontiguousarray(A[n:])


def recall(found, true):
    return len(set(found[found >= 0].tolist()) & set(true.tolist())) / len(true)


def assert_oracle_ids(X, q, ids, dists, gi):
    """ids must equal the float64 oracle's gi, except for the order inside a
    run of bit-identical float32 distances (the contract orders those by id;
    the float64 oracle can still separate them). Same rule as test_hnsw.py."""
    if np.array_equal(ids, gi):
        return
    K = len(gi)
    assert set(ids.tolist()) == set(gi.tolist()), "different sets"
    x64 = X.astype(np.float64)
    q64 = q.astype(np.float64)
    for p in np.nonzero(ids != gi)[0]:
        tie = (p > 0 and dists[p] == dists[p - 1]) or (p + 1 < K and dists[p] == dists[p + 1])
        assert tie, f"pos {p}: order differs outside a float32 tie"
        gap = abs(((x64[ids[p]] - q64) ** 2).sum() - ((x64[gi[p]] - q64) ** 2).sum())
        assert gap < 1e-6, f"pos {p}: float64 gap {gap} is not float32-indistinguishable"


# ---------------------------------------------------------------- 1. recall gate
@pytest.fixture(scope="module", params=[8, 64, 384])
def scan_setup(request):
    d = request.param
    X, Q = split(N, d, NQ)
    idx = PStableLSH(k=12, L=4, w=1e6)
    idx.build(X)
    gt = [brute_force_topk(X, q, 100) for q in Q]
    return X, Q, idx, gt


@pytest.mark.parametrize("K", [1, 10, 100])
def test_recall_gate_degenerate_scan(scan_setup, K):
    X, Q, idx, gt = scan_setup
    st = idx.stats()
    assert st["buckets_nonempty_mean"] == 1.0 and st["bucket_size_max"] == N
    hits = 0
    for q, (gi, gd) in zip(Q, gt):
        ids, dists = idx.query(q, K)
        assert idx.last_ndist == N
        assert ids.dtype == np.int64 and dists.dtype == np.float32
        assert_oracle_ids(X, q, ids, dists, gi[:K])
        np.testing.assert_allclose(dists, gd[:K], rtol=1e-5, atol=1e-6)
        hits += recall(ids, gi[:K]) * K
    assert hits / (len(Q) * K) == 1.0


# ------------------------------------------------- 2. recall vs tables probed
def test_recall_rises_with_tables_and_prefix_rule():
    X, Q = split(N, 64, 100)
    gt = [brute_force_topk(X, q, 10)[0] for q in Q]
    idx = PStableLSH(k=8, L=32, w=1.0)
    idx.build(X)
    budgets = [1, 2, 4, 8, 16, 32]
    rec = np.zeros((len(Q), len(budgets)))
    ncand = np.zeros((len(Q), len(budgets)), dtype=np.int64)
    for i, q in enumerate(Q):
        for j, b in enumerate(budgets):
            ids, _ = idx.query(q, 10, b)
            rec[i, j] = recall(ids, gt[i])
            ncand[i, j] = idx.last_ndist
    # nested candidate sets => per-query recall and candidate count non-decreasing
    assert np.all(np.diff(rec, axis=1) >= 0)
    assert np.all(np.diff(ncand, axis=1) >= 0)
    mean = rec.mean(axis=0)
    assert mean[0] < 0.2 and mean[-1] > 0.7, mean

    # budget=None and budget >= L mean all tables
    q = Q[0]
    a = idx.query(q, 10, None)
    for b in (32, 33, 1000):
        r = idx.query(q, 10, b)
        assert np.array_equal(a[0], r[0]) and np.array_equal(a[1], r[1])

    # first-B-tables == a separate build with L = B, same seed
    for B in (1, 5, 8):
        small = PStableLSH(k=8, L=B, w=1.0)
        small.build(X)
        assert np.array_equal(small.keys, idx.keys[:B])
        assert np.array_equal(small.ids, idx.ids[:B])
        for q in Q[:50]:
            r1 = idx.query(q, 10, B)
            n1 = idx.last_ndist
            r2 = small.query(q, 10)
            assert small.last_ndist == n1
            assert np.array_equal(r1[0], r2[0]) and np.array_equal(r1[1], r2[1])


# ------------------------------------------------- 3. collision probability
def _pairs(dists, d=32, seed=7):
    rng = np.random.default_rng(seed)
    rows = []
    for c in dists:
        x = rng.standard_normal(d)
        x /= np.linalg.norm(x)
        u = rng.standard_normal(d)
        u /= np.linalg.norm(u)
        rows += [x, x + c * u]
    P = np.ascontiguousarray(np.array(rows, dtype=np.float32))
    true = np.linalg.norm(P[0::2].astype(np.float64) - P[1::2].astype(np.float64), axis=1)
    return P, true


def test_collision_probability_closed_form():
    # sanity of the formula itself
    assert collision_probability(0.0, 1.0) == 1.0
    c = np.array([0.1, 0.5, 1.0, 2.0, 4.0])
    p = collision_probability(c, 1.0)
    assert np.all(np.diff(p) < 0) and np.all((p > 0) & (p < 1))
    # depends only on w / c
    np.testing.assert_allclose(collision_probability(2 * c, 2.0), p, rtol=1e-12)
    # numerical integral of the paper's definition: int_0^w (1/c) f(t/c) (1 - t/w) dt
    # with f the density of |N(0,1)|
    from scipy.integrate import quad
    for ci in c:
        f = lambda t: (1 / ci) * 2 * np.exp(-(t / ci) ** 2 / 2) / np.sqrt(2 * np.pi) * (1 - t)
        np.testing.assert_allclose(collision_probability(ci, 1.0), quad(f, 0, 1.0)[0], rtol=1e-8)


@pytest.mark.parametrize("w", [1.0, 2.5])
def test_single_hash_collision_frequency(w):
    P, c = _pairs([0.1, 0.3, 0.6, 1.0, 1.5, 2.5])
    T = 20000  # independent (a, b) draws = tables with k = 1
    idx = PStableLSH(k=1, L=T, w=w, seed=11)
    idx.build(P)
    H = idx.hash_tuples(P)[:, :, 0]  # (2m, T)
    freq = (H[0::2] == H[1::2]).mean(axis=1)
    p = collision_probability(c, w)
    sigma = np.sqrt(p * (1 - p) / T)
    assert np.all(np.abs(freq - p) <= 4 * sigma + 1e-12), (freq, p)


def test_k_function_key_collision_frequency():
    k, T, w = 4, 20000, 1.0
    P, c = _pairs([0.1, 0.25, 0.5, 0.8, 1.2])
    idx = PStableLSH(k=k, L=T, w=w, seed=12)
    idx.build(P)
    keys = idx.hash_keys(P)  # (T, 2m)
    H = idx.hash_tuples(P)  # (2m, T, k)
    key_eq = keys[:, 0::2] == keys[:, 1::2]  # (T, m)
    tup_eq = np.all(H[0::2] == H[1::2], axis=2).T  # (T, m)
    assert np.array_equal(key_eq, tup_eq)
    freq = key_eq.mean(axis=0)
    pk = collision_probability(c, w) ** k
    sigma = np.sqrt(pk * (1 - pk) / T)
    assert np.all(np.abs(freq - pk) <= 4 * sigma + 1e-12), (freq, pk)


# ---------------------------------------------- 64-bit key vs full k-tuple
def _labels(rows):
    return np.unique(rows, axis=0, return_inverse=True)[1].ravel()


@pytest.mark.parametrize("k,w", [(4, 0.6), (12, 1.0), (12, 3.0)])
def test_key_membership_equals_tuple_membership(k, w):
    X, _ = split(N, 64, 1)
    L = 8
    idx = PStableLSH(k=k, L=L, w=w)
    idx.build(X)
    H = idx.hash_tuples(X)  # (n, L, k)
    by_point = np.empty((L, N), dtype=np.uint64)
    for t in range(L):
        by_point[t, idx.ids[t]] = idx.keys[t]
    assert np.array_equal(by_point, idx.hash_keys(X))
    for t in range(L):
        lt = _labels(H[:, t, :])
        lk = _labels(by_point[t][:, None])
        n_pairs = len(np.unique(lt.astype(np.int64) * (N + 1) + lk))
        # same partition of the points  <=>  #tuple classes == #key classes == #pairs
        assert n_pairs == lt.max() + 1 == lk.max() + 1
    # buckets must not be trivial for the test to mean something
    assert idx.stats()["bucket_size_max"] > 1


def test_mixing_hash_injective_on_small_tuples():
    # every tuple in {-3..3}^6 (117,649 tuples) gets a distinct key
    k = 6
    grid = np.stack(np.meshgrid(*[np.arange(-3, 4)] * k, indexing="ij"), -1).reshape(-1, k)
    idx = PStableLSH(k=k, L=1, w=1.0)
    idx.build(make_clustered(10, 8))
    P = grid.astype(np.float32)
    out = np.empty((1, len(P)), dtype=np.uint64)
    B = np.full(k, 0.5)  # floor((h + 0.5) / 1) == h
    _keys_from_proj(P, B, 1.0, idx.R, 1, k, out, 0)
    assert len(np.unique(out[0])) == len(grid)


# -------------------------------------- 4./5. candidates == colliding points
def _ref_tuples(idx, V, eps=1e-5):
    """Slow float64 reference: full tuples and an 'ambiguous' flag for values
    within eps of a bucket boundary (float32 projection rounding)."""
    z = (V.astype(np.float64) @ idx.A.astype(np.float64) + idx.B) / idx.w
    H = np.floor(z).astype(np.int64)
    frac = z - np.floor(z)
    amb = np.minimum(frac, 1 - frac) < eps
    m = V.shape[0]
    return H.reshape(m, idx.L, idx.k), amb.reshape(m, idx.L, idx.k).any(axis=2)


def test_candidates_are_exactly_the_colliding_points():
    X, Q = split(3000, 32, 60)
    idx = PStableLSH(k=6, L=10, w=0.8)
    idx.build(X)
    HX, aX = _ref_tuples(idx, X)
    HQ, aQ = _ref_tuples(idx, Q)
    n = X.shape[0]
    checked = 0
    for budget in (1, 4, 10):
        for i, q in enumerate(Q):
            ids, dists = idx.query(q, n, budget)
            cand = set(ids[ids >= 0].tolist())
            assert len(cand) == idx.last_ndist
            strict, loose = set(), set()
            nonempty = 0
            for t in range(budget):
                match = np.all(HX[:, t, :] == HQ[i, t], axis=1)
                nonempty += bool(match.any())
                if aQ[i, t]:
                    loose |= set(range(n))
                    continue
                strict |= set(np.flatnonzero(match & ~aX[:, t]).tolist())
                loose |= set(np.flatnonzero(match | aX[:, t]).tolist())
            # 4. no false negatives inside a probed bucket
            assert strict <= cand
            # 5. every returned id really collided with q in a probed table
            assert cand <= loose
            if not aQ[i, :budget].any() and not aX[:, :budget].any():
                assert idx.last_buckets_nonempty == nonempty
            checked += len(strict)
    assert checked > 1000  # the buckets were not all empty


def test_results_exact_sorted_ties_and_padding():
    d = 48
    X, Q = split(4000, d, 40)
    X = X.copy()
    # planted duplicates: rows 1000..1049 copy rows 0..49, and rows 2000..2049 too
    X[1000:1050] = X[0:50]
    X[2000:2050] = X[0:50]
    Qd = np.concatenate([Q, X[0:20]])  # queries that sit exactly on duplicates
    idx = PStableLSH(k=6, L=12, w=0.9)
    idx.build(X)
    n = X.shape[0]
    for q in Qd:
        allc, _ = idx.query(q, n)
        cand = np.sort(allc[allc >= 0])
        for K in (1, 10, 100):
            ids, dists = idx.query(q, K)
            assert len(ids) == K and len(dists) == K
            nf = min(K, len(cand))
            # identical to brute force restricted to the candidate set
            gi, gd = brute_force_topk(X[cand], q, nf)
            assert np.array_equal(ids[:nf], cand[gi])
            np.testing.assert_allclose(dists[:nf], gd, rtol=1e-5, atol=1e-6)
            # exact distances, ascending, ties by smaller id
            real = ((X[ids[:nf]].astype(np.float64) - q.astype(np.float64)) ** 2).sum(1)
            np.testing.assert_allclose(dists[:nf], real, rtol=1e-6, atol=1e-7)
            for a in range(nf - 1):
                assert (dists[a], ids[a]) < (dists[a + 1], ids[a + 1])
            # padding
            assert np.all(ids[nf:] == -1) and np.all(np.isinf(dists[nf:]))
    # duplicate queries: the three copies come first, smaller id first
    for j in range(20):
        ids, dists = idx.query(X[j], 3)
        assert list(ids) == [j, 1000 + j, 2000 + j] and np.all(dists == 0)

    # far-away query: nothing collides
    far = np.full(d, 50.0, dtype=np.float32)
    ids, dists = idx.query(far, 5)
    assert np.all(ids == -1) and np.all(np.isinf(dists))
    assert idx.last_ndist == 0 and idx.last_buckets_nonempty == 0

    # K > n on the degenerate (scan) index
    sc = PStableLSH(k=4, L=2, w=1e6)
    sc.build(X)
    ids, dists = sc.query(Q[0], n + 7)
    gi, gd = brute_force_topk(X, Q[0], n)
    assert np.array_equal(ids[:n], gi)
    assert np.all(ids[n:] == -1) and np.all(np.isinf(dists[n:]))


# ------------------------------------------------ 6. determinism, max_cand
def test_determinism_in_seed():
    X, Q = split(3000, 64, 20)
    a, b, c = (PStableLSH(k=8, L=6, w=1.0, seed=s) for s in (553, 553, 554))
    for i in (a, b, c):
        i.build(X)
    assert np.array_equal(a.keys, b.keys) and np.array_equal(a.ids, b.ids)
    assert np.array_equal(a.A, b.A) and np.array_equal(a.B, b.B)
    assert not np.array_equal(a.A, c.A) and not np.array_equal(a.keys, c.keys)
    for q in Q:
        ra, rb = a.query(q, 10), b.query(q, 10)
        assert np.array_equal(ra[0], rb[0]) and np.array_equal(ra[1], rb[1])
    assert a.stats() == b.stats()


def test_max_candidates_and_ndist_counter():
    X, Q = split(4000, 64, 50)
    L = 16
    full = PStableLSH(k=6, L=L, w=1.0)
    capped = PStableLSH(k=6, L=L, w=1.0, max_candidates=3 * L)
    full.build(X)
    capped.build(X)
    total = 0
    hit_cap = 0
    for q in Q:
        idf, _ = full.query(q, 4000)
        nf = full.last_ndist
        idc, dc = capped.query(q, 10)
        nc = capped.last_ndist
        total += nc
        assert nc == min(nf, 3 * L)
        hit_cap += nc == 3 * L
        # capped candidates are a subset of the full candidate set
        allc, _ = capped.query(q, 4000)
        assert capped.last_ndist == nc
        total += nc
        assert set(allc[allc >= 0].tolist()) <= set(idf[idf >= 0].tolist())
        assert np.array_equal(allc[:10], idc)
    assert hit_cap > 0
    assert capped.ndist_total == total
    assert capped.stats()["params"]["max_candidates"] == 3 * L
