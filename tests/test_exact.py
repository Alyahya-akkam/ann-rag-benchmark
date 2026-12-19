"""Tests for annrag.exact.ExactScan and scripts/make_ground_truth.py."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from annrag.common import brute_force_topk, make_clustered, recall_at_k
from annrag.exact import ExactScan

REPO = Path(__file__).resolve().parents[1]
GT_SCRIPT = REPO / "scripts" / "make_ground_truth.py"


def _split(n, nq, d, seed=553):
    A = make_clustered(n + nq, d, seed=seed)
    return np.ascontiguousarray(A[:n]), np.ascontiguousarray(A[n:])


@pytest.fixture(scope="module", params=[8, 64, 384])
def clustered(request):
    d = request.param
    X, Q = _split(5000, 200, d)
    idx = ExactScan()
    idx.build(X)
    return X, Q, idx


# --------------------------------------------------------------------------- #
# agreement with the references
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("K", [1, 10, 100])
def test_matches_brute_force(clustered, K):
    X, Q, idx = clustered
    found, true = [], []
    for q in Q:
        ids, dists = idx.query(q, K)
        bi, bd = brute_force_topk(X, q, K)
        np.testing.assert_array_equal(ids, bi)
        np.testing.assert_allclose(dists, bd, rtol=0, atol=1e-5)
        found.append(ids)
        true.append(bi)
    assert recall_at_k(np.array(found), np.array(true), K) == 1.0


def test_matches_faiss_flat(clustered):
    faiss = pytest.importorskip("faiss")
    X, Q, idx = clustered
    faiss.omp_set_num_threads(1)
    K = 100
    fx = faiss.IndexFlatL2(X.shape[1])
    fx.add(X)
    FD, FI = fx.search(Q, K)
    for qi, q in enumerate(Q):
        ids, dists = idx.query(q, K)
        np.testing.assert_allclose(dists, FD[qi], rtol=0, atol=1e-5)
        mism = np.flatnonzero(ids != FI[qi])
        if mism.size:
            # a mismatch is only allowed where FAISS's id is tied (within 1e-6)
            # with ours at the same rank
            diff = X[FI[qi][mism]].astype(np.float64) - q.astype(np.float64)
            exact_f = np.einsum("ij,ij->i", diff, diff)
            assert np.all(np.abs(exact_f - dists[mism]) <= 1e-6)


# --------------------------------------------------------------------------- #
# contract
# --------------------------------------------------------------------------- #
def test_contract_shape_dtype_order_and_counter():
    X, Q = _split(1000, 10, 32)
    idx = ExactScan()
    idx.build(X)
    assert idx.name == "exact" and idx.budget_name == "none"
    assert idx.ndist_total == 0
    for K in (1, 7, 50):
        ids, dists = idx.query(Q[0], K, budget=123)  # budget is ignored
        assert ids.shape == (K,) and ids.dtype == np.int64
        assert dists.shape == (K,) and dists.dtype == np.float32
        assert np.all(np.diff(dists) >= 0)
        assert len(set(ids.tolist())) == K
    assert idx.ndist_total == 3 * 1000
    st = idx.stats()
    assert st["index_bytes"] == 0 and isinstance(st["params"], dict)
    assert idx.X is X  # reference, not a copy


def test_tie_break_by_smaller_id_with_duplicated_rows():
    rng = np.random.default_rng(1)
    Y, Q = _split(200, 30, 16)
    # every row appears 3 times at scattered positions
    X = np.ascontiguousarray(np.concatenate([Y, Y, Y])[rng.permutation(600)])
    idx = ExactScan()
    idx.build(X)
    # queries: fresh points and exact copies of data rows (distance 0 ties)
    queries = list(Q) + [X[i].copy() for i in rng.choice(600, 20, replace=False)]
    for q in queries:
        for K in (1, 2, 3, 10, 100):
            ids, dists = idx.query(q, K)
            bi, bd = brute_force_topk(X, q, K)
            np.testing.assert_array_equal(ids, bi)
            # explicit: inside every run of equal distances ids ascend
            eq = dists[1:] == dists[:-1]
            assert np.all(ids[1:][eq] > ids[:-1][eq])
    # the copy of a data row finds the smallest id among its 3 copies first, at 0
    q = X[17]
    ids, dists = idx.query(q, 3)
    same = np.flatnonzero((X == q).all(axis=1))
    np.testing.assert_array_equal(ids, same)
    assert dists[0] == 0.0


def test_near_ties_and_imperfect_norms():
    """Many points within float32 rounding of the cut: the margin rule must
    still recover the float64 ordering exactly."""
    rng = np.random.default_rng(5)
    d = 384
    q = rng.standard_normal(d)
    q /= np.linalg.norm(q)
    E = rng.standard_normal((3000, d))
    X = q[None, :] + 1e-3 * E / np.linalg.norm(E, axis=1, keepdims=True)
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    X = np.ascontiguousarray(X, dtype=np.float32)
    X[::7] *= np.float32(1 + 3e-7)  # norms slightly off 1
    idx = ExactScan()
    idx.build(X)
    q32 = q.astype(np.float32)
    for K in (1, 10, 100, 1000):
        ids, _ = idx.query(q32, K)
        bi, _ = brute_force_topk(X, q32, K)
        np.testing.assert_array_equal(ids, bi)


def test_k_larger_than_n_pads():
    X, Q = _split(7, 2, 8)
    idx = ExactScan()
    idx.build(X)
    ids, dists = idx.query(Q[0], 10)
    bi, bd = brute_force_topk(X, Q[0], 7)
    np.testing.assert_array_equal(ids[:7], bi)
    np.testing.assert_allclose(dists[:7], bd, atol=1e-6)
    assert np.all(ids[7:] == -1) and np.all(np.isposinf(dists[7:]))
    ids, dists = idx.query(Q[0], 7)  # K == n: no padding
    np.testing.assert_array_equal(ids, bi)


def test_bad_inputs():
    idx = ExactScan()
    with pytest.raises(RuntimeError):
        idx.query(np.zeros(4, np.float32), 1)
    with pytest.raises(ValueError):
        idx.build(np.zeros((5, 4), np.float64))
    idx.build(make_clustered(10, 4))
    with pytest.raises(ValueError):
        idx.query(np.zeros(4, np.float32), 0)


# --------------------------------------------------------------------------- #
# ground-truth script
# --------------------------------------------------------------------------- #
def _run_gt(data_dir, results_dir, *extra):
    env = dict(os.environ, ANNRAG_DATA=str(data_dir))
    cmd = [sys.executable, str(GT_SCRIPT), "--threads", "2", "--results-out", str(results_dir), *extra]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def _load_gt(data_dir, n):
    with np.load(Path(data_dir) / "gt" / f"gt_n{n}.npz") as z:
        return z["ids"], z["dists"]


def _check_against_exactscan(data_dir, sizes):
    X_all = np.load(Path(data_dir) / "corpus_perm.npy")
    Q = np.load(Path(data_dir) / "queries.npy")
    for n in sizes:
        ids, dists = _load_gt(data_dir, n)
        assert ids.shape == (len(Q), 100) and ids.dtype == np.int32
        assert dists.shape == (len(Q), 100) and dists.dtype == np.float32
        idx = ExactScan()
        idx.build(np.ascontiguousarray(X_all[:n]))
        for qi, q in enumerate(Q):
            ei, ed = idx.query(q, 100)
            np.testing.assert_array_equal(ids[qi], ei.astype(np.int32))
            np.testing.assert_array_equal(dists[qi], ed)  # bit-identical
            if qi < 10:
                bi, _ = brute_force_topk(X_all[:n], q, 100)
                np.testing.assert_array_equal(ids[qi], bi)


def _expected_tie_stats(X, Q):
    """Independent float64 brute force: ties at cut and duplicate pairs."""
    import collections

    ties = collections.Counter()
    pairs = set()
    qwith = 0
    for q in Q:
        diff = X.astype(np.float64) - q.astype(np.float64)
        dist = np.einsum("ij,ij->i", diff, diff)
        order = np.lexsort((np.arange(len(X)), dist))[:101]
        for K in (1, 10, 100):
            ties[K] += int(dist[order[K - 1]] == dist[order[K]])
        seen = collections.defaultdict(list)
        for i in order[:100]:
            seen[X[i].tobytes()].append(int(i))
        found = False
        for group in seen.values():
            group.sort()
            for a in range(len(group)):
                for b in range(a + 1, len(group)):
                    pairs.add((group[a], group[b]))
                    found = True
        qwith += found
    return ties, len(pairs), qwith


def test_ground_truth_matches_exactscan(tmp_path):
    from annrag.data import make_synthetic_dataset

    ddir = make_synthetic_dataset(tmp_path / "data", 2500, 64, 60)
    out = _run_gt(ddir, tmp_path / "res", "--sizes", "300,1000,2500,99999", "--block", "700")
    assert "skip n=99999" in out
    _check_against_exactscan(ddir, [300, 1000, 2500])
    import pandas as pd

    t = pd.read_csv(tmp_path / "res" / "gt_ties.csv")
    assert sorted(set(t["n"])) == [300, 1000, 2500]
    assert set(t["data_tag"]) == {"synthetic"}


@pytest.mark.parametrize("candidates", [160, 101])
def test_ground_truth_counts_planted_ties(tmp_path, candidates):
    """Corpus where every vector occurs exactly 3 times: in each sorted list
    positions (1,2,3), (4,5,6), ... tie, so the K-th and (K+1)-th distances
    tie for K = 1, 10 and 100 for every query. candidates=101 forces the
    fallback path (the heap certificate cannot hold with triplicates)."""
    import pandas as pd

    rng = np.random.default_rng(3)
    Y, Q = _split(700, 25, 24, seed=11)
    X = np.ascontiguousarray(np.concatenate([Y, Y, Y])[rng.permutation(2100)])
    ddir = tmp_path / "data"
    ddir.mkdir()
    np.save(ddir / "corpus_perm.npy", X)
    np.save(ddir / "queries.npy", Q)
    np.save(ddir / "perm.npy", np.arange(len(X)))
    out = _run_gt(ddir, tmp_path / "res", "--sizes", "500,2100", "--block", "512",
                  "--candidates", str(candidates))
    _check_against_exactscan(ddir, [500, 2100])
    if candidates == 101:
        assert "fallback queries 0" not in out

    t = pd.read_csv(tmp_path / "res" / "gt_ties.csv")
    full = t[t["n"] == 2100].set_index("K")
    nq = len(Q)
    for K in (1, 10, 100):
        assert full.loc[K, "ties_at_cut_f64"] == nq
        assert full.loc[K, "ties_at_cut_f32"] == nq
    assert (full["queries_with_dup_top100"] == nq).all()
    for n in (500, 2100):
        ties, npairs, qwith = _expected_tie_stats(X[:n], Q)
        sub = t[t["n"] == n].set_index("K")
        for K in (1, 10, 100):
            assert sub.loc[K, "ties_at_cut_f64"] == ties[K]
        assert (sub["dup_pairs_top100"] == npairs).all()
        assert (sub["queries_with_dup_top100"] == qwith).all()
    # 33 full triples + 1 element of the 34th inside each top-100 -> 99 pairs/query
    assert full["dup_pairs_top100"].iloc[0] >= 99
