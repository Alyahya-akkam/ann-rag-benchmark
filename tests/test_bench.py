"""Tests for annrag.bench and scripts/run_bench.py (independent of the other
methods' modules: a dummy ANNIndex defined here exercises the harness)."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from annrag import bench
from annrag.common import ANNIndex, brute_force_topk, make_clustered, recall_at_k

REPO = Path(__file__).resolve().parents[1]

# Schema copied from the brief, independently of bench.py's constants.
EXPECTED_BUILD = ["run_id", "timestamp_utc", "method", "n", "d", "params_json", "build_seconds",
                  "index_bytes", "peak_rss_bytes", "threads", "seed", "data_tag"]
EXPECTED_QUERY = ["run_id", "timestamp_utc", "method", "n", "d", "params_json", "K", "budget_name",
                  "budget", "recall", "qps", "mean_ms", "median_ms", "p95_ms", "mean_ndist", "nq",
                  "threads", "data_tag"]


class PrefixScan(ANNIndex):
    """Dummy method: exact search restricted to the first `budget` points.

    budget < K returns padded results (-1 / +inf), so it also exercises the
    padding path of the harness.
    """

    name = "prefix"
    budget_name = "prefix_len"

    def __init__(self, seed=7):
        self.seed = seed
        self.ndist_total = 0
        self.calls = 0

    def build(self, X):
        self.X = X
        self.extra = np.zeros(10, dtype=np.int64)

    def query(self, q, K, budget=None):
        self.calls += 1
        m = self.X.shape[0] if budget is None else min(int(budget), self.X.shape[0])
        ids = np.full(K, -1, dtype=np.int64)
        dists = np.full(K, np.inf, dtype=np.float32)
        if m:
            i, d = brute_force_topk(self.X[:m], q, K)
            ids[: len(i)] = i
            dists[: len(d)] = d
        self.ndist_total += m
        return ids, dists

    def stats(self):
        return {"index_bytes": int(self.extra.nbytes), "params": {"seed": self.seed}}


@pytest.fixture(scope="module")
def small():
    A = make_clustered(1530, 16)
    X, Q = np.ascontiguousarray(A[:1500]), np.ascontiguousarray(A[1500:])
    gt = np.stack([brute_force_topk(X, q, 100)[0] for q in Q])
    return X, Q, gt


def test_registry_is_lazy_and_resolves_exact():
    assert set(bench.METHODS) == {"exact", "kdtree", "lsh", "hnsw"}
    assert bench.METHODS["kdtree"] == ("annrag.kdtree", "RandomizedKDForest")
    assert bench.METHODS["lsh"] == ("annrag.lsh", "PStableLSH")
    assert bench.METHODS["hnsw"] == ("annrag.hnsw", "HNSW")
    from annrag.exact import ExactScan

    assert bench.get_method_class("exact") is ExactScan
    with pytest.raises(ValueError):
        bench.get_method_class("nope")


def test_time_build(small):
    X, _, _ = small
    idx = PrefixScan()
    b = bench.time_build(idx, X)
    assert b["build_seconds"] >= 0
    assert b["index_bytes"] == 80
    assert b["peak_rss_bytes"] > 10 * 2**20
    assert b["stats"]["params"] == {"seed": 7}


@pytest.mark.parametrize("K", [1, 10, 100])
def test_run_queries_budget_sweep_with_padding(small, K):
    X, Q, gt = small
    idx = PrefixScan()
    idx.build(X)
    prev = -1.0
    for budget in (5, 50, 500, None):
        idx.calls = 0
        r = bench.run_queries(idx, Q, K, budget, gt, warmup=7, return_ids=True)
        m = 1500 if budget is None else budget
        # independent recall: the dummy's answers are the exact top-K of X[:m]
        exp_ids = np.full((len(Q), K), -1)
        for i, q in enumerate(Q):
            e, _ = brute_force_topk(X[:m], q, K)
            exp_ids[i, : len(e)] = e
        np.testing.assert_array_equal(r["ids"], exp_ids)
        manual = np.mean([len(set(a[a >= 0]) & set(b[:K])) / K for a, b in zip(exp_ids, gt)])
        assert r["recall"] == pytest.approx(manual, abs=1e-12)
        assert r["recall"] == recall_at_k(exp_ids, gt[:, :K], K)
        assert r["recall"] >= prev
        prev = r["recall"]
        assert r["mean_ndist"] == m  # warm-up queries are not counted
        assert r["nq"] == len(Q)
        assert idx.calls == len(Q) + 7
        assert r["qps"] > 0 and r["mean_ms"] > 0
        assert r["median_ms"] <= r["p95_ms"]
        assert r["qps"] == pytest.approx(1e3 / r["mean_ms"], rel=1e-9)
    assert prev == 1.0
    if K > 5:  # budget 5 < K: padded answers never count as hits
        r = bench.run_queries(idx, Q, K, 5, gt, warmup=0, return_ids=True)
        assert (r["ids"][:, 5:] == -1).all()
        assert r["recall"] <= 5 / K
        # with gt = the dummy's own padded answers, the -1s still never match
        r2 = bench.run_queries(idx, Q, K, 5, np.where(r["ids"] < 0, -1, r["ids"]), warmup=0)
        assert r2["recall"] == pytest.approx(5 / K)


def test_run_queries_rejects_bad_output(small):
    X, Q, gt = small

    class Broken(PrefixScan):
        def query(self, q, K, budget=None):
            ids, d = super().query(q, K, budget)
            return ids[:-1], d[:-1]

    idx = Broken()
    idx.build(X)
    with pytest.raises(ValueError):
        bench.run_queries(idx, Q, 10, None, gt, warmup=0)
    with pytest.raises(ValueError):
        bench.run_queries(PrefixScan(), Q, 101, None, gt)


def _qrow(**kw):
    row = dict(run_id="r1", timestamp_utc=bench.utc_now(), method="prefix", n=1500, d=16,
               params_json="{}", K=10, budget_name="prefix_len", budget=None, recall=1.0, qps=10.0,
               mean_ms=1.0, median_ms=1.0, p95_ms=2.0, mean_ndist=3.0, nq=30, threads=1,
               data_tag="synthetic")
    row.update(kw)
    return row


def test_csv_append_schema_and_guards(tmp_path, small):
    X, Q, gt = small
    idx = PrefixScan()
    b = bench.time_build(idx, X)
    brow = dict(run_id="r1", timestamp_utc=bench.utc_now(), method=idx.name, n=1500, d=16,
                params_json=bench.params_json(b["stats"]["params"]), build_seconds=b["build_seconds"],
                index_bytes=b["index_bytes"], peak_rss_bytes=b["peak_rss_bytes"], threads=1,
                seed=7, data_tag="synthetic")
    bench.append_build_row(tmp_path, brow)
    bench.append_build_row(tmp_path, brow)
    for budget in (5, 50, None):
        r = bench.run_queries(idx, Q, 10, budget, gt, warmup=2)
        bench.append_query_row(tmp_path, _qrow(budget=budget, **{k: r[k] for k in (
            "recall", "qps", "mean_ms", "median_ms", "p95_ms", "mean_ndist", "nq")}))
    with open(tmp_path / "build.csv", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == EXPECTED_BUILD and len(rows) == 3
    with open(tmp_path / "query.csv", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == EXPECTED_QUERY and len(rows) == 4
    assert [r[EXPECTED_QUERY.index("budget")] for r in rows[1:]] == ["5", "50", ""]

    import pandas as pd

    q = pd.read_csv(tmp_path / "query.csv")
    assert q["budget"].isna().tolist() == [False, False, True]
    assert q["recall"].iloc[-1] == 1.0

    with pytest.raises(ValueError):  # missing column
        bench.append_query_row(tmp_path, {k: v for k, v in _qrow().items() if k != "qps"})
    with pytest.raises(ValueError):  # unknown column
        bench.append_query_row(tmp_path, _qrow(extra=1))
    with pytest.raises(ValueError):  # bad data tag
        bench.append_query_row(tmp_path, _qrow(data_tag="maybe"))
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "query.csv").write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):  # existing file with another header
        bench.append_query_row(tmp_path / "other", _qrow())


def test_data_tag(tmp_path):
    assert bench.data_tag(tmp_path) == "synthetic"
    (tmp_path / "META.json").write_text("{}")
    assert bench.data_tag(tmp_path) == "real"


def test_run_bench_end_to_end(tmp_path):
    import pandas as pd

    from annrag.data import make_synthetic_dataset

    ddir = make_synthetic_dataset(tmp_path / "data", 3000, 64, 40)
    out = tmp_path / "res"
    env = dict(os.environ, ANNRAG_DATA=str(ddir))
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "make_ground_truth.py"), "--sizes", "3000",
                        "--threads", "2", "--results-out", str(out)],
                       env=env, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stdout + r.stderr
    cmd = [sys.executable, str(REPO / "scripts" / "run_bench.py"), "--method", "exact", "--n", "3000",
           "--budgets", "none", "--K", "1,10,100", "--out", str(out), "--max-queries", "30", "--warmup", "3"]
    for _ in range(2):  # second run must append, not rewrite the header
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout + r.stderr
        assert "recall=1.0000" in r.stdout

    with open(out / "build.csv", newline="") as f:
        assert next(csv.reader(f)) == EXPECTED_BUILD
    with open(out / "query.csv", newline="") as f:
        assert next(csv.reader(f)) == EXPECTED_QUERY
    b = pd.read_csv(out / "build.csv")
    q = pd.read_csv(out / "query.csv")
    assert len(b) == 2 and len(q) == 6
    assert (b["method"] == "exact").all() and (b["data_tag"] == "synthetic").all()
    assert (b["n"] == 3000).all() and (b["d"] == 64).all() and (b["index_bytes"] == 0).all()
    assert (b["threads"] == 1).all() and (b["build_seconds"] >= 0).all()
    assert (q["data_tag"] == "synthetic").all() and (q["recall"] == 1.0).all()
    assert sorted(q["K"].tolist()) == [1, 1, 10, 10, 100, 100]
    assert (q["nq"] == 30).all() and (q["mean_ndist"] == 3000).all()
    assert (q["budget_name"] == "none").all() and q["budget"].isna().all()
    assert (q["threads"] == 1).all() and (q["qps"] > 0).all()
    assert set(q["run_id"]) == set(b["run_id"]) and b["run_id"].nunique() == 2
