#!/usr/bin/env python3
"""Reference check of our implementations against FAISS -> results/faiss_reference_check.csv.

Purpose: the paper's statement on agreement with FAISS quotes a measured number from this
file, not the tolerance of a test.

Data: exactly the construction of tests/test_hnsw.py (fixture `big`, used by
test_recall_close_to_faiss): one draw annrag.common.make_clustered(20,000 + 200, d,
seed=553), the first 20,000 rows are the data, the last 200 the queries, for d in {64, 384}.
Ground truth: exact top-10 in float64 with ties broken by id (as exact_ids() in that test).

Rows written (one per d and check):
  check=hnsw_recall10, ef in {10, 50, 200}: Recall@10 of our HNSW (M=16,
      ef_construction=200, seed=553) and of faiss.IndexHNSWFlat(d, 16) with
      efConstruction=200, efSearch=ef, one thread; abs_gap = |ours - faiss|.
  check=exact_top10_identical: fraction of queries for which our ExactScan and
      faiss.IndexFlatL2 return the same top-10 ids in the same order (value_ours),
      and the largest absolute difference of the returned squared distances (abs_gap).
Usage: .venv/bin/python scripts/record_reference_checks.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import faiss  # noqa: E402

from annrag.common import make_clustered, recall_at_k  # noqa: E402
from annrag.exact import ExactScan  # noqa: E402
from annrag.hnsw import HNSW  # noqa: E402

OUT = ROOT / "results" / "faiss_reference_check.csv"
N, NQ, K, M, EFC, SEED = 20_000, 200, 10, 16, 200, 553
DIMS = (64, 384)
EFS = (10, 50, 200)


def split(n, nq, d, seed=SEED):
    A = make_clustered(n + nq, d, seed=seed)
    return np.ascontiguousarray(A[:n]), np.ascontiguousarray(A[n:])


def exact_ids(X, Q, k):
    X64 = X.astype(np.float64)
    nx = np.einsum("ij,ij->i", X64, X64)
    out = np.empty((len(Q), k), np.int64)
    for i, q in enumerate(Q.astype(np.float64)):
        d = nx - 2.0 * (X64 @ q) + q @ q
        out[i] = np.lexsort((np.arange(len(X)), d))[:k]
    return out


def main():
    faiss.omp_set_num_threads(1)
    rows = []
    for d in DIMS:
        X, Q = split(N, NQ, d)
        gt = exact_ids(X, Q, K)
        ours = HNSW(M=M, ef_construction=EFC, seed=SEED)
        ours.build(X)
        ref = faiss.IndexHNSWFlat(d, M)
        ref.hnsw.efConstruction = EFC
        ref.add(X)
        for ef in EFS:
            r_ours = recall_at_k(np.stack([ours.query(q, K, ef)[0] for q in Q]), gt, K)
            ref.hnsw.efSearch = ef
            _, I = ref.search(Q, K)
            r_faiss = recall_at_k(I, gt, K)
            rows.append({"d": d, "n": N, "nq": NQ, "K": K, "check": "hnsw_recall10", "ef_search": ef,
                         "value_ours": r_ours, "value_faiss": r_faiss, "abs_gap": abs(r_ours - r_faiss)})
        ex = ExactScan()
        ex.build(X)
        fx = faiss.IndexFlatL2(d)
        fx.add(X)
        FD, FI = fx.search(Q, K)
        same, dgap = 0, 0.0
        for i, q in enumerate(Q):
            ids, dists = ex.query(q, K)
            same += int(np.array_equal(ids, FI[i]))
            dgap = max(dgap, float(np.max(np.abs(dists.astype(np.float64) - FD[i]))))
        rows.append({"d": d, "n": N, "nq": NQ, "K": K, "check": "exact_top10_identical", "ef_search": np.nan,
                     "value_ours": same / NQ, "value_faiss": np.nan, "abs_gap": dgap})
    df = pd.DataFrame(rows)
    df["faiss_version"] = faiss.__version__
    df["faiss_threads"] = 1
    df.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
