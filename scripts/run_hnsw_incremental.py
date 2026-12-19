#!/usr/bin/env python
"""Benchmark HNSW on all subset sizes with ONE incremental build.

The subsets are nested prefixes of corpus_perm.npy and HNSW inserts points in
id order, so the graph after inserting the first n points is identical to a
from-scratch build on that prefix (tested in tests/test_hnsw.py). We therefore
build once, and at each subset size record the cumulative build time, save a
checkpoint, and run the query sweep against that size's ground truth.

Writes the same build.csv / query.csv / build_stats.jsonl rows as run_bench.py.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from annrag.common import set_single_thread  # noqa: E402

set_single_thread()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sizes", default=None, help="comma list; default: all SUBSET_SIZES")
    ap.add_argument("--params", type=json.loads, default={})
    ap.add_argument("--budgets", default="10,20,40,80,160,320,640")
    ap.add_argument("--K", default="10", help="K values for every size")
    ap.add_argument("--K-full", default="1,10,100", help="K values for the largest size")
    ap.add_argument("--out", default="results")
    ap.add_argument("--ckpt-dir", default=None)
    ap.add_argument("--max-queries", type=int, default=None)
    args = ap.parse_args()

    import numpy as np
    from threadpoolctl import threadpool_limits

    from annrag import bench, data
    from annrag.hnsw import HNSW

    threadpool_limits(1)
    sizes = [int(s) for s in args.sizes.split(",")] if args.sizes else list(data.SUBSET_SIZES)
    budgets = [int(b) for b in args.budgets.split(",")]
    Ks_small = [int(k) for k in args.K.split(",")]
    Ks_full = [int(k) for k in args.K_full.split(",")]
    ckpt = Path(args.ckpt_dir) if args.ckpt_dir else data.data_dir() / "hnsw_ckpt"
    ckpt.mkdir(parents=True, exist_ok=True)

    X = data.load_corpus(max(sizes))
    Q = data.load_queries()
    if args.max_queries:
        Q = Q[: args.max_queries]
    tag = bench.data_tag()
    threads = bench.current_threads()
    run_id = bench.new_run_id()
    # untimed warm-up so Numba compilation is not counted in build_seconds
    warm = HNSW(**args.params)
    warm.build(np.ascontiguousarray(X[:3000]))
    warm.query(Q[0], 10, 50)
    del warm
    idx = HNSW(**args.params)

    for n in sorted(sizes):
        idx.add(X, n, progress=True)
        st = idx.stats()
        idx.save(ckpt / f"hnsw_n{n}.npz")
        pj = bench.params_json({**args.params, **(st.get("params") or {})})
        bench.append_build_row(args.out, {
            "run_id": run_id, "timestamp_utc": bench.utc_now(), "method": "hnsw",
            "n": n, "d": X.shape[1], "params_json": pj,
            "build_seconds": st["build_seconds"], "index_bytes": st["index_bytes"],
            "peak_rss_bytes": bench.peak_rss_bytes(), "threads": threads,
            "seed": st["params"].get("seed"), "data_tag": tag,
        })
        bench.append_stats_line(args.out, run_id, "hnsw", n, tag, st)
        print(f"[{run_id}] hnsw n={n}: cumulative build {st['build_seconds']:.1f}s, "
              f"index {st['index_bytes'] / 2**20:.1f} MiB", flush=True)
        gt_ids, _ = data.load_gt(n)
        gt_ids = gt_ids[: len(Q)]
        for K in (Ks_full if n == max(sizes) else Ks_small):
            for b in budgets:
                r = bench.run_queries(idx, Q, K, b, gt_ids)
                bench.append_query_row(args.out, {
                    "run_id": run_id, "timestamp_utc": bench.utc_now(), "method": "hnsw",
                    "n": n, "d": X.shape[1], "params_json": pj, "K": K,
                    "budget_name": "ef_search", "budget": b, "recall": r["recall"],
                    "qps": r["qps"], "mean_ms": r["mean_ms"], "median_ms": r["median_ms"],
                    "p95_ms": r["p95_ms"], "mean_ndist": r["mean_ndist"], "nq": r["nq"],
                    "threads": threads, "data_tag": tag,
                })
                print(f"  K={K:<3d} ef={b}: recall={r['recall']:.4f} qps={r['qps']:.1f} "
                      f"ndist={r['mean_ndist']:.0f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
