#!/usr/bin/env python
"""Benchmark one method on one subset size: build once, then sweep K x budget.

Example:
    .venv/bin/python scripts/run_bench.py --method exact --n 100000 --K 1,10,100
    .venv/bin/python scripts/run_bench.py --method hnsw --n 100000 \
        --params '{"M": 16, "ef_construction": 200}' --budgets 10,20,50,100

Appends one row to <out>/build.csv and one row per (K, budget) to
<out>/query.csv. All timed work is single-threaded.
"""
from annrag.common import set_single_thread

set_single_thread()  # must run before numpy / numba are imported

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402


def _parse_budget(tok: str):
    tok = tok.strip()
    if tok.lower() in ("none", "null", "inf", "unlimited"):
        return None
    try:
        return int(tok)
    except ValueError:
        return float(tok)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", required=True, help="exact | kdtree | lsh | hnsw")
    p.add_argument("--n", type=int, required=True, help="subset size (prefix of corpus_perm.npy)")
    p.add_argument("--params", default="{}", help="JSON dict passed to the class constructor")
    p.add_argument("--budgets", default="none", help='comma list of budgets; "none" = unlimited')
    p.add_argument("--K", default="1,10,100", help="comma list of K values")
    p.add_argument("--out", default="results", help="output directory for build.csv / query.csv")
    p.add_argument("--max-queries", type=int, default=None, help="use only the first M queries (smoke tests)")
    p.add_argument("--warmup", type=int, default=20, help="untimed warm-up queries per configuration")
    a = p.parse_args(argv)
    a.params = json.loads(a.params)
    if not isinstance(a.params, dict):
        p.error("--params must be a JSON object")
    a.budgets = [_parse_budget(t) for t in a.budgets.split(",") if t.strip()]
    a.K = [int(t) for t in a.K.split(",") if t.strip()]
    return a


def main(argv=None) -> int:
    args = parse_args(argv)

    import numpy as np  # noqa: F401
    from threadpoolctl import threadpool_limits

    from annrag import bench, data

    threadpool_limits(1)  # belt and braces on top of the env variables
    cls = bench.get_method_class(args.method)
    tag = bench.data_tag()

    X = data.load_corpus(args.n)  # fully in RAM, C-contiguous float32
    Q = data.load_queries()
    gt_ids, _ = data.load_gt(args.n)
    if args.max_queries is not None:
        Q = Q[: args.max_queries]
        gt_ids = gt_ids[: args.max_queries]
    n, d = X.shape
    threads = bench.current_threads()
    run_id = bench.new_run_id()

    # Untimed warm-up build + query on a small prefix, so Numba compilation
    # (or cache loading) is never included in the timed build below.
    warm = cls(**args.params)
    warm.build(X[: min(n, 3000)])
    warm.query(Q[0], min(10, n), None)
    del warm

    index = cls(**args.params)
    b = bench.time_build(index, X)
    params = {**args.params, **(b["stats"].get("params") or {})}
    pj = bench.params_json(params)
    seed = params.get("seed")
    bench.append_build_row(args.out, {
        "run_id": run_id, "timestamp_utc": bench.utc_now(), "method": cls.name or args.method,
        "n": n, "d": d, "params_json": pj, "build_seconds": b["build_seconds"],
        "index_bytes": b["index_bytes"], "peak_rss_bytes": b["peak_rss_bytes"],
        "threads": threads, "seed": seed, "data_tag": tag,
    })
    bench.append_stats_line(args.out, run_id, cls.name or args.method, n, tag, b["stats"])
    print(f"[{run_id}] {args.method} n={n} d={d} params={pj} data={tag} threads={threads}: "
          f"build {b['build_seconds']:.3f}s, index {b['index_bytes'] / 2**20:.1f} MiB, "
          f"peak RSS {b['peak_rss_bytes'] / 2**30:.2f} GiB", flush=True)

    for K in args.K:
        for budget in args.budgets:
            r = bench.run_queries(index, Q, K, budget, gt_ids, warmup=args.warmup)
            bench.append_query_row(args.out, {
                "run_id": run_id, "timestamp_utc": bench.utc_now(), "method": cls.name or args.method,
                "n": n, "d": d, "params_json": pj, "K": K,
                "budget_name": cls.budget_name, "budget": budget,
                "recall": r["recall"], "qps": r["qps"], "mean_ms": r["mean_ms"],
                "median_ms": r["median_ms"], "p95_ms": r["p95_ms"],
                "mean_ndist": r["mean_ndist"], "nq": r["nq"], "threads": threads, "data_tag": tag,
            })
            print(f"  K={K:<3d} {cls.budget_name}={'none' if budget is None else budget}: "
                  f"recall={r['recall']:.4f} qps={r['qps']:.1f} mean={r['mean_ms']:.3f}ms "
                  f"p95={r['p95_ms']:.3f}ms ndist={r['mean_ndist']:.0f} nq={r['nq']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
