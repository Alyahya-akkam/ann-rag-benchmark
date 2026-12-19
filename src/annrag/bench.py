"""Benchmark harness: build timing, per-query timing, recall, CSV output.

Every number in the paper passes through this module, so it is deliberately
small and explicit:

* `time_build`  - wall-clock build time (time.perf_counter), index size,
                  process peak RSS.
* `run_queries` - untimed warm-up queries (Numba compilation is never timed),
                  then every query one at a time, each call timed on its own.
* `append_build_row` / `append_query_row` - append one row to
                  <out_dir>/build.csv or <out_dir>/query.csv, writing the header
                  when the file is new and refusing to append to a file whose
                  header differs from the schema below.

CSV conventions: `params_json` is the index's build parameters as sorted JSON;
`budget` is empty when the budget was None (unlimited); `data_tag` is "real" or
"synthetic" (see `data_tag`).
"""
from __future__ import annotations

import csv
import datetime as _dt
import importlib
import json
import math
import os
import resource
import time
import uuid
from pathlib import Path

import numpy as np

from .common import ANNIndex, recall_at_k

#: method name -> (module, class); imported lazily by `get_method_class`
METHODS = {
    "exact": ("annrag.exact", "ExactScan"),
    "kdtree": ("annrag.kdtree", "RandomizedKDForest"),
    "lsh": ("annrag.lsh", "PStableLSH"),
    "hnsw": ("annrag.hnsw", "HNSW"),
}

BUILD_COLUMNS = (
    "run_id", "timestamp_utc", "method", "n", "d", "params_json",
    "build_seconds", "index_bytes", "peak_rss_bytes", "threads", "seed", "data_tag",
)
QUERY_COLUMNS = (
    "run_id", "timestamp_utc", "method", "n", "d", "params_json",
    "K", "budget_name", "budget", "recall", "qps", "mean_ms", "median_ms",
    "p95_ms", "mean_ndist", "nq", "threads", "data_tag",
)
DATA_TAGS = ("real", "synthetic")


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def get_method_class(name: str):
    """Import and return the index class registered under `name`."""
    try:
        module, cls = METHODS[name]
    except KeyError:
        raise ValueError(f"unknown method {name!r}; known: {sorted(METHODS)}") from None
    return getattr(importlib.import_module(module), cls)


def new_run_id() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]


def utc_now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def peak_rss_bytes() -> int:
    """Peak resident set size of this process so far (Linux: ru_maxrss in KiB)."""
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def current_threads() -> int:
    """Largest thread count among the BLAS/OpenMP pools and Numba."""
    counts = []
    try:
        from threadpoolctl import threadpool_info

        counts += [int(p.get("num_threads", 1)) for p in threadpool_info()]
    except Exception:  # pragma: no cover - threadpoolctl is installed
        pass
    try:
        import numba

        counts.append(int(numba.get_num_threads()))
    except Exception:  # pragma: no cover
        pass
    return max(counts) if counts else 1


def data_tag(directory=None) -> str:
    """"real" if the data directory holds META.json (written only by the
    embedding pipeline), else "synthetic" (make_synthetic_dataset never writes it).
    """
    from . import data as _data

    directory = Path(directory) if directory is not None else _data.data_dir()
    return "real" if (directory / "META.json").is_file() else "synthetic"


def params_json(params) -> str:
    return json.dumps(params or {}, sort_keys=True, separators=(",", ":"))


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return repr(float(v))
    return str(v)


# --------------------------------------------------------------------------- #
# timing
# --------------------------------------------------------------------------- #
def time_build(index: ANNIndex, X) -> dict:
    """Build `index` on X and time it.

    Returns build_seconds (perf_counter wall clock), index_bytes (from
    stats()), peak_rss_bytes (process peak so far: includes X and whatever was
    loaded before the build) and the stats dict itself.
    """
    t0 = time.perf_counter()
    index.build(X)
    t1 = time.perf_counter()
    st = index.stats()
    return {
        "build_seconds": t1 - t0,
        "index_bytes": int(st["index_bytes"]),
        "peak_rss_bytes": peak_rss_bytes(),
        "stats": st,
    }


def run_queries(index: ANNIndex, Q, K: int, budget, gt_ids, warmup: int = 20,
                return_ids: bool = False) -> dict:
    """Run every query of Q one at a time and measure recall and speed.

    `warmup` untimed queries (Q[0], Q[1], ... cycled) run first so that JIT
    compilation and cold caches are never timed; the distance counter is
    read only around the timed loop. recall = common.recall_at_k against
    gt_ids[:, :K]. qps = nq / (sum of per-query times).
    """
    Q = np.asarray(Q)
    nq = Q.shape[0]
    K = int(K)
    gt_ids = np.asarray(gt_ids)
    if gt_ids.shape[0] != nq:
        raise ValueError(f"gt_ids has {gt_ids.shape[0]} rows, Q has {nq}")
    if gt_ids.shape[1] < K:
        raise ValueError(f"ground truth has only {gt_ids.shape[1]} columns, K={K}")
    if nq == 0:
        raise ValueError("no queries")

    for i in range(warmup):
        index.query(Q[i % nq], K, budget)

    found = np.empty((nq, K), dtype=np.int64)
    times = np.empty(nq, dtype=np.float64)
    nd0 = index.ndist_total
    perf = time.perf_counter
    for i in range(nq):
        q = Q[i]
        t0 = perf()
        ids, _ = index.query(q, K, budget)
        t1 = perf()
        times[i] = t1 - t0
        ids = np.asarray(ids)
        if ids.shape != (K,):
            raise ValueError(f"{type(index).__name__}.query returned ids of shape {ids.shape}, expected ({K},)")
        found[i] = ids
    nd1 = index.ndist_total

    total = float(times.sum())
    ms = times * 1e3
    out = {
        "recall": recall_at_k(found, gt_ids[:, :K], K),
        "qps": nq / total if total > 0 else math.inf,
        "mean_ms": float(ms.mean()),
        "median_ms": float(np.median(ms)),
        "p95_ms": float(np.percentile(ms, 95)),
        "mean_ndist": (nd1 - nd0) / nq,
        "nq": nq,
    }
    if return_ids:
        out["ids"] = found
    return out


# --------------------------------------------------------------------------- #
# CSV output
# --------------------------------------------------------------------------- #
def _append_row(path: Path, columns, row: dict) -> None:
    missing = [c for c in columns if c not in row]
    extra = [c for c in row if c not in columns]
    if missing or extra:
        raise ValueError(f"row for {path.name}: missing {missing}, unexpected {extra}")
    if row["data_tag"] not in DATA_TAGS:
        raise ValueError(f"data_tag must be one of {DATA_TAGS}, got {row['data_tag']!r}")
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists() or path.stat().st_size == 0
    if not new:
        with open(path, newline="") as f:
            header = next(csv.reader(f), None)
        if tuple(header or ()) != tuple(columns):
            raise ValueError(f"{path} exists with a different header: {header}")
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(columns)
        w.writerow([_fmt(row[c]) for c in columns])
        f.flush()
        os.fsync(f.fileno())


def append_build_row(out_dir, row: dict) -> Path:
    path = Path(out_dir) / "build.csv"
    _append_row(path, BUILD_COLUMNS, row)
    return path


def append_query_row(out_dir, row: dict) -> Path:
    path = Path(out_dir) / "query.csv"
    _append_row(path, QUERY_COLUMNS, row)
    return path


def append_stats_line(out_dir, run_id: str, method: str, n: int, tag: str, stats: dict) -> Path:
    """Append the full stats() dict of a built index as one JSON line to
    <out_dir>/build_stats.jsonl (method-specific counters such as tree depth,
    build_coord_ops, build_ndist, level histogram)."""
    import json

    def default(o):
        try:
            return o.tolist()
        except AttributeError:
            return str(o)

    path = Path(out_dir) / "build_stats.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps({"run_id": run_id, "timestamp_utc": utc_now(), "method": method,
                            "n": int(n), "data_tag": tag, "stats": stats}, default=default) + "\n")
    return path
