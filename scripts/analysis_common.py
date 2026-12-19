"""Shared helpers for the analysis scripts.

Nothing here is timed. The scripts that import this module read results/ and
data/ and write only derived files (results/*.csv, results/figures/).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

for p in (ROOT / "src", ROOT / "scripts"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

N_FULL = 2_681_468
SIZES = (10_000, 30_000, 100_000, 300_000, 1_000_000, N_FULL)
SEED = 553

# Benchmark record (read only). The analysis never writes these.
BENCH_FILES = ("build.csv", "query.csv", "build_stats.jsonl", "gt_ties.csv")

# LSH configurations of the benchmark (scripts/run_all_benchmarks.sh):
# A, B, C tuned on pilots; T = k and w prescribed by the analysis (L truncated).
LSH_LABELS = {(12, 3.0): "A", (16, 3.0): "B", (20, 4.0): "C", (32, 2.64): "T"}


def lsh_label(params: dict) -> str:
    return LSH_LABELS[(int(params["k"]), round(float(params["w"]), 2))]


def config_label(method: str, params_json: str) -> str:
    """Short label for a (method, params) configuration."""
    if method == "lsh":
        p = json.loads(params_json)
        return f"lsh{lsh_label(p)}"
    return method


def load_query():
    import pandas as pd

    q = pd.read_csv(RESULTS / "query.csv")
    q["config"] = [config_label(m, p) for m, p in zip(q.method, q.params_json)]
    return q


def load_build():
    import pandas as pd

    b = pd.read_csv(RESULTS / "build.csv")
    b["config"] = [config_label(m, p) for m, p in zip(b.method, b.params_json)]
    return b


def load_build_stats():
    rows = []
    with open(RESULTS / "build_stats.jsonl") as fh:
        for line in fh:
            r = json.loads(line)
            r["config"] = config_label(r["method"], json.dumps(r["stats"].get("params", {})))
            rows.append(r)
    return rows


def write_csv(df, name: str):
    """Write a DataFrame to results/<name>, refusing to touch benchmark files."""
    if name in BENCH_FILES:
        raise RuntimeError(f"refusing to overwrite benchmark file {name}")
    path = RESULTS / name
    df.to_csv(path, index=False, float_format="%.10g")
    print(f"wrote {path.relative_to(ROOT)} ({len(df)} rows)")
    return path
