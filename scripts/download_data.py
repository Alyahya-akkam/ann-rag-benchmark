"""Download the BEIR version of Natural Questions (BeIR/nq) from Hugging Face.

Anonymous download (no token is sent) of the corpus and queries parquet files,
pinned to the resolved commit hash, into data/raw/beir_nq/. Verifies the
expected counts (2,681,468 passages, 3,452 queries) and prints examples.

Usage:  .venv/bin/python scripts/download_data.py
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw" / "beir_nq"
DATASET = "BeIR/nq"
CORPUS_FILE = "corpus/corpus-00000-of-00001.parquet"
QUERIES_FILE = "queries/queries-00000-of-00001.parquet"
N_CORPUS = 2_681_468
N_QUERIES = 3_452


def main() -> int:
    from huggingface_hub import HfApi, hf_hub_download
    import pyarrow.parquet as pq

    api = HfApi(token=False)
    sha = api.dataset_info(DATASET).sha
    print(f"{DATASET} resolved revision: {sha}")
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    for fn in (QUERIES_FILE, CORPUS_FILE):
        p = hf_hub_download(DATASET, fn, repo_type="dataset", revision=sha,
                            local_dir=RAW_DIR, token=False)
        print(f"  {fn} -> {p} ({Path(p).stat().st_size / 1e6:.1f} MB)")
    dl_seconds = time.perf_counter() - t0
    print(f"download wall-clock: {dl_seconds:.1f} s")

    corpus_pf = pq.ParquetFile(RAW_DIR / CORPUS_FILE)
    queries = pq.read_table(RAW_DIR / QUERIES_FILE)
    n_c, n_q = corpus_pf.metadata.num_rows, queries.num_rows
    print(f"corpus rows: {n_c}  columns: {corpus_pf.schema_arrow.names}")
    print(f"queries rows: {n_q}  columns: {queries.column_names}")
    if n_c != N_CORPUS or n_q != N_QUERIES:
        print(f"COUNT MISMATCH: expected {N_CORPUS} passages / {N_QUERIES} queries", file=sys.stderr)
        return 1

    first = next(corpus_pf.iter_batches(batch_size=3)).to_pylist()
    print("\nexample passages:")
    for r in first[:3]:
        print(f"  _id={r['_id']!r} title={r['title']!r}\n    text={r['text'][:200]!r}")
    print("\nexample queries:")
    for r in queries.slice(0, 3).to_pylist():
        print(f"  _id={r['_id']!r} text={r['text']!r}")

    info = {"dataset": DATASET, "revision": sha, "files": [CORPUS_FILE, QUERIES_FILE],
            "n_corpus": n_c, "n_queries": n_q, "download_seconds": round(dl_seconds, 2)}
    (RAW_DIR / "DOWNLOAD.json").write_text(json.dumps(info, indent=2))
    print(f"\nwrote {RAW_DIR / 'DOWNLOAD.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
