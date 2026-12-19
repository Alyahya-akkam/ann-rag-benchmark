"""Embed BeIR/nq passages and questions with all-MiniLM-L6-v2 into the
project's on-disk layout (see src/annrag/data.py).

Outputs in --out (default data/):
    corpus_perm.npy  (n, 384) float32 unit-norm; row i = original doc perm[i]
    perm.npy         (n,) int64
    corpus_ids.npy   (N,) corpus `_id` strings in ORIGINAL order (always the full corpus)
    queries.npy      (3452, 384) float32 unit-norm, original order
    query_ids.npy, queries_text.json, META.json

perm = np.random.default_rng(553).permutation(N) over the full corpus. With
--limit n only the first n rows of that permuted order are embedded, i.e. the
output is an exact prefix of the full run (perm.npy = perm_full[:n]).

Passage text: title + " " + text if title is non-empty, else text (BEIR
convention for sentence-transformers). Queries: the question text as is.

Resumable: the corpus is processed in blocks of permuted rows; finished blocks
are recorded in _progress.json and skipped on restart.

Usage:
    .venv/bin/python scripts/embed.py --limit 20000 --out data/sample20k --precision fp32
    .venv/bin/python scripts/embed.py --precision fp32           # full run into data/
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import sys
import time
from pathlib import Path

THREADS = 4
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, str(THREADS))
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw" / "beir_nq"
HF_CACHE = REPO_ROOT / "data" / "hf_cache"
CORPUS_FILE = RAW_DIR / "corpus" / "corpus-00000-of-00001.parquet"
QUERIES_FILE = RAW_DIR / "queries" / "queries-00000-of-00001.parquet"
DATASET = "BeIR/nq"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
SEED = 553
N_CORPUS = 2_681_468
N_QUERIES = 3_452
D = 384
PASSAGE_RULE = 'title + " " + text if title is non-empty, else text'


def rss_info() -> dict:
    """Current RssAnon / VmHWM (MB) from /proc and ru_maxrss."""
    out = {"ru_maxrss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            k, _, v = line.partition(":")
            if k in ("VmHWM", "VmRSS", "RssAnon", "RssFile"):
                out[k + "_mb"] = int(v.split()[0]) / 1024
    except OSError:
        pass
    return out


def load_corpus_table():
    """Arrow table (_id, title, text) of the full corpus, read row group by
    row group to keep the peak low."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    pa.set_cpu_count(THREADS)
    pa.set_io_thread_count(THREADS)
    pf = pq.ParquetFile(CORPUS_FILE)
    parts = [pf.read_row_group(i, columns=["_id", "title", "text"]) for i in range(pf.num_row_groups)]
    tb = pa.concat_tables(parts)
    del parts
    # return decompression scratch to the OS (about 0.9 GB less resident)
    pa.default_memory_pool().release_unused()
    return tb


def load_queries_table():
    import pyarrow.parquet as pq

    return pq.read_table(QUERIES_FILE, columns=["_id", "text"])


def passage_texts(table, idx: np.ndarray) -> list[str]:
    """Passage strings (BEIR convention) for original doc indices idx."""
    import pyarrow as pa

    sub = table.take(idx)
    titles = sub.column("title").to_pylist()
    texts = sub.column("text").to_pylist()
    del sub
    pa.default_memory_pool().release_unused()
    return [(t + " " + x) if t else x for t, x in zip(titles, texts)]


def unit_norm(E: np.ndarray) -> np.ndarray:
    E64 = E.astype(np.float64)
    n = np.linalg.norm(E64, axis=1, keepdims=True)
    if not np.all(n > 0):
        raise RuntimeError("zero-norm embedding")
    return (E64 / n).astype(np.float32)


def resolve_revisions() -> tuple[str, str]:
    from huggingface_hub import HfApi

    api = HfApi(token=False)
    return api.dataset_info(DATASET).sha, api.model_info(MODEL).sha


def load_model(revision: str):
    import torch
    from sentence_transformers import SentenceTransformer

    torch.set_num_threads(THREADS)
    model = SentenceTransformer(MODEL, device="cuda", revision=revision,
                                cache_folder=str(HF_CACHE), token=False)
    model.eval()
    return model


def encode(model, texts: list[str], batch_size: int, precision: str) -> np.ndarray:
    import torch

    with torch.inference_mode():
        if precision == "fp16":
            with torch.autocast("cuda", dtype=torch.float16):
                E = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                                 normalize_embeddings=False, show_progress_bar=False)
        else:
            E = model.encode(texts, batch_size=batch_size, convert_to_numpy=True,
                             normalize_embeddings=False, show_progress_bar=False)
    # model.encode sorts each call's texts by length internally and returns
    # them in input order, so passing a whole block gives length-sorted batching.
    return unit_norm(np.asarray(E, dtype=np.float32))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="embed only the first n permuted rows")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "data")
    ap.add_argument("--precision", choices=["fp32", "fp16"], required=True)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=100_000)
    args = ap.parse_args()

    import torch
    import sentence_transformers

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    ds_rev, model_rev = resolve_revisions()
    print(f"dataset {DATASET}@{ds_rev}\nmodel {MODEL}@{model_rev}", flush=True)

    table = load_corpus_table()
    N = table.num_rows
    qtab = load_queries_table()
    if N != N_CORPUS or qtab.num_rows != N_QUERIES:
        print(f"COUNT MISMATCH: corpus {N} (expected {N_CORPUS}), queries {qtab.num_rows} "
              f"(expected {N_QUERIES})", file=sys.stderr)
        return 1
    print(f"corpus {N} passages, {qtab.num_rows} queries; {rss_info()}", flush=True)

    perm_full = np.random.default_rng(SEED).permutation(N).astype(np.int64)
    n = N if args.limit is None else min(args.limit, N)
    perm = perm_full[:n]

    config = {"n": n, "precision": args.precision, "batch_size": args.batch_size,
              "block_size": args.block_size, "model_revision": model_rev, "dataset_revision": ds_rev}
    prog_path = out / "_progress.json"
    corpus_path = out / "corpus_perm.npy"
    if prog_path.exists():
        prog = json.loads(prog_path.read_text())
        if prog["config"] != config:
            print(f"existing _progress.json has a different config:\n  {prog['config']}\n  vs {config}\n"
                  "refusing to resume; delete the output directory to restart", file=sys.stderr)
            return 1
        print(f"resuming: {len(prog['done_blocks'])} blocks already done", flush=True)
    else:
        prog = {"config": config, "done_blocks": [], "block_seconds": {}, "queries_done": False}
        np.lib.format.open_memmap(corpus_path, mode="w+", dtype=np.float32, shape=(n, D)).flush()
        prog_path.write_text(json.dumps(prog))

    np.save(out / "perm.npy", perm)
    np.save(out / "corpus_ids.npy", np.array(table.column("_id").to_pylist()))
    table = table.drop_columns(["_id"])
    import gc
    gc.collect()

    model = load_model(model_rev)
    print(f"model loaded: max_seq_length={model.max_seq_length}, "
          f"GPU={torch.cuda.get_device_name(0)}; {rss_info()}", flush=True)

    # ---- queries -----------------------------------------------------------
    qids = qtab.column("_id").to_pylist()
    qtexts = qtab.column("text").to_pylist()
    if not prog["queries_done"]:
        tq = time.perf_counter()
        Q = encode(model, qtexts, args.batch_size, args.precision)
        np.save(out / "queries.npy", Q)
        np.save(out / "query_ids.npy", np.array(qids))
        (out / "queries_text.json").write_text(json.dumps(dict(zip(qids, qtexts)), ensure_ascii=False))
        prog["queries_done"] = True
        prog["query_seconds"] = time.perf_counter() - tq
        prog_path.write_text(json.dumps(prog))
        print(f"queries embedded in {prog['query_seconds']:.1f}s", flush=True)

    # ---- corpus, block by block ------------------------------------------
    nblocks = (n + args.block_size - 1) // args.block_size
    done = set(prog["done_blocks"])
    todo = [b for b in range(nblocks) if b not in done]
    t_run = time.perf_counter()
    rows_this_run = 0
    peak = rss_info()
    for k, b in enumerate(todo):
        lo, hi = b * args.block_size, min((b + 1) * args.block_size, n)
        tb0 = time.perf_counter()
        texts = passage_texts(table, perm[lo:hi])
        E = encode(model, texts, args.batch_size, args.precision)
        del texts
        mm = np.lib.format.open_memmap(corpus_path, mode="r+")
        mm[lo:hi] = E
        mm.flush()
        del mm, E
        dt = time.perf_counter() - tb0
        prog["done_blocks"].append(b)
        prog["block_seconds"][str(b)] = dt
        prog_path.write_text(json.dumps(prog))
        rows_this_run += hi - lo
        elapsed = time.perf_counter() - t_run
        rate = rows_this_run / elapsed
        rows_left = sum(min((bb + 1) * args.block_size, n) - bb * args.block_size for bb in todo[k + 1:])
        cur = rss_info()
        peak = {key: max(peak.get(key, 0), v) for key, v in cur.items()}
        print(f"block {b + 1}/{nblocks} rows [{lo},{hi}) {dt:.1f}s | {rate:.0f} passages/s | "
              f"ETA {rows_left / rate / 60:.1f} min | RssAnon {cur.get('RssAnon_mb', 0):.0f} MB "
              f"VmHWM {cur.get('VmHWM_mb', 0):.0f} MB | GPU max alloc "
              f"{torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)

    # ---- META ----------------------------------------------------------------
    embed_seconds = sum(prog["block_seconds"].values())
    dl = {}
    if (RAW_DIR / "DOWNLOAD.json").exists():
        dl = json.loads((RAW_DIR / "DOWNLOAD.json").read_text())
    meta = {
        "dataset": DATASET,
        "dataset_revision": ds_rev,
        "dataset_files": ["corpus/corpus-00000-of-00001.parquet", "queries/queries-00000-of-00001.parquet"],
        "model": MODEL,
        "model_revision": model_rev,
        "N_full_corpus": N,
        "n_rows": n,
        "limit": args.limit,
        "n_queries": int(qtab.num_rows),
        "d": D,
        "passage_text": PASSAGE_RULE,
        "query_text": "question text as is",
        "normalization": "unit L2 norm computed in float64, stored float32",
        "max_seq_length": int(model.max_seq_length),
        "batch_size": args.batch_size,
        "block_size": args.block_size,
        "batching": "sentence-transformers encode() sorts each block by text length internally",
        "precision": args.precision,
        "precision_note": ("full float32 inference" if args.precision == "fp32"
                           else "torch.autocast fp16 on CUDA"),
        "torch_version": torch.__version__,
        "sentence_transformers_version": sentence_transformers.__version__,
        "numpy_version": np.__version__,
        "python_version": platform.python_version(),
        "gpu": torch.cuda.get_device_name(0),
        "cpu_threads": THREADS,
        "download_seconds": dl.get("download_seconds"),
        "embed_corpus_seconds": round(embed_seconds, 2),
        "embed_queries_seconds": round(prog.get("query_seconds", 0.0), 2),
        "corpus_passages_per_second": round(n / embed_seconds, 1) if embed_seconds else None,
        "resumed_runs": prog.get("runs", 0) + 1,
        "seed": SEED,
        "perm": "np.random.default_rng(553).permutation(N_full); perm.npy = first n_rows of it",
        "peak_rss_this_run": {k: round(v, 1) for k, v in peak.items()},
        "total_script_seconds_this_run": round(time.perf_counter() - t_start, 2),
    }
    prog["runs"] = meta["resumed_runs"]
    prog_path.write_text(json.dumps(prog))
    (out / "META.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2), flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
