"""Validation of the embedded BeIR/nq data written by scripts/embed.py.

Runs against the directory ANNRAG_DATA points to (default data/). Skipped if
that directory holds no real embeddings (no corpus_ids.npy / META.json).

    .venv/bin/python -m pytest tests/test_data_pipeline.py -s
    ANNRAG_DATA=data/sample20k .venv/bin/python -m pytest tests/test_data_pipeline.py -s
"""
from __future__ import annotations

import json
import os

import numpy as np
import pytest

from annrag import data

N_FULL = 2_681_468
N_QUERIES = 3_452
D = 384
SEED = 553
REPO_ROOT = data.REPO_ROOT
CORPUS_PARQUET = REPO_ROOT / "data" / "raw" / "beir_nq" / "corpus" / "corpus-00000-of-00001.parquet"
QUERIES_PARQUET = REPO_ROOT / "data" / "raw" / "beir_nq" / "queries" / "queries-00000-of-00001.parquet"

DIR = data.data_dir()
pytestmark = pytest.mark.skipif(
    not (DIR / "corpus_ids.npy").exists() or not (DIR / "META.json").exists(),
    reason=f"no embedded BeIR/nq data in {DIR}",
)


@pytest.fixture(scope="module")
def meta():
    return json.loads((DIR / "META.json").read_text())


@pytest.fixture(scope="module")
def corpus_mm():
    return np.load(data.corpus_path(), mmap_mode="r")


@pytest.fixture(scope="module")
def perm():
    return np.load(DIR / "perm.npy")


def test_shapes_and_dtypes(meta, corpus_mm, perm):
    n = meta["n_rows"]
    assert corpus_mm.shape == (n, D) and corpus_mm.dtype == np.float32
    assert perm.shape == (n,) and perm.dtype == np.int64
    Q = np.load(data.queries_path(), mmap_mode="r")
    assert Q.shape == (N_QUERIES, D) and Q.dtype == np.float32
    assert np.load(DIR / "query_ids.npy").shape == (N_QUERIES,)
    assert np.load(DIR / "corpus_ids.npy").shape == (N_FULL,)
    assert len(json.loads((DIR / "queries_text.json").read_text())) == N_QUERIES
    assert meta["d"] == D and meta["n_queries"] == N_QUERIES and meta["seed"] == SEED
    if meta["limit"] is None:
        assert n == N_FULL


def _check_rows(path, chunk=200_000):
    """Max |norm-1| over all rows; a fresh memmap per chunk keeps RSS small
    (pages of a long-lived mapping of the 4 GB file would stay resident)."""
    worst = 0.0
    nrows = np.load(path, mmap_mode="r").shape[0]
    for lo in range(0, nrows, chunk):
        X = np.load(path, mmap_mode="r")
        B = np.array(X[lo:lo + chunk], dtype=np.float32)
        del X
        assert np.isfinite(B).all(), f"non-finite values in rows [{lo},{lo + chunk})"
        nrm = np.linalg.norm(B.astype(np.float64), axis=1)
        worst = max(worst, float(np.abs(nrm - 1).max()))
    return worst


def test_norms_finite():
    wc = _check_rows(data.corpus_path())
    wq = _check_rows(data.queries_path())
    print(f"\nmax |norm-1|: corpus {wc:.3g}, queries {wq:.3g}")
    assert wc <= 1e-5 and wq <= 1e-5


def test_perm(meta, perm):
    n = meta["n_rows"]
    expected = np.random.default_rng(SEED).permutation(N_FULL)[:n]
    assert np.array_equal(perm, expected)
    assert perm.min() >= 0 and perm.max() < N_FULL
    assert np.unique(perm).size == n
    if n == N_FULL:
        assert np.array_equal(np.sort(perm), np.arange(N_FULL))


def test_loaders():
    X = data.load_corpus(1000)
    assert X.shape == (1000, D) and X.dtype == np.float32 and X.flags.c_contiguous
    Q = data.load_queries()
    assert Q.shape == (N_QUERIES, D) and Q.dtype == np.float32 and Q.flags.c_contiguous


def test_ids_match_raw(perm):
    import pyarrow.parquet as pq

    qids = pq.read_table(QUERIES_PARQUET, columns=["_id"]).column("_id").to_pylist()
    assert np.load(DIR / "query_ids.npy").tolist() == qids
    cids = np.load(DIR / "corpus_ids.npy")
    raw = pq.read_table(CORPUS_PARQUET, columns=["_id"]).column("_id").to_pylist()
    assert cids.tolist() == raw


def _raw_passages(orig_idx: np.ndarray) -> list[str]:
    """Passage text (BEIR convention) for original doc indices, reading one
    parquet row group at a time to keep RAM low."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(CORPUS_PARQUET)
    out: dict[int, str] = {}
    start = 0
    for g in range(pf.num_row_groups):
        cnt = pf.metadata.row_group(g).num_rows
        sel = orig_idx[(orig_idx >= start) & (orig_idx < start + cnt)]
        if sel.size:
            t = pf.read_row_group(g, columns=["title", "text"]).take(sel - start)
            for i, ti, tx in zip(sel, t.column("title").to_pylist(), t.column("text").to_pylist()):
                out[int(i)] = (ti + " " + tx) if ti else tx
        start += cnt
    return [out[int(i)] for i in orig_idx]


@pytest.mark.slow
def test_reembed_spot_check(meta, corpus_mm, perm):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no CUDA")
    os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(meta["model"], device="cuda", revision=meta["model_revision"],
                                cache_folder=str(REPO_ROOT / "data" / "hf_cache"), token=False)
    rng = np.random.default_rng(12345)
    rows = np.sort(rng.choice(meta["n_rows"], size=min(200, meta["n_rows"]), replace=False))
    texts = _raw_passages(perm[rows])

    def enc(t):
        with torch.inference_mode():
            if meta["precision"] == "fp16":
                with torch.autocast("cuda", dtype=torch.float16):
                    E = model.encode(t, batch_size=64, normalize_embeddings=True)
            else:
                E = model.encode(t, batch_size=64, normalize_embeddings=True)
        return np.asarray(E, dtype=np.float64)

    E = enc(texts)
    cos = (E * np.asarray(corpus_mm[rows], dtype=np.float64)).sum(1)
    import pyarrow.parquet as pq

    qtexts = pq.read_table(QUERIES_PARQUET, columns=["text"]).column("text").to_pylist()
    qrows = np.sort(rng.choice(N_QUERIES, size=50, replace=False))
    Qe = enc([qtexts[i] for i in qrows])
    qcos = (Qe * np.load(data.queries_path())[qrows].astype(np.float64)).sum(1)
    print(f"\nre-embed spot check: passages min cos {cos.min():.7f} (200 rows), "
          f"queries min cos {qcos.min():.7f} (50 rows)")
    assert cos.min() > 0.999 and qcos.min() > 0.999
