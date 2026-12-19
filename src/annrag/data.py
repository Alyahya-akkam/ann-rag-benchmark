"""On-disk data layout and loaders.

Layout under DATA_DIR (default <repo>/data, override with env ANNRAG_DATA):

    corpus_perm.npy   (N, d) float32, unit-norm. Rows are ALREADY in a fixed
                      random order, so the size-n subset is simply rows [0, n).
    perm.npy          (N,) int64. Row i of corpus_perm.npy is original corpus
                      document perm[i].
    queries.npy       (nq, d) float32, unit-norm, original query order.
    gt/gt_n{n}.npz    exact ground truth for the size-n subset:
                      ids (nq, 100) int32, dists (nq, 100) float32
                      (squared Euclidean, ascending, ties by smaller id).
    META.json         provenance written by the embedding script.
"""
from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
GT_K = 100
SUBSET_SIZES = (10_000, 30_000, 100_000, 300_000, 1_000_000, 2_681_468)


def data_dir() -> Path:
    return Path(os.environ.get("ANNRAG_DATA", REPO_ROOT / "data"))


def corpus_path() -> Path:
    return data_dir() / "corpus_perm.npy"


def queries_path() -> Path:
    return data_dir() / "queries.npy"


def gt_path(n: int) -> Path:
    return data_dir() / "gt" / f"gt_n{n}.npz"


def load_corpus(n: int | None = None, mmap: bool = False):
    """First n rows of the permuted corpus (all rows if n is None).

    mmap=False reads the rows fully into RAM as a C-contiguous float32 array
    (what timed code must use). mmap=True returns a read-only memmap slice.
    """
    import numpy as np

    X = np.load(corpus_path(), mmap_mode="r")
    if n is not None:
        if n > X.shape[0]:
            raise ValueError(f"requested n={n} but corpus has {X.shape[0]} rows")
        X = X[:n]
    if mmap:
        return X
    return np.ascontiguousarray(X, dtype=np.float32)


def load_queries():
    import numpy as np

    return np.ascontiguousarray(np.load(queries_path()), dtype=np.float32)


def load_gt(n: int):
    """Return (ids, dists) of the exact top-100 for the size-n subset."""
    import numpy as np

    with np.load(gt_path(n)) as z:
        return z["ids"], z["dists"]


def make_synthetic_dataset(directory, n: int, d: int, nq: int, seed: int = 553) -> Path:
    """Write corpus_perm.npy / perm.npy / queries.npy with synthetic clustered
    data in the layout above (no ground truth). For tests and smoke runs:
    point ANNRAG_DATA at `directory` afterwards.
    """
    import numpy as np

    from .common import make_clustered

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    allv = make_clustered(n + nq, d, seed=seed)
    rng = np.random.default_rng(seed + 1)
    order = rng.permutation(n + nq)
    np.save(directory / "corpus_perm.npy", allv[order[:n]])
    np.save(directory / "queries.npy", allv[order[n:]])
    np.save(directory / "perm.npy", np.arange(n, dtype=np.int64))
    return directory
