#!/usr/bin/env python
"""Exact top-100 ground truth for every subset size (untimed, multi-threaded).

For each n in --sizes writes <data>/gt/gt_n{n}.npz with
    ids   (nq, 100) int32    ascending squared distance, ties by smaller id
    dists (nq, 100) float32  squared Euclidean, recomputed in float64 as
                             sum((x - q)^2) (same routine as ExactScan)
and writes <results-out>/gt_ties.csv (see below).

Method: ONE streaming pass over the corpus in row blocks (subsets are nested
prefixes, so the state after the first n rows is the answer for size n).
Per block: S = Q @ X_block^T in float32 (BLAS), then a parallel Numba kernel
keeps, per query, a min-heap of the C (default 160) largest float32
similarities; a point entering the heap gets its exact float64 distance.
At each size boundary the heap is sorted by (float64 distance, id) and the
first 101 are kept. A per-query certificate checks that no point left out of
the heap can be closer than the 101st kept one, given a rigorous bound on the
float32 dot-product error and on | ||x||^2 - 1 | (see annrag.exact). Queries
that fail the certificate (rare: >C - 101 points within ~1e-4 of the cut) are
redone by a full scan with the same margin rule as ExactScan.

Peak memory: the corpus is read block by block with plain file reads (not a
memory map), so RSS is roughly nq*block*4 bytes for S (226 MB at the defaults
with nq = 3,452) plus a few small arrays; well under 1 GB.

gt_ties.csv columns (one row per n and K in {1, 10, 100}):
    n, K, nq,
    ties_at_cut_f64   queries whose K-th and (K+1)-th exact float64 distances
                      are exactly equal (set-based Recall@K is then ambiguous)
    ties_at_cut_f32   same test after rounding the distances to float32
    dup_pairs_top100  distinct pairs {i, j} of bit-identical vectors that occur
                      together in some query's top-100 list (per n)
    queries_with_dup_top100  queries whose top-100 holds at least one such pair
    data_tag, timestamp_utc
"""
from __future__ import annotations

import argparse
import datetime as _dt
import os
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

from annrag import data as D
from annrag.exact import (
    dot_error_coef,
    norm_stats,
    selection_margin,
    sqdist64_row,
    sqdist64_rows,
)

KEEP = D.GT_K + 1  # top-101: the 101st is needed to detect ties at K = 100
TIE_KS = (1, 10, 100)
TIES_COLUMNS = ("n", "K", "nq", "ties_at_cut_f64", "ties_at_cut_f32", "dup_pairs_top100",
                "queries_with_dup_top100", "data_tag", "timestamp_utc")


# --------------------------------------------------------------------------- #
# corpus reader (plain reads: no memory map, so RSS stays small)
# --------------------------------------------------------------------------- #
class BlockReader:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.f = open(self.path, "rb")
        version = np.lib.format.read_magic(self.f)
        if version == (1, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_1_0(self.f)
        elif version == (2, 0):
            shape, fortran, dtype = np.lib.format.read_array_header_2_0(self.f)
        else:
            raise ValueError(f"{path}: unsupported .npy format version {version}")
        if dtype != np.float32 or fortran or len(shape) != 2:
            raise ValueError(f"{path}: expected C-order float32 2-D array, got {dtype} {shape} fortran={fortran}")
        self.offset = self.f.tell()
        self.N, self.d = shape

    def read(self, a: int, b: int) -> np.ndarray:
        self.f.seek(self.offset + a * self.d * 4)
        out = np.fromfile(self.f, dtype=np.float32, count=(b - a) * self.d)
        if out.size != (b - a) * self.d:
            raise IOError(f"short read from {self.path}")
        return out.reshape(b - a, self.d)

    def close(self):
        self.f.close()


# --------------------------------------------------------------------------- #
# kernel
# --------------------------------------------------------------------------- #
@njit(parallel=True, cache=True)
def _heap_update(S, Xb, base, Q64, hs, hid, hd):
    """Push block similarities S (nq, B) into per-query min-heaps of size C.

    hs: float32 similarities (heap key, root = smallest kept), hid: ids,
    hd: exact float64 squared distances of the kept points.
    """
    nq, B = S.shape
    C = hs.shape[1]
    for i in prange(nq):
        q64 = Q64[i]
        for j in range(B):
            s = S[i, j]
            if s > hs[i, 0]:
                dist = sqdist64_row(Xb, j, q64)
                pos = 0
                while True:
                    c = 2 * pos + 1
                    if c >= C:
                        break
                    r = c + 1
                    if r < C and hs[i, r] < hs[i, c]:
                        c = r
                    if hs[i, c] < s:
                        hs[i, pos] = hs[i, c]
                        hid[i, pos] = hid[i, c]
                        hd[i, pos] = hd[i, c]
                        pos = c
                    else:
                        break
                hs[i, pos] = s
                hid[i, pos] = base + j
                hd[i, pos] = dist


# --------------------------------------------------------------------------- #
# per-size finalisation
# --------------------------------------------------------------------------- #
def _fallback(reader, n, Q, qidx, keep, dev, coef, block, batch=64):
    """Exact top-`keep` over rows [0, n) for queries Q[qidx] by a full scan
    with the ExactScan margin rule. Returns (ids int64, d64 float64)."""
    mm = np.load(reader.path, mmap_mode="r")
    out_ids = np.full((len(qidx), keep), -1, dtype=np.int64)
    out_d = np.full((len(qidx), keep), np.inf, dtype=np.float64)
    for b0 in range(0, len(qidx), batch):
        sel = qidx[b0 : b0 + batch]
        Qs = Q[sel]
        s_all = np.empty((len(sel), n), dtype=np.float32)
        for a in range(0, n, block):
            b = min(n, a + block)
            s_all[:, a:b] = Qs @ reader.read(a, b).T
        for r, qi in enumerate(sel):
            s = s_all[r]
            q64 = Q[qi].astype(np.float64)
            if keep >= n:
                cand = np.arange(n, dtype=np.int64)
            else:
                s_k = np.partition(s, n - keep)[n - keep]
                m = selection_margin(coef, dev, float(np.sqrt(q64 @ q64)))
                cand = np.flatnonzero(s >= s_k - m).astype(np.int64)
            rows = np.ascontiguousarray(np.asarray(mm[cand]))
            d64 = sqdist64_rows(rows, np.arange(len(cand), dtype=np.int64), q64)
            order = np.lexsort((cand, d64))[:keep]
            out_ids[b0 + r, : len(order)] = cand[order]
            out_d[b0 + r, : len(order)] = d64[order]
    del mm
    return out_ids, out_d


def _dup_stats(path, ids, d64, k=D.GT_K):
    """Distinct bit-identical vector pairs inside the top-k lists."""
    mm = np.load(path, mmap_mode="r")
    ids = ids[:, :k]
    d64 = d64[:, :k]
    eq = (d64[:, 1:] == d64[:, :-1]) & np.isfinite(d64[:, 1:])
    pairs = set()
    nq_with = 0
    for qi in np.flatnonzero(eq.any(axis=1)):
        found = False
        row_d = d64[qi]
        row_i = ids[qi]
        j = 0
        while j < k:
            e = j + 1
            while e < k and row_d[e] == row_d[j] and np.isfinite(row_d[j]):
                e += 1
            if e - j >= 2:
                grp = np.sort(row_i[j:e])
                vecs = np.asarray(mm[grp]).view(np.uint32)
                for u in range(len(grp)):
                    for v in range(u + 1, len(grp)):
                        if np.array_equal(vecs[u], vecs[v]):
                            pairs.add((int(grp[u]), int(grp[v])))
                            found = True
            j = e
        nq_with += found
    del mm
    return len(pairs), nq_with


def finalize(n, reader, Q, hs, hid, hd, dev, coef, block, keep=KEEP):
    """Sort heaps by (distance, id), certify, fall back where needed.

    Returns (ids (nq, keep) int64, d64 (nq, keep) float64, n_fallback).
    """
    nq = Q.shape[0]
    keep_eff = min(keep, n)
    order = np.lexsort((hid, hd), axis=-1)[:, :keep_eff]
    ids = np.take_along_axis(hid, order, axis=1)
    d64 = np.take_along_axis(hd, order, axis=1)

    # certificate: every point outside the heap has float32 similarity <= h,
    # hence exact distance >= (1 - dev) + |q|^2 - 2 (h + e_q).
    Q64 = Q.astype(np.float64)
    qn2 = np.einsum("ij,ij->i", Q64, Q64)
    e_q = coef * np.sqrt(qn2)
    h = hs[:, 0].astype(np.float64)
    with np.errstate(invalid="ignore", over="ignore"):
        lb = (1.0 - dev) + qn2 - 2.0 * (h + e_q)
    lb[np.isneginf(h)] = np.inf  # heap not full: it holds every point
    ok = (lb - 1e-9) > d64[:, keep_eff - 1]
    bad = np.flatnonzero(~ok)
    if bad.size:
        fi, fd = _fallback(reader, n, Q, bad, keep_eff, dev, coef, block)
        ids[bad] = fi
        d64[bad] = fd
    if keep_eff < keep:  # n < keep: pad per contract
        ids = np.concatenate([ids, np.full((nq, keep - keep_eff), -1, np.int64)], axis=1)
        d64 = np.concatenate([d64, np.full((nq, keep - keep_eff), np.inf)], axis=1)
    return ids, d64, int(bad.size)


def tie_rows(n, ids, d64, corpus_path, tag, stamp):
    nq = ids.shape[0]
    dup_pairs, q_dup = _dup_stats(corpus_path, ids, d64)
    rows = []
    for K in TIE_KS:
        if n > K:
            a, b = d64[:, K - 1], d64[:, K]
            t64 = int(np.sum(a == b))
            t32 = int(np.sum(a.astype(np.float32) == b.astype(np.float32)))
        else:
            t64 = t32 = ""
        rows.append({"n": n, "K": K, "nq": nq, "ties_at_cut_f64": t64, "ties_at_cut_f32": t32,
                     "dup_pairs_top100": dup_pairs, "queries_with_dup_top100": q_dup,
                     "data_tag": tag, "timestamp_utc": stamp})
    return rows


def write_ties_csv(path: Path, rows):
    import pandas as pd

    new = pd.DataFrame(rows, columns=list(TIES_COLUMNS))
    if path.exists() and path.stat().st_size > 0:
        old = pd.read_csv(path)
        if list(old.columns) != list(TIES_COLUMNS):
            raise ValueError(f"{path} has unexpected columns {list(old.columns)}")
        replaced = set(zip(new["n"], new["data_tag"]))
        old = old[[(n, t) not in replaced for n, t in zip(old["n"], old["data_tag"])]]
        new = pd.concat([old, new], ignore_index=True)
    new = new.sort_values(["data_tag", "n", "K"]).reset_index(drop=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    new.to_csv(tmp, index=False)
    os.replace(tmp, path)


def save_gt(n, ids, d64):
    path = D.gt_path(n)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        np.savez(f, ids=np.ascontiguousarray(ids[:, : D.GT_K], dtype=np.int32),
                 dists=np.ascontiguousarray(d64[:, : D.GT_K], dtype=np.float32))
    os.replace(tmp, path)
    return path


# --------------------------------------------------------------------------- #
def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", default=",".join(str(s) for s in D.SUBSET_SIZES),
                   help="comma list of subset sizes (default: annrag.data.SUBSET_SIZES)")
    p.add_argument("--threads", type=int, default=os.cpu_count(), help="BLAS + Numba threads")
    p.add_argument("--block", type=int, default=16384, help="corpus rows per block")
    p.add_argument("--candidates", type=int, default=160, help="heap size C per query (>= 101)")
    p.add_argument("--results-out", default=str(D.REPO_ROOT / "results"), help="directory for gt_ties.csv")
    args = p.parse_args(argv)
    if args.candidates < KEEP:
        p.error(f"--candidates must be >= {KEEP}")

    import numba
    from threadpoolctl import threadpool_limits

    from annrag.bench import data_tag

    threads = max(1, min(args.threads, numba.config.NUMBA_NUM_THREADS))
    numba.set_num_threads(threads)
    threadpool_limits(threads)

    reader = BlockReader(D.corpus_path())
    N, d = reader.N, reader.d
    Q = D.load_queries()
    if Q.shape[1] != d:
        raise ValueError(f"query dim {Q.shape[1]} != corpus dim {d}")
    nq = Q.shape[0]
    Q64 = Q.astype(np.float64)
    sizes = sorted({int(s) for s in args.sizes.split(",") if s.strip()})
    skipped = [s for s in sizes if s > N]
    sizes = [s for s in sizes if s <= N]
    for s in skipped:
        print(f"skip n={s}: corpus has only {N} rows", flush=True)
    if not sizes:
        print("nothing to do", flush=True)
        return 0
    tag = data_tag()
    print(f"corpus {N}x{d}, queries {nq}, sizes {sizes}, threads {threads}, block {args.block}, "
          f"C {args.candidates}, data_tag {tag}", flush=True)

    C = args.candidates
    hs = np.full((nq, C), -np.inf, dtype=np.float32)
    hid = np.full((nq, C), -1, dtype=np.int64)
    hd = np.full((nq, C), np.inf, dtype=np.float64)
    dev, maxnorm = 0.0, 0.0
    all_rows = []
    t_start = time.perf_counter()
    pos = 0
    for n in sizes:
        t0 = time.perf_counter()
        while pos < n:
            b = min(n, pos + args.block)
            Xb = reader.read(pos, b)
            bd, bm = norm_stats(Xb)
            dev, maxnorm = max(dev, bd), max(maxnorm, bm)
            S = Q @ Xb.T
            _heap_update(S, Xb, pos, Q64, hs, hid, hd)
            pos = b
        coef = dot_error_coef(d, maxnorm)
        ids, d64, nfb = finalize(n, reader, Q, hs, hid, hd, dev, coef, args.block)
        path = save_gt(n, ids, d64)
        stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = tie_rows(n, ids, d64, D.corpus_path(), tag, stamp)
        all_rows += rows
        ties = ", ".join(f"K={r['K']}:{r['ties_at_cut_f64']}" for r in rows)
        print(f"n={n}: wrote {path} in {time.perf_counter() - t0:.1f}s; fallback queries {nfb}; "
              f"max|norm^2-1|={dev:.2e}; ties at cut {ties}; dup pairs in top100 "
              f"{rows[0]['dup_pairs_top100']} ({rows[0]['queries_with_dup_top100']} queries)", flush=True)
    reader.close()
    out = Path(args.results_out) / "gt_ties.csv"
    write_ties_csv(out, all_rows)
    print(f"wrote {out}; total {time.perf_counter() - t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
