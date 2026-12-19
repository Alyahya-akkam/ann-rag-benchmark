#!/usr/bin/env python3
"""Near/far distance contrast per subset size.

Writes results/nn_distance_stats.csv with, for every subset size n:
  * quantiles (5, 25, 50, 75, 95 %) and mean of the EUCLIDEAN distance from a
    query to its 1st, 10th and 100th exact neighbour (ground truth, sqrt of the
    stored squared distances), over all 3,452 queries;
  * the same for the distance from a query to a uniformly random corpus point
    of the size-n prefix (N_PAIRS independent (query, point) pairs, fixed seed);
  * the relative contrast mean_x ||x - q||^2 / r_K(q)^2 for K = 1, 10, 100
    (the data-dependent factor of the KD-tree bound in the paper), using
    mean_x ||x - q||^2 = 2 - 2 q . xbar for unit vectors (xbar = mean of the
    prefix, computed exactly in float64);
  * the ratio (median random-pair distance) / (median distance to the K-th NN).
Counts only; nothing is timed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_common import SEED, SIZES, write_csv
from annrag.data import load_corpus, load_gt, load_queries

N_PAIRS = 1_000_000
CHUNK = 100_000
QS = (5, 25, 50, 75, 95)


def summarize(n, quantity, v, unit, note=""):
    v = np.asarray(v, dtype=np.float64)
    qv = np.percentile(v, QS)
    row = {"n": n, "quantity": quantity, "count": v.size, "unit": unit}
    for p, x in zip(QS, qv):
        row[f"q{p:02d}"] = x
    row["mean"] = float(v.mean())
    row["note"] = note
    return row


def prefix_means(X, sizes, chunk=262_144):
    """Exact float64 mean of every prefix X[:n] for n in sizes (one pass)."""
    out = {}
    acc = np.zeros(X.shape[1], np.float64)
    start = 0
    for n in sizes:
        for s in range(start, n, chunk):
            e = min(n, s + chunk)
            acc += np.asarray(X[s:e], dtype=np.float64).sum(axis=0)
        start = n
        out[n] = acc / n
    return out


def random_pair_dists(X, Q, n, rng):
    """Euclidean distances of N_PAIRS independent uniform (query, point<n) pairs."""
    qi = rng.integers(0, Q.shape[0], size=N_PAIRS)
    xi = rng.integers(0, n, size=N_PAIRS)
    order = np.argsort(xi, kind="stable")  # sorted row access on the memmap
    d = np.empty(N_PAIRS, np.float64)
    for s in range(0, N_PAIRS, CHUNK):
        sel = order[s:s + CHUNK]
        xr = np.asarray(X[xi[sel]], dtype=np.float64)
        diff = xr - Q[qi[sel]].astype(np.float64)
        d[sel] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    return d


def main():
    X = load_corpus(mmap=True)
    Q = load_queries()
    means = prefix_means(X, SIZES)
    rows = []
    for n in SIZES:
        _, gd = load_gt(n)                       # squared, ascending
        eu = np.sqrt(np.maximum(gd.astype(np.float64), 0.0))
        for k in (1, 10, 100):
            rows.append(summarize(n, f"dist_nn{k}", eu[:, k - 1], "euclidean",
                                  f"distance to the {k}-th exact neighbour, all queries"))
        rng = np.random.default_rng([SEED, n])
        rp = random_pair_dists(X, Q, n, rng)
        rows.append(summarize(n, "dist_random_pair", rp, "euclidean",
                              f"{N_PAIRS} uniform (query, corpus point) pairs, seed [553, n]"))
        dbar2 = 2.0 - 2.0 * (Q.astype(np.float64) @ means[n])   # mean_x ||x-q||^2
        rows.append(summarize(n, "mean_sq_dist_all_points", dbar2, "squared_euclidean",
                              "exact mean over the prefix: 2 - 2 q.xbar"))
        for k in (1, 10, 100):
            rk2 = np.maximum(gd[:, k - 1].astype(np.float64), 1e-30)
            rows.append(summarize(n, f"rel_contrast_K{k}", dbar2 / rk2, "ratio",
                                  f"mean_x||x-q||^2 / r_{k}(q)^2 (Prop. K.3 factor)"))
        med_rand = float(np.median(rp))
        for k in (1, 10, 100):
            r = {"n": n, "quantity": f"median_random_over_median_nn{k}", "count": 1,
                 "unit": "ratio", "mean": med_rand / float(np.median(eu[:, k - 1])),
                 "note": "median random-pair distance / median distance to k-th NN"}
            rows.append(r)
        print(f"n={n}: median d_nn1={np.median(eu[:,0]):.4f} d_nn10={np.median(eu[:,9]):.4f} "
              f"d_nn100={np.median(eu[:,99]):.4f} d_rand={med_rand:.4f}")
    cols = ["n", "quantity", "count", "unit", "q05", "q25", "q50", "q75", "q95", "mean", "note"]
    write_csv(pd.DataFrame(rows)[cols], "nn_distance_stats.csv")


if __name__ == "__main__":
    main()
