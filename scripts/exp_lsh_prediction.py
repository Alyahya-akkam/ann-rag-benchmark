#!/usr/bin/env python3
"""LSH analysis (Datar et al. 2004) versus measurement.

Outputs
-------
results/lsh_pred_vs_meas.csv
    one row per LSH row of results/query.csv:
      pred_recall = mean_q (1/K) sum_{i<=K} [1 - (1 - p(u_i(q); w)^k)^L']
        (u_i = Euclidean distance to the i-th exact neighbour, from the ground
        truth; L' = number of tables probed = the row's budget),
      pred_candidates = E|C(q)| averaged over queries
        = (1/nq) sum_q sum_{x in X_n} [1 - (1 - p(||x-q||)^k)^L'],
        evaluated over ALL n corpus points and ALL queries (not a sample) from a
        pooled histogram of the query-to-point distances (bin width BIN_W in u;
        each bin is evaluated at its centre);
      next to the measured recall and mean_ndist.
results/lsh_theory_params.csv
    lsh_params.theory_row for n = 2,681,468, R = measured median
    distance to the 10th neighbour (results/nn_distance_stats.csv), delta = 0.1,
    c in {1.2, 1.5, 2.0}, plus: the fraction of corpus points within R and cR
    of a query (exact, all queries x all points), the predicted Recall@10 and
    candidates for the prescribed (k, L, w) and for the same (k, w) with L
    truncated to 64. One extra row reproduces configuration T of the benchmark
    (k = 32, w = 2.64): R_T = w_T / (w*/R at c = 1.5).
results/lsh_distance_hist.npz
    the pooled histograms (one per subset size) used for the candidate
    prediction, so the figures and checks can reuse them.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
from numba import njit, prange

from analysis_common import N_FULL, RESULTS, SIZES, load_query, write_csv
from annrag.data import load_corpus, load_gt, load_queries
import lsh_params as LP

BIN_W = 5e-4
NBINS = int(round(2.0 / BIN_W)) + 2          # u in [0, 2]; last bins catch rounding
BLOCK = 32_768
C_LIST = (1.2, 1.5, 2.0)
DELTA = 0.1


@njit(parallel=True, cache=False)
def _hist_block(S, hist_q, thr_s, cnt_q, inv_w, nb):
    """S: (nq, m) float32 similarities q.x. Adds per-query histograms of
    u = sqrt(max(0, 2 - 2 s)) and per-query counts of s >= thr_s[j]
    (i.e. u <= the j-th radius)."""
    nq, m = S.shape
    nt = thr_s.shape[0]
    for qi in prange(nq):
        for j in range(m):
            s = np.float64(S[qi, j])
            u2 = 2.0 - 2.0 * s
            if u2 < 0.0:
                u2 = 0.0
            b = int(math.sqrt(u2) * inv_w)
            if b >= nb:
                b = nb - 1
            hist_q[qi, b] += 1
            for t in range(nt):
                if s >= thr_s[t]:
                    cnt_q[qi, t] += 1


def distance_histograms(radii):
    """Pooled histograms of query-to-point distances for every prefix size,
    and per-query counts of points within each radius at every size."""
    X = load_corpus(mmap=True)
    Q = load_queries()
    nq = Q.shape[0]
    hist_q = np.zeros((nq, NBINS), np.int64)
    radii = np.asarray(radii, np.float64)
    thr_s = 1.0 - radii ** 2 / 2.0       # u <= r  <=>  s >= 1 - r^2/2
    cnt_q = np.zeros((nq, radii.size), np.int64)
    pooled, counts = {}, {}
    start = 0
    for n in SIZES:
        for s in range(start, n, BLOCK):
            e = min(n, s + BLOCK)
            Xb = np.ascontiguousarray(X[s:e])
            S = np.ascontiguousarray(Q @ Xb.T)          # (nq, m) float32
            _hist_block(S, hist_q, thr_s, cnt_q, 1.0 / BIN_W, NBINS)
        start = n
        pooled[n] = hist_q.sum(axis=0)
        counts[n] = cnt_q.copy()
        assert pooled[n].sum() == n * nq
        print(f"  histogram up to n={n} done")
    return pooled, counts


def retrieval(u, w, k, L):
    return 1.0 - (1.0 - LP.p_collision(u, w) ** k) ** L


def pred_candidates(hist, nq, w, k, L):
    centres = (np.arange(hist.size) + 0.5) * BIN_W
    f = retrieval(centres, w, k, L)
    return float((hist * f).sum() / nq)


def main():
    q = load_query()
    nn = pd.read_csv(RESULTS / "nn_distance_stats.csv")
    R = float(nn[(nn.n == N_FULL) & (nn.quantity == "dist_nn10")].q50.iloc[0])
    print(f"R = median distance to 10th NN at n={N_FULL}: {R:.6f}")

    # configuration T of the benchmark: R_T from w_T and w*/R at c = 1.5
    lsh_rows = q[q.method == "lsh"].copy()
    lsh_rows["k"] = [json.loads(p)["k"] for p in lsh_rows.params_json]
    lsh_rows["w"] = [json.loads(p)["w"] for p in lsh_rows.params_json]
    wT = float(lsh_rows[lsh_rows.config == "lshT"].w.iloc[0])
    w15, _ = LP.optimal_w(1.0, 1.5)
    R_T = wT / w15

    radii = [R] + [c * R for c in C_LIST] + [R_T, 1.5 * R_T]
    print("computing exact query-to-corpus distance histograms ...")
    pooled, counts = distance_histograms(radii)
    np.savez_compressed(RESULTS / "lsh_distance_hist.npz", bin_width=BIN_W,
                        sizes=np.array(SIZES), hist=np.stack([pooled[n] for n in SIZES]))
    Q_nq = load_queries().shape[0]

    # ---------------- per-row prediction vs measurement
    gt_cache = {}
    out = []
    for _, r in lsh_rows.iterrows():
        n, K, L = int(r.n), int(r.K), int(r.budget)
        if n not in gt_cache:
            gt_cache[n] = np.sqrt(np.maximum(load_gt(n)[1].astype(np.float64), 0.0))
        U = gt_cache[n][:, :K]
        pr, per_q = LP.predicted_recall(U, r.w, int(r.k), L)
        pc = pred_candidates(pooled[n], Q_nq, r.w, int(r.k), L)
        out.append({
            "config": r.config, "k": int(r.k), "w": r.w, "n": n, "K": K, "tables_probed": L,
            "pred_recall": pr, "meas_recall": r.recall, "abs_diff_recall": abs(pr - r.recall),
            "diff_recall_meas_minus_pred": r.recall - pr,
            "pred_candidates": pc, "meas_mean_ndist": r.mean_ndist,
            "ratio_meas_over_pred_candidates": r.mean_ndist / pc if pc > 0 else np.nan,
            "pred_candidates_frac_of_n": pc / n,
            "params_json": r.params_json,
        })
    df = pd.DataFrame(out).sort_values(["config", "K", "n", "tables_probed"])
    write_csv(df, "lsh_pred_vs_meas.csv")

    # ---------------- theory parameters at the full size
    cntF = counts[N_FULL]                    # (nq, len(radii)) points within radius
    nqF = cntF.shape[0]
    UF = gt_cache.get(N_FULL)
    if UF is None:
        UF = np.sqrt(np.maximum(load_gt(N_FULL)[1].astype(np.float64), 0.0))
    th = []
    settings = [(R, c, None, "R=median dist to 10th NN (measured)", 1 + i) for i, c in enumerate(C_LIST)]
    settings.append((R_T, 1.5, wT, "benchmark config T: R_T = w_T/(w*/R at c=1.5)", None))
    for Rv, c, w, src, ci in settings:
        row = LP.theory_row(N_FULL, Rv, c, DELTA)   # w = argmin rho in every row
        if w is not None:  # T: the theory row computed from R_T must reproduce w_T
            row["w_check_matches_benchmark"] = bool(abs(row["w"] - w) < 5e-3)
        else:
            row["w_check_matches_benchmark"] = ""
        row["R_source"] = src
        if ci is not None:
            iR, icR = 0, ci
        else:
            iR, icR = len(radii) - 2, len(radii) - 1
        fR = cntF[:, iR] / N_FULL
        fcR = cntF[:, icR] / N_FULL
        row["frac_points_within_R_mean"] = float(fR.mean())
        row["frac_points_within_R_median_query"] = float(np.median(fR))
        row["frac_points_within_cR_mean"] = float(fcR.mean())
        row["frac_points_within_cR_median_query"] = float(np.median(fcR))
        row["frac_points_within_cR_q95_query"] = float(np.percentile(fcR, 95))
        row["points_within_cR_mean"] = float(cntF[:, icR].mean())
        row["frac_queries_with_10th_NN_within_R"] = float((UF[:, 9] <= Rv).mean())
        row["frac_queries_with_1st_NN_within_R"] = float((UF[:, 0] <= Rv).mean())
        k, L, wv = int(row["k"]), int(row["L"]), float(row["w"])
        row["pred_recall10_prescribed_L"] = LP.predicted_recall(UF[:, :10], wv, k, L)[0]
        row["pred_candidates_prescribed_L"] = pred_candidates(pooled[N_FULL], nqF, wv, k, L)
        row["pred_recall10_L64"] = LP.predicted_recall(UF[:, :10], wv, k, 64)[0]
        row["pred_candidates_L64"] = pred_candidates(pooled[N_FULL], nqF, wv, k, 64)
        th.append(row)
        print(f"c={c}: R={Rv:.4f} w={wv:.4f} k={k} L={L} rho={row['rho']:.4f} "
              f"frac within cR={row['frac_points_within_cR_mean']:.3e} "
              f"pred R@10 (L)={row['pred_recall10_prescribed_L']:.4f}")
    write_csv(pd.DataFrame(th), "lsh_theory_params.csv")


if __name__ == "__main__":
    main()
