#!/usr/bin/env python3
"""Fraction of points examined by EXACT KD-forest search versus dimension.

Data: the first N_SUB = 100,000 corpus rows. For d' < 384 the rows are reduced by
PCA fitted on those rows (centred, top-d' principal directions), the first
N_Q = 300 queries are projected with the same map, and rows and queries are
re-normalised to unit norm. d' = 384 is the original data (variant "original").
An extra variant "pca_rotation" at d' = 384 applies the full PCA rotation (all
384 directions, centred, re-normalised) to separate the effect of rotating the
axes from the effect of the dimension.

For every d' and n_trees in {1, 8}: RandomizedKDForest(n_trees, leaf_size=16,
top_dims=5) is built, every query is answered EXACTLY (budget=None, K=10), and
the script records last_ndist / n (fraction of points whose distance was
computed) and last_leaves / n_leaves (fraction of all leaves of the forest
examined), the tree depth h, and the data-dependent bound from the paper (Prop. K.3):
   per query  b(q) = (1/n) sum_x (1 - (h/d') ||x - q||^2 / r_K(q)^2)^+
   and the weaker 1 - (h/d') Dbar^2(q) / r_K(q)^2,
evaluated by brute force on the d'-dimensional data. Prop. K.3 is proved for
random-coordinate trees, NOT for our top-5-variance split rule. The heuristic
replacement of h/d' by the variance share omega_h of the h coordinates of
largest variance is also reported (a heuristic, not a proved bound).
For every d' the first N_CHECK = 20 queries are checked against brute force.
Counts only; nothing is timed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from analysis_common import write_csv
from annrag.common import brute_force_topk
from annrag.data import load_corpus, load_queries
from annrag.kdtree import RandomizedKDForest

N_SUB = 100_000
N_Q = 300
N_CHECK = 20
K = 10
DIMS = (4, 8, 16, 32, 64, 128, 256, 384)
TREES = (1, 8)
LEAF = 16
TOP = 5


def unit(A):
    A = np.asarray(A, np.float64)
    return A / np.linalg.norm(A, axis=1, keepdims=True)


def prop_k3(Xd, Qd, h):
    """Per-query brute-force quantities for Prop. K.3 on d'-dimensional data."""
    n, d = Xd.shape
    X32 = Xd.astype(np.float32)
    xbar = Xd.mean(axis=0)
    mean_sq_norm = float((Xd * Xd).sum(axis=1).mean())
    out = {"bound_clipped": [], "bound_mean": [], "rel_contrast": [], "rK2": []}
    for i in range(Qd.shape[0]):
        q = Qd[i]
        d2 = ((Xd - q) ** 2).sum(axis=1)
        rK2 = np.partition(d2, K - 1)[K - 1]
        # mean_x ||x - q||^2 = mean ||x||^2 - 2 q.xbar + ||q||^2
        dbar2 = float(mean_sq_norm - 2.0 * q @ xbar + q @ q)
        ratio = h / d
        out["bound_clipped"].append(np.maximum(0.0, 1.0 - ratio * d2 / rK2).mean())
        out["bound_mean"].append(1.0 - ratio * dbar2 / rK2)
        out["rel_contrast"].append(dbar2 / rK2)
        out["rK2"].append(rK2)
    return {k: np.asarray(v) for k, v in out.items()}


def omega_h(Xd, h):
    """Variance share of the h coordinates of largest variance."""
    v = np.sort(Xd.var(axis=0))[::-1]
    return float(v[:min(h, v.size)].sum() / v.sum())


def main():
    X0 = load_corpus(N_SUB).astype(np.float64)
    Q0 = load_queries()[:N_Q].astype(np.float64)
    mu = X0.mean(axis=0)
    C = np.cov(X0 - mu, rowvar=False, bias=True)
    evals, evecs = np.linalg.eigh(C)
    order = np.argsort(evals)[::-1]
    evals, evecs = evals[order], evecs[:, order]

    variants = [(d, "pca") for d in DIMS if d < 384] + [(384, "original"), (384, "pca_rotation")]
    rows, checks = [], []
    for d, var in variants:
        if var == "original":
            Xd, Qd = X0, Q0
        else:
            V = evecs[:, :d]
            Xd = unit((X0 - mu) @ V)
            Qd = unit((Q0 - mu) @ V)
        X32 = np.ascontiguousarray(Xd, dtype=np.float32)
        Q32 = np.ascontiguousarray(Qd, dtype=np.float32)
        pca_var_share = float(evals[:d].sum() / evals.sum())
        for t in TREES:
            f = RandomizedKDForest(n_trees=t, leaf_size=LEAF, top_dims=TOP)
            f.build(X32)
            st = f.stats()
            h = int(st["depth_max"])
            frac_pts = np.empty(N_Q)
            frac_leaves = np.empty(N_Q)
            n_mismatch = 0
            for i in range(N_Q):
                ids, dists = f.query(Q32[i], K, None)
                frac_pts[i] = f.last_ndist / N_SUB
                frac_leaves[i] = f.last_leaves / st["n_leaves"]
                if i < N_CHECK:
                    bi, bd = brute_force_topk(X32, Q32[i], K)
                    same_ids = np.array_equal(ids, bi)
                    # float32 search vs float64 oracle: equal ids, or (if a
                    # rounding-level near-tie reorders them) equal distance sets
                    same_d = np.allclose(np.sort(dists), np.sort(bd), rtol=1e-5, atol=1e-6)
                    if not same_ids:
                        n_mismatch += 1
                    checks.append({"d": d, "variant": var, "n_trees": t, "query": i,
                                   "ids_equal": same_ids, "dists_equal": bool(same_d)})
            pk = prop_k3(Xd, Qd, h)
            om = omega_h(Xd, h)
            rows.append({
                "d": d, "variant": var, "n_trees": t, "n": N_SUB, "nq": N_Q, "K": K,
                "leaf_size": LEAF, "top_dims": TOP, "depth_h": h, "depth_min": st["depth_min"],
                "n_leaves_total": st["n_leaves"],
                "frac_points_examined_mean": frac_pts.mean(),
                "frac_points_examined_median": float(np.median(frac_pts)),
                "frac_points_examined_q05": float(np.percentile(frac_pts, 5)),
                "frac_points_examined_q95": float(np.percentile(frac_pts, 95)),
                "frac_leaves_examined_mean": frac_leaves.mean(),
                "propK3_bound_clipped_mean": pk["bound_clipped"].mean(),
                "propK3_bound_mean_form_mean": pk["bound_mean"].mean(),
                "propK3_bound_mean_form_clipped_mean": np.maximum(pk["bound_mean"], 0).mean(),
                "rel_contrast_mean": pk["rel_contrast"].mean(),
                "rel_contrast_median": float(np.median(pk["rel_contrast"])),
                "h_over_d": h / d,
                "omega_h_variance_share": om,
                "heuristic_bound_omega_mean": np.maximum(0.0, 1.0 - om * pk["rel_contrast"]).mean(),
                "pca_variance_retained": pca_var_share if var != "original" else 1.0,
                "check_queries": N_CHECK, "check_id_mismatches": n_mismatch,
                "check_dist_mismatches": int(sum(1 for c in checks if c["d"] == d and c["variant"] == var
                                                 and c["n_trees"] == t and not c["dists_equal"])),
            })
            r = rows[-1]
            print(f"d={d:3d} {var:13s} t={t}: h={h} frac_pts={r['frac_points_examined_mean']:.4f} "
                  f"leaves={r['frac_leaves_examined_mean']:.4f} K3={r['propK3_bound_clipped_mean']:.4f} "
                  f"omega={om:.3f} heur={r['heuristic_bound_omega_mean']:.4f} "
                  f"mismatch ids={n_mismatch} d={r['check_dist_mismatches']}")
    write_csv(pd.DataFrame(rows), "kd_dim_sweep.csv")
    write_csv(pd.DataFrame(checks), "kd_dim_sweep_bruteforce_check.csv")


if __name__ == "__main__":
    main()
