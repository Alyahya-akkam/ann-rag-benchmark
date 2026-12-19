#!/usr/bin/env python3
"""HNSW graph structure from the checkpoints versus the level analysis.

For every subset size n (one checkpoint loaded at a time, data memory-mapped):
  * observed maximum level and number of points on every layer l (level >= l)
    next to the expected n M^-l and the expected maximum level E[H] with its
    bounds (hnsw_levels.py);
  * the number of layer-0 nodes unreachable from the entry point along
    out-links (HNSW.reachable_layer0), how many of them appear in any query's
    exact top-10 / top-100 (ground truth of the same n), how many queries have
    an unreachable node among their true top-10 / top-100, and how many
    unreachable nodes are exact duplicates (squared distance 0 in float64) of
    another point of the prefix;
  * mean layer-0 and upper-layer out-degree.
Writes results/hnsw_structure.csv (one row per n) and
results/hnsw_layer_sizes.csv (one row per n and layer). Counts only.
"""
from __future__ import annotations

import gc

import numpy as np
import pandas as pd

from analysis_common import ROOT, SIZES, write_csv
from annrag.data import load_corpus, load_gt
from annrag.hnsw import HNSW
import hnsw_levels as HL

CKPT = ROOT / "data" / "hnsw_ckpt"


def duplicate_flags(X, n, ids, block=262_144):
    """For each id in `ids`, whether another row of X[:n] is identical (float64
    squared distance exactly 0)."""
    if len(ids) == 0:
        return np.zeros(0, bool)
    U = np.asarray(X[np.sort(ids)], dtype=np.float64)
    order = np.argsort(ids)
    inv = np.empty_like(order)
    inv[order] = np.arange(len(ids))
    Uq = U[inv]                                   # back in the order of `ids`
    usq = (Uq * Uq).sum(axis=1)
    found = np.zeros(len(ids), bool)
    for s in range(0, n, block):
        e = min(n, s + block)
        B = np.asarray(X[s:e], dtype=np.float64)
        d2 = usq[:, None] - 2.0 * Uq @ B.T + (B * B).sum(axis=1)[None, :]
        # candidates with near-zero distance, then verify exactly (not the row itself)
        cand = np.argwhere(d2 < 1e-9)
        for a, j in cand:
            gj = s + j
            if gj != ids[a] and np.array_equal(np.asarray(X[gj]), np.asarray(X[ids[a]])):
                found[a] = True
    return found


def main():
    X = load_corpus(mmap=True)
    rows, layers = [], []
    for n in SIZES:
        h = HNSW.load(CKPT / f"hnsw_n{n}.npz", X)
        st = h.stats()
        M = h.M
        on_layer = np.asarray(st["points_on_layer"], np.int64)
        reach = h.reachable_layer0()
        unreach = np.flatnonzero(~reach)
        gt_ids, _ = load_gt(n)
        top10 = gt_ids[:, :10]
        top100 = gt_ids[:, :100]
        in10 = np.isin(unreach, top10)
        in100 = np.isin(unreach, top100)
        q10 = np.isin(top10, unreach).any(axis=1)
        q100 = np.isin(top100, unreach).any(axis=1)
        slots10 = int(np.isin(top10, unreach).sum())
        dup = duplicate_flags(X, n, unreach)
        lam, _, lower, _, upper = HL.bounds_max_level(n, M)
        EH = HL.expected_max_level(n, M)
        pmax = HL.max_level_distribution(n, M)
        H = int(st["max_level"])
        deg0 = h.deg0[:n]
        rows.append({
            "n": n, "M": M, "M0": h.M0,
            "max_level_observed": H, "E_max_level": EH, "E_max_level_lower_bound": lower,
            "E_max_level_upper_bound": upper, "log_M_n": lam,
            "P_max_level_eq_observed": pmax.get(H, 0.0),
            "mean_level_observed": float(h.levels[:n].astype(np.float64).mean()),
            "E_level": HL.expected_level(M),
            "layer0_unreachable": int(unreach.size),
            "layer0_unreachable_frac": unreach.size / n,
            "unreachable_exact_duplicates": int(dup.sum()),
            "unreachable_in_any_top10": int(in10.sum()),
            "unreachable_in_any_top100": int(in100.sum()),
            "queries_with_unreachable_in_top10": int(q10.sum()),
            "queries_with_unreachable_in_top100": int(q100.sum()),
            "top10_slots_unreachable": slots10,
            "recall10_ceiling_if_unreachable_never_found": 1.0 - slots10 / top10.size,
            "mean_degree0": float(deg0.mean()), "min_degree0": int(deg0.min()),
            "frac_degree0_full": float((deg0 == h.M0).mean()),
            "mean_degree_upper": float(st["mean_degree_upper"]),
            "build_ndist": int(st["build_ndist"]),
            "entry_point": int(st["entry_point"]),
        })
        for l, cnt in enumerate(on_layer):
            layers.append({"n": n, "layer": l, "points_on_layer_observed": int(cnt),
                           "expected_n_M_pow_minus_l": n * float(M) ** (-l),
                           "ratio_obs_over_expected": cnt / (n * float(M) ** (-l))})
        r = rows[-1]
        print(f"n={n}: H={H} (E[H]={EH:.3f}) unreachable={unreach.size} dup={dup.sum()} "
              f"in top10={in10.sum()} in top100={in100.sum()} deg0={r['mean_degree0']:.3f}")
        del h, reach, deg0
        gc.collect()
    write_csv(pd.DataFrame(rows), "hnsw_structure.csv")
    write_csv(pd.DataFrame(layers), "hnsw_layer_sizes.csv")


if __name__ == "__main__":
    main()
