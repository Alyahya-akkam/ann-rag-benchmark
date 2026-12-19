#!/usr/bin/env python3
"""Growth fits of the measurements against the analysis.

Inputs : results/build.csv, results/query.csv, results/build_stats.jsonl,
         results/lsh_pred_vs_meas.csv, results/lsh_theory_params.csv,
         results/hnsw_structure.csv, hnsw_levels.py (E[H]).
Outputs:
  results/scaling_fits.csv       one row per fit (quantity, config, model,
                                 parameter, value, SE, residual RMS, R^2,
                                 n range, theoretical prediction)
  results/scaling_points.csv     per-size derived values used by the fits
                                 (cost at a recall target, ratios, ns per
                                 distance, ...), long format
  results/operating_points.csv   full corpus, K = 10: for each configuration
                                 and target recall, the measured row with the
                                 smallest budget whose recall >= target, its
                                 speedup over the exact scan, the fraction of
                                 the corpus examined, and K = 1 / K = 100
                                 recall and QPS at the same budget
Fits are ordinary least squares; "loglog" = log(y) on log(n) (slope = growth
exponent), "lin_ln" = y on ln(n). Standard errors use n_points - 2 degrees of
freedom (NaN with two points). Timings are the benchmark's; nothing new is timed.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd

from analysis_common import N_FULL, RESULTS, SIZES, load_build, load_build_stats, load_query, write_csv
import hnsw_levels as HL

TARGETS = (0.90, 0.95)
LEAF_B = 16          # leaf size b of the KD-forest (results/build_stats.jsonl params)


# ----------------------------------------------------------------- fitting
def ols(x, y):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    m = x.size
    A = np.vstack([np.ones(m), x]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    res = y - A @ coef
    rms = float(np.sqrt(np.mean(res ** 2)))
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - float((res ** 2).sum()) / ss_tot if ss_tot > 0 else np.nan
    if m > 2:
        s2 = float((res ** 2).sum()) / (m - 2)
        cov = s2 * np.linalg.inv(A.T @ A)
        se = np.sqrt(np.diag(cov))
    else:
        se = np.array([np.nan, np.nan])
    return coef[0], coef[1], se[0], se[1], rms, r2


FITS = []


def add_fit(quantity, config, model, x_n, y, prediction, predicted_value=np.nan, note="",
            K=np.nan, budget=np.nan):
    x_n = np.asarray(x_n, float)
    y = np.asarray(y, float)
    ok = np.isfinite(y) & (y > 0 if model == "loglog" else np.isfinite(y))
    x_n, y = x_n[ok], y[ok]
    if x_n.size < 2:
        return None
    if model == "loglog":
        a, b, sea, seb, rms, r2 = ols(np.log(x_n), np.log(y))
        param = "exponent"
    elif model == "lin_ln":
        a, b, sea, seb, rms, r2 = ols(np.log(x_n), y)
        param = "slope_per_ln_n"
    elif model == "lin_log10":
        a, b, sea, seb, rms, r2 = ols(np.log10(x_n), y)
        param = "slope_per_decade"
    else:
        raise ValueError(model)
    row = {"quantity": quantity, "config": config, "K": K, "budget": budget, "model": model,
           "parameter": param, "value": b, "se": seb, "intercept": a, "intercept_se": sea,
           "residual_rms": rms, "r2": r2, "n_min": int(x_n.min()), "n_max": int(x_n.max()),
           "n_points": int(x_n.size), "prediction": prediction, "predicted_value": predicted_value,
           "note": note}
    FITS.append(row)
    return row


def local_exponent(fun, sizes):
    """OLS slope of log(fun(n)) on log(n) over `sizes`: the growth exponent a
    model such as n log n shows over exactly the measured range."""
    s = np.asarray(sizes, float)
    return ols(np.log(s), np.log([fun(v) for v in s]))[1]


POINTS = []


def add_point(quantity, config, n, value, K=np.nan, budget=np.nan, status="ok", note=""):
    POINTS.append({"quantity": quantity, "config": config, "n": int(n), "K": K, "budget": budget,
                   "value": value, "status": status, "note": note})


# ------------------------------------------------------- recall-target cost
def cost_at_target(sub, target, cost_cols):
    """sub: rows of one (config, n, K) sweep. Linear interpolation of recall in
    log(budget) between the two measured budgets bracketing `target` (first
    crossing); costs interpolated linearly in log(cost) vs log(budget) with
    the same weight. Returns dict(status, budget, cost_col -> value)."""
    s = sub.sort_values("budget")
    b = s.budget.to_numpy(float)
    r = s.recall.to_numpy(float)
    out = {"monotone": bool(np.all(np.diff(r) >= -1e-12))}
    if r.max() < target:
        out["status"] = "not_reached"
        return out
    i = int(np.argmax(r >= target))
    if i == 0:
        out["status"] = "reached_at_smallest_budget"
        out["budget"] = b[0]
        for c in cost_cols:
            out[c] = float(s[c].iloc[0])
        return out
    t = (target - r[i - 1]) / (r[i] - r[i - 1])
    lb = math.log(b[i - 1]) + t * (math.log(b[i]) - math.log(b[i - 1]))
    out["status"] = "interpolated"
    out["budget"] = math.exp(lb)
    for c in cost_cols:
        c0, c1 = float(s[c].iloc[i - 1]), float(s[c].iloc[i])
        out[c] = math.exp(math.log(c0) + t * (math.log(c1) - math.log(c0)))
    return out


def main():
    q = load_query()
    b = load_build()
    bs = load_build_stats()
    sizes = np.array(SIZES, float)
    nlogn_exp = local_exponent(lambda n: n * math.log(n), SIZES)
    kd_exp = local_exponent(lambda n: n * math.log2(n / LEAF_B), SIZES)

    # ============================================================ build time
    for cfg, sub in b.groupby("config"):
        sub = sub.sort_values("n")
        if cfg == "hnsw":
            pred, pv = "O(n log n) (Malkov & Yashunin Sec. 4.2.2, low d)", nlogn_exp
        elif cfg == "kdtree":
            pred, pv = "Theta(t d n log(n/b)) (kdtree.tex eq. kd-closed)", kd_exp
        elif cfg.startswith("lsh"):
            pred, pv = "Theta(n k L d) at fixed k, L (lsh.tex, Space)", 1.0
        else:
            pred, pv = "Theta(n d) (norm statistics only)", 1.0
        add_fit("build_seconds", cfg, "loglog", sub.n, sub.build_seconds, pred, pv,
                note="all sizes; predicted_value = local exponent of the model over the same sizes")
        big = sub[sub.n >= 100_000]
        add_fit("build_seconds", cfg, "loglog", big.n, big.build_seconds, pred,
                local_exponent(lambda n: n * math.log(n), big.n) if cfg == "hnsw" else
                local_exponent(lambda n: n * math.log2(n / LEAF_B), big.n) if cfg == "kdtree" else 1.0,
                note="n >= 100,000 only")
        for _, r in sub.iterrows():
            add_point("build_seconds", cfg, r.n, r.build_seconds)
            add_point("index_bytes", cfg, r.n, r.index_bytes)
            add_point("index_bytes_per_point", cfg, r.n, r.index_bytes / r.n)

    # -------- KD machine-independent build work
    kd = sorted([s for s in bs if s["method"] == "kdtree"], key=lambda s: s["n"])
    kd_n, kd_ops, kd_ratio = [], [], []
    for s in kd:
        st = s["stats"]
        n, t, bb = s["n"], st["params"]["n_trees"], st["params"]["leaf_size"]
        d = 384
        model = t * d * n * math.log2(n / bb)
        ratio = st["build_coord_ops"] / model
        kd_n.append(n)
        kd_ops.append(st["build_coord_ops"])
        kd_ratio.append(ratio)
        add_point("kd_coord_ops_over_tdn_log2_n_over_b", "kdtree", n, ratio,
                  note="build_coord_ops / (t d n log2(n/b)); should be near constant")
        add_point("kd_coord_ops_over_tdn_depth", "kdtree", n,
                  st["build_coord_ops"] / (t * d * n * st["depth_max"]),
                  note="build_coord_ops / (t d n h), h = leaf depth")
        add_point("kd_depth", "kdtree", n, st["depth_max"])
        add_point("kd_ceil_log2_n_over_b", "kdtree", n, math.ceil(math.log2(n / bb)))
        add_point("kd_mean_leaf_size", "kdtree", n, t * n / st["n_leaves"],
                  note="points per leaf = n / leaves per tree")
        bsec = float(b[(b.config == "kdtree") & (b.n == n)].build_seconds.iloc[0])
        add_point("kd_build_ns_per_coord_op", "kdtree", n, 1e9 * bsec / st["build_coord_ops"])
    add_fit("kd_build_coord_ops", "kdtree", "loglog", kd_n, kd_ops,
            "Theta(t d n log(n/b))", kd_exp)
    add_fit("kd_coord_ops_ratio_to_tdn_log2_n_over_b", "kdtree", "loglog", kd_n, kd_ratio,
            "constant (exponent 0)", 0.0)

    # -------- HNSW machine-independent build work
    hs = sorted([s for s in bs if s["method"] == "hnsw"], key=lambda s: s["n"])
    h_n = np.array([s["n"] for s in hs], float)
    h_nd = np.array([s["stats"]["build_ndist"] for s in hs], float)
    add_fit("hnsw_build_ndist_per_point", "hnsw", "lin_ln", h_n, h_nd / h_n,
            "O(log n) per insertion => linear in ln n")
    add_fit("hnsw_build_ndist", "hnsw", "loglog", h_n, h_nd, "O(n log n)", nlogn_exp)
    for n, v in zip(h_n, h_nd):
        add_point("hnsw_build_ndist_per_point", "hnsw", n, v / n)
        bsec = float(b[(b.config == "hnsw") & (b.n == n)].build_seconds.iloc[0])
        add_point("hnsw_build_ns_per_distance", "hnsw", n, 1e9 * bsec / v,
                  note="build_seconds / build_ndist (includes graph bookkeeping)")

    # ============================================================ exact scan
    ex = q[(q.method == "exact") & (q.K == 10)].sort_values("n")
    add_fit("query_mean_ms", "exact", "loglog", ex.n, ex.mean_ms, "Theta(n d)", 1.0)
    exb = ex[ex.n >= 100_000]
    add_fit("query_mean_ms", "exact", "loglog", exb.n, exb.mean_ms, "Theta(n d)", 1.0,
            note="n >= 100,000 only")
    for _, r in ex.iterrows():
        add_point("ns_per_distance", "exact", r.n, 1e6 * r.mean_ms / r.mean_ndist, K=10)

    # ns per distance for the approximate methods (fixed budgets), K = 10
    for cfg in ("hnsw", "kdtree", "lshA"):
        sub = q[(q.config == cfg) & (q.K == 10)]
        for _, r in sub.iterrows():
            if r.mean_ndist > 0:
                add_point("ns_per_distance", cfg, r.n, 1e6 * r.mean_ms / r.mean_ndist, K=10,
                          budget=r.budget, note="mean_ms / mean_ndist (includes non-distance work)")

    # ============================================= cost to reach recall target
    tgt_rows = []
    approx = q[(q.method != "exact") & (q.K == 10)]
    for (cfg, n), sub in approx.groupby(["config", "n"]):
        for target in TARGETS:
            res = cost_at_target(sub, target, ["mean_ndist", "mean_ms"])
            tgt_rows.append({"config": cfg, "n": n, "target": target, **res})
            tag = f"{target:.2f}"
            for qty, key in (("budget", "budget"), ("ndist", "mean_ndist"), ("ms", "mean_ms")):
                add_point(f"{qty}_at_recall{tag}", cfg, n, res.get(key, np.nan), K=10,
                          status=res["status"],
                          note="" if res["monotone"] else "recall not monotone in budget")
    for target in TARGETS:
        for _, r in ex.iterrows():
            add_point(f"ndist_at_recall{target:.2f}", "exact", r.n, r.mean_ndist, K=10)
            add_point(f"ms_at_recall{target:.2f}", "exact", r.n, r.mean_ms, K=10)
    T = pd.DataFrame(tgt_rows)
    rho15 = pd.read_csv(RESULTS / "lsh_theory_params.csv")
    rho_c = {float(c): float(r) for c, r in zip(rho15.c, rho15.rho)}
    for target in TARGETS:
        tag = f"{target:.2f}"
        for cfg, sub in T[T.target == target].groupby("config"):
            sub = sub[sub.status == "interpolated"].sort_values("n")
            if cfg == "hnsw":
                pred, pv = "O(log n) distances (Sec. 4.2.1, exact-Delaunay assumption); no recall guarantee", 0.0
            elif cfg == "kdtree":
                pred, pv = "no bound for finite budget; exact search -> Theta(n) at d=384 (Prop. K.3)", 1.0
            else:
                pred, pv = (f"O(n^rho log n) for the (R,c) problem, rho(c=1.5)={rho_c.get(1.5, np.nan):.4f}; "
                            "not a recall statement"), rho_c.get(1.5, np.nan)
            note = f"sizes where recall {tag} is reached by interpolation inside the sweep"
            add_fit(f"ndist_at_recall{tag}", cfg, "loglog", sub.n, sub.mean_ndist, pred, pv, note, K=10)
            add_fit(f"ms_at_recall{tag}", cfg, "loglog", sub.n, sub.mean_ms, pred, pv, note, K=10)
            add_fit(f"budget_at_recall{tag}", cfg, "loglog", sub.n, sub.budget,
                    "HNSW: ef for fixed recall saturates with n only shown for d=4 (Fig. 11)"
                    if cfg == "hnsw" else "none", np.nan, note, K=10)
            if cfg == "hnsw":
                add_fit(f"ndist_at_recall{tag}", cfg, "lin_ln", sub.n, sub.mean_ndist,
                        "O(log n) => linear in ln n", np.nan, note, K=10)
        add_fit(f"ms_at_recall{tag}", "exact", "loglog", ex.n, ex.mean_ms, "Theta(n d)", 1.0, K=10)

    # ======================================================== fixed budgets
    EH = {n: HL.expected_max_level(n, 16) for n in SIZES}
    hq = q[(q.config == "hnsw") & (q.K == 10)]
    for ef, sub in hq.groupby("budget"):
        sub = sub.sort_values("n")
        add_fit("hnsw_ndist_fixed_ef", "hnsw", "lin_ln", sub.n, sub.mean_ndist,
                "O(log n) at fixed ef (upper layers ~ E[H] ~ log_M n; layer 0 term: no theory at d=384)",
                np.nan, K=10, budget=ef)
        add_fit("hnsw_ndist_fixed_ef", "hnsw", "loglog", sub.n, sub.mean_ndist,
                "O(log n) => exponent -> 0", 0.0, K=10, budget=ef)
        add_fit("hnsw_ms_fixed_ef", "hnsw", "loglog", sub.n, sub.mean_ms,
                "time ~ ndist => same growth as ndist", np.nan, K=10, budget=ef)
        add_fit("hnsw_recall_fixed_ef", "hnsw", "lin_log10", sub.n, sub.recall,
                "no recall guarantee", np.nan, K=10, budget=ef)
        # model a + b E[H](n)
        a_, b_, sea, seb, rms, r2 = ols([EH[n] for n in sub.n], sub.mean_ndist)
        FITS.append({"quantity": "hnsw_ndist_fixed_ef", "config": "hnsw", "K": 10, "budget": ef,
                     "model": "lin_EH", "parameter": "slope_per_unit_E[H]", "value": b_, "se": seb,
                     "intercept": a_, "intercept_se": sea, "residual_rms": rms, "r2": r2,
                     "n_min": int(sub.n.min()), "n_max": int(sub.n.max()), "n_points": len(sub),
                     "prediction": "a + b E[H](n) (b ~ (s+1) m_up <= M*Mmax)",
                     "predicted_value": np.nan, "note": "E[H] from hnsw_levels.py"})
    kq = q[(q.config == "kdtree") & (q.K == 10)]
    for B, sub in kq.groupby("budget"):
        sub = sub.sort_values("n")
        sub_t = sub[sub.n * 8 / 16 > B]  # budget below the number of leaves (else exact)
        add_fit("kd_recall_fixed_leaf_budget", "kdtree", "lin_log10", sub_t.n, sub_t.recall,
                "no accuracy guarantee for finite B (kdtree.tex)", np.nan, K=10, budget=B,
                note="sizes where B < total leaves only")
        add_fit("kd_ndist_fixed_leaf_budget", "kdtree", "loglog", sub_t.n, sub_t.mean_ndist,
                "<= B b, independent of n (eq. kd-query)", 0.0, K=10, budget=B,
                note="sizes where B < total leaves only")
    lp = pd.read_csv(RESULTS / "lsh_pred_vs_meas.csv")
    for (cfg, L), sub in lp[lp.K == 10].groupby(["config", "tables_probed"]):
        sub = sub.sort_values("n")
        add_fit("lsh_candidates_fixed_k_L", cfg, "loglog", sub.n, sub.meas_mean_ndist,
                "E|C| = sum_x [1-(1-p^k)^L'] grows linearly in n at fixed k (n^rho needs k ~ log n)",
                1.0, K=10, budget=L, note="measured mean_ndist")
        add_fit("lsh_pred_candidates_fixed_k_L", cfg, "loglog", sub.n, sub.pred_candidates,
                "Prop. L.2 (ii) evaluated on the measured distance profile", 1.0, K=10, budget=L,
                note="predicted E|C| from all query-point distances")
        add_fit("lsh_recall_fixed_k_L", cfg, "lin_log10", sub.n, sub.meas_recall,
                "Prop. L.2: rises as neighbour distances shrink with n", np.nan, K=10, budget=L)
    # LSH recall prediction quality per configuration (one row each, all K)
    for cfg, sub in lp.groupby("config"):
        FITS.append({"quantity": "lsh_recall_pred_vs_meas", "config": cfg, "K": np.nan,
                     "budget": np.nan, "model": "mean_abs_diff", "parameter": "mean_abs_diff",
                     "value": sub.abs_diff_recall.mean(), "se": np.nan, "intercept": np.nan,
                     "intercept_se": np.nan, "residual_rms": float(np.sqrt((sub.abs_diff_recall ** 2).mean())),
                     "r2": np.nan, "n_min": int(sub.n.min()), "n_max": int(sub.n.max()),
                     "n_points": len(sub), "prediction": "Prop. L.2 (lsh.tex eq. lsh-recall)",
                     "predicted_value": 0.0,
                     "note": f"max abs diff {sub.abs_diff_recall.max():.4g}; rows = all (n, K, L') of the config"})
    # HNSW maximum level vs E[H]
    hsx = pd.read_csv(RESULTS / "hnsw_structure.csv")
    add_fit("hnsw_max_level_observed", "hnsw", "lin_ln", hsx.n, hsx.max_level_observed,
            "E[H] = log_M n + O(1) => slope 1/ln M per ln n", 1.0 / math.log(16))
    add_fit("hnsw_E_max_level", "hnsw", "lin_ln", hsx.n, hsx.E_max_level,
            "E[H] = log_M n + O(1) => slope 1/ln M per ln n", 1.0 / math.log(16),
            note="theory curve itself, for reference")

    # =========================================== operating points, full size
    ex_full = q[(q.method == "exact") & (q.n == N_FULL)]
    qps_exact = {int(r.K): float(r.qps) for _, r in ex_full.iterrows()}
    ops = []
    full = q[(q.n == N_FULL) & (q.method != "exact")]
    for cfg, sub in full[full.K == 10].groupby("config"):
        sub = sub.sort_values("budget")
        for target in TARGETS:
            ok = sub[sub.recall >= target]
            base = {"config": cfg, "method": sub.method.iloc[0], "target": target, "n": N_FULL}
            if ok.empty:
                ops.append({**base, "reached": False, "max_recall": float(sub.recall.max())})
                continue
            r = ok.iloc[0]
            row = {**base, "reached": True, "budget_name": r.budget_name, "budget": r.budget,
                   "recall": r.recall, "qps": r.qps, "mean_ms": r.mean_ms, "mean_ndist": r.mean_ndist,
                   "frac_examined": r.mean_ndist / N_FULL, "speedup_vs_exact": r.qps / qps_exact[10],
                   "qps_exact": qps_exact[10], "params_json": r.params_json,
                   "max_recall": float(sub.recall.max())}
            for K in (1, 100):
                o = full[(full.config == cfg) & (full.K == K) & (full.budget == r.budget)]
                if len(o):
                    row[f"recall_K{K}"] = float(o.recall.iloc[0])
                    row[f"qps_K{K}"] = float(o.qps.iloc[0])
                    row[f"speedup_K{K}"] = float(o.qps.iloc[0]) / qps_exact[K]
            ops.append(row)
    for target in TARGETS:
        r = ex_full[ex_full.K == 10].iloc[0]
        row = {"config": "exact", "method": "exact", "target": target, "n": N_FULL, "reached": True,
               "budget_name": "none", "budget": np.nan, "recall": r.recall, "qps": r.qps,
               "mean_ms": r.mean_ms, "mean_ndist": r.mean_ndist, "frac_examined": 1.0,
               "speedup_vs_exact": 1.0, "qps_exact": r.qps, "params_json": "{}", "max_recall": 1.0}
        for K in (1, 100):
            o = ex_full[ex_full.K == K].iloc[0]
            row[f"recall_K{K}"], row[f"qps_K{K}"], row[f"speedup_K{K}"] = o.recall, o.qps, 1.0
        ops.append(row)

    write_csv(pd.DataFrame(FITS), "scaling_fits.csv")
    write_csv(pd.DataFrame(POINTS), "scaling_points.csv")
    write_csv(pd.DataFrame(ops), "operating_points.csv")

    # ---------------------------------------------------- data sanity report
    issues = []
    for (cfg, n, K), sub in q[q.method != "exact"].groupby(["config", "n", "K"]):
        s = sub.sort_values("budget")
        dr = np.diff(s.recall.to_numpy())
        dn = np.diff(s.mean_ndist.to_numpy())
        if (dr < -1e-12).any():
            issues.append({"config": cfg, "n": n, "K": K, "issue": "recall decreases with budget",
                           "detail": json.dumps(s.recall.round(6).tolist())})
        if (dn < -1e-9).any():
            issues.append({"config": cfg, "n": n, "K": K, "issue": "mean_ndist decreases with budget",
                           "detail": json.dumps(s.mean_ndist.round(3).tolist())})
        dup = s[s.duplicated(["recall", "mean_ndist"], keep=False)]
        if len(dup):
            issues.append({"config": cfg, "n": n, "K": K,
                           "issue": "identical recall and mean_ndist at different budgets",
                           "detail": "budgets " + json.dumps(dup.budget.tolist())})
    for (cfg, B), sub in q[(q.method != "exact") & (q.K == 10)].groupby(["config", "budget"]):
        s = sub.sort_values("n")
        r = s.recall.to_numpy()
        sgn = np.sign(np.diff(r))
        if (sgn > 0).any() and (sgn < 0).any():
            issues.append({"config": cfg, "n": np.nan, "K": 10, "issue": f"recall not monotone in n at budget {B:g}",
                           "detail": json.dumps(dict(zip(s.n.astype(int).astype(str), s.recall.round(4))))})
    write_csv(pd.DataFrame(issues), "data_checks.csv")


if __name__ == "__main__":
    main()
