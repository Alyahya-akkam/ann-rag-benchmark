#!/usr/bin/env python3
"""Theory-prescribed parameters for p-stable (Gaussian, p = 2) LSH.

Reference: Datar, Immorlica, Indyk, Mirrokni, "Locality-Sensitive Hashing
Scheme Based on p-Stable Distributions", SoCG 2004 (Sec. 2, 3.2, 4.1).
Their bucket width is called r and their near radius is normalised to R = 1;
here the width is w and R is kept explicit.

Conventions
-----------
* u, R, c*R are EUCLIDEAN distances (not squared). The project's code stores
  squared distances; take a square root before calling these functions.
* h_{a,b}(v) = floor((a.v + b) / w), a ~ N(0, I_d), b ~ Uniform[0, w).
* p(u; w)   = probability that two points at distance u collide under one h.
              It depends on u and w only through w/u.
* rho       = ln(1/p1) / ln(1/p2), p1 = p(R; w), p2 = p(cR; w).
* k         = ceil(ln n / ln(1/p2))      (expected far collisions per table <= 1)
* L         = ceil(ln(1/delta) / p1^k)   (a point within R is missed by all L
                                         tables with probability <= delta)
* predicted retrieval probability of a point at distance u when every
  colliding point of L tables is examined: 1 - (1 - p(u)^k)^L.

Usage
-----
  python scripts/lsh_params.py --n 2681468 --R 0.8 --c 2 --delta 0.1
        (w omitted -> w chosen to minimise rho; writes results/lsh_theory_params.csv)
  python scripts/lsh_params.py --grid --out lsh_grid.csv
        (illustration over c in {1.2, 1.5, 2, 3} with R = 1)
  python scripts/lsh_params.py --selfcheck
        (Monte Carlo check of p(u), closed form vs integral, Datar's rho < 1/c claim)
  python scripts/lsh_params.py --k 12 --L 32 --w 1.0 --nn-dists D.npy [--squared]
        (predicted mean Recall@K for an (nq, K) array of true-neighbour distances)

Only numpy and scipy are used.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize_scalar
from scipy.stats import norm

N_DATASET = 2_681_468
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_OUT = PROJECT_ROOT / "results" / "lsh_theory_params.csv"
ILLUSTRATION_C = (1.2, 1.5, 2.0, 3.0)


# ---------------------------------------------------------------------------
# collision probability
# ---------------------------------------------------------------------------
def p_collision(u, w):
    """Closed form of P[h(x) = h(y)] for ||x - y|| = u, Gaussian projections.

    p(u) = 1 - 2 Phi(-w/u) - 2 / (sqrt(2 pi) (w/u)) * (1 - exp(-(w/u)^2 / 2)),
    and p(0) = 1. Vectorised over u.
    """
    u_arr = np.asarray(u, dtype=float)
    out = np.ones_like(u_arr)
    pos = u_arr > 0
    r = w / u_arr[pos]
    out[pos] = (1.0 - 2.0 * norm.cdf(-r)
                - 2.0 / (math.sqrt(2.0 * math.pi) * r) * (-np.expm1(-0.5 * r * r)))
    return out if out.ndim else float(out)


def p_collision_integral(u, w):
    """Same probability from the defining integral (Datar Sec. 3.2):
    p(u) = int_0^w (1/u) f(t/u) (1 - t/w) dt,  f(s) = sqrt(2/pi) exp(-s^2/2), s >= 0."""
    if u == 0:
        return 1.0
    f = lambda t: (1.0 / u) * math.sqrt(2.0 / math.pi) * math.exp(-0.5 * (t / u) ** 2) * (1.0 - t / w)
    val, _ = quad(f, 0.0, w, epsabs=1e-13, epsrel=1e-12, limit=200)
    return val


def p_collision_monte_carlo(u, w, d=384, n_draws=200_000, seed=0, chunk=20_000):
    """Estimate P[h(x) = h(y)] by drawing actual hash functions h_{a,b} on two
    d-dimensional vectors at Euclidean distance u. Returns (estimate, std. error)."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(d)
    x /= np.linalg.norm(x)
    v = rng.standard_normal(d)
    v /= np.linalg.norm(v)
    y = x + u * v                       # ||x - y|| = u exactly (up to rounding)
    hits = 0
    done = 0
    while done < n_draws:
        m = min(chunk, n_draws - done)
        A = rng.standard_normal((m, d))
        b = rng.uniform(0.0, w, size=m)
        hx = np.floor((A @ x + b) / w)
        hy = np.floor((A @ y + b) / w)
        hits += int(np.count_nonzero(hx == hy))
        done += m
    est = hits / n_draws
    se = math.sqrt(max(est * (1.0 - est), 1e-300) / n_draws)
    return est, se


# ---------------------------------------------------------------------------
# rho, k, L, recall
# ---------------------------------------------------------------------------
def rho(R, c, w):
    """rho = ln(1/p1) / ln(1/p2) with p1 = p(R; w), p2 = p(cR; w)."""
    p1 = p_collision(R, w)
    p2 = p_collision(c * R, w)
    return math.log(1.0 / p1) / math.log(1.0 / p2)


def optimal_w(R, c, r_lo=1e-2, r_hi=50.0, n_grid=4000):
    """w minimising rho(R, c, w) for w/R in [r_lo, r_hi].

    Global search on a log-spaced grid of w/R, then a bounded scalar refinement
    between the neighbouring grid points. Returns (w, rho_min)."""
    rs = np.geomspace(r_lo, r_hi, n_grid)
    p1 = p_collision(1.0 / rs, 1.0)          # p(R; w) = F(w/R): evaluate with R=1/r, w=1
    p2 = p_collision(c / rs, 1.0)
    vals = np.log(p1) / np.log(p2)
    i = int(np.argmin(vals))
    lo = rs[max(i - 1, 0)]
    hi = rs[min(i + 1, n_grid - 1)]
    res = minimize_scalar(lambda r: rho(1.0, c, r), bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-10})
    r_best = float(res.x) if res.fun <= vals[i] else float(rs[i])
    return r_best * R, rho(1.0, c, r_best)


def k_param(n, p2):
    """Smallest integer k with n * p2^k <= 1, i.e. ceil(log_{1/p2} n)."""
    return int(math.ceil(math.log(n) / math.log(1.0 / p2)))


def L_param(p1, k, delta):
    """Smallest L with (1 - p1^k)^L <= exp(-L p1^k) <= delta."""
    return int(math.ceil(math.log(1.0 / delta) / p1 ** k))


def retrieval_probability(u, w, k, L):
    """P[a point at distance u collides with the query in at least one of L tables]."""
    pk = np.asarray(p_collision(u, w), dtype=float) ** k
    return 1.0 - (1.0 - pk) ** L


def predicted_recall(nn_dists, w, k, L):
    """Expected Recall@K (examine-every-colliding-point variant, exact re-ranking).

    nn_dists: (nq, K) array of EUCLIDEAN distances from each query to its K true
    nearest neighbours. Returns (mean over queries, per-query array)."""
    D = np.atleast_2d(np.asarray(nn_dists, dtype=float))
    per_query = retrieval_probability(D, w, k, L).mean(axis=1)
    return float(per_query.mean()), per_query


def theory_row(n, R, c, delta, w=None):
    """All theory quantities for one (n, R, c, delta[, w]) setting, as a dict."""
    if w is None:
        w, rho_val = optimal_w(R, c)
        w_source = "argmin_rho"
    else:
        rho_val = rho(R, c, w)
        w_source = "given"
    p1 = p_collision(R, w)
    p2 = p_collision(c * R, w)
    k = k_param(n, p2)
    L = L_param(p1, k, delta)
    return {
        "n": n,
        "R": R,
        "c": c,
        "w": w,
        "w_over_R": w / R,
        "w_source": w_source,
        "rho": rho_val,
        "one_over_c": 1.0 / c,
        "p1": p1,
        "p2": p2,
        "k": k,
        "L": L,
        "delta": delta,
        "p1_pow_k": p1 ** k,
        "lower_bound_p1_n_pow_minus_rho": p1 * n ** (-rho_val),
        "L_upper_bound_ln_inv_delta_n_pow_rho_over_p1": math.log(1.0 / delta) * n ** rho_val / p1,
        "far_collisions_per_table_bound_n_p2_pow_k": n * p2 ** k,
        "P_retrieve_at_R": float(retrieval_probability(R, w, k, L)),
        "P_retrieve_at_cR": float(retrieval_probability(c * R, w, k, L)),
        "success_prob_3L_rule_lower_bound": 1.0 - delta - 1.0 / 3.0,
        "table_entries_nL": n * L,
        # the project's implementation stores 12 bytes per point per table (src/annrag/lsh.py)
        "index_GB_at_12_bytes_per_entry": 12.0 * n * L / 1e9,
        "hash_evaluations_per_query_kL": k * L,
    }


def write_csv(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        for r in rows:
            wr.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})


def latex_table(rows):
    """Tabular for the illustration grid (values formatted exactly as printed)."""
    lines = [
        r"\begin{tabular}{rrrrrrrr}",
        r"\hline",
        r"$c$ & $w^*/R$ & $\rho$ & $1/c$ & $p_1$ & $p_2$ & $k$ & $L$ \\",
        r"\hline",
    ]
    for r in rows:
        lines.append(
            f"{r['c']:.1f} & {r['w_over_R']:.3f} & {r['rho']:.4f} & {r['one_over_c']:.4f} & "
            f"{r['p1']:.4f} & {r['p2']:.4f} & {r['k']:d} & {r['L']:,d} \\\\".replace(",", "{,}")
        )
    lines += [r"\hline", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# self check
# ---------------------------------------------------------------------------
def selfcheck(n_draws=200_000, d=384):
    ok = True
    print("== 1. closed form vs defining integral (w = 1) ==")
    max_err = 0.0
    for u in [0.01, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0, 10.0]:
        a = p_collision(u, 1.0)
        b = p_collision_integral(u, 1.0)
        max_err = max(max_err, abs(a - b))
    print(f"max |closed - integral| over 9 distances = {max_err:.3e}")
    ok &= max_err < 1e-9

    print(f"== 2. Monte Carlo with real hash functions, d = {d}, {n_draws} draws each ==")
    print(f"{'w':>5} {'u':>6} {'closed form':>12} {'MC':>10} {'SE':>9} {'z':>7}")
    zmax = 0.0
    seed = 1
    for w in (0.5, 1.0, 2.0, 4.0):
        for u in (0.25, 0.5, 1.0, 1.5, 2.0):
            exact = p_collision(u, w)
            est, se = p_collision_monte_carlo(u, w, d=d, n_draws=n_draws, seed=seed)
            seed += 1
            z = (est - exact) / se
            zmax = max(zmax, abs(z))
            print(f"{w:5.2f} {u:6.2f} {exact:12.6f} {est:10.6f} {se:9.2e} {z:7.2f}")
    print(f"max |z| over 20 cases = {zmax:.2f}  (expect < 4 if the formula is right)")
    ok &= zmax < 4.0

    print("== 3. monotonicity: p(u; w) strictly decreasing in u (w = 1, u in (0, 4]) ==")
    us = np.linspace(1e-3, 4.0, 20001)
    ps = p_collision(us, 1.0)
    mono = bool(np.all(np.diff(ps) < 0))
    print(f"strictly decreasing on grid: {mono}")
    ok &= mono

    print("== 4. Datar et al. Sec. 4.1 / Fig. 1(b): min_w rho(c) < 1/c for c in [1.05, 10] step 0.05 ==")
    cs = np.round(np.arange(1.05, 10.0001, 0.05), 2)
    worst = -np.inf
    worst_c = None
    for c in cs:
        _, r_opt = optimal_w(1.0, float(c))
        gap = r_opt - 1.0 / c
        if gap > worst:
            worst, worst_c = gap, c
    print(f"{len(cs)} values of c; max over c of (rho_opt(c) - 1/c) = {worst:.4e} at c = {worst_c}")
    ok &= worst < 0
    for c in (1.5, 2.0, 3.0, 5.0, 10.0):
        w_opt, r_opt = optimal_w(1.0, c)
        print(f"  c = {c:5.2f}: rho_opt = {r_opt:.4f}, 1/c = {1 / c:.4f}, w*/R = {w_opt:.3f}")

    print("== 5. near-point bound p1^k >= p1 n^-rho and far bound n p2^k <= 1 (illustration grid) ==")
    for c in ILLUSTRATION_C:
        r = theory_row(N_DATASET, 1.0, c, 0.1)
        b1 = r["p1_pow_k"] >= r["lower_bound_p1_n_pow_minus_rho"]
        b2 = r["far_collisions_per_table_bound_n_p2_pow_k"] <= 1.0
        b3 = r["L"] <= math.ceil(r["L_upper_bound_ln_inv_delta_n_pow_rho_over_p1"])
        print(f"  c = {c}: p1^k >= p1 n^-rho: {b1}; n p2^k <= 1: {b2}; L <= ceil(ln(1/delta) n^rho / p1): {b3}")
        ok &= b1 and b2 and b3
    print(f"== 6. success bound of the 3L rule, 1 - delta - 1/3: delta = 1/e -> {1 - math.exp(-1) - 1 / 3:.4f}; "
          f"delta = 0.1 -> {1 - 0.1 - 1 / 3:.4f} ==")

    print("SELF-CHECK", "PASSED" if ok else "FAILED")
    return ok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=N_DATASET, help="number of data points")
    ap.add_argument("--R", type=float, default=1.0, help="near radius (Euclidean, not squared)")
    ap.add_argument("--c", type=float, default=2.0, help="approximation factor c > 1")
    ap.add_argument("--w", type=float, default=None, help="bucket width; omitted -> argmin of rho")
    ap.add_argument("--delta", type=float, default=0.1, help="miss probability of a point within R")
    ap.add_argument("--out", type=str, default=str(DEFAULT_OUT), help="CSV output path")
    ap.add_argument("--grid", action="store_true",
                    help="illustration over c in {1.2, 1.5, 2, 3} (uses --n, --R, --delta)")
    ap.add_argument("--latex", type=str, default=None, help="also write the grid as a LaTeX tabular")
    ap.add_argument("--selfcheck", action="store_true", help="run numerical self-checks and exit")
    ap.add_argument("--mc-draws", type=int, default=200_000, help="Monte Carlo draws per case")
    ap.add_argument("--nn-dists", type=str, default=None,
                    help=".npy (nq, K) true-neighbour distances -> predicted Recall@K (needs --k --L --w)")
    ap.add_argument("--squared", action="store_true", help="--nn-dists holds squared distances")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--L", type=int, default=None)
    args = ap.parse_args(argv)

    if args.selfcheck:
        return 0 if selfcheck(n_draws=args.mc_draws) else 1

    if args.nn_dists is not None:
        if args.k is None or args.L is None or args.w is None:
            ap.error("--nn-dists needs --k, --L and --w")
        D = np.load(args.nn_dists)
        if args.squared:
            D = np.sqrt(np.maximum(D, 0.0))
        mean_rec, _ = predicted_recall(D, args.w, args.k, args.L)
        print(f"predicted mean Recall@{D.shape[1]} over {D.shape[0]} queries "
              f"(k={args.k}, L={args.L}, w={args.w}): {mean_rec:.6f}")
        return 0

    if args.grid:
        rows = [theory_row(args.n, args.R, c, args.delta) for c in ILLUSTRATION_C]
    else:
        rows = [theory_row(args.n, args.R, args.c, args.delta, args.w)]
    write_csv(rows, args.out)
    for r in rows:
        print(f"c={r['c']:.2f}  w={r['w']:.6g} (w/R={r['w_over_R']:.4f}, {r['w_source']})  "
              f"rho={r['rho']:.6f}  1/c={r['one_over_c']:.6f}  p1={r['p1']:.6f}  p2={r['p2']:.6f}  "
              f"k={r['k']}  L={r['L']}  P_ret(R)={r['P_retrieve_at_R']:.4f}  "
              f"P_ret(cR)={r['P_retrieve_at_cR']:.3e}  nL={r['table_entries_nL']:.3e}")
    print(f"wrote {args.out}")
    if args.latex:
        Path(args.latex).write_text(latex_table(rows))
        print(f"wrote {args.latex}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
