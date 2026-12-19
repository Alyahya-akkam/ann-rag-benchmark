#!/usr/bin/env python3
"""Layer statistics of HNSW (Malkov & Yashunin, arXiv:1603.09320, Alg. 1 line 4).

Level of an element: l = floor(-ln(U) * mL), U ~ Uniform(0, 1], mL = 1/ln(M).
Exact facts used:
  P(l >= j)          = exp(-j/mL) = M^-j
  E[#elements on layer j] = n M^-j
  E[l]               = 1/(exp(1/mL) - 1) = 1/(M-1)
  H = max level over n elements:
  P(H >= j)          = 1 - (1 - M^-j)^n,   E[H] = sum_{j>=1} P(H >= j)
  log_M n - 1 + gamma/ln M  <=  E[H]  <=  log_M n + 1/(M-1)
  expected link slots per element = Mmax0 + Mmax/(M-1)   (Mmax0 = 2M, Mmax = M)

The script evaluates all of these for given n and M, checks them against a
direct simulation of the level rule, and optionally writes a CSV.

Usage:
  python scripts/hnsw_levels.py                      # n = 2,681,468, M = 16
  python scripts/hnsw_levels.py --n 1000000 --M 16 --reps 400 --csv levels.csv
Only numpy and scipy are used.
"""
from __future__ import annotations

import argparse
import csv
import math
import sys

import numpy as np
from scipy.integrate import quad

N_DATASET = 2_681_468
SUBSET_SIZES = (10_000, 30_000, 100_000, 300_000, 1_000_000, N_DATASET)
EULER_GAMMA = 0.5772156649015329


def p_level_at_least(j, M):
    return M ** (-float(j))


def expected_level(M):
    return 1.0 / (M - 1.0)


def prob_max_at_least(j, n, M):
    """P(H >= j) = 1 - (1 - M^-j)^n, computed stably."""
    if j <= 0:
        return 1.0
    return -math.expm1(n * math.log1p(-(M ** (-float(j)))))


def expected_max_level(n, M, tol=1e-17):
    """E[H] = sum_{j>=1} P(H >= j), summed until the terms are below tol."""
    s = 0.0
    j = 1
    while True:
        t = prob_max_at_least(j, n, M)
        s += t
        if t < tol and j > math.log(n, M) + 2:
            break
        j += 1
    return s


def max_level_distribution(n, M, jmax=12):
    return {j: prob_max_at_least(j, n, M) - prob_max_at_least(j + 1, n, M) for j in range(0, jmax + 1)}


def bounds_max_level(n, M):
    lam = math.log(n) / math.log(M)
    upper = lam + 1.0 / (M - 1.0)
    lower = lam - 1.0 + EULER_GAMMA / math.log(M)
    lower_elem = lam - 1.0 + (0.75 - math.exp(-1.0)) / math.log(M)
    integral_lower = integral_lower_bound(n, M)
    return lam, lower_elem, lower, integral_lower, upper


def integral_lower_bound(n, M):
    """(1/ln M) * int_0^{n/M} (1 - e^-y)/y dy, the integral lower bound on E[H]."""
    Z = n / M
    f = lambda y: (-math.expm1(-y)) / y if y > 0 else 1.0
    # split for accuracy: [0,1] and [1,Z] with 1/y - e^-y/y on the second part
    a, _ = quad(f, 0.0, 1.0, epsabs=1e-14, epsrel=1e-13)
    b = math.log(Z) - quad(lambda y: math.exp(-y) / y, 1.0, Z, epsabs=1e-14, epsrel=1e-13, limit=400)[0]
    return (a + b) / math.log(M)


def euler_gamma_check():
    """kappa = int_0^1 (1-e^-y)/y dy - int_1^inf e^-y/y dy  (should equal Euler's gamma)."""
    a, _ = quad(lambda y: (-math.expm1(-y)) / y if y > 0 else 1.0, 0.0, 1.0, epsabs=1e-13, epsrel=1e-12)
    b, _ = quad(lambda y: math.exp(-y) / y, 1.0, np.inf, epsabs=1e-13, epsrel=1e-12)
    return a - b


def link_slots_per_element(M, Mmax0=None, Mmax=None):
    Mmax0 = 2 * M if Mmax0 is None else Mmax0
    Mmax = M if Mmax is None else Mmax
    exact = Mmax0 + Mmax / (M - 1.0)
    paper = Mmax0 + Mmax / math.log(M)     # Sec. 4.2.3 formula (Mmax0 + mL*Mmax), mL = 1/ln M
    return exact, paper


def simulate(n, M, reps, seed, jmax=10):
    """Draw n levels with the paper's rule, `reps` times. Returns (H samples, mean counts per layer)."""
    rng = np.random.default_rng(seed)
    mL = 1.0 / math.log(M)
    H = np.empty(reps, dtype=np.int64)
    counts = np.zeros(jmax + 1)
    for r in range(reps):
        U = 1.0 - rng.random(n)                  # Uniform(0, 1]
        lev = np.floor(-np.log(U) * mL).astype(np.int64)
        H[r] = lev.max()
        bc = np.bincount(lev, minlength=jmax + 1)
        # elements on layer j = elements with level >= j
        counts += bc[::-1].cumsum()[::-1][: jmax + 1]
    return H, counts / reps


def report(n, M, reps, seed, csv_path=None):
    mL = 1.0 / math.log(M)
    lam, lower_elem, lower, integral_lower, upper = bounds_max_level(n, M)
    EH = expected_max_level(n, M)
    slots, slots_paper = link_slots_per_element(M)
    print(f"n = {n:,}, M = {M}, mL = 1/ln M = {mL:.6f} (= {mL:.4f})")
    print(f"P(l >= 1) = {p_level_at_least(1, M):.6f}  (= skip-list promotion probability 1/M)")
    print(f"E[l] = 1/(M-1) = {expected_level(M):.4f};  paper Eq. (1) value E[-ln(U) mL] = mL = {mL:.4f}")
    print(f"expected layers per element E[l]+1 = M/(M-1) = {1 + expected_level(M):.6f}")
    print("expected number of elements on layer j, n M^-j:")
    for j in range(0, 9):
        print(f"  j = {j}: {n * M ** (-j):,.2f}")
    print(f"expected number of elements on layers >= 1: n/(M-1) = {n / (M - 1):,.2f}")
    print(f"log_M n = {lam:.4f}")
    print(f"E[H] exact series = {EH:.4f}")
    print(f"bounds on E[H]: lower (3/4-1/e) {lower_elem:.4f} <= lower (gamma) {lower:.4f} "
          f"<= integral {integral_lower:.4f} <= E[H] {EH:.4f} <= upper {upper:.4f}")
    dist = max_level_distribution(n, M)
    print("distribution of H:")
    for j, p in dist.items():
        if p > 1e-12:
            print(f"  P(H = {j}) = {p:.4f}")
    print(f"tail: P(H >= ceil(log_M n)+1 = {math.ceil(lam) + 1}) = {prob_max_at_least(math.ceil(lam) + 1, n, M):.4f}"
          f"  (union bound n M^-j = {n * M ** (-(math.ceil(lam) + 1)):.4f})")
    print(f"Euler-gamma check: kappa = {euler_gamma_check():.12f}, gamma = {EULER_GAMMA:.12f}")
    print(f"link slots per element: exact Mmax0 + Mmax/(M-1) = {slots:.4f}; "
          f"paper (Mmax0 + mL*Mmax) = {slots_paper:.4f}  [Mmax0 = 2M = {2 * M}, Mmax = M]")
    print(f"  at 4 bytes/link: {4 * slots:.2f} B/element (paper formula {4 * slots_paper:.2f}); "
          f"expected total for n: {4 * slots * n / 1e6:.2f} MB (paper formula {4 * slots_paper * n / 1e6:.2f} MB)")
    print("E[H] for the planned subset sizes:")
    rows_sub = []
    for m in SUBSET_SIZES:
        e = expected_max_level(m, M)
        lm, _, lo, _, up = bounds_max_level(m, M)
        rows_sub.append((m, lm, lo, e, up))
        print(f"  n = {m:>9,}: log_M n = {lm:.4f}, lower = {lo:.4f}, E[H] = {e:.4f}, upper = {up:.4f}")

    ok = lower_elem <= lower <= integral_lower <= EH <= upper
    if reps > 0:
        H, counts = simulate(n, M, reps, seed)
        se = H.std(ddof=1) / math.sqrt(reps)
        z = (H.mean() - EH) / se if se > 0 else 0.0
        print(f"simulation ({reps} reps of n levels, seed {seed}): mean H = {H.mean():.4f} "
              f"(SE {se:.4f}, z = {z:.2f}); empirical P(H=j): "
              + ", ".join(f"{j}:{np.mean(H == j):.3f}" for j in range(int(H.min()), int(H.max()) + 1)))
        print("  mean elements on layer j (simulated vs n M^-j):")
        for j in range(0, 8):
            print(f"    j = {j}: {counts[j]:,.3f} vs {n * M ** (-j):,.3f}")
        dev = max(abs(counts[j] / (n * M ** (-j)) - 1.0) for j in range(1, 6))
        print(f"  max relative deviation of simulated layer sizes, j = 1..5: {100 * dev:.2f}%")
        ok &= abs(z) < 4
    print("CHECKS", "PASSED" if ok else "FAILED")

    if csv_path:
        with open(csv_path, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["n", "M", "log_M_n", "lower_bound", "E_H", "upper_bound"])
            for m, lm, lo, e, up in rows_sub:
                wr.writerow([m, M, repr(lm), repr(lo), repr(e), repr(up)])
        print(f"wrote {csv_path}")
    return ok


def check_bounds_wide():
    """Check lower <= E[H] <= upper for M in [2, 64] and n from M to 1e9 (log grid)."""
    viol = 0
    gap_lo = gap_up = math.inf
    cases = 0
    for M in (2, 3, 4, 5, 8, 10, 16, 24, 32, 48, 64):
        ns = sorted(set([M, M + 1, 2 * M, 1000, 12345, 100_000, N_DATASET, 10 ** 7, 3 * 10 ** 8, 10 ** 9]
                        + [int(x) for x in np.geomspace(M, 1e9, 60)]))
        for n in ns:
            if n < M:
                continue
            EH = expected_max_level(n, M)
            _, lo_e, lo, lo_int, up = bounds_max_level(n, M)
            cases += 1
            if not (lo_e <= lo <= lo_int + 1e-12 and lo_int <= EH + 1e-12 and EH <= up + 1e-12):
                viol += 1
            gap_lo = min(gap_lo, EH - lo)
            gap_up = min(gap_up, up - EH)
    print(f"wide bound check: {cases} (n, M) pairs, violations = {viol}, "
          f"min(E[H] - lower) = {gap_lo:.4f}, min(upper - E[H]) = {gap_up:.4f}")
    return viol == 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=N_DATASET)
    ap.add_argument("--M", type=int, default=16)
    ap.add_argument("--reps", type=int, default=400, help="simulation repetitions (0 = skip)")
    ap.add_argument("--seed", type=int, default=553)
    ap.add_argument("--csv", type=str, default=None, help="write E[H] and bounds for the subset sizes")
    ap.add_argument("--check-bounds", action="store_true",
                    help="also check the E[H] bounds for M in [2, 64], n in [M, 1e9]")
    args = ap.parse_args(argv)
    ok = report(args.n, args.M, args.reps, args.seed, args.csv)
    if args.check_bounds:
        ok &= check_bounds_wide()
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
