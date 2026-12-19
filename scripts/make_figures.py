#!/usr/bin/env python3
"""One-column figures (3.4 in wide, 7-8 pt).

Reads only results/*.csv. Writes vector PDFs to results/figures/ and, with
--preview DIR, PNG renderings of the same figures for visual checking.

  fig_recall_qps.pdf     (a) Recall@10 vs QPS at n = 2,681,468
  fig_build_time.pdf     (b) build time vs n, log-log, fitted slopes
  fig_cost_recall90.pdf  (c) distance computations per query to reach Recall@10 = 0.90 vs n
  fig_kd_dimension.pdf   (d) fraction of points examined by exact KD search vs d'
  fig_lsh_pred.pdf       (e) LSH predicted vs measured recall and candidates
Encoding: every series has its own marker AND line style (readable in grayscale);
colours from a CVD-validated categorical palette.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_common import FIGS, N_FULL, RESULTS, load_build, load_query

W = 3.4
plt.rcParams.update({
    "font.size": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 6.8, "font.family": "serif", "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "lines.linewidth": 1.1,
    "lines.markersize": 3.8, "pdf.fonttype": 42, "ps.fonttype": 42,
    "axes.grid": True, "grid.linewidth": 0.3, "grid.color": "#d0d0d0",
    "legend.frameon": False, "legend.handlelength": 2.6, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.015,
})

# fixed identity per configuration: colour, marker, line style, label
STYLE = {
    "hnsw":   dict(color="#257de0", marker="o", ls="-", label="HNSW"),
    "kdtree": dict(color="#f47230", marker="s", ls="--", label="KD-forest"),
    "lshA":   dict(color="#00b894", marker="^", ls="-.", label="LSH A (k=12)"),
    "lshB":   dict(color="#008a17", marker="v", ls=":", label="LSH B (k=16)"),
    "lshC":   dict(color="#f2a600", marker="D", ls=(0, (5, 1.5, 1, 1.5, 1, 1.5)), label="LSH C (k=20)"),
    "lshT":   dict(color="#ee7fac", marker="x", ls=(0, (1, 1)), label="LSH T (k=32, theory)"),
    "exact":  dict(color="#222222", marker="*", ls="-", label="Exact scan"),
}
LSH = ("lshA", "lshB", "lshC", "lshT")
SIZES_IN = {}


def st(cfg, **over):
    s = dict(STYLE[cfg])
    s.update(over)
    return s


def fits():
    return pd.read_csv(RESULTS / "scaling_fits.csv")


def fit_value(f, quantity, config, model="loglog", n_min=None):
    r = f[(f.quantity == quantity) & (f.config == config) & (f.model == model)]
    if n_min is not None:
        r = r[r.n_min == n_min]
    return float(r.value.iloc[0]), float(r.se.iloc[0]), float(r.predicted_value.iloc[0])


def save(fig, name, preview):
    FIGS.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGS / f"{name}.pdf")
    bb = fig.get_tightbbox(fig.canvas.get_renderer())
    SIZES_IN[name] = (bb.width, bb.height)
    if preview:
        Path(preview).mkdir(parents=True, exist_ok=True)
        fig.savefig(Path(preview) / f"{name}.png", dpi=300)
    plt.close(fig)
    print(f"wrote results/figures/{name}.pdf")


# ----------------------------------------------------------------- (a)
def fig_recall_qps(q, preview):
    full = q[(q.n == N_FULL) & (q.K == 10)]
    fig, ax = plt.subplots(figsize=(W, 2.35))
    for cfg in ("hnsw", "kdtree") + LSH:
        s = full[full.config == cfg].sort_values("budget")
        ax.plot(s.recall, s.qps, **st(cfg))
    ex = full[full.method == "exact"].iloc[0]
    ax.axhline(ex.qps, color=STYLE["exact"]["color"], lw=0.8, ls="-", zorder=1)
    ax.plot([ex.recall], [ex.qps], **st("exact", markersize=7, ls="none"))
    ax.set_yscale("log")
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Recall@10")
    ax.set_ylabel("Queries per second (1 thread)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, columnspacing=0.6,
              handlelength=2.0, borderaxespad=0.2)
    save(fig, "fig_recall_qps", preview)


# ----------------------------------------------------------------- (b)
def fig_build_time(b, f, preview):
    fig, ax = plt.subplots(figsize=(W, 2.1))
    pred_name = {"hnsw": r"$n\ln n$", "kdtree": r"$n\log_2(n/b)$", "lshA": r"$n$"}
    for cfg in ("hnsw", "kdtree", "lshA"):
        s = b[b.config == cfg].sort_values("n")
        v, se, pv = fit_value(f, "build_seconds", cfg, n_min=10_000)
        lab = STYLE[cfg]["label"] if cfg != "lshA" else "LSH A (B, C, T alike)"
        lab += f": {v:.2f}$\\pm${se:.2f} ({pred_name[cfg]}: {pv:.2f})"
        ax.plot(s.n, s.build_seconds, **st(cfg, label=lab))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Corpus size $n$ (points)")
    ax.set_ylabel("Build time (s, 1 thread)")
    ax.legend(loc="upper left", handlelength=2.4,
              title="fitted log-log slope (model's slope over the same $n$)", title_fontsize=6.8)
    save(fig, "fig_build_time", preview)


# ----------------------------------------------------------------- (c)
def fig_cost(f, preview):
    p = pd.read_csv(RESULTS / "scaling_points.csv")
    fig, ax = plt.subplots(figsize=(W, 2.2))
    for cfg in ("exact", "kdtree", "lshA", "hnsw"):
        s = p[(p.quantity == "ndist_at_recall0.90") & (p.config == cfg)].sort_values("n")
        s = s[s.value.notna() & s.status.isin(["ok", "interpolated"])]
        if cfg == "exact":
            lab = "Exact scan ($n$)"
        else:
            v, se, _ = fit_value(f, "ndist_at_recall0.90", cfg)
            sel = f"{v:.2f}" + (f"\\pm{se:.2f}" if np.isfinite(se) else "")
            lab = f"{STYLE[cfg]['label'].split(' (')[0]} ($\\propto n^{{{sel}}}$" + (")" if np.isfinite(se) else ", 2 sizes)")
        ax.plot(s.n, s.value, **st(cfg, label=lab, markersize=5 if cfg == "exact" else 3.8))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Corpus size $n$ (points)")
    ax.set_ylabel("Distance computations / query\nat Recall@10 = 0.90")
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, handlelength=2.2,
              columnspacing=0.6, borderaxespad=0.2)
    save(fig, "fig_cost_recall90", preview)


# ----------------------------------------------------------------- (d)
def fig_kd_dim(preview):
    k = pd.read_csv(RESULTS / "kd_dim_sweep.csv")
    k = k[k.variant.isin(["pca", "original"])].sort_values("d")
    fig, ax = plt.subplots(figsize=(W, 2.15))
    t1 = k[k.n_trees == 1]
    t8 = k[k.n_trees == 8]
    ax.plot(t8.d, t8.frac_points_examined_mean, color="#f47230", marker="s", ls="--",
            label="Measured, 8 trees")
    ax.plot(t1.d, t1.frac_points_examined_mean, color="#257de0", marker="o", ls="-",
            label="Measured, 1 tree")
    ax.plot(t1.d, t1.propK3_bound_clipped_mean, color="#555555", marker="^", ls=":",
            label="Prop. 1 bound\n(random-coord. trees)")
    h = int(t1.depth_h.iloc[0])
    ax.axvline(h, color="#888888", lw=0.7, ls=(0, (4, 2)))
    ax.text(h / 1.06, 0.75, f"$d' = h = {h}$", fontsize=6.8, color="#444444", va="center", ha="right")
    ax.set_xscale("log", base=2)
    ax.set_xticks(k.d.unique())
    ax.set_xticklabels([str(v) for v in k.d.unique()])
    ax.minorticks_off()
    ax.set_ylim(-0.03, 1.05)
    ax.set_xlabel("Dimension $d'$ (PCA; 384 = original)")
    ax.set_ylabel("Fraction of points examined\n(exact search, $n$ = 100,000)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, handlelength=2.2,
              columnspacing=0.8, borderaxespad=0.2)
    save(fig, "fig_kd_dimension", preview)


# ----------------------------------------------------------------- (e)
def fig_lsh(preview):
    d = pd.read_csv(RESULTS / "lsh_pred_vs_meas.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.75))
    for cfg in LSH:
        s = d[d.config == cfg]
        kw = st(cfg, ls="none", markersize=3.2, markerfacecolor="none" if cfg != "lshT" else None,
                markeredgewidth=0.7)
        axes[0].plot(s.pred_recall, s.meas_recall, **kw)
        axes[1].plot(s.pred_candidates, s.meas_mean_ndist, **kw)
    for ax, lo, hi in ((axes[0], 1e-5, 1.5), (axes[1], 3e-4, 2e6)):
        ax.plot([lo, hi], [lo, hi], color="#333333", lw=0.7, zorder=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.minorticks_off()
    axes[0].set_xticks([1e-4, 1e-2, 1])
    axes[0].set_yticks([1e-4, 1e-2, 1])
    axes[1].set_xticks([1e-2, 1e1, 1e4])
    axes[1].set_yticks([1e-2, 1e1, 1e4])
    axes[0].set_xlabel("Predicted Recall@$K$")
    axes[0].set_ylabel("Measured Recall@$K$")
    axes[1].set_xlabel("Predicted candidates")
    axes[1].set_ylabel("Measured distances / query")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.86), ncol=2,
               columnspacing=1.0, handlelength=1.2)
    fig.subplots_adjust(wspace=0.55)
    save(fig, "fig_lsh_pred", preview)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", default=None, help="also write PNG previews to this directory")
    a = ap.parse_args()
    q = load_query()
    b = load_build()
    f = fits()
    fig_recall_qps(q, a.preview)
    fig_build_time(b, f, a.preview)
    fig_cost(f, a.preview)
    fig_kd_dim(a.preview)
    fig_lsh(a.preview)
    for k, (w, h) in SIZES_IN.items():
        print(f"{k}: {w:.2f} x {h:.2f} in" + ("  WIDER THAN 3.45 in" if w > 3.45 else ""))


if __name__ == "__main__":
    main()
