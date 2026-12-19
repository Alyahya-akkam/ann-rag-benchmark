# ANN search for RAG: experiments

Code and results for our ICS 553 term project. I implemented three approximate
nearest-neighbor methods from scratch (a randomized KD-forest, p-stable LSH and
HNSW) plus an exact scan. Then I checked how well their textbook analyses predict
what actually happens on a retrieval workload: 2,681,468 Wikipedia passages from
BEIR Natural Questions, embedded with all-MiniLM-L6-v2 (384 dimensions), and run at
six nested corpus sizes from 10k up to the full set.

Everything is single-threaded Python + Numba. All four methods share one distance
kernel, so the timings compare the algorithms and not the implementations.

## Layout

```
src/annrag/   the index implementations (exact, kdtree, lsh, hnsw) and the benchmark harness
tests/        pytest suite (140 tests)
scripts/      data preparation, benchmark drivers, analysis experiments, figures
results/      everything measured, plus the figures
```

The result files you'll most likely want:

- `results/build.csv`, `results/query.csv`: the raw benchmark, one row per build and
  per (method, n, K, budget)
- `results/operating_points.csv`: full corpus, cheapest setting of each method that
  reaches Recall@10 of 0.90 and 0.95
- `results/scaling_fits.csv`: growth exponents fitted over n
- `results/lsh_pred_vs_meas.csv`: predicted vs measured LSH recall and candidates
- `results/kd_dim_sweep.csv`: exact KD-tree search cost as the dimension changes
- `results/hnsw_structure.csv`, `results/hnsw_layer_sizes.csv`: HNSW layer sizes
  and reachability
- `results/figures/`: the plots

## Main numbers (full corpus, K = 10)

| method | build | setting | Recall@10 | queries/s |
|---|---|---|---|---|
| exact scan | 1.4 s | - | 1.000 | 4.3 |
| KD-forest (8 trees) | 117 s | 16,384 leaves | 0.903 | 30 |
| LSH (k=12, L=64, w=3) | 23 s | all 64 tables | 0.958 | 11.6 |
| HNSW (M=16, efC=200) | 1,192 s | ef = 20 | 0.934 | 12,871 |

HNSW is roughly 3000x faster than the exact scan at 93% recall, and it is also by far
the slowest to build. LSH is slower than the exact scan here: it ends up checking
about 22% of the corpus per query. The other LSH configurations never reach 0.90 recall.

Machine: AMD Ryzen 7 7800X3D, 16 GB RAM, Python 3.12
(full details in `results/environment.json`).

## Reproducing

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.lock.txt
.venv/bin/pip install -e .
```

The embeddings are not in the repo (about 4 GB). Rebuilding them needs a CUDA GPU:

```bash
.venv/bin/python scripts/download_data.py
.venv/bin/python scripts/embed.py --precision fp32
.venv/bin/python scripts/make_ground_truth.py
```

Then:

```bash
scripts/run_all_benchmarks.sh   # the timed benchmark, run it on an idle machine
scripts/reproduce_analysis.sh   # every derived CSV and figure from results/
.venv/bin/python -m pytest -q
```

The full benchmark took a few hours on the machine above, most of it HNSW build time.
To redraw the figures without the embeddings, `scripts/make_figures.py` only reads
`results/*.csv`. The data tests skip themselves when `data/` is missing.
