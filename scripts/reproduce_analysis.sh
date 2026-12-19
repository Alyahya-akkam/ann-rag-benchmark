#!/usr/bin/env bash
# Regenerates every derived CSV and figure from the benchmark record in results/
# and the embeddings in data/. Nothing here is timed, so it uses all cores.
# The benchmark files themselves (build.csv, query.csv, build_stats.jsonl,
# gt_ties.csv) are only read; the script checks that they did not change.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
BENCH="results/build.csv results/query.csv results/build_stats.jsonl results/gt_ties.csv"
before=$(sha256sum $BENCH)

$PY scripts/exp_nn_distances.py         # results/nn_distance_stats.csv
$PY scripts/exp_lsh_prediction.py       # results/lsh_pred_vs_meas.csv, lsh_theory_params.csv, lsh_distance_hist.npz
$PY scripts/exp_kd_dimension.py         # results/kd_dim_sweep.csv, kd_dim_sweep_bruteforce_check.csv
$PY scripts/exp_hnsw_structure.py       # results/hnsw_structure.csv, hnsw_layer_sizes.csv
$PY scripts/fit_scaling.py              # results/scaling_fits.csv, scaling_points.csv, operating_points.csv, data_checks.csv
$PY scripts/make_figures.py             # results/figures/*.pdf
$PY scripts/record_environment.py       # results/environment.json
$PY scripts/record_reference_checks.py  # results/faiss_reference_check.csv (needs faiss-cpu)
$PY scripts/record_tests.py             # results/test_summary.json

after=$(sha256sum $BENCH)
if [ "$before" != "$after" ]; then
  echo "ERROR: benchmark files changed" >&2
  exit 1
fi
echo "benchmark files unchanged"
