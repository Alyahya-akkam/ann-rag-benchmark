#!/usr/bin/env bash
# Full timed benchmark. Run ALONE on an idle machine: everything is sequential
# and single-threaded. Appends to results/build.csv, results/query.csv and
# results/build_stats.jsonl; logs to results/logs/.
#
# K = 10 at every subset size; K = 1 and 100 additionally on the full corpus.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
OUT=${OUT:-results}
mkdir -p "$OUT/logs"
SIZES="10000 30000 100000 300000 1000000"
FULL=2681468
STEPS=${STEPS:-"hnsw kdtree lsh exact"}

ks() { if [ "$1" = "$FULL" ]; then echo "1,10,100"; else echo "10"; fi; }

for step in $STEPS; do
  case $step in
    hnsw)
      $PY scripts/run_hnsw_incremental.py --params '{"M":16,"ef_construction":200}' \
          --budgets 10,20,40,80,160,320,640 --K 10 --K-full 1,10,100 --out "$OUT" \
          2>&1 | tee "$OUT/logs/hnsw.log" ;;
    kdtree)
      for n in $SIZES $FULL; do
        $PY scripts/run_bench.py --method kdtree --n $n --K "$(ks $n)" --out "$OUT" \
            --params '{"n_trees":8,"leaf_size":16,"top_dims":5}' \
            --budgets 64,256,1024,4096,16384,65536 2>&1 | tee -a "$OUT/logs/kdtree.log"
      done ;;
    lsh)
      # A, B, C: tuned on pilots. T: k and w prescribed by the analysis of
      # Datar et al. for R = 0.837, c = 1.5 (scripts/lsh_params.py), with L
      # truncated from the prescribed 25,870 tables to the 64 that fit in RAM.
      for cfg in '{"k":12,"L":64,"w":3.0}' '{"k":16,"L":64,"w":3.0}' '{"k":20,"L":64,"w":4.0}' '{"k":32,"L":64,"w":2.64}'; do
        for n in $SIZES $FULL; do
          $PY scripts/run_bench.py --method lsh --n $n --K "$(ks $n)" --out "$OUT" \
              --params "$cfg" --budgets 1,2,4,8,16,32,64 2>&1 | tee -a "$OUT/logs/lsh.log"
        done
      done ;;
    exact)
      for n in $SIZES $FULL; do
        $PY scripts/run_bench.py --method exact --n $n --K "$(ks $n)" --out "$OUT" \
            --budgets none 2>&1 | tee -a "$OUT/logs/exact.log"
      done ;;
  esac
done
echo "ALL DONE $(date -u +%FT%TZ)" | tee "$OUT/logs/done.txt"
