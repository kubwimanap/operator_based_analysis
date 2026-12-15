#!/bin/bash
# Reproduces every table and figure of the manuscript (release 1.1.0). Results go to certificate/results/.
cd "$(dirname "$0")"
mkdir -p results
( export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  for e in sharp cert sens floor computed bench sens_alg trace; do python3 exps.py $e --seeds 30 > results/log_$e.txt 2>&1; done ) &
( export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
  for e in baselines shift accuracy; do python3 exps2.py $e --seeds 30 > results/log2_$e.txt 2>&1; done
  python3 purification.py   > results/log_purification.txt 2>&1
  python3 schatten_check.py > results/log_schatten.txt 2>&1
  python3 rate_check.py     > results/log_rate_check.txt 2>&1
  python3 check_dataset.py  > results/log_dataset.txt 2>&1
  python3 run_upgrades_v1_1_0.py > results/upgrades_output.txt 2>&1 ) &
wait
python3 exps2.py time2 --seeds 10 > results/log2_time2.txt 2>&1   # timings: run alone, all threads
python3 figures.py
echo DONE > results/DONE
