#!/bin/bash
# Runs every review02 script in order.  Logs go to out/log_<script>.txt.
# The timing script runs LAST and alone.  One BLAS thread per process.
cd "$(dirname "$0")"
mkdir -p out
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
for job in "r2_selftest.py" "r2_x1_table.py" "r2_x3_search.py" "r2_x2_digitisation.py" "r2_x6_datasets.py mpeg7" \
           "r2_x6_datasets.py leaves" "r2_x5_noise.py" "r2_x5_noise.py extend" "r2_x5_noise.py rosin" "r2_x7_timing.py"; do
    name=$(echo "$job" | tr ' ' '_' | sed 's/\.py//')
    echo "=== $job  $(date +%H:%M:%S)"
    python3 $job > "out/log_${name}.txt" 2>&1 || echo "    FAILED: see out/log_${name}.txt"
done
echo "=== finished $(date +%H:%M:%S)"
