#!/usr/bin/env bash
# Reproduces the README Performance tables: each case in Python (bench.py), then in R
# (bench.R), on the same data, both with one BLAS thread and nthreads=1 (single threaded),
# then the bam() cases with nthreads=8. Choose the interpreters with PYTHON and RSCRIPT
# (R needs mgcv 1.9-5), e.g.
#   PYTHON=~/.venvs/purepymgcv/bin/python RSCRIPT=/path/to/Rscript benchmarks/run.sh
# The n = 10^7 case needs about 4 GiB of RAM (R) and the data about 1.3 GB of disk.
set -euo pipefail
cd "$(dirname "$0")"
# OpenBLAS otherwise uses one thread per core, which made mgcv up to 39% slower in our runs.
# PurePyMGCV limits its BLAS threads itself; setting this keeps the two sides the same.
export OPENBLAS_NUM_THREADS=1
PY=${PYTHON:-python}
RS=${RSCRIPT:-Rscript}
for n in 20000 1000000 10000000; do
  [ -f "out/data_$n.npz" ] || "$PY" make_data.py "$n"
done
# Fill Numba's on-disk cache first: compiling the kernels happens once per install, not per
# fit. Loading them from the cache does happen in every new process and is in the timings.
for c in gam chunked discrete; do
  "$PY" bench.py "$c" 20000 > /dev/null
  "$PY" bench.py "$c" 20000 8 > /dev/null
done
for args in "gam 20000" "discrete 1000000" "chunked 1000000" "discrete 10000000" \
            "discrete 1000000 8" "chunked 1000000 8" "discrete 10000000 8"; do
  echo "## $args"
  # shellcheck disable=SC2086  # word-split args into CASE, n and nthreads
  "$PY" bench.py $args
  "$RS" bench.R $args
done
