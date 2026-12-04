#!/bin/sh
# Run the examples and save their output.
#   ./run_examples.sh              # the installed mgcv            -> output/
#   ./run_examples.sh LIBRARY      # mgcv installed in LIBRARY      -> output-patched/
#                                  # (e.g. built from patches/mgcv-1.9-5-fixes.diff)
# RSCRIPT=/path/to/Rscript selects the R installation.
set -e
here=$(cd "$(dirname "$0")" && pwd)
RSCRIPT=${RSCRIPT:-Rscript}
if [ -n "$1" ]; then
  R_LIBS=$(cd "$1" && pwd); export R_LIBS
  out="$here/output-patched"
else
  out="$here/output"
fi
mkdir -p "$out"
# English messages, a neutral locale and time zone; one BLAS thread unless stated (issue 13 varies it)
LANGUAGE=en LC_ALL=C.UTF-8 TZ=UTC
export LANGUAGE LC_ALL TZ
for f in "$here"/examples/[0-9]*.R; do
  name=$(basename "$f" .R)
  case "$name" in
    13_*) for t in 1 2 24; do OPENBLAS_NUM_THREADS=$t "$RSCRIPT" "$f" || true; done > "$out/$name.Rout" 2>&1 ;;
    *) OPENBLAS_NUM_THREADS=1 "$RSCRIPT" "$f" > "$out/$name.Rout" 2>&1 || true ;;
  esac
  echo "$name"
done
OPENBLAS_NUM_THREADS=1 "$RSCRIPT" -e 'suppressMessages(library(mgcv)); print(sessionInfo()); cat("mgcv from", find.package("mgcv"), "\n"); print(extSoftVersion()); print(La_version()); print(La_library())' > "$out/sessionInfo.txt" 2>&1
