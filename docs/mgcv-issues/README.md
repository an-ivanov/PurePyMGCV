# Issues found in mgcv 1.9-5

Open `index.html` in a browser: it explains each issue found in R's mgcv 1.9-5 while porting
it to Python, with a runnable example, its output, a proposed patch, the output with the
patch, and a ready-to-send bug report text.

| Path | Contents |
|---|---|
| `index.html` | the report (self-contained) |
| `examples/NN_*.R` | one standalone R example per issue |
| `output/` | the examples' output with mgcv 1.9-5, and the session information |
| `output-patched/` | the examples' output with mgcv 1.9-5 plus `patches/mgcv-1.9-5-fixes.diff` |
| `patches/NN-*.diff` | proposed fix per issue, each against the pristine mgcv 1.9-5 sources |
| `patches/mgcv-1.9-5-fixes.diff` | all fixes together |
| `run_examples.sh` | reruns the examples: `./run_examples.sh` (installed mgcv) or `./run_examples.sh LIB` (mgcv installed in LIB) |
| `build_report.py` | rebuilds `index.html` from the files above (Python standard library only) |
| `make_patches.py` | writes `patches/` from the fixes it defines (Python standard library only) |

To build the patched mgcv: unpack `mgcv_1.9-5.tar.gz`, then from the directory that holds
`mgcv/` run `patch -p1 < patches/mgcv-1.9-5-fixes.diff` and `R CMD INSTALL --library=LIB mgcv`.

To change a fix, edit it in `make_patches.py`, not in the diffs: two pairs of fixes touch the
same code (05 and 06, 07 and 16), so the combined diff is not the single ones joined, and the
script keeps them consistent. Each fix is a set of exact substitutions, checked to match, so a
fix that no longer fits the sources fails loudly. Then:

    python3 make_patches.py --src path/to/mgcv --tree NEW_DIR   # rewrites patches/
    R CMD INSTALL --library=LIB NEW_DIR
    ./run_examples.sh LIB && ./run_examples.sh && python3 build_report.py
