"""Benchmarks behind the README Performance table. bench.R runs the same fits in R, and
run.sh runs every case in both languages.

Usage: python bench.py CASE n [nthreads]

  gam       gam(method="REML"):  y ~ s(x0) + s(x1) + s(x2) + s(x3)
  chunked   bam() (chunked QR):  y ~ s(x0) + s(x1) + s(x2) + s(x3)
  discrete  bam(discrete=True):  y ~ s(x0) + s(x1) + s(x2) + s(x3) + s(fac, bs="re")

Each case fits a gaussian model to y and then a poisson model to yp, using
out/data_<n>.npz from make_data.py. It prints the wall time, criterion score and total edf
of each fit (the score and edf should equal R's), then the peak resident memory of the
process. The first fit in a process includes loading the compiled kernels from Numba's
on-disk cache (about 0.3 s for the discrete kernels); later fits in the process reuse them.
"""

import resource
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

import purepymgcv as mg

SMOOTHS = "s(x0) + s(x1) + s(x2) + s(x3)"
CASES = {"gam": SMOOTHS, "chunked": SMOOTHS, "discrete": SMOOTHS + " + s(fac, bs='re')"}


def peak_mib():
    """Peak resident memory of this process (ru_maxrss is in KiB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def main(case, n, nthreads=1):
    z = np.load(Path(__file__).parent / "out" / f"data_{n}.npz")
    d = pd.DataFrame({k: z[k] for k in z.files})
    del z
    d["fac"] = pd.Categorical(d["fac"].astype(int))
    print(f"Py {case} n={n} nthreads={nthreads} (data loaded: {peak_mib():.0f} MiB)", flush=True)
    warnings.simplefilter("ignore")
    for yv, fam in (("y", mg.gaussian()), ("yp", mg.poisson())):
        form = f"{yv} ~ {CASES[case]}"
        t0 = time.perf_counter()
        if case == "gam":
            m = mg.gam(form, data=d, family=fam, method="REML")
        else:
            m = mg.bam(form, data=d, family=fam, discrete=case == "discrete", nthreads=nthreads)
        t = time.perf_counter() - t0
        print(f"  {fam.family:<8} {t:7.2f} s   score {m.gcv_ubre:.6f}   edf {m.edf.sum():.4f}",
              flush=True)
        del m
    print(f"  peak RSS {peak_mib():.0f} MiB")


if __name__ == "__main__":
    if len(sys.argv) < 3 or sys.argv[1] not in CASES:
        sys.exit(__doc__)
    main(sys.argv[1], int(float(sys.argv[2])), int(sys.argv[3]) if len(sys.argv) > 3 else 1)
