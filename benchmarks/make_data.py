"""Generate benchmark data (gamSim-1 style + factor) as .npz shared by R and Python."""
import sys
from pathlib import Path

import numpy as np


def f0(x): return 2 * np.sin(np.pi * x)
def f1(x): return np.exp(2 * x)
def f2(x): return 0.2 * x**11 * (10 * (1 - x))**6 + 10 * (10 * x)**3 * (1 - x)**10

def make(n, seed=1):
    rng = np.random.default_rng(seed)
    x0, x1, x2, x3 = (rng.uniform(size=n) for _ in range(4))
    fac = rng.integers(0, 50, size=n)
    re = rng.normal(scale=0.5, size=50)
    eta = f0(x0) + f1(x1) + f2(x2) + re[fac]
    y = eta + rng.normal(scale=2.0, size=n)
    yp = rng.poisson(np.exp((eta - eta.mean()) / 4))
    return dict(y=y, yp=yp.astype(float), x0=x0, x1=x1, x2=x2, x3=x3, fac=fac)

if __name__ == "__main__":
    out = Path(__file__).parent / "out"
    out.mkdir(exist_ok=True)
    for n in [int(float(a)) for a in sys.argv[1:]] or [100_000, 1_000_000]:
        d = make(n)
        np.savez(out / f"data_{n}.npz", **d)
        # CSV-free binary for R: one float64 file per column
        for k, v in d.items():
            np.asarray(v, dtype=np.float64).tofile(out / f"data_{n}_{k}.bin")
        print("wrote", n)
