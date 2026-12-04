# PurePyMGCV

A pure-Python port of R's [mgcv](https://cran.r-project.org/package=mgcv) **1.9-5**
(Simon N. Wood): generalized additive models with automatic smoothness selection by
GCV, UBRE, REML or ML, and `bam()` for very large datasets.

* **Faithful.** Algorithms are translated function-by-function from mgcv's R and C
  sources and checked against R: on the parity suite, coefficients, smoothing
  parameters, effective degrees of freedom, covariance matrices, predictions with standard
  errors and summary tables agree with mgcv to ~1e-10, usually with identical optimizer
  iteration counts.
* **Pure Python, compiled where it matters.** NumPy + SciPy (the same LAPACK routines R
  calls) + Numba for the row-level loops (discrete cross-products, basis evaluation,
  Davies' algorithm). No compiler is needed to install; Numba caches compiled code on disk.
* **Built for big data.** `bam()` never forms the full model matrix in one piece: either
  rows are processed in blocks, on `nthreads` threads, and only the p x p QR factor is
  kept, or (`discrete=True`) covariates are discretized and X'WX, X'Wy and X beta are
  computed from compressed marginal matrices and int32 index vectors with multithreaded
  kernels.

## Install

```bash
pip install -e .            # from a checkout
pip install -e ".[plot]"    # with matplotlib for plotting
```

Requires Python >= 3.11, numpy, scipy, numba, pandas and threadpoolctl.

## Quick start

```python
import numpy as np, pandas as pd
import purepymgcv as mg

rng = np.random.default_rng(1)
n = 400
df = pd.DataFrame({"x0": rng.uniform(size=n), "x1": rng.uniform(size=n),
                   "fac": pd.Categorical(rng.choice(list("abc"), size=n))})
df["y"] = np.sin(2 * np.pi * df.x0) + np.exp(df.x1) + rng.normal(scale=0.3, size=n)

m = mg.gam("y ~ fac + s(x0) + s(x1, bs='cr')", data=df, method="REML")
print(m.summary())
p = m.predict(df.head(), se_fit=True)          # dict with "fit" and "se_fit"
lp = m.predict(df.head(), type="lpmatrix")     # linear predictor matrix

b = mg.gam("y ~ te(x0, x1) + s(fac, bs='re')", data=df, family=mg.gaussian(), method="ML")

big = mg.bam("y ~ s(x0) + s(x1) + s(fac, bs='re')", data=df, discrete=True, nthreads=8)
```

Formulae use R syntax (`s()`, `te()`, `ti()`, `by=`, `k=`, `bs=`, `m=`, `id=`, `sp=`,
`fx=`, `xt=`, `offset()`, `I()`, `poly()`, `log()`, interactions `*`, `:`, `/`, `%in%`, `^`)
and also accept Python spellings (`'cr'`, `[5, 5]`, `True`). Variables not found in
`data` are looked up in the calling namespace.

### R to Python

| R (mgcv) | PurePyMGCV |
|---|---|
| `gam(y ~ s(x), data = d, method = "REML")` | `mg.gam("y ~ s(x)", data=d, method="REML")` |
| `bam(..., discrete = TRUE, nthreads = 8)` | `mg.bam(..., discrete=True, nthreads=8)` |
| `family = poisson`, `Gamma(link = "log")` | `family=mg.poisson()`, `mg.Gamma(link="log")` |
| `family = nb()`, `tw()`, `ocat(R = 4)` | `family=mg.nb()`, `mg.tw()`, `mg.ocat(R=4)` |
| `gam(cbind(y, ylim) ~ s(x), family = cnorm())` | `mg.gam("cbind(y, ylim) ~ s(x)", family=mg.cnorm())` |
| `gam.control(epsilon = 1e-8)` | `control=mg.gam_control(epsilon=1e-8)` |
| `summary(b)`, `anova(b1, b2)` | `b.summary()`, `b1.anova(b2)` |
| `predict(b, nd, type = "terms", se.fit = TRUE)` | `b.predict(nd, type="terms", se_fit=True)` |
| `b$coefficients`, `b$Vp`, `b$sp`, `b$edf` | `b.coefficients`, `b.Vp`, `b.sp`, `b.edf` |
| `plot(b, pages = 1)` | `b.plot(pages=1)` |

Dotted mgcv names become underscores (`se.fit` -> `se_fit`, `fitted.values` ->
`fitted_values`, `inverse.gaussian` -> `inverse_gaussian`).

## What is ported

* `gam()` with `GCV.Cp`/`UBRE` (the `magic` optimizer for additive models) and
  `REML`, `ML`, `P-REML`, `P-ML`, `GACV.Cp` via Newton or BFGS outer optimization
  with exact derivatives (`gam.fit3`, `gdi.c`), smoothing parameter uncertainty corrected
  covariance (`Vc`, `edf2`), `select=TRUE`, `id` linking, fixed `sp`, `knots`, `paraPen`,
  weights, offsets, `na.omit`/`na.exclude`.
* Smooths: `tp`, `ts`, `cr`, `cs`, `cc`, `ps`, `cp`, `bs`, `re`, `fs`, `te`, `ti`, numeric
  and factor `by` variables, identifiability side conditions (`gam.side`).
* Families: gaussian, binomial, poisson, Gamma, inverse.gaussian, quasi, quasibinomial,
  quasipoisson (all R links).
* Extended families in `gam()`, fitted by Newton P-IRLS (`gam.fit4`, `gdi2`) with their
  parameters estimated along with the smoothing parameters by `REML` or `ML`: `nb`
  (negative binomial), `tw` (Tweedie, with p estimated), `betar` (beta regression), `scat`
  (scaled t), `ziP` (zero inflated Poisson) and `ocat` (ordered categorical). Their own
  response predictions (class probabilities for `ocat`), residuals and saturated
  likelihoods are ported too. Fixed or starting values are given as in mgcv, e.g.
  `mg.nb(theta=3)` or `mg.tw(theta=-1.5)`; the fitted values are in `b.family.get_theta()`
  (`get_theta(trans=True)` on the original scale). In `bam()` (both modes) they are
  estimated between the coefficient updates, as mgcv does (`estimate.theta`). Two
  deliberate differences in `bam()`: with a fixed Tweedie p, mgcv 1.9-5 never estimates the
  scale but sets it to (p - a)/(b - p) (it reads p's parameter where the scale estimate
  is); PurePyMGCV estimates it, as mgcv does when p is estimated. And the scale of the
  other families (and of the censored ones below) is known, as in `gam()`: mgcv 1.9-5's
  `bam()` treats it as estimated, so its summaries use t and F tests instead of z and
  chi-squared ones, and its `logLik` is 1 too high, with one more degree of freedom.
* Censored response families, in `gam()` and `bam()`: `cnorm` (censored normal: Tobit
  regression, log-normal AFT models, rounded data), `clog` (censored logistic), `cpois`
  (censored Poisson) and `bcg` (Box-Cox transformed Gaussian). The response has two
  columns, e.g. `"cbind(y, ylim) ~ s(x)"`: a second column equal to the first means
  uncensored, `-Inf` left censored at `y` (`bcg`: 0), `Inf` right censored at `y`, and any
  other value is the other end of the interval holding the observation. The fitted
  object's `y` is the first column, with the second as `b.y.censor` (mgcv's
  `attr(y, "censor")`). Six deliberate differences from mgcv 1.9-5. The AIC is -2 log
  likelihood: mgcv's `cnorm` and `bcg` AICs leave out the log standard deviation of the
  uncensored observations, and `clog`'s does not depend on the fitted values, so their
  `logLik`, `AIC()`, likelihood ratio tests in `anova` and the score `bam()` reports
  (derived from the AIC) barely reflect the fit. `bcg(theta=[lambda, sigma])` fixes
  theta, as documented; mgcv 1.9-5 stores three values and its `gam()` fails. `cpois`
  uses the prior weights, which mgcv's ignores, and gives zero counts their expected
  Fisher weights: mgcv's are 0, so its `bam()` without `discrete` leaves the zeros out and
  does not converge, and its `gam()` edf and standard errors leave out their information.
  `clog` computes log(1 + e^x) correctly for every x: mgcv 1.9-5 returns e^x for
  33.3 < x <= 37, so its fits to data whose scale is well above 1 fail or return deviances
  of 1e15 and more. And a negative theta given to `cnorm` (sigma, to `bcg`) starts the
  estimation at the standard deviation -theta, as mgcv documents; mgcv 1.9-5 starts at log
  standard deviation theta.
* With `method="ML"`, while some working weight is exactly 0 (for example a censored point
  far in the tail), mgcv 1.9-5 computes the gradient of the ML score wrongly (in
  `MLpenalty1`), so its smoothing parameter search takes wrong steps; PurePyMGCV computes it
  correctly (a deliberate difference). REML is not affected.
* [`docs/mgcv-issues/`](docs/mgcv-issues/index.html) describes every mgcv 1.9-5 issue found
  while porting, with an R example for each, its output, a proposed patch, and whether
  PurePyMGCV follows mgcv or fixes it.
* `summary`, `anova`, `predict` (`link`, `response`, `terms`, `iterms`, `lpmatrix`),
  `residuals`, `logLik`/`AIC`/`BIC`, `vcov`, `plot` (1-D, 2-D, random effects).
* `bam()`: chunked QR fitting with `fREML`, `GCV.Cp`, `REML`, `ML`; AR1 errors (`rho`,
  `AR_start`); `discrete=True` covariate discretization with multithreaded kernels; the
  extended and censored families above. Two more deliberate differences from mgcv 1.9-5.
  `b.residuals("working")` and partial residual plots (`b.plot(residuals=True)`) use
  working residuals, as for `gam()` fits; mgcv's `bam()` gives deviance residuals. And
  without `discrete`, a non-Gaussian fit halves a coefficient step when its penalized
  deviance rises: mgcv computes that penalty from coefficients and penalty matrices in
  different parameterizations, which for tensor terms gives meaningless values, so its
  steps are halved at random and depend on rounding; PurePyMGCV computes the actual
  penalty.

## Performance

Wall time and peak memory on the same machine and data, from `benchmarks/run.sh`. In the
first table both sides run single-threaded: `nthreads=1`, which in PurePyMGCV covers every
compiled kernel, and one BLAS thread (`OPENBLAS_NUM_THREADS=1`). R with OpenBLAS's default
of one thread per core was never faster in our runs, and up to 39% slower. All models have
4 smooths (`s(x0) + ... + s(x3)`); the discrete ones also have a 50-level random effect.
Every single-threaded fit's criterion score and edf match R's to all printed digits.

| | PurePyMGCV | R mgcv 1.9-5 |
|---|---|---|
| `bam(discrete=TRUE)`, gaussian, n = 10^6 | 0.45 s | 2.2 s |
| `bam(discrete=TRUE)`, poisson, n = 10^6 | 1.9 s | 4.9 s |
| `bam(discrete=TRUE)`, gaussian, n = 10^7 | 2.3 s | 35 s |
| `bam(discrete=TRUE)`, poisson, n = 10^7 | 19 s | 72 s |
| peak memory, discrete, n = 10^7 | 1.72 GiB | 3.80 GiB |
| `bam()` chunked, gaussian, n = 10^6 | 11 s | 52 s |
| `bam()` chunked, poisson, n = 10^6 | 13 s | 178 s |
| peak memory, chunked, n = 10^6 | 607 MiB | 554 MiB |
| `gam(method="REML")`, n = 20 000, gaussian / poisson | 1.3 s / 1.0 s | 2.7 s / 1.9 s |
| peak memory, `gam()`, n = 20 000 | 272 MiB | 330 MiB |

With `nthreads=8` on both sides:

| | PurePyMGCV | R mgcv 1.9-5 |
|---|---|---|
| `bam(discrete=TRUE)`, gaussian / poisson, n = 10^6 | 0.41 s / 0.83 s | 2.4 s / 4.4 s |
| `bam(discrete=TRUE)`, gaussian / poisson, n = 10^7 | 2.0 s / 9.2 s | 34 s / 70 s |
| `bam()` chunked, gaussian / poisson, n = 10^6 | 1.8 s / 2.5 s | 53 s / 182 s |
| peak memory, discrete n = 10^7 / chunked n = 10^6 | 2.08 GiB / 713 MiB | 3.81 GiB / 540 MiB |

With 8 threads the scores agree with R's to at least 12 significant digits, and the edf to
all printed digits: both sum the discrete cross products in thread blocks, but not the same
blocks. PurePyMGCV's chunked `bam()` splits the rows between the threads, as mgcv does when
given a `cluster` of processes (not benchmarked here); with `nthreads` alone, R
parallelizes its block QR but evaluates the basis functions, the dominant cost here, on one
thread.

Peak memory is the whole process's, including the interpreter and the data (about 0.5 GiB
at n = 10^7). Each benchmark fits the gaussian model first, so its Python time includes
loading the compiled kernels from Numba's disk cache, about 0.25 s once per process. With
small data that can make the first fit slower than R's: 0.26 s against 0.13 s for the
discrete gaussian fit at n = 20 000 (the poisson fit after it takes 0.09 s, R 0.13 s).

The chunked path keeps the model matrix blocks when the whole model matrix fits in
`cache_mb` (default 512 MiB): later iterations and the final fitted values reuse them,
where mgcv forms them again. That is why it uses more memory than R here; `cache_mb=0`
streams the blocks as mgcv does.

Not yet: location-scale/general families (`gaulss`, `multinom`, `cox.ph`, ...),
`ds`/`gp`/`mrf`/`sos`/`so`/`ad`/`t2` smooths, linear functionals, NCV, `gamm()`, `jagam()`.

## Threads and reproducibility

`nthreads` (default 1, like mgcv) is the number of threads a `gam()` or `bam()` call may
use. It applies to every compiled kernel, and to BLAS in the fitting stage only:
multithreaded BLAS badly oversubscribes the small factorizations used in GAM fitting, so
everything else runs BLAS on one thread.

`predict()` (which `summary()` and `plot()` also use) runs on all cores unless given
`nthreads`: every CPU the process may use, or `NUMBA_NUM_THREADS` if that is set. Its results
are the same for any thread count: basis functions are evaluated row by row, and standard
errors in fixed pieces of rows, all on one BLAS thread. Predictions with standard errors for
10^6 new rows of the benchmark `gam` model take 2.4 s by default, against 10 s with
`nthreads=1`.

Calls from several threads, and from `multiprocessing` workers, are safe and give the same
results as one call at a time. Numba runs its parallel kernels through TBB if that is
installed, otherwise through OpenMP or its own `workqueue` layer, and without TBB it would
end the process in two cases: a process forked after OpenMP had started in its parent (on
Linux, `multiprocessing`'s default start method before Python 3.14) running a parallel
kernel, and two threads running parallel kernels at once under `workqueue` (likely on
macOS). PurePyMGCV runs a serial version of the kernel in those cases instead, with the same
results; such work then runs on one core. `nthreads=1` never uses the threading layer.

While a PurePyMGCV call runs, it limits BLAS to one thread (to `nthreads` while fitting).
With the OpenBLAS in numpy's and scipy's pip wheels, BLAS's thread count is one setting for
the whole program, so other threads of the program get the same limit in the meantime; the
previous setting comes back when the last PurePyMGCV call ends. MKL, and OpenBLAS built with
OpenMP (as in some conda installs), keep a separate setting for each thread: PurePyMGCV then
limits only its own threads, and limits that other threads set do not affect it. To leave
BLAS alone, for example in a program whose other threads do heavy matrix work at the same
time, call `mg.set_mgcv_options(limit_blas=False)`. Results then depend on BLAS's thread
count; with one BLAS thread (for example `OPENBLAS_NUM_THREADS=1`) they are the default's
(for `nthreads=1`).

Other code can limit BLAS too, through threadpoolctl (scikit-learn does during some of its
calls). A limit set by the thread that calls PurePyMGCV is replaced for the length of the
call. With the pip wheels' OpenBLAS, threadpoolctl lets only one thread at a time change the
setting: a limit that another thread set first stays in force (PurePyMGCV's results then
follow it), and one that another thread sets during a PurePyMGCV call is ignored. A limit
that another thread sets during a PurePyMGCV call and lifts after the call has ended leaves
BLAS at one thread, because threadpoolctl restores the setting it found, which was
PurePyMGCV's. threadpoolctl does the same between any two threads that use it;
`limit_blas=False` avoids it.

Work split by rows (basis functions, family functions) gives the same results for any
`nthreads`. Sums split between threads can change the last digits: multithreaded BLAS in
the fitting stage, the cross products of discrete `bam()` (summed in thread blocks, as in
mgcv), and chunked `bam()`, which with `nthreads > 1` gives each thread its own rows and
combines the threads' QR factors, as mgcv does with a `cluster`.

One BLAS thread also keeps results the same on every machine. Eigenvector-based bases (`tp`,
`ts`, multi-dimensional `tp`, `fs`) depend on BLAS rounding, and rounding changes with the
number of BLAS threads, in R as much as here:

* `tp` and `ts` coefficients can flip sign or rotate within a smooth. Fitted values,
  predictions, edf and p-values stay the same.
* An `fs` smooth puts a separate penalty on each null-space direction, and mgcv takes those
  directions from an eigen-decomposition in which the null space is a repeated zero
  eigenvalue, so rounding decides which directions are penalized. The fitted model itself
  can change. For one test model (a discrete `bam()` with `s(x0, g, bs = "fs")`), R's own
  smoothing parameters were (2.1, 2.8, 0.20, 4.0) with OpenBLAS's default of 24 threads,
  (2.1, 0.19, 93, 4.0) with 2 threads, and (2.1, 2.8e5, 0.19, 4.0) with 1.

PurePyMGCV therefore matches R run with `OPENBLAS_NUM_THREADS=1`, which is how the parity
fixtures are generated. A different CPU architecture can still change BLAS rounding.

## Development

* Tests: `python -m pytest -q` (parity tests compare with fixtures generated by
  `scripts/r/*.R` using R 4.5 + mgcv 1.9-5; run them as
  `OPENBLAS_NUM_THREADS=1 Rscript scripts/r/make_fixtures_gam.R`). Where a fixture meets
  an mgcv bug in R code that PurePyMGCV fixes, the script first applies the same fix to
  mgcv (`fix_mgcv` and `patch_mgcv` in `scripts/r/fixture_utils.R`).
* Benchmarks: `benchmarks/run.sh` reproduces the Performance tables (`make_data.py` writes
  the data, `bench.py` and `bench.R` run the same fits, both with `OPENBLAS_NUM_THREADS=1`).

## License

GPL-2.0-or-later, like mgcv. mgcv is Copyright (C) Simon N. Wood; see `NOTICE`.
