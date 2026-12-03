## Parity fixtures for smoothCon/PredictMat on the core bases (tp, 2-D tp, cr, cs, cc, ts, factor by).
## Run with OPENBLAS_NUM_THREADS=1 (see fixture_utils.R).
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "fixture_utils.R"))
outdir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))
set.seed(3); n <- 200
dat <- data.frame(x = runif(n), z = runif(n), fac = factor(sample(c("a","b","c"), n, TRUE)))
dat$y <- sin(2*pi*dat$x) + rnorm(n)*.3
nd <- data.frame(x = c(0.05, 0.5, 0.97, 1.1, -0.1), z = c(0.2, 0.3, 0.9, 0.5, 0.5), fac = factor(c("a","b","c","a","b"), levels=c("a","b","c")))
out <- list(data = dat, newdata = nd)
specs <- list(tp = s(x, k = 10), tp2 = s(x, z, k = 20), cr = s(x, bs = "cr", k = 8), cs = s(x, bs = "cs"),
              cc = s(x, bs = "cc", k = 7), ts = s(x, bs = "ts", k = 6), byfac = s(x, by = fac, bs = "cr", k = 6))
for (nm in names(specs)) {
  sm <- smoothCon(specs[[nm]], dat, knots = NULL, absorb.cons = TRUE)
  out[[nm]] <- lapply(sm, function(s) list(X = s$X, S = s$S, rank = s$rank, null_space_dim = s$null.space.dim, df = s$df,
                     S_scale = s$S.scale, label = s$label, P = PredictMat(s, nd)))
}
save_fixture("smoothcon_basic", out, outdir)
