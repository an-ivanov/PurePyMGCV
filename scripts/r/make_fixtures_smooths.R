## Parity fixtures for smooth construction (smoothCon / PredictMat) of the
## ps, cp, bs, re, fs, te and ti classes. Run with the mgcv-ref R:
##   Rscript scripts/r/make_fixtures_smooths.R
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "fixture_utils.R"))
out_dir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))
set.seed(7); n <- 300
dat <- data.frame(x = runif(n), z = runif(n),
                  fac = factor(sample(c("a","b","c","d"), n, TRUE)),
                  g = factor(sample(letters[1:5], n, TRUE)))
dat$w <- rnorm(n)
nd <- data.frame(x = c(0.02, 0.4, 0.99, 1.05, -0.05), z = c(0.1, 0.5, 0.95, 0.3, 0.7),
                 fac = factor(c("a","b","c","d","a"), levels = levels(dat$fac)),
                 g = factor(c("a","b","c","d","e"), levels = levels(dat$g)),
                 w = c(0.3, -1, 2, 0.1, 0.5))
nd_in <- nd[1:3, ]  ## inside the data range (for bases that cannot extrapolate)
specs <- list(
  ps_default = s(x, bs = "ps"),
  ps_m22 = s(x, bs = "ps", m = c(2, 2), k = 12),
  ps_m31 = s(x, bs = "ps", m = c(3, 1), k = 8),
  cp = s(x, bs = "cp", k = 9),
  bs_default = s(x, bs = "bs"),
  bs_m32 = s(x, bs = "bs", m = c(3, 2), k = 12),
  bs_m31 = s(x, bs = "bs", m = c(3, 1), k = 8),
  bs_m2 = s(x, bs = "bs", m = 2, k = 9),
  re1 = s(fac, bs = "re"),
  re2 = s(fac, x, bs = "re"),
  re3 = s(fac, g, bs = "re"),
  fs_cr = s(x, fac, bs = "fs", xt = "cr", k = 6),
  fs_tp = s(x, fac, bs = "fs", k = 5),
  te_default = te(x, z),
  te_tpcr = te(x, z, bs = c("tp", "cr"), k = c(5, 6)),
  te_by = te(x, z, by = fac, k = c(4, 4)),
  te_ps = te(x, z, bs = "ps", k = c(6, 7)),
  te_bs = te(x, z, bs = "bs", k = c(6, 6)),
  ti_xz = ti(x, z),
  ti_x = ti(x),
  ti_tpcr = ti(x, z, bs = c("tp", "cr"), k = c(5, 5)),
  te_np = te(x, z, np = FALSE, k = c(5, 5)),
  ti_mc = ti(x, z, mc = c(TRUE, FALSE), k = c(5, 5)),
  te_re = te(x, fac, bs = c("cr", "re"), k = c(5, 4)),
  te_fx = te(x, z, fx = c(TRUE, FALSE), k = c(4, 5))
)
out <- list(data = dat, newdata = nd)
for (nm in names(specs)) {
  sm <- smoothCon(specs[[nm]], dat, knots = NULL, absorb.cons = TRUE)
  out[[nm]] <- lapply(sm, function(s) list(X = s$X, S = s$S, rank = s$rank,
       null_space_dim = s$null.space.dim, df = s$df, S_scale = s$S.scale,
       label = s$label, P = PredictMat(s, nd)))
}
## sweep and drop constraints (smoothCon(..., sparse.cons = -1), as used by bam)
sd_specs <- list(sd_cr = s(x, bs = "cr", k = 8), sd_tp = s(x, k = 7),
                 sd_crby = s(x, bs = "cr", k = 6, by = fac), sd_tpw = s(x, k = 6, by = w))
for (nm in names(sd_specs)) {
  sm <- smoothCon(sd_specs[[nm]], dat, knots = NULL, absorb.cons = TRUE, sparse.cons = -1)
  out[[nm]] <- lapply(sm, function(s) list(X = s$X, S = s$S, rank = s$rank,
       null_space_dim = s$null.space.dim, df = s$df, S_scale = s$S.scale,
       label = s$label, P = PredictMat(s, nd)))
}
save_fixture("smoothcon_phase2", out, out_dir)
cat("done\n")
