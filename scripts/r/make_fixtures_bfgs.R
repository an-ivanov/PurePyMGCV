## Parity fixtures for the bfgs outer optimizer: gam(..., optimizer = c("outer", "bfgs")).
##   Rscript scripts/r/make_fixtures_bfgs.R
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "fixture_utils.R"))
outdir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))

fitinfo <- function(b) {
  oi <- b$outer.info
  list(coefficients = unname(coef(b)), fitted = unname(fitted(b)), sp = unname(b$sp),
       edf = unname(b$edf), edf2 = if (is.null(b$edf2)) NULL else unname(b$edf2),
       gcv_ubre = unname(b$gcv.ubre), scale = b$scale, sig2 = b$sig2, Vp = unname(b$Vp),
       Vc = if (is.null(b$Vc)) NULL else unname(b$Vc), deviance = b$deviance,
       iter = oi$iter, conv = oi$conv, score_hist = oi$score.hist, grad = as.numeric(oi$grad),
       hess = unname(oi$hess))
}
set.seed(2)
dg <- gamSim(1, n = 400, dist = "normal", scale = 2, verbose = FALSE)
dp <- gamSim(1, n = 400, dist = "poisson", scale = .25, verbose = FALSE)
db <- gamSim(1, n = 400, dist = "binary", scale = .33, verbose = FALSE)
f <- y ~ s(x0) + s(x1) + s(x2) + s(x3)
opt <- c("outer", "bfgs")
out <- list(data_gauss = dg[, c("y", "x0", "x1", "x2", "x3")],
            data_pois = dp[, c("y", "x0", "x1", "x2", "x3")],
            data_bin = db[, c("y", "x0", "x1", "x2", "x3")])
out$gauss_reml <- fitinfo(gam(f, data = dg, method = "REML", optimizer = opt))
out$gauss_ml <- fitinfo(gam(f, data = dg, method = "ML", optimizer = opt))
out$pois_reml <- fitinfo(gam(f, data = dp, family = poisson, method = "REML", optimizer = opt))
out$bin_ubre <- fitinfo(gam(f, data = db, family = binomial, method = "GCV.Cp", optimizer = opt))
out$gamma_gcv <- fitinfo(gam(f, data = transform(dg, y = exp(y / 4)), family = Gamma(link = "log"),
                             method = "GCV.Cp", optimizer = opt))
out$gauss_idlink <- fitinfo(gam(y ~ s(x0, id = 1) + s(x1, id = 1) + s(x2), data = dg,
                                method = "REML", optimizer = opt))
save_fixture("bfgs", out, outdir)
cat("bfgs fixtures written\n")
