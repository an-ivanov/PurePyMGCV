## Parity fixtures for bam() (non-discrete and discrete).
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "fixture_utils.R"))
outdir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))
fix_mgcv_bam()  # mgcv with PurePyMGCV's bam() fixes (fixture_utils.R)
info <- function(b, nd) {
  p <- predict(b, nd, se.fit = TRUE)
  list(coefficients = unname(coef(b)), sp = unname(b$sp), edf = unname(b$edf), scale = b$sig2,
       gcv_ubre = unname(b$gcv.ubre), deviance = b$deviance, null_deviance = b$null.deviance, aic = b$aic,
       Vp = unname(b$Vp), linear_predictors = unname(b$linear.predictors), pred_link = unname(p$fit),
       pred_se = unname(p$se.fit), method = b$method, s_table = unname(summary(b)$s.table),
       r_sq = summary(b)$r.sq, edf2 = if (is.null(b$edf2)) NULL else unname(b$edf2))
}
set.seed(7)
dg <- gamSim(1, n = 12000, dist = "normal", scale = 2, verbose = FALSE)
dp <- gamSim(1, n = 12000, dist = "poisson", scale = .25, verbose = FALSE)
nd <- data.frame(x0 = c(.1, .5, .9, .33), x1 = c(.2, .4, .6, .8), x2 = c(.15, .5, .85, .6), x3 = c(.9, .1, .5, .3))
f <- y ~ s(x0) + s(x1) + s(x2, bs = "cr") + s(x3)
out <- list(data_gauss = dg[, c("y","x0","x1","x2","x3")], data_pois = dp[, c("y","x0","x1","x2","x3")], newdata = nd)
out$g_gcv <- info(bam(f, data = dg, method = "GCV.Cp", chunk.size = 5000), nd)
out$g_reml <- info(bam(f, data = dg, method = "REML", chunk.size = 5000), nd)
out$g_ml <- info(bam(f, data = dg, method = "ML", chunk.size = 5000), nd)
out$g_freml <- info(bam(f, data = dg, chunk.size = 5000), nd)
out$g_freml_ar <- info(bam(f, data = dg, chunk.size = 5000, rho = 0.6), nd)
out$p_ubre <- info(bam(f, data = dp, family = poisson, method = "GCV.Cp", chunk.size = 5000), nd)
out$p_reml <- info(bam(f, data = dp, family = poisson, method = "REML", chunk.size = 5000), nd)
out$p_freml <- info(bam(f, data = dp, family = poisson, chunk.size = 5000), nd)
out$g_freml_disc <- info(bam(f, data = dg, discrete = TRUE), nd)
out$p_freml_disc <- info(bam(f, data = dp, family = poisson, discrete = TRUE), nd)
save_fixture("bam_gamsim1", out, outdir)
cat("done\n")
