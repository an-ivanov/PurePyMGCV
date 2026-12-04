## Issue 01: bam(discrete = TRUE) misplaces the coefficients of terms that follow a tensor
## smooth from which gam.side() deleted columns (bam.r, discrete set up of lpip).
## Run: OPENBLAS_NUM_THREADS=1 Rscript 01_discrete_bam_coef_index.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

set.seed(2)
dat <- gamSim(1, n = 500, verbose = FALSE)

## s(x0) is nested in te(x0, x1), so gam.side() deletes a column of the tensor
f <- y ~ s(x0) + te(x0, x1) + s(x2)
bd <- bam(f, data = dat, discrete = TRUE)
bg <- gam(f, data = dat, method = "REML")

cat("columns deleted from the tensor (dinfo$drop, full coefficient numbering):", bd$dinfo$drop, "\n")
nl <- length(bd$dinfo$lpip)
ns <- length(bd$smooth)
for (i in seq_len(ns)) {
  lp <- bd$dinfo$lpip[[nl - ns + i]]
  cat(sprintf("  %-10s first.para..last.para = %2d..%2d   lpip = %2d..%2d\n", bd$smooth[[i]]$label,
              bd$smooth[[i]]$first.para, bd$smooth[[i]]$last.para, min(lp), max(lp)))
}
cat("\nOBSERVED\n")
cat("  deviance: bam(discrete = TRUE)", format(deviance(bd)), "   gam()", format(deviance(bg)), "\n")
cat("  max |fitted(bam) - fitted(gam)|:", format(max(abs(fitted(bd) - fitted(bg)))), "\n")
cat("  max |fitted(bam) - predict(bam, discrete = FALSE)|:",
    format(max(abs(fitted(bd) - predict(bd, dat, discrete = FALSE)))), "\n")
cat("EXPECTED: deviance close to gam()'s; fitted values equal to the model's own predictions\n\n")

## the same terms with the tensor last: no term follows it, and the fit is fine
f2 <- y ~ s(x0) + s(x2) + te(x0, x1)
bd2 <- bam(f2, data = dat, discrete = TRUE)
bg2 <- gam(f2, data = dat, method = "REML")
cat("tensor last: deviance bam", format(deviance(bd2)), "  gam", format(deviance(bg2)),
    "  max |fitted(bam) - predict(bam, discrete = FALSE)|:",
    format(max(abs(fitted(bd2) - predict(bd2, dat, discrete = FALSE)))), "\n")
