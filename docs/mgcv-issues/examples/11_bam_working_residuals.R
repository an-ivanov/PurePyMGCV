## Issue 11: for bam() fits, residuals(b, "working") returns the deviance residuals: bam()
## stores deviance residuals in object$residuals, which residuals.gam(type = "working")
## returns (gam() stores working residuals there). plot(b, residuals = TRUE) therefore draws
## partial deviance residuals for bam() fits, and partial working residuals for gam() fits.
## Run: OPENBLAS_NUM_THREADS=1 Rscript 11_bam_working_residuals.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

set.seed(6)
dat <- gamSim(1, n = 400, dist = "poisson", scale = .1, verbose = FALSE)
f <- y ~ s(x0) + s(x1) + s(x2) + s(x3)
b <- bam(f, family = poisson(), data = dat)
g <- gam(f, family = poisson(), data = dat, method = "REML")
wr <- function(m) (dat$y - fitted(m)) / poisson()$mu.eta(m$linear.predictors)  # (y - mu) g'(mu)
cat("gam: max |residuals(g, 'working') - (y - mu) g'(mu)|:", format(max(abs(residuals(g, "working") - wr(g)))), "\n")
cat("bam: max |residuals(b, 'working') - (y - mu) g'(mu)|:", format(max(abs(residuals(b, "working") - wr(b)))), "\n")
cat("bam: max |residuals(b, 'working') - residuals(b, 'deviance')|:",
    format(max(abs(residuals(b, "working") - residuals(b, "deviance")))), "\n")
cat("EXPECTED: working residuals (y - mu) g'(mu) for bam() fits too\n")
