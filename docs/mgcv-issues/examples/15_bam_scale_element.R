## Issue 15: for every bam() fit with an estimated scale, the documented object$scale
## ("when present, the scale (as sig2)", ?gamObject) is TRUE. bam() runs
##   object$scale.estimated <- TRUE; object$scale <- object$scale.est
## and the fit has no 'scale.est' element, so $ partial matching returns scale.estimated.
## Run: OPENBLAS_NUM_THREADS=1 Rscript 15_bam_scale_element.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

set.seed(1)
dat <- gamSim(1, n = 600, dist = "normal", scale = 1, verbose = FALSE)
dat$yg <- rgamma(600, shape = 3, scale = exp(dat$f / 6) / 3)
b1 <- bam(y ~ s(x0) + s(x1) + s(x2) + s(x3), data = dat)
b2 <- bam(yg ~ s(x0) + s(x1) + s(x2) + s(x3), family = Gamma(link = "log"), data = dat)
b3 <- bam(yg ~ s(x0) + s(x1) + s(x2) + s(x3), family = Gamma(link = "log"), data = dat, discrete = TRUE)
g2 <- gam(yg ~ s(x0) + s(x1) + s(x2) + s(x3), family = Gamma(link = "log"), data = dat, method = "REML")
for (m in list(list("bam gaussian", b1), list("bam Gamma", b2), list("bam Gamma discrete", b3), list("gam Gamma", g2)))
  cat(sprintf("%-20s $scale = %-10s  $sig2 = %s\n", m[[1]], format(m[[2]]$scale), format(m[[2]]$sig2)))
cat("EXPECTED: $scale equal to $sig2\n")
