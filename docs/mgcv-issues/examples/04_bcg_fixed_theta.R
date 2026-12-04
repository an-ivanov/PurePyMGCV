## Issue 04: bcg(theta = c(lambda, sigma)) with sigma > 0 (fixed theta) stores three values,
## c(lambda, log(lambda), log(sigma)), and gam() then fails (efam.r, bcg).
## Run: OPENBLAS_NUM_THREADS=1 Rscript 04_bcg_fixed_theta.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

fam <- bcg(theta = c(0.5, 2))
cat("bcg(theta = c(0.5, 2))$getTheta():     ", format(fam$getTheta()), "\n")
cat("bcg(theta = c(0.5, 2))$getTheta(TRUE): ", format(fam$getTheta(TRUE)), "\n")
cat("EXPECTED: 0.5 0.6931472 (lambda, log sigma), and 0.5 2 on the original scale\n\n")

## the ?bcg example data
set.seed(3)
dat <- gamSim(1, n = 400, dist = "normal", scale = 1, verbose = FALSE)
dat$f <- dat$f / 4
Ey <- exp(dat$f)
scale <- .5
dat$y <- rgamma(Ey * 0, shape = 1 / scale, scale = Ey * scale)
b <- try(gam(y ~ s(x0) + s(x1) + s(x2) + s(x3), family = bcg(theta = c(0.5, 2)), data = dat), silent = TRUE)
cat("gam(..., family = bcg(theta = c(0.5, 2))):",
    if (inherits(b, "try-error")) paste("ERROR:", conditionMessage(attr(b, "condition")))
    else paste("ok,", b$family$family), "\n")
