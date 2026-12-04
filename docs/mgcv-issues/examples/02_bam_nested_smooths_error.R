## Issue 02: bam() (not discrete) fails for models whose smooths need gam.side()
## identifiability constraints, e.g. s(x0) + s(x1) + te(x0, x1).
## Run: OPENBLAS_NUM_THREADS=1 Rscript 02_bam_nested_smooths_error.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

set.seed(2)
dat <- gamSim(1, n = 500, verbose = FALSE)
f <- y ~ s(x0) + s(x1) + te(x0, x1)

g <- gam(f, data = dat, method = "REML")
cat("gam():               ok, deviance", format(deviance(g)), "\n")
d <- bam(f, data = dat, discrete = TRUE)
cat("bam(discrete=TRUE):  ok, deviance", format(deviance(d)), "\n")
b <- try(bam(f, data = dat), silent = TRUE)
cat("bam():              ",
    if (inherits(b, "try-error")) paste("ERROR:", conditionMessage(attr(b, "condition")))
    else paste("ok, deviance", format(deviance(b))), "\n\n")

## Why: bam() sets the smooths up with sparse.cons = -1 ("sweep and drop" constraints).
## After absorbing that constraint smoothCon() sets sm$C <- 0, a number rather than NULL,
## and gam.side() then subsets it as a matrix: sm[[i]]$C[, -ind, drop = FALSE].
sm <- smoothCon(te(x0, x1), data = dat, absorb.cons = TRUE, sparse.cons = -1)[[1]]
cat("smoothCon(..., sparse.cons = -1)$C =", sm$C, "  is.matrix:", is.matrix(sm$C), "\n")
sm <- smoothCon(te(x0, x1), data = dat, absorb.cons = TRUE, sparse.cons = 0)[[1]]
cat("smoothCon(..., sparse.cons =  0)$C =", if (is.null(sm$C)) "NULL" else sm$C, "\n")
