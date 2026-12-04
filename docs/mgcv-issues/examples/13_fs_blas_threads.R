## Issue 13: an "fs" smooth's fit depends on the number of BLAS threads. Its null space
## penalty directions come from an eigen-decomposition in which the null space is a
## repeated zero eigenvalue, so rounding decides which directions get which penalty.
## Run with several thread counts (see run_examples.sh), e.g.
##   for t in 1 2 24; do OPENBLAS_NUM_THREADS=$t Rscript 13_fs_blas_threads.R; done
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "  OPENBLAS_NUM_THREADS =", Sys.getenv("OPENBLAS_NUM_THREADS"), "\n")

set.seed(11)
n <- 15000
dat <- gamSim(1, n = n, dist = "normal", scale = 2, verbose = FALSE)
dat <- dat[, c("y", "x0", "x1", "x2", "x3")]
dat$fac <- factor(sample(c("a", "b", "c", "d"), n, replace = TRUE))
dat$g <- factor(sample(sprintf("g%02d", 1:30), n, replace = TRUE))
ref <- rnorm(30)
dat$y <- dat$y + c(0, 1, -1, 0.5)[as.integer(dat$fac)] + ref[as.integer(dat$g)] + 0.5 * dat$x3
b <- bam(y ~ s(x0, g, bs = "fs", k = 5) + s(x1), data = dat, discrete = TRUE)
cat("smoothing parameters:", format(b$sp, digits = 3), "  fREML score:", format(b$gcv.ubre, digits = 10),
    "  edf:", format(sum(b$edf), digits = 6), "\n")
