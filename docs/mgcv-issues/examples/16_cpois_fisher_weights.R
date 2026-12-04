## Issue 16: cpois's Fisher weights (EDmu2 in its Dd()) are its observed second derivatives,
## which are 0 for zero counts. bam()'s chunked fit (the default) works with Fisher weights and
## drops observations whose weight is 0, so it fits as if there were no zero counts, while its
## step control (which uses the full deviance) keeps rejecting those steps: the fit never
## converges and stops far from the optimum. gam() uses the Fisher weights for the edf and the
## covariance matrix, so its standard errors leave out the zeros' information. Without
## censoring cpois should reproduce poisson().
## Run: OPENBLAS_NUM_THREADS=1 Rscript 16_cpois_fisher_weights.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

set.seed(6)
dat <- gamSim(1, n = 600, dist = "poisson", scale = .1, verbose = FALSE)
cat("zero counts:", sum(dat$y == 0), "of", nrow(dat), "(no censoring)\n\n")
f <- y ~ s(x0, bs = "cr") + s(x1, bs = "cr") + s(x2, bs = "cr") + s(x3, bs = "cr")
fit <- function(expr) { ## the fit, and its warnings
  w <- character(0)
  b <- withCallingHandlers(expr, warning = function(cnd) {
    w <<- c(w, conditionMessage(cnd)); invokeRestart("muffleWarning") })
  b$warn <- unique(w)
  b
}
cat("bam() (chunked, fREML):\n")
for (fam in c("poisson", "cpois")) {
  b <- fit(bam(f, family = get(fam)(), data = dat))
  cat(sprintf("  %-8s iterations %3d, deviance %.7g, edf %.5g  %s\n", fam, b$iter, b$deviance, sum(b$edf),
              if (length(b$warn)) paste("Warning:", b$warn) else ""))
}
nd <- data.frame(x0 = c(.1, .5, .9), x1 = c(.2, .5, .8), x2 = c(.15, .5, .85), x3 = c(.9, .1, .5))
cat("gam() (REML):\n")
for (fam in c("poisson", "cpois")) {
  g <- gam(f, family = get(fam)(), data = dat, method = "REML")
  p <- predict(g, nd, se.fit = TRUE)
  cat(sprintf("  %-8s deviance %.7g, edf %.5g, prediction se %s\n", fam, g$deviance, sum(g$edf),
              paste(format(p$se.fit, digits = 5), collapse = " ")))
}
cat("EXPECTED: cpois gives poisson()'s fits (bam: same iterations and deviance), edf and standard errors\n")
