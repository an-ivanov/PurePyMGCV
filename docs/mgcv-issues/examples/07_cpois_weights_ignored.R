## Issue 07: cpois ignores prior weights: dev.resids, Dd, aic and ls never use wt, so
## gam(..., family = cpois(), weights = w) fits as if all weights were 1.
## Run: OPENBLAS_NUM_THREADS=1 Rscript 07_cpois_weights_ignored.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

set.seed(6)
n <- 400
dat <- gamSim(1, n = n, dist = "poisson", scale = .1, verbose = FALSE)
f <- y ~ s(x0) + s(x1) + s(x2) + s(x3)
w <- rep(c(0.5, 4), n / 2)
c1 <- gam(f, family = cpois(), data = dat, method = "REML")
c2 <- gam(f, family = cpois(), data = dat, weights = w, method = "REML")
p1 <- gam(f, family = poisson(), data = dat, method = "REML")
p2 <- gam(f, family = poisson(), data = dat, weights = w, method = "REML")
cat("OBSERVED max |coef(cpois, weights) - coef(cpois)|:    ", format(max(abs(coef(c2) - coef(c1)))), "\n")
cat("         max |coef(poisson, weights) - coef(poisson)|:", format(max(abs(coef(p2) - coef(p1)))), "\n")
cat("         cpois vs poisson without weights (no censoring here):", format(max(abs(coef(c1) - coef(p1)))), "\n")
cat("cpois()$dev.resids(y = 3, mu = 2, wt = 1) =", cpois()$dev.resids(3, 2, 1),
    "  with wt = 10:", cpois()$dev.resids(3, 2, 10),
    "  poisson()$dev.resids with wt = 1 / 10:", poisson()$dev.resids(3, 2, 1), "/", poisson()$dev.resids(3, 2, 10), "\n")
cat("EXPECTED: weights act as for poisson (weights 2 = every observation twice)\n")
d2 <- rbind(dat, dat)
c3 <- gam(f, family = cpois(), data = dat, weights = rep(2, n), method = "REML")
c4 <- gam(f, family = cpois(), data = d2, method = "REML")
cat("max |coef(cpois, weights 2) - coef(cpois, data twice)|:", format(max(abs(coef(c3) - coef(c4)))), "\n")
