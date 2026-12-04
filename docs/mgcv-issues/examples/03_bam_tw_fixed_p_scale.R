## Issue 03: bam() with a fixed Tweedie power, tw(theta = p), never estimates the scale:
## it sets phi = (p - a)/(b - p) (bgam.fit and bgam.fitd read theta[family$n.theta + 1]).
## Run: OPENBLAS_NUM_THREADS=1 Rscript 03_bam_tw_fixed_p_scale.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

f <- y ~ s(x0) + s(x1) + s(x2) + s(x3)
for (phi in c(0.5, 2)) {
  set.seed(3)
  dat <- gamSim(1, n = 400, dist = "poisson", scale = 0.2, verbose = FALSE)
  dat$y <- rTweedie(exp(dat$f), p = 1.3, phi = phi)
  bc <- bam(f, family = tw(theta = 1.3), data = dat)
  bd <- bam(f, family = tw(theta = 1.3), data = dat, discrete = TRUE)
  g <- gam(f, family = tw(theta = 1.3), data = dat, method = "REML")
  be <- bam(f, family = tw(), data = dat)  # p estimated: the scale is estimated too
  cat(sprintf("true phi = %.1f\n", phi))
  cat(sprintf("  OBSERVED bam(tw(theta = 1.3))$sig2 = %.7f, discrete = %.7f\n", bc$sig2, bd$sig2))
  cat(sprintf("  EXPECTED close to gam(tw(theta = 1.3))$sig2 = %.4f (bam with p estimated: p = %.3f, sig2 = %.4f)\n",
              g$sig2, be$family$getTheta(TRUE), be$sig2))
}
cat(sprintf("\n(p - a)/(b - p) with p = 1.3, a = 1.01, b = 1.99: %.7f\n", (1.3 - 1.01) / (1.99 - 1.3)))
