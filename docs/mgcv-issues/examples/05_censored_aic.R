## Issue 05: the AIC of cnorm, bcg and clog is not -2 log likelihood, so logLik(), AIC(),
## likelihood ratio tests in anova() and bam()'s reported score barely reflect the fit
## (efam.r: the families' aic functions).
## Run: OPENBLAS_NUM_THREADS=1 Rscript 05_censored_aic.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

set.seed(3)
dat <- gamSim(1, n = 400, scale = 2, verbose = FALSE)
f <- y ~ s(x0) + s(x1) + s(x2) + s(x3)

## (a) Without censoring cnorm is a Gaussian model, so its log likelihood should be close
##     to the Gaussian family's.
bg <- gam(f, data = dat, method = "REML")
bc <- gam(f, family = cnorm(), data = dat, method = "REML")
fam <- bc$family
th <- fam$getTheta()
m2ll <- sum(fam$dev.resids(bc$y, fitted(bc), bc$prior.weights, th)) -
  2 * fam$ls(bc$y, bc$prior.weights, th, 1)$ls  # deviance - 2 x saturated log likelihood
cat("(a) logLik: gaussian", format(as.numeric(logLik(bg))), "  cnorm", format(as.numeric(logLik(bc))),
    "  cnorm from -2 log lik = deviance - 2 ls:", format(-m2ll / 2), "\n")
cat("    sum of -2 log dnorm(y, mu, sd) at the cnorm fit:",
    format(-2 * sum(dnorm(dat$y, fitted(bc), fam$getTheta(TRUE), log = TRUE))),
    "  cnorm family$aic():", format(fam$aic(bc$y, fitted(bc), th, bc$prior.weights, 0)), "\n")

## (b) Consequence: AIC prefers a much worse model, and the likelihood ratio test finds
##     nothing between them.
b0 <- gam(y ~ s(x0), family = cnorm(), data = dat, method = "REML")
cat(sprintf("(b) AIC: full model %.1f (sd %.3f);  s(x0) only %.1f (sd %.3f)\n", AIC(bc),
            bc$family$getTheta(TRUE), AIC(b0), b0$family$getTheta(TRUE)))
print(anova(b0, bc, test = "Chisq"))

## (c) clog: the AIC does not depend on the fitted values at all.
bl <- gam(f, family = clog(), data = dat, method = "REML")
fl <- bl$family
cat("(c) clog family$aic() at the fitted values:", format(fl$aic(bl$y, fitted(bl), fl$getTheta(), bl$prior.weights, 0)),
    "  at mu = 0:", format(fl$aic(bl$y, 0 * fitted(bl), fl$getTheta(), bl$prior.weights, 0)), "\n")

## (d) cnorm's aic treats every censoring value <= 0 as left censoring (the test is
##     yat <= 0, copied from bcg, where 0 means left censored), e.g. uncensored y <= 0.
fn <- cnorm(theta = 1)  # sd fixed at 1
y <- c(-1, 1)
attr(y, "censor") <- y  # both uncensored
cat("(d) cnorm aic, uncensored y = -1 and 1, mu = 0, sd = 1:", format(fn$aic(y, c(0, 0), 0, c(1, 1), 0)),
    "  -2 sum log dnorm:", format(-2 * sum(dnorm(c(-1, 1), log = TRUE))),
    "  (mgcv uses -2 log pnorm(-1) for y = -1)\n")

## (e) bcg: no log sd and no Box-Cox Jacobian (lambda - 1) log y for uncensored data.
fb <- bcg(theta = c(0.5, -1))  # initial values; lambda = 0.5, log sd = -1
yb <- c(0.5, 3)
attr(yb, "censor") <- yb
mu <- c(0, 0.5)
lam <- 0.5
sd <- exp(-1)
z <- ((yb^lam - 1) / lam - mu) / sd
cat("(e) bcg aic:", format(fb$aic(yb, mu, c(lam, -1), c(1, 1), 0)),
    "  -2 log likelihood:", format(-2 * sum(dnorm(z, log = TRUE) - log(sd) + (lam - 1) * log(yb))), "\n")
