## Issue 06: clog's log1pexp() returns exp(x) instead of about x for 33.3 < x <= 37
## (efam.r: ii <- which(x<=37) should be which(x <= -37)), so an observation 33.3 to 37 scale
## units below its fitted value gets a deviance of order 1e15. Fits start at scale 1, so with
## data on a larger scale the first iterations meet that range, and gam() and
## bam(discrete = TRUE) fail or return nonsense.
## Run: OPENBLAS_NUM_THREADS=1 Rscript 06_clog_log1pexp.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

fam <- clog()  # theta = 0: logistic scale exp(0) = 1
mu <- c(20, 30, 34, 36, 40)
d <- fam$dev.resids(y = rep(0, 5), mu = mu, wt = rep(1, 5), theta = 0)
## uncensored: d = 2 * (-2 log 2 + u + 2 log(1 + exp(-u))), u = (y - mu)/scale = -mu
expected <- 2 * (-2 * log(2) - mu + 2 * (mu + log1p(exp(-mu))))
print(data.frame(mu = mu, observed = d, expected = expected))

## clog's local log1pexp() as written in mgcv 1.9-5 (copied here, so this part shows the
## 1.9-5 code even when run with a patched mgcv):
log1pexp <- function(x) {
  result <- x
  ii <- which(x <= 37); result[ii] <- exp(x[ii])
  ii <- which(-37 < x & x <= 18); result[ii] <- log1p(exp(x[ii]))
  ii <- which(18 < x & x <= 33.3); result[ii] <- x[ii] + exp(-x[ii])
  result
}
cat("\nlog1pexp(c(30, 34, 36, 40)):", format(log1pexp(c(30, 34, 36, 40))), "\n")
cat("EXPECTED (log(1 + exp(x))):  ", format(c(30, 34, 36, 40) + log1p(exp(-c(30, 34, 36, 40)))), "\n")

## Fits: the same logistic data (smooth effects plus logistic errors with scale 1), multiplied
## by s. The fitted scale should be about s, and the deviance the same for every s.
set.seed(8)
dat <- gamSim(1, n = 400, scale = 1, verbose = FALSE)
e <- rlogis(400, 0, 1)
f <- y ~ s(x0) + s(x1) + s(x2) + s(x3)
show <- function(label, expr) { ## the fit's scale and deviance, or its error; and any warnings
  w <- character(0)
  b <- tryCatch(withCallingHandlers(expr, warning = function(cnd) {
    w <<- c(w, conditionMessage(cnd)); invokeRestart("muffleWarning") }), error = function(e) e)
  cat(label, if (inherits(b, "error")) paste("Error:", conditionMessage(b)) else
    sprintf("scale %.4g, deviance %.7g", b$family$getTheta(TRUE), b$deviance), "\n")
  for (m in unique(w)) cat("          Warning:", m, "\n")
}
cat("\n")
for (s in c(1, 5, 10, 20)) {
  dat$y <- s * (dat$f + e)
  show(sprintf("s = %2g  gam():               ", s), gam(f, family = clog(), data = dat, method = "REML"))
  show("        bam(discrete = TRUE):", bam(f, family = clog(), data = dat, discrete = TRUE))
}
cat("EXPECTED: scale about s; deviance about 475.6 (gam) and 493.7 (bam) for every s\n")
