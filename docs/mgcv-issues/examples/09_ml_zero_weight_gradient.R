## Issue 09: with method = "ML", when some working weight is exactly 0, gdi2() uses its
## "type 1" method, and MLpenalty1() (gdi.c) forms K = X_U1 P without the column pivoting
## of the QR that P = R^-1 comes from: the gradient of the ML score it returns disagrees
## with the score itself. (REML is not affected.)
## Run: OPENBLAS_NUM_THREADS=1 Rscript 09_ml_zero_weight_gradient.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

## the ?bcg example with censoring: observation 76 is left censored at 69.2 and lies
## 51 sd above the starting fitted value, so its working weight underflows to 0
set.seed(3)
dat <- gamSim(1, n = 400, dist = "normal", scale = 1, verbose = FALSE)
dat$f <- dat$f / 4
Ey <- exp(dat$f)
scale <- .5
yv <- rgamma(Ey * 0, shape = 1 / scale, scale = Ey * scale)
yb <- cbind(yv, yv)
yb[1:100, 2] <- yb[1:100, 1] + runif(100) * 3
yb[51:100, 2] <- 0  ## left censored
yb[101:140, 2] <- Inf  ## right censored
dat$y <- yb

## the first point of gam()'s smoothing parameter search, set up as estimate.gam() does
G <- gam(y ~ s(x0) + s(x1) + s(x2) + s(x3), family = bcg(), data = dat, method = "ML", fit = FALSE)
G$rS <- mgcv:::mini.roots(G$S, G$off, ncol(G$X), G$rank)
Ssp <- mgcv:::totalPenaltySpace(G$S, G$H, G$off, ncol(G$X))
G$Eb <- Ssp$E
G$U1 <- cbind(Ssp$Y, Ssp$Z)
G$Mp <- ncol(Ssp$Z)
G$UrS <- lapply(G$rS, function(r) t(Ssp$Y) %*% r)
lsp <- c(G$family$getTheta(), log(mgcv:::initial.spg(G$X, G$y, G$w, G$family, G$S, G$rank, G$off,
                                                      offset = G$offset, L = G$L, lsp0 = G$lsp0, E = G$Eb)))
null.coef <- mgcv:::get.null.coef(G)$null.coef
score <- function(lsp, type, deriv)
  mgcv:::gam.fit3(x = G$X, y = G$y, sp = lsp, Eb = G$Eb, UrS = G$UrS, weights = G$w, offset = G$offset,
                  U1 = G$U1, Mp = G$Mp, family = G$family, control = gam.control(), deriv = deriv,
                  scoreType = type, null.coef = null.coef)
cat("parameters: lambda, log sd, 4 log smoothing parameters =", format(lsp, digits = 4), "\n\n")
for (type in c("REML", "ML")) {
  fit <- score(lsp, type, 2)
  h <- 1e-5
  fd <- sapply(seq_along(lsp), function(j) {
    e <- replace(0 * lsp, j, h)
    (score(lsp + e, type, 0)$REML - score(lsp - e, type, 0)$REML) / (2 * h)
  })
  cat(type, " (working weights exactly 0: ", sum(fit$working.weights == 0), ")\n", sep = "")
  cat("  gradient returned:  ", format(drop(fit$REML1), digits = 9), "\n")
  cat("  finite differences: ", format(fd, digits = 9), "\n")
  cat("  max relative difference:", format(max(abs(drop(fit$REML1) - fd) / abs(fd))), "\n\n")
}
cat("EXPECTED: the ML gradient agrees with finite differences, as the REML one does\n")
