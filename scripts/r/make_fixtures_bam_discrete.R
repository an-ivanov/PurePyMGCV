## Parity fixtures for bam(..., discrete = TRUE): tensor terms (incl. margin
## re-ordering, side constraints, ti), random effects, factor and numeric by
## variables, parametric factor/numeric terms, offsets, weights, AR1 errors,
## joint discretization (2-D smooths), fs smooths, numeric `discrete`, and
## prediction (link, se, terms, lpmatrix).
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "fixture_utils.R"))
outdir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))
fix_mgcv_bam()  # mgcv with PurePyMGCV's bam() fixes (fixture_utils.R)

set.seed(11)
n <- 15000
dat <- gamSim(1, n = n, dist = "normal", scale = 2, verbose = FALSE)
dat <- dat[, c("y", "x0", "x1", "x2", "x3")]
dat$fac <- factor(sample(c("a", "b", "c", "d"), n, replace = TRUE))
dat$g <- factor(sample(sprintf("g%02d", 1:30), n, replace = TRUE))
ref <- rnorm(30)
dat$y <- dat$y + c(0, 1, -1, 0.5)[as.integer(dat$fac)] + ref[as.integer(dat$g)] + 0.5 * dat$x3
dat$wt <- runif(n, 0.5, 2)
dat$off <- runif(n, -0.3, 0.3)
dat$x4 <- round(runif(n) * 3)
eta <- 0.4 * sin(2 * pi * dat$x0) + 0.3 * dat$x1 + c(0, .2, -.2, .1)[as.integer(dat$fac)] + dat$off
dat$yp <- rpois(n, exp(eta + 1))
dat$yb <- rbinom(n, 1, binomial()$linkinv(eta))
## AR1 errors in blocks of 500 consecutive observations
dat$start <- rep(c(TRUE, rep(FALSE, 499)), n / 500)
e <- rnorm(n)
for (i in 2:n) if (!dat$start[i]) e[i] <- 0.6 * e[i - 1] + e[i]
dat$yar <- 2 * sin(2 * pi * dat$x0) + exp(2 * dat$x1) / 3 + e

nd <- data.frame(x0 = c(.1, .5, .9, .33, .71, .05), x1 = c(.2, .4, .6, .8, .95, .5),
                 x2 = c(.15, .5, .85, .6, .3, .99), x3 = c(.9, .1, .5, .3, .7, .2),
                 fac = factor(c("a", "c", "d", "b", "a", "c"), levels = levels(dat$fac)),
                 g = factor(c("g01", "g07", "g30", "g15", "g02", "g22"), levels = levels(dat$g)),
                 off = c(.1, -.2, 0, .25, -.1, .05), x4 = c(0, 1, 2, 3, 1, 2))

info <- function(b, terms = FALSE, lpm = FALSE) {
  p <- predict(b, nd, se.fit = TRUE)
  out <- list(coefficients = unname(coef(b)), coef_names = names(coef(b)), sp = unname(b$sp),
              edf = unname(b$edf), scale = b$sig2, gcv_ubre = unname(b$gcv.ubre),
              deviance = b$deviance, aic = b$aic, Vp = unname(b$Vp),
              lp_sub = unname(b$linear.predictors)[seq(1, n, by = 25)], pred_link = unname(p$fit),
              pred_se = unname(p$se.fit), s_table = unname(summary(b)$s.table),
              smooth_labels = sapply(b$smooth, function(s) s$label), method = b$method,
              iter = b$iter)
  if (terms) {
    pt <- predict(b, nd, type = "terms", se.fit = TRUE)
    out$terms_fit <- unname(pt$fit)
    out$terms_se <- unname(pt$se.fit)
    out$terms_names <- colnames(pt$fit)
  }
  if (lpm) out$lpmatrix <- unname(predict(b, nd, type = "lpmatrix"))
  out
}

out <- list(data = dat, newdata = nd)
out$te <- info(bam(y ~ te(x0, x1, k = c(8, 5)) + s(x2), data = dat, discrete = TRUE), terms = TRUE)
out$te_side <- info(bam(y ~ s(x0) + s(x1) + te(x0, x1), data = dat, discrete = TRUE))
out$ti <- info(bam(y ~ s(x0) + s(x1) + ti(x0, x1), data = dat, discrete = TRUE))
out$re <- info(bam(y ~ s(x0) + s(g, bs = "re"), data = dat, discrete = TRUE), terms = TRUE)
out$by <- info(bam(y ~ fac + s(x1, by = fac) + s(x2), data = dat, discrete = TRUE), terms = TRUE)
out$para <- info(bam(yp ~ fac + x3 + x4 + s(x0) + s(x1) + offset(off), family = poisson,
                     weights = wt, data = dat, discrete = TRUE), terms = TRUE, lpm = TRUE)
out$offarg <- info(bam(y ~ s(x0) + s(x1), offset = off, data = dat, discrete = TRUE))
out$ar <- info(bam(yar ~ s(x0) + s(x1), rho = 0.6, AR.start = start, data = dat, discrete = TRUE))
out$s2d <- info(bam(y ~ s(x0, x1) + s(x2), data = dat, discrete = TRUE))
out$numby <- info(bam(y ~ s(x0, by = x3) + s(x1), data = dat, discrete = TRUE))
out$binom <- info(bam(yb ~ s(x0) + s(x1) + fac, family = binomial, data = dat, discrete = TRUE))
out$disc_m <- info(bam(y ~ s(x0) + s(x1) + s(x2), data = dat, discrete = 50))
out$fs <- info(bam(y ~ s(x0, g, bs = "fs", k = 5) + s(x1), data = dat, discrete = TRUE))
out$re2 <- info(bam(y ~ s(x0) + s(g, fac, bs = "re"), data = dat, discrete = TRUE))
out$threads <- info(bam(y ~ te(x0, x1) + s(x2) + s(g, bs = "re"), data = dat, discrete = TRUE,
                        nthreads = 4))
save_fixture("bam_discrete", out, outdir)
cat("done\n")
