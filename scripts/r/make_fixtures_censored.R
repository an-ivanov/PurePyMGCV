## Parity fixtures for the censored families cpois, cnorm, bcg and clog (efam.r) in gam()
## and bam() (chunked and discrete).
##   OPENBLAS_NUM_THREADS=1 Rscript scripts/r/make_fixtures_censored.R
## Responses are two column matrices; JSON cannot hold Inf, so each data set stores the
## second column as y1 (0 where infinite) and yinf (-1, 0 or 1: its sign where infinite).
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "fixture_utils.R"))
outdir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))

## PurePyMGCV's deliberate deviations, applied to mgcv for the reference values:
## 1. AIC = -2 log likelihood = sum(dev.resids) - 2 ls for cnorm, bcg and clog (mgcv 1.9-5's
##    leave out terms depending on the fit: log sd for cnorm and bcg, and all of mu for clog).
fixaic <- function(fam) {
  fam$aic <- function(y, mu, theta = NULL, wt, dev) {
    if (is.null(theta)) theta <- fam$getTheta()
    sum(fam$dev.resids(y, mu, wt, theta)) - 2 * fam$ls(y, wt, theta, 1)$ls
  }
  fam
}
## The others edit the family's source: each substitution must occur exactly n times, unless
## mgcv already has the fix (only the replacement occurs: e.g. mgcv built with the patches in
## docs/mgcv-issues/patches, which give the same values).
patch_mgcv <- function(f, subs) {
  src <- paste(deparse(f, width.cutoff = 500L,
                       control = c("keepNA", "keepInteger", "niceNames", "showAttributes", "digits17")),
               collapse = "\n")
  count <- function(s) lengths(regmatches(src, gregexpr(s, src, fixed = TRUE)))
  for (s in subs) {
    hits <- count(s$from)
    if (hits == 0 && count(s$to) > 0) next
    if (hits != s$n) stop(sprintf("'%s' occurs %d times, not %d", s$from, hits, s$n))
    src <- gsub(s$from, s$to, src, fixed = TRUE)
  }
  g <- eval(parse(text = src))
  environment(g) <- asNamespace("mgcv")
  g
}
sub1 <- function(from, to, n = 1) list(from = from, to = to, n = n)
## 2. bcg(theta = c(lambda, sigma)) with sigma > 0 fixes theta at c(lambda, log(sigma)); mgcv
##    1.9-5 stores c(lambda, log(c(lambda, sigma))) (three values) and gam() then fails.
bcg_patched <- patch_mgcv(mgcv::bcg, list(sub1("iniTheta <- c(theta[1], log(theta))",
                                               "iniTheta <- c(theta[1], log(theta[2]))")))
## 3. clog's log1pexp(x) is log(1 + e^x) for every x: mgcv 1.9-5 tests x <= 37 instead of
##    x <= -37 (three copies in clog), which leaves e^x for 33.3 < x <= 37.
clog_patched <- patch_mgcv(mgcv::clog, list(sub1("which(x <= 37)", "which(x <= -37)", 3)))
## 4. cpois uses the prior weights: mgcv 1.9-5's dev.resids, Dd, aic and ls ignore them.
## 5. cpois's Fisher weights (EDmu2) are positive: the expected 2 wt/mu for uncensored
##    observations and left censoring below 1. mgcv 1.9-5's are the observed Dmu2, 0 for zero
##    counts, so bam()'s chunked fit drops them (and never converges) and gam()'s edf and Vp
##    leave out their information.
cpois_patched <- patch_mgcv(mgcv::cpois, list(
  sub1("r$EDmu2 = r$Dmu2\n", paste0("r$EDmu2 = r$Dmu2\n        ii <- c(iu, il[y[il] < 1])\n",
                                    "        if (length(ii)) r$EDmu2[ii] <- 2 * wt[ii]/mu[ii]\n")),
  sub1("lower.tail = FALSE, log.p = TRUE)\n        d\n", "lower.tail = FALSE, log.p = TRUE)\n        d * wt\n"),
  sub1("list(Dmu = -2 * (f1 - 1), Dmu2 = -2 * (f2 - f1^2))",
       "list(Dmu = -2 * wt * (f1 - 1), Dmu2 = -2 * wt * (f2 - f1^2))"),
  sub1("r$Dmu3 <- -2 * (", "r$Dmu3 <- -2 * wt * ("),
  sub1("r$Dmu4 <- -2 * (", "r$Dmu4 <- -2 * wt * ("),
  sub1("-2 * sum(d)", "-2 * sum(d * wt)"),
  sub1("list(ls = sum(d),", "list(ls = sum(d * w),")))

cens_df <- function(y, d, cols) {
  out <- data.frame(y0 = y[, 1], y1 = ifelse(is.finite(y[, 2]), y[, 2], 0),
                    yinf = ifelse(is.finite(y[, 2]), 0, sign(y[, 2])))
  cbind(out, d[, cols, drop = FALSE])
}
fitinfo <- function(b, nd) {
  p <- predict(b, nd, se.fit = TRUE)
  pr <- predict(b, nd, type = "response", se.fit = TRUE)
  pt <- predict(b, nd, type = "terms", se.fit = TRUE)
  sm <- summary(b)
  ll <- logLik(b)
  list(coefficients = unname(coef(b)), fitted = unname(fitted(b)), linear_predictors = unname(b$linear.predictors),
       theta = unname(b$family$getTheta(TRUE)), family = b$family$family, link = b$family$link,
       sp = unname(b$sp), full_sp = if (is.null(b$full.sp)) NULL else unname(b$full.sp),
       edf = unname(b$edf), edf1 = unname(b$edf1), edf2 = if (is.null(b$edf2)) NULL else unname(b$edf2),
       sig2 = b$sig2, scale_estimated = b$scale.estimated, gcv_ubre = unname(b$gcv.ubre),
       deviance = b$deviance, null_deviance = b$null.deviance, aic = b$aic,
       Vp = unname(b$Vp), Ve = unname(b$Ve), Vc = if (is.null(b$Vc)) NULL else unname(b$Vc),
       hat = if (is.null(b$hat)) NULL else unname(b$hat), method = b$method,
       iter = if (inherits(b, "bam")) b$iter else b$outer.info$iter,
       pred_link = unname(p$fit), pred_se = unname(p$se.fit), pred_resp = unname(pr$fit),
       pred_resp_se = unname(pr$se.fit), pred_terms = unname(pt$fit), pred_terms_se = unname(pt$se.fit),
       residuals_dev = unname(residuals(b, "deviance")),
       residuals_pearson = suppressWarnings(unname(residuals(b, "pearson"))),
       residuals_working = unname(residuals(b, "working")),
       residuals_response = as.numeric(residuals(b, "response")),
       logLik = as.numeric(ll), logLik_df = attr(ll, "df"), AIC = AIC(b),
       s_table = unname(sm$s.table), p_table = unname(sm$p.table), r_sq = sm$r.sq, dev_expl = sm$dev.expl,
       dispersion = sm$dispersion, residual_df = sm$residual.df)
}
nd <- data.frame(x0 = c(.1, .5, .9, .33), x1 = c(.2, .4, .6, .8), x2 = c(.15, .5, .85, .6),
                 x3 = c(.9, .1, .5, .3), off = c(0, 0.1, -0.1, 0.05),
                 fac = factor(c("a", "b", "c", "a"), levels = c("a", "b", "c")))
out <- list(newdata = nd)
xs <- c("x0", "x1", "x2", "x3")
f <- y ~ s(x0) + s(x1) + s(x2) + s(x3)

## censored normal: Tobit regression (the ?cnorm example): left censored at 0
set.seed(3)
dat <- gamSim(1, n = 400, verbose = FALSE)
ys <- dat$y - 5
y <- cbind(ys, ys)
y[ys < 0, 2] <- -Inf
y[ys < 0, 1] <- 0
dat$y <- y
out$data_tobit <- cens_df(y, dat, xs)
out$cnorm_tobit <- fitinfo(gam(f, family = fixaic(cnorm()), data = dat, method = "REML"), nd)
out$cnorm_tobit_ml <- fitinfo(gam(f, family = fixaic(cnorm()), data = dat, method = "ML"), nd)
out$cnorm_tobit_default <- fitinfo(gam(f, family = fixaic(cnorm()), data = dat), nd)
out$cnorm_fixed <- fitinfo(gam(f, family = fixaic(cnorm(theta = 2.5)), data = dat, method = "REML"), nd)
out$cnorm_start <- fitinfo(gam(f, family = fixaic(cnorm(theta = -1)), data = dat, method = "REML"), nd)
## mgcv's own AIC for this fit (deviation 1)
b0 <- gam(f, family = cnorm(), data = dat, method = "REML")
out$cnorm_tobit_mgcv <- list(aic = b0$aic, logLik = as.numeric(logLik(b0)))

## censored normal: rounded data (interval censoring), and the same without censoring
set.seed(4)
dat <- gamSim(1, n = 400, verbose = FALSE)
yr <- round(dat$y)
y <- cbind(yr - .5, yr + .5)
dr <- dat
dr$y <- y
out$data_round <- cbind(cens_df(y, dat, xs), yv = dat$y)
out$cnorm_round <- fitinfo(gam(f, family = fixaic(cnorm()), data = dr, method = "REML"), nd)
dv <- dat
out$cnorm_vector <- fitinfo(gam(f, family = fixaic(cnorm()), data = dv, method = "REML"), nd)

## mixed censoring: uncensored, left, right and interval censored together, with weights
## and an offset; and a log link for positive data
set.seed(5)
dat <- gamSim(1, n = 400, scale = 2, verbose = FALSE)
dat$fac <- factor(sample(c("a", "b", "c"), 400, replace = TRUE))
dat$off <- runif(400, -0.3, 0.3)
yy <- dat$y + as.numeric(dat$fac) / 2
y <- cbind(yy, yy)
il <- yy < 6
y[il, 1] <- 6
y[il, 2] <- -Inf
ir <- yy > 13
y[ir, 1] <- 13
y[ir, 2] <- Inf
ii <- which(!il & !ir)[seq(1, 200, by = 3)]
y[ii, 1] <- floor(yy[ii])
y[ii, 2] <- floor(yy[ii]) + 1
dat$y <- y
wts <- rep(c(1, 2, 0.5, 1), 100)
out$data_mixed <- cens_df(y, dat, c(xs, "fac", "off"))
out$weights_mixed <- wts
out$cnorm_mixed <- fitinfo(gam(y ~ s(x0) + s(x1) + s(x2) + s(x3) + offset(off), family = fixaic(cnorm()),
                               data = dat, weights = wts, method = "REML"), nd)
out$cnorm_log <- fitinfo(gam(f, family = fixaic(cnorm(link = "log")), data = dat, method = "REML"), nd)
out$cnorm_te_by <- fitinfo(gam(y ~ fac + te(x0, x1) + s(x2, by = fac, bs = "cr") + s(x3),
                               family = fixaic(cnorm()), data = dat, method = "REML"), nd)
ba <- gam(y ~ fac + s(x0) + s(x1) + s(x2), family = fixaic(cnorm()), data = dat, method = "REML")
a1 <- anova(ba)
out$anova_single <- list(pterms = unname(a1$pTerms.table), s_table = unname(a1$s.table))
bb <- gam(y ~ fac + s(x0) + s(x2), family = fixaic(cnorm()), data = dat, method = "REML")
a2 <- anova(bb, ba, test = "Chisq")
out$anova_cmp <- list(table = unname(as.matrix(a2)), cols = colnames(a2))

## censored logistic: the same response with logistic errors
set.seed(6)
dat <- gamSim(1, n = 400, scale = 1, verbose = FALSE)
yy <- dat$f + rlogis(400, 0, 1.2)
y <- cbind(yy, yy)
il <- yy < 4
y[il, 1] <- 4
y[il, 2] <- -Inf
ir <- yy > 12
y[ir, 1] <- 12
y[ir, 2] <- Inf
ii <- which(!il & !ir)[seq(2, 200, by = 3)]
y[ii, 1] <- yy[ii] - runif(length(ii))
y[ii, 2] <- yy[ii] + runif(length(ii))
dat$y <- y
out$data_clog <- cens_df(y, dat, xs)
out$clog_mixed <- fitinfo(gam(f, family = fixaic(clog_patched()), data = dat, method = "REML"), nd)
out$clog_ml <- fitinfo(gam(f, family = fixaic(clog_patched()), data = dat, method = "ML"), nd)
out$clog_fixed <- fitinfo(gam(f, family = fixaic(clog_patched(theta = 1.2)), data = dat, method = "REML"), nd)
out$clog_start <- fitinfo(gam(f, family = fixaic(clog_patched(theta = -2)), data = dat, method = "REML"), nd)
out$clog_wt <- fitinfo(gam(f, family = fixaic(clog_patched()), data = dat, weights = wts, method = "REML"), nd)

## censored logistic with outliers 30 to 42 units below the curve: early iterations (scale near
## 1) put some 33.3 to 37 scale units below their fitted values (deviation 3; with mgcv 1.9-5's
## clog, gam() fails, "inner loop 3; can't correct step size", and discrete bam() returns a
## deviance of 2.7e16 with the scale left at 1)
set.seed(7)
dat <- gamSim(1, n = 400, scale = 1, verbose = FALSE)
yy <- dat$f + rlogis(400, 0, 1)
io <- seq(20, 400, by = 40)
yy[io] <- dat$f[io] - c(30, 32, 33, 34, 35, 36, 37, 38, 40, 42)
y <- cbind(yy, yy)
ii <- setdiff(seq(3, 400, by = 4), io)
y[ii, 1] <- yy[ii] - runif(length(ii))
y[ii, 2] <- yy[ii] + runif(length(ii))
dat$y <- y
out$data_clog_outlier <- cens_df(y, dat, xs)
out$clog_outlier <- fitinfo(gam(f, family = fixaic(clog_patched()), data = dat, method = "REML"), nd)

## censored logistic, plain logistic data with scale 20 (deviation 3: the first iterations, at
## scale 1, put observations in the faulty range; with mgcv 1.9-5's clog gam() fails and
## discrete bam() returns a deviance of 2.9e16 with the scale left at 1)
set.seed(8)
dat <- gamSim(1, n = 400, scale = 1, verbose = FALSE)
yy <- 20 * (dat$f + rlogis(400, 0, 1))
y <- cbind(yy, yy)
dat$y <- y
out$data_clog_scaled <- cens_df(y, dat, xs)
out$clog_scaled <- fitinfo(gam(f, family = fixaic(clog_patched()), data = dat, method = "REML"), nd)

## censored Poisson (the ?cpois example, smaller)
set.seed(6)
n <- 600
dat <- gamSim(1, n = n, dist = "poisson", scale = .1, verbose = FALSE)
y <- matrix(dat$y, n, ncol = 2)
m <- 90
ii <- sample(n, 3 * m)
for (i in 1:m) { ## right, left, interval...
  j <- ii[i]; if (y[j, 1] > 4.5) y[j, ] <- c(4.5, Inf)
  j <- ii[m + i]; if (y[j, 1] < 2.5) y[j, ] <- c(2.5, -Inf)
  j <- ii[2 * m + i]; if (y[j, 1] > 1.5 & y[j, 1] < 5.5) y[j, ] <- c(1.5, 5.5)
}
yv <- dat$y
dat$y <- y
out$data_cpois <- cbind(cens_df(y, dat, xs), yv = yv)
fc <- y ~ s(x0, bs = "cr") + s(x1, bs = "cr") + s(x2, bs = "cr") + s(x3, bs = "cr")
out$cpois_cens <- fitinfo(gam(fc, family = cpois_patched(), data = dat, method = "REML"), nd)
out$cpois_ml <- fitinfo(gam(fc, family = cpois_patched(), data = dat, method = "ML"), nd)
out$cpois_sqrt <- fitinfo(gam(fc, family = cpois_patched(link = "sqrt"), data = dat, method = "REML"), nd)
wts_cpois <- rep(c(1, 2, 0.5, 1), 150) ## deviation 4
out$weights_cpois <- wts_cpois
out$cpois_wt <- fitinfo(gam(fc, family = cpois_patched(), data = dat, weights = wts_cpois, method = "REML"), nd)
dv <- dat
dv$y <- yv
out$cpois_vector <- fitinfo(gam(fc, family = cpois_patched(), data = dv, method = "REML"), nd)

## Box-Cox Gaussian (the ?bcg example)
set.seed(3)
dat <- gamSim(1, n = 400, dist = "normal", scale = 1, verbose = FALSE)
dat$f <- dat$f / 4
Ey <- exp(dat$f)
scale <- .5
yv <- rgamma(Ey * 0, shape = 1 / scale, scale = Ey * scale)
dat$y <- yv
out$bcg_vector <- fitinfo(gam(f, family = fixaic(bcg()), data = dat), nd)
yb <- cbind(yv, yv)
ind <- 1:100
yb[ind, 2] <- yb[ind, 1] + runif(100) * 3
yb[51:100, 2] <- 0 ## left censored
yb[101:140, 2] <- Inf ## right censored
dat$y <- yb
out$data_bcg <- cbind(cens_df(yb, dat, xs), yv = yv)
out$bcg_cens <- fitinfo(gam(f, family = fixaic(bcg()), data = dat, method = "REML"), nd)
out$bcg_ml <- fitinfo(gam(f, family = fixaic(bcg()), data = dat, method = "ML"), nd)
out$bcg_start <- fitinfo(gam(f, family = fixaic(bcg(theta = c(0.5, -1))), data = dat, method = "REML"), nd)
out$bcg_fixed <- fitinfo(gam(f, family = fixaic(bcg_patched(theta = c(0.3, 0.9))), data = dat,
                             method = "REML"), nd)

## bam(), chunked and discrete
mk <- function(dd) { dd$y <- cbind(dd$y0, ifelse(dd$yinf == 0, dd$y1, dd$yinf * Inf)); dd }
dat <- mk(out$data_mixed)
fb <- y ~ s(x0) + s(x1) + s(x2) + s(x3)
out$bam_cnorm_chunked <- fitinfo(bam(fb, family = fixaic(cnorm()), data = dat), nd)
out$bam_cnorm_discrete <- fitinfo(bam(fb, family = fixaic(cnorm()), data = dat, discrete = TRUE), nd)
out$bam_cnorm_wt_off <- fitinfo(bam(y ~ s(x0) + s(x2) + offset(off), family = fixaic(cnorm()), data = dat,
                                    weights = wts), nd)
out$bam_cnorm_wt_off_discrete <- fitinfo(bam(y ~ s(x0) + s(x2) + offset(off), family = fixaic(cnorm()),
                                             data = dat, weights = wts, discrete = TRUE), nd)
out$bam_cnorm_chunk100 <- fitinfo(bam(fb, family = fixaic(cnorm()), data = dat, chunk.size = 100), nd)
dat <- mk(out$data_clog)
out$bam_clog_chunked <- fitinfo(bam(fb, family = fixaic(clog_patched()), data = dat), nd)
out$bam_clog_discrete <- fitinfo(bam(fb, family = fixaic(clog_patched()), data = dat, discrete = TRUE), nd)
dat <- mk(out$data_clog_outlier) ## (the chunked fit warns of possible divergence in fast.REML.fit)
out$bam_clog_outlier_discrete <- fitinfo(bam(fb, family = fixaic(clog_patched()), data = dat, discrete = TRUE),
                                         nd)
dat <- mk(out$data_clog_scaled)
out$bam_clog_scaled_discrete <- fitinfo(bam(fb, family = fixaic(clog_patched()), data = dat, discrete = TRUE),
                                        nd)
dat <- mk(out$data_cpois)
out$bam_cpois_chunked <- fitinfo(bam(fc, family = cpois_patched(), data = dat), nd)
out$bam_cpois_discrete <- fitinfo(bam(fc, family = cpois_patched(), data = dat, discrete = TRUE), nd)
out$bam_cpois_wt_chunked <- fitinfo(bam(fc, family = cpois_patched(), data = dat, weights = wts_cpois), nd)
out$bam_cpois_wt_discrete <- fitinfo(bam(fc, family = cpois_patched(), data = dat, weights = wts_cpois,
                                         discrete = TRUE), nd)
dat <- mk(out$data_bcg)
out$bam_bcg_chunked <- fitinfo(bam(fb, family = fixaic(bcg()), data = dat), nd)
out$bam_bcg_discrete <- fitinfo(bam(fb, family = fixaic(bcg()), data = dat, discrete = TRUE), nd)
save_fixture("censored", out, outdir)
cat("done\n")
