## Parity fixtures for bam() with extended families (bgam.fit / bgam.fitd efam branches,
## estimate.theta): nb, tw, betar, scat, ziP, ocat, chunked and discrete.
##   OPENBLAS_NUM_THREADS=1 Rscript scripts/r/make_fixtures_bam_extended.R
## The data are those of make_fixtures_extended.R (same seeds and code).
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "fixture_utils.R"))
outdir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))
## mgcv with PurePyMGCV's bam() fixes (fixture_utils.R): these fits meet issue 08 (the
## step-halving check: nb_te_by_chunked), 10 (known scale: all families but tw) and 11
## (working residuals).
fix_mgcv_bam()
fitinfo <- function(b, nd) {
  p <- predict(b, nd, se.fit = TRUE)
  pr <- predict(b, nd, type = "response", se.fit = TRUE)
  pt <- predict(b, nd, type = "terms", se.fit = TRUE)
  sm <- summary(b)
  ll <- logLik(b)
  list(coefficients = unname(coef(b)), fitted = unname(fitted(b)), linear_predictors = unname(b$linear.predictors),
       theta = unname(b$family$getTheta(TRUE)), family = b$family$family,
       sp = unname(b$sp), full_sp = if (is.null(b$full.sp)) NULL else unname(b$full.sp),
       edf = unname(b$edf), edf1 = unname(b$edf1), edf2 = if (is.null(b$edf2)) NULL else unname(b$edf2),
       sig2 = b$sig2, scale_estimated = b$scale.estimated, gcv_ubre = unname(b$gcv.ubre),
       deviance = b$deviance, null_deviance = b$null.deviance, aic = b$aic,
       Vp = unname(b$Vp), Ve = unname(b$Ve), Vc = if (is.null(b$Vc)) NULL else unname(b$Vc),
       hat = if (is.null(b$hat)) NULL else unname(b$hat), method = b$method, iter = b$iter,
       pred_link = unname(p$fit), pred_se = unname(p$se.fit), pred_resp = unname(pr$fit),
       pred_resp_se = unname(pr$se.fit), pred_terms = unname(pt$fit), pred_terms_se = unname(pt$se.fit),
       residuals_dev = unname(residuals(b, "deviance")),
       residuals_pearson = tryCatch(unname(residuals(b, "pearson")), error = function(e) NULL),
       residuals_working = unname(residuals(b, "working")), residuals_response = unname(residuals(b, "response")),
       logLik = as.numeric(ll), logLik_df = attr(ll, "df"), AIC = AIC(b),
       s_table = unname(sm$s.table), p_table = unname(sm$p.table), r_sq = sm$r.sq, dev_expl = sm$dev.expl,
       dispersion = sm$dispersion, residual_df = sm$residual.df)
}
f <- y ~ s(x0) + s(x1) + s(x2) + s(x3)

## negative binomial (the ?nb example)
set.seed(3)
dat <- gamSim(1, n = 400, dist = "poisson", scale = 0.1, verbose = FALSE)
g <- exp(dat$f / 5)
dat$y <- rnbinom(g, size = 3, mu = g)
dat$off <- runif(400, -0.2, 0.2)
nd <- data.frame(x0 = c(.1, .5, .9, .33), x1 = c(.2, .4, .6, .8), x2 = c(.15, .5, .85, .6),
                 x3 = c(.9, .1, .5, .3), off = c(0, 0.1, -0.1, 0.05))
out <- list(data_nb = dat[, c("y", "x0", "x1", "x2", "x3", "off")], newdata = nd)
wts <- rep(c(1, 2, 0.5, 1), 100)
out$nb_chunked <- fitinfo(bam(f, family = nb(), data = dat), nd)
out$nb_discrete <- fitinfo(bam(f, family = nb(), data = dat, discrete = TRUE), nd)
out$nb_reml <- fitinfo(bam(f, family = nb(), data = dat, method = "REML"), nd)
out$nb_gcv <- fitinfo(bam(f, family = nb(), data = dat, method = "GCV.Cp"), nd)
out$nb_fixed <- fitinfo(bam(f, family = nb(theta = 3), data = dat), nd)
out$nb_fixed_discrete <- fitinfo(bam(f, family = nb(theta = 3), data = dat, discrete = TRUE), nd)
out$nb_sqrt <- fitinfo(bam(f, family = nb(link = "sqrt"), data = dat), nd)
out$nb_wt_off <- fitinfo(bam(y ~ s(x0) + s(x2) + offset(off), family = nb(), data = dat, weights = wts), nd)
out$nb_wt_off_discrete <- fitinfo(bam(y ~ s(x0) + s(x2) + offset(off), family = nb(), data = dat,
                                      weights = wts, discrete = TRUE), nd)
out$nb_chunk100 <- fitinfo(bam(f, family = nb(), data = dat, chunk.size = 100), nd)
out$nb_ar_discrete <- fitinfo(bam(f, family = nb(), data = dat, discrete = TRUE, rho = 0.3), nd)

## Tweedie (the ?tw example)
set.seed(3)
dtw <- gamSim(1, n = 400, dist = "poisson", scale = 0.2, verbose = FALSE)
dtw$y <- rTweedie(exp(dtw$f), p = 1.3, phi = 0.5)
out$data_tw <- dtw[, c("y", "x0", "x1", "x2", "x3")]
out$tw_chunked <- fitinfo(bam(f, family = tw(), data = dtw), nd)
out$tw_discrete <- fitinfo(bam(f, family = tw(), data = dtw, discrete = TRUE), nd)
out$tw_ml <- fitinfo(bam(f, family = tw(), data = dtw, method = "ML"), nd)

## beta regression (the ?betar example)
set.seed(3)
dbr <- gamSim(1, n = 300, dist = "normal", scale = 0.5, verbose = FALSE)
mu <- binomial()$linkinv(dbr$f / 4 - 2)
phi <- 0.5
a <- mu * phi; b <- phi - a
dbr$y <- rbeta(300, a, b)
out$data_betar <- dbr[, c("y", "x0", "x1", "x2", "x3")]
out$betar_chunked <- fitinfo(bam(f, family = betar(link = "logit"), data = dbr), nd)
out$betar_discrete <- fitinfo(bam(f, family = betar(link = "logit"), data = dbr, discrete = TRUE), nd)

## scaled t
set.seed(4)
dst <- gamSim(1, n = 400, dist = "normal", scale = 1, verbose = FALSE)
dst$y <- dst$f + rt(400, df = 4) * 1.5
out$data_scat <- dst[, c("y", "x0", "x1", "x2", "x3")]
out$scat_chunked <- fitinfo(bam(f, family = scat(), data = dst), nd)
out$scat_discrete <- fitinfo(bam(f, family = scat(), data = dst, discrete = TRUE), nd)

## zero inflated Poisson (the ?ziP example)
rzip <- function(gamma, theta = c(-2, .3)) {
  y <- gamma; n <- length(y)
  lambda <- exp(gamma)
  eta <- theta[1] + exp(theta[2]) * gamma
  p <- 1 - exp(-exp(eta))
  ind <- p > runif(n)
  y[!ind] <- 0
  np <- sum(ind)
  y[ind] <- qpois(runif(np, dpois(0, lambda[ind]), 1), lambda[ind])
  y
}
set.seed(1)
dzp <- gamSim(1, n = 400, verbose = FALSE)
dzp$y <- rzip(dzp$f / 4 - 1)
out$data_zip <- dzp[, c("y", "x0", "x1", "x2", "x3")]
out$zip_chunked <- fitinfo(bam(f, family = ziP(), data = dzp), nd)
out$zip_discrete <- fitinfo(bam(f, family = ziP(), data = dzp, discrete = TRUE), nd)

## ordered categorical (the ?ocat example)
set.seed(3)
doc <- gamSim(1, n = 400, verbose = FALSE)
doc$f <- doc$f - mean(doc$f)
alpha <- c(-Inf, -1, 0, 5, Inf)
R <- length(alpha) - 1
y <- doc$f
u <- runif(400)
u <- doc$f + log(u / (1 - u))
for (i in 1:R) y[u > alpha[i] & u <= alpha[i + 1]] <- i
doc$y <- y
out$data_ocat <- doc[, c("y", "x0", "x1", "x2", "x3")]
out$ocat_chunked <- fitinfo(bam(f, family = ocat(R = R), data = doc), nd)
out$ocat_discrete <- fitinfo(bam(f, family = ocat(R = R), data = doc, discrete = TRUE), nd)

## tensors, factor by, parametric factor; anova
set.seed(5)
dx <- gamSim(1, n = 500, dist = "poisson", scale = 0.15, verbose = FALSE)
dx$fac <- factor(sample(c("a", "b", "c"), 500, replace = TRUE))
dx$y <- rnbinom(500, size = 2, mu = exp(dx$f / 6 + as.numeric(dx$fac) / 4))
ndx <- data.frame(x0 = c(.1, .5, .9, .33), x1 = c(.2, .4, .6, .8), x2 = c(.15, .5, .85, .6),
                  x3 = c(.9, .1, .5, .3), fac = factor(c("a", "b", "c", "a"), levels = c("a", "b", "c")))
out$data_x <- dx[, c("y", "x0", "x1", "x2", "x3", "fac")]
out$newdata_x <- ndx
fx <- y ~ fac + te(x0, x1) + s(x2, by = fac, bs = "cr") + s(x3)
out$nb_te_by_chunked <- fitinfo(bam(fx, family = nb(), data = dx), ndx)
out$nb_te_by_discrete <- fitinfo(bam(fx, family = nb(), data = dx, discrete = TRUE), ndx)
bp <- bam(fx, family = poisson(), data = dx)  ## issue 08 for a non-extended family
out$pois_te_by_chunked <- list(iter = bp$iter, coefficients = unname(coef(bp)), sp = unname(bp$sp),
                               fitted = unname(fitted(bp)), edf = unname(bp$edf), deviance = bp$deviance)
bx <- bam(y ~ fac + s(x0) + s(x1) + s(x2), family = nb(), data = dx)
a2 <- anova(bx)
out$anova_single <- list(pterms = unname(a2$pTerms.table), s_table = unname(a2$s.table))

## mgcv 1.9-5 takes the scale from theta[n.theta+1] after estimate.theta, so with a fixed
## Tweedie p (n.theta = 0) it uses p's own parameter: phi = (p-a)/(b-p), never estimated.
## PurePyMGCV uses the estimated log scale (appended last by estimate.theta); its reference
## values come from mgcv with that one index changed.
out$tw_fixed_mgcv_sig2 <- bam(f, family = tw(theta = 1.3), data = dtw)$sig2  ## unpatched: 0.29/0.69
last_theta <- function(n) list(sub1("theta[family$n.theta + 1]", "theta[length(theta)]", n))
fix_mgcv("bgam.fit", last_theta(2))
fix_mgcv("bgam.fitd", last_theta(1))
out$tw_fixed_chunked <- fitinfo(bam(f, family = tw(theta = 1.3), data = dtw), nd)
out$tw_fixed_discrete <- fitinfo(bam(f, family = tw(theta = 1.3), data = dtw, discrete = TRUE), nd)
save_fixture("bam_extended", out, outdir)
cat("done\n")
