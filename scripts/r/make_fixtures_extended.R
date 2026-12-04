## Parity fixtures for gam() with extended families (gam.fit4 / gdi2): nb, ...
##   OPENBLAS_NUM_THREADS=1 Rscript scripts/r/make_fixtures_extended.R
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "fixture_utils.R"))
outdir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))
fitinfo <- function(b, nd) {
  p <- predict(b, nd, se.fit = TRUE)
  pr <- predict(b, nd, type = "response", se.fit = TRUE)
  pt <- predict(b, nd, type = "terms", se.fit = TRUE)
  sm <- summary(b)
  list(coefficients = unname(coef(b)), fitted = unname(fitted(b)), linear_predictors = unname(b$linear.predictors),
       theta = unname(b$family$getTheta(TRUE)), family = b$family$family, link = b$family$link,
       sp = unname(b$sp), full_sp = if (is.null(b$full.sp)) NULL else unname(b$full.sp),
       edf = unname(b$edf), edf1 = unname(b$edf1), edf2 = if (is.null(b$edf2)) NULL else unname(b$edf2),
       scale = b$scale, sig2 = b$sig2, gcv_ubre = unname(b$gcv.ubre), deviance = b$deviance,
       null_deviance = b$null.deviance, aic = b$aic, Vp = unname(b$Vp), Ve = unname(b$Ve),
       Vc = if (is.null(b$Vc)) NULL else unname(b$Vc), rank = b$rank, method = b$method,
       iter = if (is.null(b$outer.info)) NA else b$outer.info$iter,
       grad = if (is.null(b$outer.info)) NULL else unname(b$outer.info$grad),
       pred_link = unname(p$fit), pred_se = unname(p$se.fit), pred_resp = unname(pr$fit),
       pred_resp_se = unname(pr$se.fit), pred_terms = unname(pt$fit), pred_terms_se = unname(pt$se.fit),
       reml_scale = if (is.null(b$reml.scale)) NULL else b$reml.scale, hat = unname(b$hat),
       residuals_dev = unname(residuals(b, "deviance")), residuals_pearson = tryCatch(unname(residuals(b, "pearson")), error = function(e) NULL),
       residuals_working = unname(residuals(b, "working")), residuals_response = unname(residuals(b, "response")),
       logLik = as.numeric(logLik(b)), logLik_df = attr(logLik(b), "df"), AIC = AIC(b),
       s_table = unname(sm$s.table), p_table = unname(sm$p.table), r_sq = sm$r.sq, dev_expl = sm$dev.expl,
       dispersion = sm$dispersion, residual_df = sm$residual.df)
}

## negative binomial (the ?nb example)
set.seed(3)
dat <- gamSim(1, n = 400, dist = "poisson", scale = 0.1, verbose = FALSE)
g <- exp(dat$f / 5)
dat$y <- rnbinom(g, size = 3, mu = g)
dat$off <- runif(400, -0.2, 0.2)
nd <- data.frame(x0 = c(.1, .5, .9, .33), x1 = c(.2, .4, .6, .8), x2 = c(.15, .5, .85, .6),
                 x3 = c(.9, .1, .5, .3), off = c(0, 0.1, -0.1, 0.05))
f <- y ~ s(x0) + s(x1) + s(x2) + s(x3)
out <- list(data_nb = dat[, c("y", "x0", "x1", "x2", "x3", "off")], newdata = nd)
out$nb_reml <- fitinfo(gam(f, family = nb(), data = dat, method = "REML"), nd)
out$nb_ml <- fitinfo(gam(f, family = nb(), data = dat, method = "ML"), nd)
out$nb_default <- fitinfo(gam(f, family = nb(), data = dat), nd)
out$nb_fixed <- fitinfo(gam(f, family = nb(theta = 3), data = dat, method = "REML"), nd)
out$nb_start <- fitinfo(gam(f, family = nb(theta = -10), data = dat, method = "REML"), nd)
out$nb_sqrt <- fitinfo(gam(f, family = nb(link = "sqrt"), data = dat, method = "REML"), nd)
out$nb_wt_off <- fitinfo(gam(y ~ s(x0) + s(x2) + offset(off), family = nb(), data = dat,
                             weights = rep(c(1, 2, 0.5, 1), 100), method = "REML"), nd)

## Tweedie (the ?tw example)
set.seed(3)
dtw <- gamSim(1, n = 400, dist = "poisson", scale = 0.2, verbose = FALSE)
dtw$y <- rTweedie(exp(dtw$f), p = 1.3, phi = 0.5)
out$data_tw <- dtw[, c("y", "x0", "x1", "x2", "x3")]
out$tw_reml <- fitinfo(gam(f, family = tw(), data = dtw, method = "REML"), nd)
out$tw_ml <- fitinfo(gam(f, family = tw(), data = dtw, method = "ML"), nd)
out$tw_fixed <- fitinfo(gam(f, family = tw(theta = 1.5), data = dtw, method = "REML"), nd)
out$tw_sqrt <- fitinfo(gam(f, family = tw(link = "sqrt"), data = dtw, method = "REML"), nd)

## beta regression (the ?betar example)
set.seed(3)
dbr <- gamSim(1, n = 300, dist = "normal", scale = 0.5, verbose = FALSE)
mu <- binomial()$linkinv(dbr$f / 4 - 2)
phi <- 0.5
a <- mu * phi; b <- phi - a
dbr$y <- rbeta(300, a, b)
out$data_betar <- dbr[, c("y", "x0", "x1", "x2", "x3")]
out$betar_reml <- fitinfo(gam(f, family = betar(link = "logit"), data = dbr, method = "REML"), nd)
out$betar_ml <- fitinfo(gam(f, family = betar(link = "probit"), data = dbr, method = "ML"), nd)
out$betar_fixed <- fitinfo(gam(f, family = betar(theta = 2), data = dbr, method = "REML"), nd)

## scaled t (heavy tailed errors)
set.seed(4)
dst <- gamSim(1, n = 400, dist = "normal", scale = 1, verbose = FALSE)
dst$y <- dst$f + rt(400, df = 4) * 1.5
out$data_scat <- dst[, c("y", "x0", "x1", "x2", "x3")]
out$scat_reml <- fitinfo(gam(f, family = scat(), data = dst, method = "REML"), nd)
out$scat_ml <- fitinfo(gam(f, family = scat(), data = dst, method = "ML"), nd)
out$scat_fixed <- fitinfo(gam(f, family = scat(theta = c(5, 1.4)), data = dst, method = "REML"), nd)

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
out$zip_reml <- fitinfo(gam(f, family = ziP(), data = dzp, method = "REML"), nd)
out$zip_ml <- fitinfo(gam(f, family = ziP(), data = dzp, method = "ML"), nd)
out$zip_fixed <- fitinfo(gam(f, family = ziP(theta = c(-1.8, 0.2)), data = dzp, method = "REML"), nd)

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
out$ocat_reml <- fitinfo(gam(f, family = ocat(R = R), data = doc, method = "REML"), nd)
out$ocat_ml <- fitinfo(gam(f, family = ocat(R = R), data = doc, method = "ML"), nd)
out$ocat_fixed <- fitinfo(gam(f, family = ocat(theta = c(1, 4.5)), data = doc, method = "REML"), nd)

## other model terms with extended families: tensors, factor by, parametric factor; anova
set.seed(5)
dx <- gamSim(1, n = 500, dist = "poisson", scale = 0.15, verbose = FALSE)
dx$fac <- factor(sample(c("a", "b", "c"), 500, replace = TRUE))
dx$y <- rnbinom(500, size = 2, mu = exp(dx$f / 6 + as.numeric(dx$fac) / 4))
ndx <- data.frame(x0 = c(.1, .5, .9, .33), x1 = c(.2, .4, .6, .8), x2 = c(.15, .5, .85, .6),
                  x3 = c(.9, .1, .5, .3), fac = factor(c("a", "b", "c", "a"), levels = c("a", "b", "c")))
out$data_x <- dx[, c("y", "x0", "x1", "x2", "x3", "fac")]
out$newdata_x <- ndx
out$nb_te_by <- fitinfo(gam(y ~ fac + te(x0, x1) + s(x2, by = fac, bs = "cr") + s(x3), family = nb(),
                            data = dx, method = "REML"), ndx)
out$tw_ti <- fitinfo(gam(y ~ s(x0, bs = "cr") + ti(x1) + ti(x2) + ti(x1, x2), family = tw(), data = dtw,
                         method = "REML"), nd)
bx1 <- gam(y ~ fac + s(x0) + s(x2), family = nb(), data = dx, method = "REML")
bx2 <- gam(y ~ fac + s(x0) + s(x1) + s(x2), family = nb(), data = dx, method = "REML")
a2 <- anova(bx2)
out$anova_single <- list(pterms = unname(a2$pTerms.table), s_table = unname(a2$s.table))
acmp <- anova(bx1, bx2, test = "Chisq")
out$anova_cmp <- list(table = unname(as.matrix(acmp)), cols = colnames(acmp))
save_fixture("gam_extended", out, outdir)
cat("done\n")
