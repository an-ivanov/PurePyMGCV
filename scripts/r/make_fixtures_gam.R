## Parity fixtures for gam(): gamSim examples x families x methods.
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "fixture_utils.R"))
outdir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))
fitinfo <- function(b, nd) {
  p <- predict(b, nd, se.fit = TRUE)
  pr <- predict(b, nd, type = "response")
  pt <- predict(b, nd, type = "terms", se.fit = TRUE)
  list(coefficients = unname(coef(b)), fitted = unname(fitted(b)), linear_predictors = unname(b$linear.predictors),
       sp = unname(b$sp), full_sp = unname(b$full.sp), edf = unname(b$edf), edf1 = unname(b$edf1),
       edf2 = if (is.null(b$edf2)) NULL else unname(b$edf2), scale = b$scale, sig2 = b$sig2,
       gcv_ubre = unname(b$gcv.ubre), deviance = b$deviance, null_deviance = b$null.deviance,
       aic = b$aic, Vp = unname(b$Vp), Ve = unname(b$Ve), Vc = if (is.null(b$Vc)) NULL else unname(b$Vc),
       rank = b$rank, method = b$method, iter = if (is.null(b$outer.info)) NA else b$outer.info$iter,
       pred_link = unname(p$fit), pred_se = unname(p$se.fit), pred_resp = unname(pr),
       pred_terms = unname(pt$fit), pred_terms_se = unname(pt$se.fit),
       reml_scale = if (is.null(b$reml.scale)) NULL else b$reml.scale, hat = unname(b$hat),
       residuals_dev = unname(residuals(b, "deviance")), logLik = as.numeric(logLik(b)), AIC = AIC(b),
       s_table = unname(summary(b)$s.table), p_table = unname(summary(b)$p.table),
       r_sq = summary(b)$r.sq, dev_expl = summary(b)$dev.expl)
}
set.seed(2)
dg <- gamSim(1, n = 400, dist = "normal", scale = 2, verbose = FALSE)
dp <- gamSim(1, n = 400, dist = "poisson", scale = .25, verbose = FALSE)
db <- gamSim(1, n = 400, dist = "binary", scale = .33, verbose = FALSE)
nd <- data.frame(x0 = c(.1, .5, .9, .33), x1 = c(.2, .4, .6, .8), x2 = c(.15, .5, .85, .6), x3 = c(.9, .1, .5, .3))
f <- y ~ s(x0) + s(x1) + s(x2) + s(x3)
fc <- y ~ s(x0, bs = "cr") + s(x1, bs = "cr") + s(x2, bs = "cr") + s(x3, bs = "cr")
out <- list(data_gauss = dg[, c("y","x0","x1","x2","x3")], data_pois = dp[, c("y","x0","x1","x2","x3")],
            data_bin = db[, c("y","x0","x1","x2","x3")], newdata = nd)
out$gauss_reml <- fitinfo(gam(f, data = dg, method = "REML"), nd)
out$gauss_ml <- fitinfo(gam(f, data = dg, method = "ML"), nd)
out$gauss_gcv <- fitinfo(gam(f, data = dg), nd)
out$gauss_cr_reml <- fitinfo(gam(fc, data = dg, method = "REML"), nd)
out$pois_reml <- fitinfo(gam(f, data = dp, family = poisson, method = "REML"), nd)
out$pois_ubre <- fitinfo(gam(f, data = dp, family = poisson), nd)
out$bin_reml <- fitinfo(gam(f, data = db, family = binomial, method = "REML"), nd)
out$bin_ubre <- fitinfo(gam(f, data = db, family = binomial), nd)
out$gauss_preml <- fitinfo(gam(f, data = dg, method = "P-REML"), nd)
out$gamma_reml <- fitinfo(gam(f, data = transform(dg, y = exp(y/4)), family = Gamma(link = "log"), method = "REML"), nd)
out$gamma_gcv <- fitinfo(gam(f, data = transform(dg, y = exp(y/4)), family = Gamma(link = "log")), nd)
out$pois_gacv <- fitinfo(gam(f, data = dp, family = poisson, method = "GACV.Cp"), nd)
out$gauss_gacv <- fitinfo(gam(f, data = dg, method = "GACV.Cp"), nd)
save_fixture("gam_gamsim1", out, outdir)
cat("done\n")

## paraPen and other gam options
set.seed(11)
d2 <- gamSim(1, n = 300, dist = "normal", scale = 2, verbose = FALSE)
d2$fac <- factor(sample(c("a","b","c","d"), 300, replace = TRUE))
nd2 <- data.frame(x0 = c(.1, .5), x1 = c(.2, .4), x2 = c(.15, .5), x3 = c(.9, .1), fac = factor(c("a","c"), levels=c("a","b","c","d")))
op <- list(data_opts = d2[, c("y","x0","x1","x2","x3","fac")], newdata = nd2)
op$parapen <- fitinfo(gam(y ~ fac + s(x0) + s(x2), data = d2, method = "REML", paraPen = list(fac = list(diag(3)))), nd2)
op$select <- fitinfo(gam(y ~ s(x0) + s(x1) + s(x2) + s(x3), data = d2, method = "REML", select = TRUE), nd2)
op$fixsp <- fitinfo(gam(y ~ s(x0) + s(x2), data = d2, sp = c(0.5, -1), method = "REML"), nd2)
op$idlink <- fitinfo(gam(y ~ s(x0, id = 1) + s(x1, id = 1) + s(x2), data = d2, method = "REML"), nd2)
op$facby <- fitinfo(gam(y ~ fac + s(x2, by = fac, bs = "cr"), data = d2, method = "REML"), nd2)
op$weights <- fitinfo(gam(y ~ s(x0) + s(x2), data = d2, weights = rep(c(1, 2, 0.5), 100), method = "REML"), nd2)
op$offset <- fitinfo(gam(y ~ s(x0) + s(x2) + offset(x3), data = d2, method = "GCV.Cp"), nd2)
op$knots <- fitinfo(gam(y ~ s(x2, bs = "cr", k = 6), knots = list(x2 = c(0, .1, .3, .5, .8, 1)), data = d2), nd2)
save_fixture("gam_options", op, outdir)
