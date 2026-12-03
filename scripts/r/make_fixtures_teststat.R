## Parity fixtures for summary.gam p-value numerics (davies, psum.chisq, liu2,
## testStat, reTest, parametric term tests). Run from the repository root:
##   Rscript scripts/r/make_fixtures_teststat.R
source("scripts/r/fixture_utils.R")
fdir <- "tests/fixtures"
out <- list()

## ---------------------------------------------------------------- davies (direct C)
dav <- function(lb, nc = rep(0, length(lb)), n = rep(1, length(lb)), sigma = 0, c = 1,
                lim = 100000L, acc = 2e-5) {
  oo <- .C(mgcv:::C_davies, as.double(lb), as.double(nc), as.integer(n), as.integer(length(lb)),
           as.double(sigma), c = as.double(c), as.integer(lim), as.double(acc),
           trace = as.double(rep(0, 7)), ifault = as.integer(0))
  list(lb = lb, nc = nc, n = n, sigma = sigma, c_in = c, lim = lim, acc = acc,
       c = oo$c, trace = oo$trace, ifault = oo$ifault)
}
out$davies <- list(
  dav(c(1), c = 3.84),
  dav(c(1, 0.8, 0.3), c = 2.5),
  dav(c(2, -1, 0.5), n = c(1, 2, 3), c = 0.1),
  dav(c(2, -1, 0.5), n = c(1, 2, 3), c = 0),
  dav(c(1, 1, 1), nc = c(0.5, 1, 2), c = 7),
  dav(c(1, 0.01), c = 1e-4),
  dav(c(1, 1, 1, 1, 0.5), c = 45),
  dav(c(1, 0.5, -0.02), n = c(1, 1, 200), c = 0),
  dav(c(0.6, 0.4, -3.1 / 150), n = c(1, 1, 150), c = 0),
  dav(c(1.3, 0.7), c = 0.05),
  dav(c(5, 4, 3, 2, 1), n = c(2, 2, 1, 3, 1), sigma = 0.7, c = 25),
  dav(c(1, 1), c = 1, lim = 50L),
  dav(rep(1, 12), c = 30),
  dav(c(1e-3, 1), c = 2)
)

## ---------------------------------------------------------------- psum.chisq
ps <- function(q, lb, df = rep(1, length(lb)), nc = rep(0, length(lb)), sigz = 0, lower.tail = FALSE) {
  p <- suppressWarnings(mgcv:::psum.chisq(q, lb, df = df, nc = nc, sigz = sigz, lower.tail = lower.tail))
  list(q = q, lb = lb, df = df, nc = nc, sigz = sigz, lower_tail = lower.tail, p = as.numeric(p))
}
out$psum <- list(
  ps(c(0.5, 2, 10), 1),
  ps(c(1, 3.7, 15), c(1, 0.8, 0.3)),
  ps(c(0, 0.1, 3), c(2, -1, 0.5), df = c(1, 2, 3)),
  ps(0, c(1, 0.5, -0.2), df = c(1, 1, 50)),
  ps(c(5, 20), c(1, 1, 1), nc = c(0.5, 1, 2)),
  ps(c(30, 60), c(1, 1, 1, 1, 0.5)),
  ps(c(1, 5), c(1, 0.4), lower.tail = TRUE),
  ps(c(2, 8), c(1.6, 0.4), sigz = 0.5)
)

## ---------------------------------------------------------------- liu2
lu <- function(x, lambda, h = rep(1, length(lambda)), lower.tail = FALSE)
  list(x = x, lambda = lambda, h = h, lower_tail = lower.tail,
       p = mgcv:::liu2(x, lambda, h = h, lower.tail = lower.tail))
out$liu2 <- list(
  lu(c(-1, 0, 0.5, 3, 12), c(1, 0.5)),
  lu(c(2, 9, 30), c(3, 2, 1, 0.2), h = c(1, 2, 3, 1)),
  lu(c(0.15, 1, 4), c(1.2, 0.3), lower.tail = TRUE),
  lu(c(1, 10), c(1, 1, 1)),
  lu(c(5, 50), c(10, 0.1, 0.1, 0.1))
)

## ---------------------------------------------------------------- models
set.seed(2)
dat <- gamSim(1, n = 400, dist = "normal", scale = 2, verbose = FALSE)
dat$fac <- factor(sample(letters[1:6], 400, TRUE))
dat$fac2 <- factor(sample(LETTERS[1:4], 400, TRUE))
re_eff <- rnorm(6) * 1.5; re_eff2 <- rnorm(4)
dat$y2 <- dat$y + re_eff[as.integer(dat$fac)] + re_eff2[as.integer(dat$fac2)]
dat$x4 <- runif(400)
set.seed(3)
datp <- gamSim(1, n = 500, dist = "poisson", scale = 0.25, verbose = FALSE)
datp$fac <- factor(sample(c("u", "v", "w"), 500, TRUE))
datp$z <- runif(500)

models <- list(
  gauss_gcv = gam(y ~ s(x0) + s(x1) + s(x2) + s(x3), data = dat),
  gauss_reml_cr = gam(y ~ s(x0, bs = "cr") + s(x1, bs = "cr") + s(x2, k = 20) + s(x3, fx = TRUE, k = 5),
                      data = dat, method = "REML"),
  pois_reml = gam(y ~ s(x0, bs = "cr") + s(x1) + s(x2) + s(x3) + fac + z, family = poisson,
                  data = datp, method = "REML"),
  pois_ml_te = gam(y ~ te(x1, x2) + s(x0) + fac * z, family = poisson, data = datp, method = "ML"),
  re_model = gam(y2 ~ s(x0) + s(x2) + s(fac, bs = "re") + s(fac2, bs = "re") + s(x4, bs = "ts"),
                 data = dat, method = "REML"),
  re_model1 = gam(y2 ~ s(x2) + s(fac, bs = "re"), data = dat, method = "REML")
)

dump_model <- function(b) {
  sm <- lapply(b$smooth, function(s) list(first_para = s$first.para, last_para = s$last.para,
       S = s$S, random = isTRUE(s$random), null_space_dim = s$null.space.dim,
       fixed = isTRUE(s$fixed) || (inherits(s, "tensor.smooth") && !is.null(s$fx) && all(s$fx)),
       label = s$label))
  sb <- summary(b)
  st <- sb$s.table
  pt <- sb$p.table
  ptt <- sb$pTerms.table
  rdf <- length(b$y) - sum(b$edf)
  tests <- lapply(seq_along(b$smooth), function(i) {
    s <- b$smooth[[i]]; ind <- s$first.para:s$last.para
    X <- b$R[, ind, drop = FALSE]
    edf1i <- sum(b$edf1[ind])
    list(p = unname(b$coefficients[ind]), X = X, V = b$Vp[ind, ind, drop = FALSE],
         rank = min(ncol(X), edf1i), res_df = if (b$scale.estimated) rdf else -1)
  })
  list(coefficients = unname(b$coefficients), R = b$R, Vp = b$Vp, Ve = b$Ve, sig2 = b$sig2,
       smooths = sm, full_sp = unname(if (is.null(b$full.sp)) b$sp else b$full.sp),
       scale_estimated = b$scale.estimated, df_residual = b$df.residual, residual_df = rdf,
       nsdf = b$nsdf, assign = b$assign, edf = unname(b$edf), edf1 = unname(b$edf1),
       s_table = unname(st), s_labels = rownames(st), p_table = unname(pt), p_names = rownames(pt),
       pterms_table = if (is.null(ptt)) NULL else unname(ptt),
       pterms_labels = if (is.null(ptt)) NULL else rownames(ptt), tests = tests)
}
out$models <- lapply(models, dump_model)

## ---------------------------------------------------------------- direct testStat calls
b <- models$gauss_reml_cr
ts_direct <- list()
for (i in 1:3) {
  s <- b$smooth[[i]]; ind <- s$first.para:s$last.para
  X <- b$R[, ind, drop = FALSE]; V <- b$Vp[ind, ind]; p <- b$coefficients[ind]
  for (rk in c(0.3, 1, 1.4, 2, 2.5, 3.97, ncol(X) + 0.5)) for (ty in 0:1) for (rdf in c(-1, 387.4)) {
    r <- mgcv:::testStat(p, X, V, rk, type = ty, res.df = rdf)
    ts_direct[[length(ts_direct) + 1]] <- list(p = unname(p), X = X, V = V, rank = rk, type = ty,
                                               res_df = rdf, stat = r$stat, pval = r$pval, rank_out = r$rank)
  }
}
out$testStat_direct <- ts_direct

## ---------------------------------------------------------------- summary sub-sample (temp.seed(11))
kind <- mgcv:::temp.seed(11)
ind <- sample(1:5000, 1000, replace = FALSE)
mgcv:::temp.seed(kind)
out$subsample <- list(n = 5000, n_coef = 40, ind = ind)

save_fixture("teststat", out, fdir)
cat("done\n")
