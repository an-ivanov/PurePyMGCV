## Parity fixtures for fitting/fast_reml.py (mgcv fast-REML.r: Sl.setup, ldetS, Sl.fitChol,
## fast.REML.fit, Sl.postproc).
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "fixture_utils.R"))
outdir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))
set.seed(7)
dat <- gamSim(1, n = 300, dist = "normal", scale = 2, verbose = FALSE)
dat$fac <- factor(sample(c("a", "b", "c"), nrow(dat), replace = TRUE))
dat$y <- dat$y + c(a = 0, b = 1, c = -1)[as.character(dat$fac)]

blk_info <- function(Sl) {
  out <- lapply(Sl, function(b) list(start = b$start, stop = b$stop, rank = b$rank, repara = b$repara,
                                     ind = b$ind, D = b$D, Di = b$Di, S = b$S, rS = b$rS, ldet = b$ldet,
                                     lambda = b$lambda, nS = length(b$S), Ddiag = !is.matrix(b$D)))
  list(blocks = out, E = attr(Sl, "E"), S = attr(Sl, "S"), lambda = attr(Sl, "lambda"))
}

case <- function(f, select = FALSE) {
  G <- gam(f, data = dat, fit = FALSE, select = select)
  Sl <- mgcv:::Sl.setup(G)
  um <- mgcv:::Sl.Xprep(Sl, G$X)
  lsp0 <- log(mgcv:::initial.sp(G$X, G$S, G$off))
  log.phi <- log(var(G$y) * .05)
  fit <- mgcv:::fast.REML.fit(um$Sl, um$X, G$y, rho = lsp0, L = G$L, rho.0 = G$lsp0, log.phi = log.phi,
                              phi.fixed = FALSE, rss.extra = 0, nobs = G$n, Mp = um$Mp, gamma = 1)
  res <- mgcv:::Sl.postproc(Sl, fit, um$undrop, G$X, cov = TRUE, scale = -1, L = G$L)
  nfull <- length(lsp0)
  ld1 <- mgcv:::ldetS(um$Sl, rho = lsp0 + 0.3, fixed = rep(FALSE, nfull), np = ncol(um$X), root = TRUE)
  ld2 <- mgcv:::ldetS(um$Sl, rho = lsp0 - 0.2, fixed = rep(FALSE, nfull), np = ncol(um$X), root = FALSE, repara = FALSE)
  XX <- mgcv:::Sl.initial.repara(Sl, crossprod(G$X), inverse = FALSE, both.sides = TRUE, cov = FALSE)
  fv <- mgcv:::Sl.initial.repara(Sl, drop(t(G$X) %*% G$y), inverse = FALSE, both.sides = TRUE, cov = FALSE)
  rhow <- if (is.null(G$L)) lsp0 else as.numeric(coef(lm(lsp0 ~ G$L - 1 + offset(G$lsp0))))
  fc <- mgcv:::Sl.fitChol(Sl, XX, fv, rho = rhow + 0.1, yy = sum(G$y^2), L = G$L, rho0 = G$lsp0,
                          log.phi = log.phi, phi.fixed = FALSE, nobs = G$n, Mp = um$Mp, tol = 0, gamma = 1)
  fc_fixed <- mgcv:::Sl.fitChol(Sl, XX, fv, rho = rhow - 0.1, yy = sum(G$y^2), L = G$L, rho0 = G$lsp0,
                                log.phi = log.phi, phi.fixed = TRUE, nobs = G$n, Mp = um$Mp, tol = 0, gamma = 1)
  ## Cholesky based setup (singleStrans/iniStrans/ldetSt) and helper products
  Slc <- mgcv:::Sl.setup(G, cholesky = TRUE)
  umc <- mgcv:::Sl.Xprep(Slc, G$X)
  ldc1 <- mgcv:::ldetS(umc$Sl, rho = lsp0 + 0.3, fixed = rep(FALSE, nfull), np = ncol(umc$X), root = TRUE)
  ldc2 <- mgcv:::ldetS(umc$Sl, rho = lsp0 - 0.2, fixed = rep(FALSE, nfull), np = ncol(umc$X), root = FALSE, repara = FALSE)
  fcc <- mgcv:::Sl.fitChol(Slc, mgcv:::Sl.initial.repara(Slc, crossprod(G$X), inverse = FALSE, both.sides = TRUE, cov = FALSE),
                           mgcv:::Sl.initial.repara(Slc, drop(t(G$X) %*% G$y), inverse = FALSE, both.sides = TRUE, cov = FALSE),
                           rho = rhow + 0.1, yy = sum(G$y^2), L = G$L, rho0 = G$lsp0, log.phi = log.phi,
                           phi.fixed = FALSE, nobs = G$n, Mp = umc$Mp, tol = 0, gamma = 1)
  ldS <- mgcv:::ldetS(um$Sl, rho = lsp0, fixed = rep(FALSE, nfull), np = ncol(um$X), root = TRUE)
  b0 <- seq(-1, 1, length = ncol(um$X))
  extra <- list(Sb = mgcv:::Sl.Sb(um$Sl, lsp0, b0), rSb = mgcv:::Sl.rSb(um$Sl, lsp0, b0),
                mult2 = mgcv:::Sl.mult(ldS$Sl, diag(ncol(um$X))[, 1:3], k = 2, full = TRUE),
                mult0 = mgcv:::Sl.mult(ldS$Sl, b0, k = 0))
  chol <- list(Sl = blk_info(Slc), Xprep = list(X = umc$X, rank = umc$rank, Mp = umc$Mp, undrop = umc$undrop),
               ld1 = list(ldetS = ldc1$ldetS, ldet1 = ldc1$ldet1, ldet2 = ldc1$ldet2, E = ldc1$E),
               ld2 = list(ldetS = ldc2$ldetS, ldet1 = ldc2$ldet1, ldet2 = ldc2$ldet2),
               fc = list(beta = fcc$beta, grad = fcc$grad, hess = fcc$hess, ldetS = fcc$ldetS, ldetXXS = fcc$ldetXXS))
  sm <- lapply(G$smooth, function(s) list(S = s$S, first_para = s$first.para, last_para = s$last.para,
                                          rank = s$rank, fixed = isTRUE(s$fixed), repara = if (is.null(s$repara)) TRUE else s$repara,
                                          label = s$label))
  list(formula = deparse(f), select = select,
       G = list(X = G$X, y = G$y, n = G$n, S = G$S, off = G$off, rank = G$rank, L = G$L, lsp0 = G$lsp0,
                smooth = sm, nsdf = G$nsdf),
       Sl = blk_info(Sl), Xprep = list(X = um$X, undrop = um$undrop, rank = um$rank, Mp = um$Mp, Sl = blk_info(um$Sl)),
       lsp0 = lsp0, log_phi = log.phi, rhow = rhow,
       fit = list(rho = fit$rho, rho_full = fit$rho.full, reml = fit$reml, beta = fit$beta, iter = fit$iter,
                  conv = fit$conv, grad = fit$outer.info$grad, hess = fit$outer.info$hess, PP = fit$PP,
                  rss = fit$rss, d1b = fit$d1b, reml_pen = fit$reml.pen),
       post = list(beta = res$beta, Vp = res$Vp, Vc = res$Vc, Ve = res$Ve, edf = res$edf, edf1 = res$edf1,
                   edf2 = res$edf2, hat = res$hat),
       ld1 = list(ldetS = ld1$ldetS, ldet1 = ld1$ldet1, ldet2 = ld1$ldet2, E = ld1$E),
       ld2 = list(ldetS = ld2$ldetS, ldet1 = ld2$ldet1, ldet2 = ld2$ldet2),
       XX = XX, f = fv,
       fc = list(beta = fc$beta, grad = fc$grad, step = fc$step, hess = fc$hess, ldetS = fc$ldetS,
                 ldetXXS = fc$ldetXXS, PP = fc$PP, rank = fc$rank, db = fc$db),
       chol = chol, extra = extra,
       fc_fixed = list(beta = fc_fixed$beta, grad = fc_fixed$grad, step = fc_fixed$step, hess = fc_fixed$hess,
                       ldetS = fc_fixed$ldetS, ldetXXS = fc_fixed$ldetXXS))
}

out <- list(data = dat[, c("y", "x0", "x1", "x2", "x3", "fac")])
out$tp4 <- case(y ~ s(x0) + s(x1) + s(x2) + s(x3))
out$cr_tp_fac <- case(y ~ s(x0, bs = "cr") + s(x1) + fac)
out$te <- case(y ~ te(x0, x1) + s(x2))
out$select <- case(y ~ s(x0) + s(x1), select = TRUE)
out$re <- case(y ~ s(x0) + s(fac, bs = "re"))
out$id <- case(y ~ s(x0) + s(x1, id = 1) + s(x2, id = 1))
save_fixture("fast_reml", out, outdir)
cat("done\n")
