## Parity fixtures for purepymgcv.fitting.magic (mgcv::magic, magic.post.proc,
## initial.sp, single.sp). Run with the mgcv-ref R environment:
##   Rscript scripts/r/make_fixtures_magic.R
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(here, "fixture_utils.R"))
outdir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))

set.seed(2)
dat <- gamSim(1, n = 200, dist = "normal", scale = 2, verbose = FALSE)
G <- gam(y ~ s(x0) + s(x1) + s(x2) + s(x3), data = dat, fit = FALSE)
G1 <- gam(y ~ s(x2, k = 12), data = dat, fit = FALSE)

designs <- list()
run <- function(name, design, sp, rank = NULL, L = NULL, lsp0 = NULL, H = NULL, C = NULL,
                w = NULL, gamma = 1, scale = 1, gcv = TRUE, ridge = NULL,
                control = list(tol = 1e-7, step.half = 15, rank.tol = .Machine$double.eps^0.5),
                post = FALSE) {
  D <- designs[[design]]; y <- D$y; X <- D$X; S <- D$S; off <- D$off
  m <- magic(y, X, sp, S, off, L = L, lsp0 = lsp0, rank = rank, H = H, C = C, w = w,
             gamma = gamma, scale = scale, gcv = gcv, ridge.parameter = ridge, control = control)
  inp <- list(design = design, sp = sp, rank = rank, L = L, lsp0 = lsp0, H = H, C = C,
              w = w, gamma = gamma, scale = scale, gcv = gcv, ridge = ridge, control = control)
  out <- list(b = m$b, scale = m$scale, score = m$score, sp = m$sp, sp_full = m$sp.full, R = m$R,
              Vr = m$rV %*% t(m$rV), rank = m$gcv.info$rank, full_rank = m$gcv.info$full.rank,
              fully_converged = m$gcv.info$fully.converged, hess_pos_def = m$gcv.info$hess.pos.def,
              iter = m$gcv.info$iter, score_calls = m$gcv.info$score.calls,
              rms_grad = m$gcv.info$rms.grad)
  if (post) {
    ww <- if (is.null(w)) NULL else w^2
    pp <- mgcv:::magic.post.proc(X, m, w = ww)
    out$post <- list(Ve = pp$Ve, Vb = pp$Vb, hat = pp$hat, edf = pp$edf, edf1 = pp$edf1, F = pp$F)
  }
  list(input = inp, output = out)
}

designs$G <- list(y = G$y, X = G$X, S = G$S, off = G$off)
designs$G1 <- list(y = G1$y, X = G1$X, S = G1$S, off = G1$off)
cases <- list()
ns <- length(G$S)
cases$gcv4 <- run("gcv4", "G", rep(-1, ns), rank = G$rank,
                  C = matrix(0, 0, ncol(G$X)), post = TRUE)
cases$ubre4 <- run("ubre4", "G", rep(-1, ns), rank = G$rank, scale = 4,
                   gcv = FALSE, post = TRUE)
cases$single <- run("single", "G1", -1, rank = G1$rank, post = TRUE)
set.seed(7)
w <- sqrt(runif(nrow(G$X)) + 0.5)
cases$weights <- run("weights", "G", rep(-1, ns), rank = G$rank, w = w, post = TRUE)
L <- matrix(c(1, 1, 0, 0, 0, 0, 1, 1), 4, 2)
cases$Lmat <- run("Lmat", "G", c(-1, -1), rank = G$rank, L = L, lsp0 = c(0, 0.5, 0, -0.5))
cases$supplied <- run("supplied", "G", c(1, 10, 0.1, 5), rank = G$rank)
set.seed(9)
Cm <- matrix(runif(ncol(G$X)), 1, ncol(G$X))
cases$constr <- run("constr", "G", rep(-1, ns), rank = G$rank, C = Cm)
cases$svdroot <- run("svdroot", "G", rep(-1, ns), rank = NULL)
cases$ridgeH <- run("ridgeH", "G", rep(-1, ns), rank = G$rank,
                    H = diag(c(rep(0, 1), rep(0.01, ncol(G$X) - 1))), ridge = 1e-3)
cases$gamma <- run("gamma", "G", rep(-1, ns), rank = G$rank, gamma = 1.4)
## over-parameterized: p > n
set.seed(3)
d2 <- gamSim(1, n = 30, dist = "normal", scale = 1, verbose = FALSE)
G2 <- gam(y ~ s(x0, k = 20) + s(x2, k = 20), data = d2, fit = FALSE)
designs$G2 <- list(y = G2$y, X = G2$X, S = G2$S, off = G2$off)
cases$overp <- run("overp", "G2", rep(-1, length(G2$S)), rank = G2$rank)
## rank deficient model matrix (duplicated covariate effect)
designs$G3 <- list(y = G$y, X = cbind(G$X, G$X[, 2]), S = G$S, off = G$off)
cases$rankdef <- run("rankdef", "G3", rep(-1, ns), rank = G$rank)

isp <- list(
            def = mgcv:::initial.sp(G$X, G$S, G$off),
            exp = mgcv:::initial.sp(G$X, G$S, G$off, expensive = TRUE),
            XX = mgcv:::initial.sp(crossprod(G$X), G$S, G$off, XX = TRUE))
St <- matrix(0, ncol(G$X), ncol(G$X))
for (i in 1:ns) { ii <- G$off[i]:(G$off[i] + ncol(G$S[[i]]) - 1); St[ii, ii] <- St[ii, ii] + G$S[[i]] }
isp$single <- mgcv:::single.sp(G$X, St)
isp$St <- St

save_fixture("magic", list(designs = designs, cases = cases, initial_sp = isp), outdir)
cat("magic fixtures written\n")
