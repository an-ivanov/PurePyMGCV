## Parity fixture for the discrete cross-product kernels (mgcv XWXd/XWyd/Xbd/diagXVXd).
## Run: Rscript scripts/r/make_fixtures_discrete.R
suppressMessages(library(mgcv))
suppressMessages(library(jsonlite))
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
source(file.path(here, "fixture_utils.R"))
outdir <- normalizePath(file.path(here, "..", "..", "tests", "fixtures"))

set.seed(11)
n <- 400
mk <- function(m, p) matrix(runif(m * p) - 0.3, m, p)
X <- list(mk(20, 4),            # 1: singleton
          mk(30, 5), mk(15, 3),  # 2,3: tensor, qc = 1
          mk(10, 4),             # 4: singleton, 2 index cols (summation)
          mk(8, 3), mk(6, 4),    # 5,6: tensor, qc = -1 (Kronecker stz contrasts)
          mk(n, 2),              # 7: dense singleton (m == n)
          mk(7, 3), mk(9, 3),    # 8,9: tensor, 2 index cols each, no constraint
          mk(150, 20), mk(140, 18)) # 10,11: big singletons (sparse accumulation path)
m <- sapply(X, nrow)
k <- cbind(sample(1:20, n, TRUE), sample(1:30, n, TRUE), sample(1:15, n, TRUE),
           sample(1:10, n, TRUE), sample(1:10, n, TRUE),
           sample(1:8, n, TRUE), sample(1:6, n, TRUE), 1:n,
           sample(1:7, n, TRUE), sample(1:7, n, TRUE), sample(1:9, n, TRUE), sample(1:9, n, TRUE),
           sample(1:150, n, TRUE), sample(1:140, n, TRUE))
storage.mode(k) <- "integer"
ks <- rbind(c(1,2), c(2,3), c(3,4), c(4,6), c(6,7), c(7,8), c(8,9), c(9,11), c(11,13), c(13,14), c(14,15))
storage.mode(ks) <- "integer"
ts <- as.integer(c(1, 2, 4, 5, 7, 8, 10, 11)); dt <- as.integer(c(1, 2, 1, 2, 1, 2, 1, 1))
hh <- function(a) { v <- a; v[1] <- v[1] + sign(a[1]) * sqrt(sum(a^2)); v * sqrt(2) / sqrt(sum(v^2)) }
v <- list(NULL, hh(runif(15) + .1), NULL, c(2, 3, 4, 6), NULL, NULL, NULL, NULL)
qc <- as.integer(c(0, 1, 0, -1, 0, 0, 0, 0))
pc <- c(4, 14, 4, 6, 2, 9, 20, 18)
cs <- cumsum(c(0, pc))
lpip <- lapply(1:8, function(i) (cs[i] + 1):cs[i + 1])
attr(X, "lpip") <- lpip
p <- sum(pc)
w <- runif(n) + 0.2
y <- rnorm(n)
beta <- rnorm(p)
V <- crossprod(matrix(rnorm(p * p), p, p)) / p
drop <- c(3L, 30L)

rho <- 0.6; ld <- 1/sqrt(1-rho^2); sd <- -rho*ld
ar.row <- c(1, rep(1:n, rep(2, n))[-c(1, 2*n)])
ar.weight <- c(1, rep(c(sd, ld), n - 1))
ar.stop <- c(1, 1:(n - 1) * 2 + 1)

out <- list(X = X, k = k - 1L, ks = ks - 1L, ts = ts - 1L, dt = dt, v = v, qc = qc,
            lpip = lapply(lpip, function(x) x - 1L), w = w, y = y, beta = beta, V = V,
            drop = drop - 1L,
            XWX = XWXd(X, w, k, ks, ts, dt, v, qc),
            XWX_drop = XWXd(X, w, k, ks, ts, dt, v, qc, drop = drop),
            XWX_ar = XWXd(X, w, k, ks, ts, dt, v, qc, ar.stop = ar.stop, ar.row = ar.row, ar.w = ar.weight),
            XWX_lt = XWXd(X, w, k, ks, ts, dt, v, qc, lt = c(2L, 4L, 6L)),
            XWX_ltrt = XWXd(X, w, k, ks, ts, dt, v, qc, lt = c(1L, 4L), rt = c(2L, 3L, 6L)),
            XWy = XWyd(X, w, y, k, ks, ts, dt, v, qc),
            XWy_drop = XWyd(X, w, y, k, ks, ts, dt, v, qc, drop = drop),
            XWy_ar = XWyd(X, w, y, k, ks, ts, dt, v, qc, ar.stop = ar.stop, ar.row = ar.row, ar.w = ar.weight),
            XWy_lt = XWyd(X, w, y, k, ks, ts, dt, v, qc, lt = c(2L, 4L)),
            Xb = Xbd(X, beta, k, ks, ts, dt, v, qc),
            Xb_drop = Xbd(X, beta[-drop], k, ks, ts, dt, v, qc, drop = drop),
            Xb_lt = Xbd(X, beta, k, ks, ts, dt, v, qc, lt = c(2L, 4L, 6L)),
            dg = diagXVXd(X, V, k, ks, ts, dt, v, qc),
            dg_ltrt = diagXVXd(X, V, k, ks, ts, dt, v, qc, lt = c(1L, 2L), rt = c(2L, 4L)),
            ar_stop = ar.stop - 1L, ar_row = ar.row - 1L, ar_w = ar.weight)
save_fixture("discrete_kernels", out, outdir)
cat("wrote", file.path(outdir, "discrete_kernels.json"), "\n")
