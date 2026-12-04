## Issue 08: bgam.fit's step-halving check (chunked bam(), method "fREML", non-Gaussian
## families) computes the penalty b'Sb from fast.REML.fit's coefficients, which are in its
## internal reparameterization (fit$rp), with the penalties of um$Sl, which are not. For
## blocks with several penalties (te) the penalty it uses is not that of the coefficients.
## Run: OPENBLAS_NUM_THREADS=1 Rscript 08_bam_step_check_parameterization.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

## Instrument bgam.fit: after it computes the penalty for the step check, also print the
## penalty of the same coefficients mapped back by Sl.repara(fit$rp, ., inverse = TRUE)
## (as Sl.postproc does).
src <- deparse(mgcv:::bgam.fit, width.cutoff = 500L,
               control = c("keepNA", "keepInteger", "niceNames", "showAttributes", "digits17"))
i <- grep("Sb <- Sl.Sb(um$Sl, rho = log(object$full.sp), pcoef)", src, fixed = TRUE)
stopifnot(length(i) == 1)
src[i] <- paste0(src[i], "; { pc <- Sl.repara(fit$rp, fit$beta, inverse = TRUE); ",
                 "cat(sprintf(\"  iter %2d: penalty used %12.6g   penalty of these coefficients %12.6g\\n\", ",
                 "iter, sum(pcoef * Sb), sum(pc * Sl.Sb(um$Sl, rho = log(object$full.sp), pc)))) }")
g <- eval(parse(text = src))
environment(g) <- asNamespace("mgcv")
assignInNamespace("bgam.fit", g, "mgcv")

set.seed(5)
dat <- gamSim(1, n = 500, dist = "poisson", scale = 0.15, verbose = FALSE)
dat$fac <- factor(sample(c("a", "b", "c"), 500, replace = TRUE))
dat$y <- rnbinom(500, size = 2, mu = exp(dat$f / 6 + as.numeric(dat$fac) / 4))
cat("y ~ fac + te(x0, x1) + s(x2, by = fac) + s(x3), nb(): te has two penalties\n")
b1 <- bam(y ~ fac + te(x0, x1) + s(x2, by = fac, bs = "cr") + s(x3), family = nb(), data = dat)
cat("the same with poisson():\n")
b2 <- bam(y ~ fac + te(x0, x1) + s(x2, by = fac, bs = "cr") + s(x3), family = poisson(), data = dat)
cat("y ~ fac + s(x0) + s(x1) + s(x2, by = fac) + s(x3), nb(): one penalty per block\n")
b3 <- bam(y ~ fac + s(x0) + s(x1) + s(x2, by = fac, bs = "cr") + s(x3), family = nb(), data = dat)
cat("\nEXPECTED: the two columns agree (as for single-penalty blocks, and for tensors whenever\n",
    "fast REML's stabilizing rotation of the tensor block happens to be the identity)\n")
cat("iterations:", b1$iter, b2$iter, b3$iter, "\n")
