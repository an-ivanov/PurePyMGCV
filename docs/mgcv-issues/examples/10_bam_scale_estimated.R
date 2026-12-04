## Issue 10: bam() marks the scale as estimated for extended families whose scale is known
## (nb, cnorm, cpois, ...): its own scale argument is -1 unless the family is poisson or
## binomial. summary() then uses t and F tests where gam() uses z and chi-squared ones, and
## logLik() counts a scale parameter. (b$scale is TRUE: issue 15.)
## Run: OPENBLAS_NUM_THREADS=1 Rscript 10_bam_scale_estimated.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

set.seed(3)
dat <- gamSim(1, n = 400, dist = "poisson", scale = 0.1, verbose = FALSE)
g0 <- exp(dat$f / 5)
dat$y <- rnbinom(g0, size = 3, mu = g0)
f <- y ~ s(x0) + s(x1) + s(x2) + s(x3)
g <- gam(f, family = nb(), data = dat, method = "REML")
b <- bam(f, family = nb(), data = dat, method = "REML")
cat("scale.estimated:            gam", g$scale.estimated, "   bam", b$scale.estimated, "\n")
cat("summary p.table test columns: gam", colnames(summary(g)$p.table)[3:4],
    "   bam", colnames(summary(b)$p.table)[3:4], "\n")
cat("logLik df:                  gam", format(attr(logLik(g), "df")), "   bam", format(attr(logLik(b), "df")), "\n")
cat("  bam's df - (sum(edf2) + n.theta):", format(attr(logLik(b), "df") - (sum(b$edf2) + b$family$n.theta)), "\n")
cat("scale: gam", format(g$scale), "   bam", format(b$scale), "\n")
cat("EXPECTED: as gam(): scale known (1), z / Chi.sq tests, no scale parameter in the df\n")
