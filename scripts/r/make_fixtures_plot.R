## Parity fixtures for plot.gam plot data and anova.gam. Run from the repository root:
##   Rscript scripts/r/make_fixtures_plot.R
source("scripts/r/fixture_utils.R")
fdir <- "tests/fixtures"
pdf(NULL)

keep_pd <- function(pd) lapply(pd, function(P) {
  if (!isTRUE(P$plot.me)) return(list(plot_me = FALSE))
  ## note: P[["..."]] (exact) -- P$y would partially match P$ylab
  g <- function(nm) P[[nm, exact = TRUE]]
  list(plot_me = TRUE, x = g("x"), y = g("y"), fit = as.numeric(g("fit")),
       se = if (is.null(g("se")) || is.logical(g("se"))) NULL else as.numeric(g("se")),
       ll = if (is.null(g("ll"))) NULL else as.numeric(g("ll")[, 1]),
       ul = if (is.null(g("ul"))) NULL else as.numeric(g("ul")[, 1]),
       se_mult = g("se.mult"), clev = g("clev"), p_resid = g("p.resid"), exclude = g("exclude"),
       main = g("main"), xlab = g("xlab"), ylab = g("ylab"))
})

## --- data
set.seed(1)
dat <- gamSim(1, n = 400, dist = "normal", scale = 2, verbose = FALSE)
dat$fac <- factor(sample(letters[1:5], 400, TRUE))
dat$y3 <- dat$y + rnorm(5)[as.integer(dat$fac)]
set.seed(4)
dat2 <- gamSim(2, n = 500, scale = 0.1, verbose = FALSE)$data
set.seed(3)
datp <- gamSim(1, n = 400, dist = "poisson", scale = 0.25, verbose = FALSE)

## --- plot data
b <- gam(y ~ s(x0) + s(x1) + s(x2) + s(x3), data = dat, method = "REML")
b2 <- gam(y ~ s(x, z, k = 30), data = dat2, method = "REML")
b3 <- gam(y3 ~ s(x2) + s(fac, bs = "re"), data = dat, method = "REML")
plots <- list(
  gauss_resid = list(model = "b", pd = keep_pd(plot(b, pages = 1, residuals = TRUE))),
  gauss_swm = list(model = "b", pd = keep_pd(plot(b, pages = 1, seWithMean = TRUE))),
  gauss_n50 = list(model = "b", pd = keep_pd(plot(b, pages = 1, n = 50, se = 0.9))),
  twod = list(model = "b2", pd = keep_pd(plot(b2, pages = 1))),
  re = list(model = "b3", pd = keep_pd(plot(b3, pages = 1)))
)

## --- anova
b0 <- gam(y ~ s(x0) + s(x1) + s(x2), data = dat, method = "REML")
bs <- gam(y ~ s(x0) + s(x1) + s(x2) + s(x3) + fac, data = dat, method = "REML")
bp0 <- gam(y ~ s(x0) + s(x1), family = poisson, data = datp, method = "REML")
bp1 <- gam(y ~ s(x0) + s(x1) + s(x2), family = poisson, data = datp, method = "REML")
tab <- function(a) list(table = unname(as.matrix(a)), cols = colnames(a))
anovas <- list(
  gauss_default = c(tab(anova(b0, b)), models = list(c("b0", "b"))),
  gauss_F = c(tab(anova(b0, b, test = "F")), models = list(c("b0", "b"))),
  gauss_Chisq = c(tab(anova(b0, b, test = "Chisq")), models = list(c("b0", "b"))),
  three = c(tab(anova(b0, b, bs, test = "F")), models = list(c("b0", "b", "bs"))),
  pois_default = c(tab(anova(bp0, bp1)), models = list(c("bp0", "bp1"))),
  pois_F = c(tab(suppressWarnings(anova(bp0, bp1, test = "F"))), models = list(c("bp0", "bp1")))
)
asg <- anova(bs)
single <- list(pterms = unname(asg$pTerms.table), pterms_labels = rownames(asg$pTerms.table),
               s_table = unname(asg$s.table), s_labels = rownames(asg$s.table))

formulas <- list(b = "y ~ s(x0) + s(x1) + s(x2) + s(x3)", b2 = "y ~ s(x, z, k = 30)",
                 b3 = "y3 ~ s(x2) + s(fac, bs = 're')", b0 = "y ~ s(x0) + s(x1) + s(x2)",
                 bs = "y ~ s(x0) + s(x1) + s(x2) + s(x3) + fac",
                 bp0 = "y ~ s(x0) + s(x1)", bp1 = "y ~ s(x0) + s(x1) + s(x2)")
datasets <- list(b = "dat", b2 = "dat2", b3 = "dat", b0 = "dat", bs = "dat", bp0 = "datp", bp1 = "datp")
families <- list(b = "gaussian", b2 = "gaussian", b3 = "gaussian", b0 = "gaussian", bs = "gaussian",
                 bp0 = "poisson", bp1 = "poisson")
dev <- lapply(list(b = b, b2 = b2, b3 = b3, b0 = b0, bs = bs, bp0 = bp0, bp1 = bp1),
              function(m) list(deviance = m$deviance, edf1 = sum(m$edf1), edf2 = sum(m$edf2), sig2 = m$sig2))

save_fixture("plot_anova", list(dat = dat[, c("y", "x0", "x1", "x2", "x3", "fac", "y3")],
                                dat2 = dat2[, c("y", "x", "z")], datp = datp[, c("y", "x0", "x1", "x2", "x3")],
                                plots = plots, anovas = anovas, single = single, formulas = formulas,
                                datasets = datasets, families = families, fits = dev), fdir)
cat("done\n")
