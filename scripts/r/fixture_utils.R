## Helpers for writing PurePyMGCV parity fixtures from R mgcv.
suppressMessages(library(mgcv))
suppressMessages(library(jsonlite))
## Eigenvector-based bases (tp, ts, fs, ...) depend on BLAS rounding, which depends on the
## number of BLAS threads (an fs smooth's fit changes too). PurePyMGCV builds bases with one
## BLAS thread, so fixtures must be generated the same way.
if (Sys.getenv("OPENBLAS_NUM_THREADS") != "1")
  stop("run fixture scripts with OPENBLAS_NUM_THREADS=1, e.g. OPENBLAS_NUM_THREADS=1 Rscript make_fixtures_gam.R")
fixture_dir <- normalizePath(file.path(dirname(sys.frame(1)$ofile %||% "."), "..", "..", "tests", "fixtures"), mustWork = FALSE)
`%||%` <- function(a, b) if (is.null(a)) b else a
to_list <- function(x) {
  if (is.null(x)) return(NULL)
  if (is.factor(x)) return(list(`__factor__` = TRUE, levels = levels(x), codes = as.integer(x) - 1L, ordered = is.ordered(x)))
  if (is.matrix(x)) return(list(`__matrix__` = TRUE, dim = dim(x), data = as.numeric(x), colnames = colnames(x)))
  if (is.data.frame(x)) { out <- lapply(x, to_list); attr(out, "names") <- names(x); return(out) }
  if (is.list(x)) return(lapply(x, to_list))
  x
}
save_fixture <- function(name, obj, dir) {
  txt <- toJSON(to_list(obj), digits = I(17), auto_unbox = TRUE, null = "null", na = "null", matrix = "columnmajor")
  writeLines(txt, file.path(dir, paste0(name, ".json")))
}

## PurePyMGCV fixes some mgcv 1.9-5 bugs (docs/mgcv-issues). Fixtures that meet them take
## their reference values from mgcv with the same fixes, made by editing the deparsed source
## of mgcv's functions. Each substitution must occur exactly n times, unless mgcv already has
## the fix (only the replacement occurs: e.g. mgcv built with the patches in
## docs/mgcv-issues/patches, which give the same values).
patch_mgcv <- function(f, subs) {
  src <- paste(deparse(f, width.cutoff = 500L,
                       control = c("keepNA", "keepInteger", "niceNames", "showAttributes", "digits17")),
               collapse = "\n")
  count <- function(s) lengths(regmatches(src, gregexpr(s, src, fixed = TRUE)))
  for (s in subs) {
    hits <- count(s$from)
    if (hits == 0 && count(s$to) > 0) next
    if (hits != s$n) stop(sprintf("'%s' occurs %d times, not %d", s$from, hits, s$n))
    src <- gsub(s$from, s$to, src, fixed = TRUE)
  }
  g <- eval(parse(text = src))
  environment(g) <- asNamespace("mgcv")
  g
}
sub1 <- function(from, to, n = 1) list(from = from, to = to, n = n)
## Replaces mgcv's function `name` by its patched version wherever it is looked up: in the
## namespace (by mgcv's own functions) and, if exported, in the attached package:mgcv.
fix_mgcv <- function(name, subs) {
  g <- patch_mgcv(get(name, envir = asNamespace("mgcv")), subs)
  assignInNamespace(name, g, "mgcv")
  pkg <- as.environment("package:mgcv")
  if (exists(name, envir = pkg, inherits = FALSE)) {
    unlockBinding(name, pkg)
    assign(name, g, envir = pkg)
    lockBinding(name, pkg)
  }
  invisible(g)
}
## The bam() fixes, for every script with bam() fits:
## 08: bgam.fit's step-halving check maps fast REML's coefficients back from its
##     reparameterization (fit$rp) before computing their penalty with um$Sl's matrices.
## 10: bam() treats the scale of extended families without a scale parameter (all but tw)
##     as known, as gam() does: z and chi-squared tests, no scale parameter in logLik.
## 11: bam() stores working residuals in object$residuals, as gam() does (residuals(b,
##     "working"), partial residual plots); mgcv 1.9-5 stores deviance residuals there.
fix_mgcv_bam <- function() {
  repara <- "Sl.repara(fit$rp, fit$beta, inverse = TRUE)"
  fix_mgcv("bgam.fit", list(
    sub1("pcoef <- fit$beta\n", paste0("pcoef <- ", repara, "\n")),
    sub1('pcoef0 <- if (method == "fREML") \n                fit$beta\n',
         paste0('pcoef0 <- if (method == "fREML") \n                ', repara, "\n"))))
  fix_mgcv("bam", list(
    sub1('if (family$family %in% c("poisson", "binomial")) \n',
         paste0('if (family$family %in% c("poisson", "binomial") || ',
                '(inherits(family, "extended.family") && is.null(family[["scale"]]))) \n')),
    sub1("object$residuals <- if (is.null(family$residuals)) \n", "rsd <- if (is.null(family$residuals)) \n"),
    sub1("AR.resid(object$residuals, rho, ", "AR.resid(rsd, rho, "),
    sub1("object$deviance <- sum(object$residuals^2)",
         paste0("object$deviance <- sum(rsd^2)\n",
                "    object$residuals <- if (efam) {\n",
                "        dd <- dDeta(object$y, object$fitted.values, object$prior.weights, family$getTheta(), family, 0)\n",
                "        -dd$Deta.Deta2\n",
                "    }\n",
                "    else (object$y - object$fitted.values)/family$mu.eta(object$linear.predictors)"))))
}
