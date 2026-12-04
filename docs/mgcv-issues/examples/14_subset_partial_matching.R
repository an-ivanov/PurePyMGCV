## Issue 14 (code fragility, results correct): with a cluster, bam()'s worker function
## qr_up() subsets the response with arg$family$subset, a name no family defines. The
## censored families define subsety, and $ partial matching finds it, so their censoring
## survives only by accident; with options(warnPartialMatchDollar = TRUE) R warns.
## Run: OPENBLAS_NUM_THREADS=1 Rscript 14_subset_partial_matching.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

fam <- cnorm()
cat("family elements containing 'subset':", grep("subset", names(fam), value = TRUE), "\n")
cat("is.function(fam$subset):      ", is.function(fam$subset), " ($ partial matching of 'subsety')\n")
cat("is.null(fam[[\"subset\"]]):     ", is.null(fam[["subset"]]), "\n")
op <- options(warnPartialMatchDollar = TRUE)
withCallingHandlers(invisible(fam$subset), warning = function(w) {
  cat("warning:", conditionMessage(w), "\n"); invokeRestart("muffleWarning") })
options(op)
