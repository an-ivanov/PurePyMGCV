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
