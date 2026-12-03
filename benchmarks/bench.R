## R twin of bench.py: the benchmarks behind the README Performance table (needs mgcv 1.9-5).
## Usage: OPENBLAS_NUM_THREADS=1 Rscript bench.R CASE n [nthreads]
## CASE is gam, chunked or discrete (see bench.py); run.sh runs every case in both languages.
##
## OPENBLAS_NUM_THREADS must be set, to 1 for the README comparison. OpenBLAS otherwise uses
## one thread per core, which made mgcv up to 39% slower in our runs (never faster), while
## PurePyMGCV limits its BLAS threads itself: comparing against that would flatter PurePyMGCV.
blas <- Sys.getenv("OPENBLAS_NUM_THREADS")
if (blas == "")
  stop("set OPENBLAS_NUM_THREADS, to 1 for the README comparison: ",
       "OPENBLAS_NUM_THREADS=1 Rscript bench.R CASE n [nthreads]")
suppressMessages(library(mgcv))
smooths <- "s(x0) + s(x1) + s(x2) + s(x3)"
cases <- c(gam = smooths, chunked = smooths, discrete = paste(smooths, "+ s(fac, bs = \"re\")"))
args <- commandArgs(TRUE)
if (length(args) < 2 || !args[1] %in% names(cases))
  stop("usage: Rscript bench.R gam|chunked|discrete n [nthreads]")
case <- args[1]
n <- as.integer(as.numeric(args[2]))
nt <- if (length(args) > 2) as.integer(args[3]) else 1L

here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))))
rd <- function(k) readBin(file.path(here, "out", sprintf("data_%d_%s.bin", n, k)), "double", n)
d <- data.frame(y = rd("y"), yp = rd("yp"), x0 = rd("x0"), x1 = rd("x1"), x2 = rd("x2"),
                x3 = rd("x3"), fac = factor(rd("fac")))
peak_mib <- function() {  # peak resident memory of this process (Linux reports it in KiB)
  hwm <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
  as.numeric(gsub("[^0-9]", "", hwm)) / 1024
}

cat(sprintf("R  %s n=%d nthreads=%d OPENBLAS_NUM_THREADS=%s BLAS=%s (data loaded: %.0f MiB)\n",
            case, n, nt, blas, basename(sessionInfo()$BLAS), peak_mib()))
for (fam in list(gaussian(), poisson())) {
  f <- as.formula(paste(if (fam$family == "gaussian") "y" else "yp", "~", cases[[case]]))
  t <- system.time(b <- if (case == "gam") gam(f, data = d, family = fam, method = "REML") else
    bam(f, data = d, family = fam, discrete = case == "discrete", nthreads = nt))[3]
  cat(sprintf("  %-8s %7.2f s   score %.6f   edf %.4f\n", fam$family, t, b$gcv.ubre, sum(b$edf)))
  rm(b)
}
cat(sprintf("  peak RSS %.0f MiB\n", peak_mib()))
