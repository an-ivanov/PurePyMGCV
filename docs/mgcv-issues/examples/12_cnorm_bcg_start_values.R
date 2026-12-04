## Issue 12: a negative theta given to cnorm() or bcg() should be minus the initial standard
## deviation ("If supplied and negative taken as negative of initial value for standard
## deviation (not its log)", ?cnorm), but is used as the initial log standard deviation
## itself: iniTheta <- theta comes before theta <- log(-theta). clog() does it as documented.
## Run: OPENBLAS_NUM_THREADS=1 Rscript 12_cnorm_bcg_start_values.R
suppressMessages(library(mgcv))
cat("mgcv", format(packageVersion("mgcv")), "\n\n")

cat("cnorm(theta = -2)$getTheta():    ", format(cnorm(theta = -2)$getTheta()), "   documented:", format(log(2)), "\n")
cat("bcg(theta = c(1, -2))$getTheta():", format(bcg(theta = c(1, -2))$getTheta()), "   documented:", format(c(1, log(2))), "\n")
cat("clog(theta = -2)$getTheta():     ", format(clog(theta = -2)$getTheta()), "   documented:", format(log(2)), "\n")
