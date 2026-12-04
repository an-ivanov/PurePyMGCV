"""Write the proposed fixes for mgcv 1.9-5 to patches/: one unified diff per issue, each against
the pristine sources so that it applies alone, and mgcv-1.9-5-fixes.diff with all of them.
Optionally also write the patched source tree, from which the patched mgcv used for
output-patched/ is built. Standard library only.

    python3 make_patches.py [--src MGCV_SOURCE] [--tree NEW_DIR]

MGCV_SOURCE is the unpacked CRAN source of mgcv 1.9-5 (the mgcv/ directory of
mgcv_1.9-5.tar.gz; default ../../reference/mgcv-1.9-5). Then, with --tree:
R CMD INSTALL --library=LIB NEW_DIR, and ./run_examples.sh LIB.

Each fix is a list of exact text substitutions, each checked to match the expected number of
times, so a fix that no longer fits the sources fails loudly. Two pairs of fixes touch the same
code: 05 replaces clog's aic(), which holds one of the four copies of log1pexp() that 06 fixes,
and 07 changes the line of cpois's Dd() after which 16 inserts its lines (after 07 they use the
weights). The combined diff applies the fixes in turn, so it is not the concatenation of the
single ones: change a fix here and rerun, rather than editing the diffs by hand.
"""

import argparse
import difflib
import pathlib
import re
import shutil
import sys

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE / "patches"
FILES = ("R/bam.r", "R/mgcv.r", "R/efam.r", "src/gdi.c")


def read(path):
    with open(path, encoding="utf-8", newline="") as f:
        return f.read()


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="") as f:
        f.write(text)


def region(text, start_pat, end_pat):
    s = text.index(start_pat)
    return s, text.index(end_pat, s)


def sub_once(text, old, new, within=None):
    """Replace old, which must occur exactly once (in text[start_pat:end_pat] if within)."""
    lo, hi = (0, len(text)) if within is None else region(text, *within)
    seg = text[lo:hi]
    n = seg.count(old)
    if n != 1:
        raise ValueError(f"{old[:60]!r} occurs {n} times, not once")
    return text[:lo] + seg.replace(old, new) + text[hi:]


def sub_all(text, old, new, counts):
    """Replace every occurrence of old; their number must be one of counts."""
    n = text.count(old)
    if n not in counts:
        raise ValueError(f"{old[:60]!r} occurs {n} times, not {counts}")
    return text.replace(old, new)


def sub_re(text, pat, repl):
    """Replace the single match of the regular expression pat."""
    new, n = re.subn(pat, repl, text)
    if n != 1:
        raise ValueError(f"{pat!r} matches {n} times, not once")
    return new


AIC = """{ind}aic <- function(y, mu, theta=NULL, wt, dev) {{ ## {fam} AIC
{ind}  ## -2 log likelihood: the deviance less twice the saturated log likelihood
{ind}  if (is.null(theta)) theta <- getTheta()
{ind}  sum(dev.resids(y,mu,wt,theta)) - 2*ls(y,wt,theta,1)$ls
{ind}}} ## AIC {fam}
"""


# Each pNN() returns {source file: function from its text to the fixed text}.

def p01():  # bam.r: discrete lpip offset
    return {"R/bam.r": lambda t: sub_once(
        t, "lp0 <- G$smooth[[i]]$first.para -1  ## offset for start of coeffs for this sub block",
        "lp0 <- G$smooth[[i]]$first.para - 1 + length(drop) ## offset for start of coeffs for this sub block\n"
        "        ## (in the coefficient vector before the deletions in 'drop')")}


def p02():  # mgcv.r: gam.side with a numeric (sweep and drop) C
    return {"R/mgcv.r": lambda t: sub_once(
        t, "if (!is.null(sm[[i]]$C)) sm[[i]]$C <- sm[[i]]$C[,-ind,drop=FALSE]",
        "if (is.matrix(sm[[i]]$C)) sm[[i]]$C <- sm[[i]]$C[,-ind,drop=FALSE] ## not 'sweep and drop' C = 0")}


def p03():  # bam.r: the estimated scale is the last element of estimate.theta's result
    def fix(t):
        for ctx in ("lsp0[n.sp+1] <- log.phi <- theta[family$n.theta+1]",
                    "object$scale <- exp(theta[family$n.theta+1])",
                    "phi.fixed <- TRUE;log.phi <- theta[family$n.theta+1]"):
            t = sub_once(t, ctx, ctx.replace("theta[family$n.theta+1]", "theta[length(theta)]"))
        return t
    return {"R/bam.r": fix}


def p04():  # efam.r: bcg fixed theta
    return {"R/efam.r": lambda t: sub_once(
        t, "iniTheta <- c(theta[1],log(theta)) ## fixed theta supplied",
        "iniTheta <- c(theta[1],log(theta[2])) ## fixed theta supplied")}


def p05():  # efam.r: AIC = -2 log likelihood for cnorm, bcg, clog
    def fix(t):
        for start, endm, fam, ind in (("cnorm <- function (theta = NULL", "    } ## AIC cnorm\n", "cnorm", "    "),
                                      ("bcg <- function (theta = NULL", "    } ## AIC bcg\n", "bcg", "    "),
                                      ("clog <- function(theta=NULL", "  } ## AIC clog\n", "clog", "  ")):
            s0 = t.index(start)
            a = t.index(ind + "aic <- function(y, mu, theta=NULL, wt, dev) {", s0)
            e = t.index(endm, a) + len(endm)
            t = t[:a] + AIC.format(ind=ind, fam=fam) + t[e:]
            # aic() must see the family's dev.resids() and ls(), not run in env
            env_old = "environment(dev.resids) <- environment(aic) <- environment(getTheta) <-"
            k = t.index(env_old, s0)
            t = t[:k] + "environment(dev.resids) <- environment(getTheta) <-" + t[k + len(env_old):]
        return t
    return {"R/efam.r": fix}


def p06():  # efam.r: log1pexp lower threshold
    # four copies (one at top level, three in clog); three once 05 has replaced clog's aic()
    return {"R/efam.r": lambda t: sub_all(t, "ii <- which(x<=37); result[ii] <- exp(x[ii])",
                                          "ii <- which(x <= -37); result[ii] <- exp(x[ii])", (3, 4))}


CPOIS = ("cpois <- function (link", "cpois0 <- function")  # cpois's code (not cpois0's)


def p07():  # efam.r: cpois prior weights
    def fix(t):
        t = sub_once(t, "      d\n    } ## dev.resids cpois",
                     "      d*wt ## prior weights scale each observation's contribution\n    } ## dev.resids cpois",
                     within=CPOIS)
        t = sub_once(t, "r <- list(Dmu=-2*(f1-1),Dmu2=-2*(f2-f1^2))",
                     "r <- list(Dmu=-2*wt*(f1-1),Dmu2=-2*wt*(f2-f1^2))", within=CPOIS)
        t = sub_once(t, "r$Dmu3 <-  -2*(f3", "r$Dmu3 <-  -2*wt*(f3", within=CPOIS)
        t = sub_once(t, "r$Dmu4 <- -2*(f4", "r$Dmu4 <- -2*wt*(f4", within=CPOIS)
        t = sub_once(t, "-2*sum(d) ## -2*log likelihood", "-2*sum(d*wt) ## -2*log likelihood", within=CPOIS)
        t = sub_once(t, "list(ls=sum(d), ## saturated log likelihood",
                     "list(ls=sum(d*w), ## saturated log likelihood", within=CPOIS)
        return t
    return {"R/efam.r": fix}


def p08():  # bam.r: step check in the parameterization of um$Sl
    def fix(t):
        t = sub_re(t, r"pcoef <- fit\$beta\n",
                   "pcoef <- Sl.repara(fit$rp,fit$beta,inverse=TRUE) ## undo fast.REML.fit's re-parameterization\n")
        t = sub_once(t, 'pcoef0 <- if (method=="fREML") fit$beta else coef',
                     'pcoef0 <- if (method=="fREML") Sl.repara(fit$rp,fit$beta,inverse=TRUE) else coef')
        return t
    return {"R/bam.r": fix}


def p09():  # gdi.c: MLpenalty1 type 1, pivot X_U1 as RU1
    def fix(t):
        t = sub_once(t, "int ScS,bt,ct,qM,*pivot,i,j,k,left,tp,n_drop=0,*drop,False=0; ",
                     "int ScS,bt,ct,qM,*pivot,i,j,k,left,tp,n_drop=0,*drop,False=0,True=1; ")
        t = sub_once(t, "    drop_cols(XU1,*n,*q,drop,n_drop); /* drop the null space columns from X */ \n",
                     "    drop_cols(XU1,*n,*q,drop,n_drop); /* drop the null space columns from X */ \n"
                     "    pivoter(XU1,n,&qM,pivot,&True,&False); /* ... in the column order of RU1's pivoted QR, as P */\n")
        return t
    return {"src/gdi.c": fix}


def p10():  # bam.r: known scale for extended families without a scale parameter
    return {"R/bam.r": lambda t: sub_once(
        t, 'if (scale==0) { if (family$family %in% c("poisson","binomial")) scale <- 1 else scale <- -1} ',
        'if (scale==0) { if (family$family %in% c("poisson","binomial")||\n'
        '                    (inherits(family,"extended.family")&&is.null(family[["scale"]]))) scale <- 1 '
        'else scale <- -1} ')}


def p11():  # bam.r: working residuals in object$residuals
    old = ("  object$residuals <- if (is.null(family$residuals)) "
           "sqrt(family$dev.resids(object$y,object$fitted.values,object$prior.weights)) * \n"  # (trailing space)
           """                      sign(object$y-object$fitted.values) else residuals(object)
  if (rho!=0) object$std.rsd <- AR.resid(object$residuals,rho,object$model$"(AR.start)")

  if (!efam || is.null(object$deviance)) object$deviance <- sum(object$residuals^2)
""")
    new = ("  rsd <- if (is.null(family$residuals)) "
           "sqrt(family$dev.resids(object$y,object$fitted.values,object$prior.weights)) *\n"
           """                      sign(object$y-object$fitted.values) else residuals(object)
  if (rho!=0) object$std.rsd <- AR.resid(rsd,rho,object$model$"(AR.start)")

  if (!efam || is.null(object$deviance)) object$deviance <- sum(rsd^2)
  ## working residuals, as gam() stores in object$residuals (residuals(b,"working"), partial residual plots)
  object$residuals <- if (efam) {
    dd <- dDeta(object$y,object$fitted.values,object$prior.weights,family$getTheta(),family,0)
    -dd$Deta.Deta2 } else (object$y-object$fitted.values)/family$mu.eta(object$linear.predictors)
""")
    return {"R/bam.r": lambda t: sub_once(t, old, new)}


def p12():  # efam.r: cnorm/bcg negative theta as documented
    def fix(t):
        t = sub_once(t, "        iniTheta <- theta\n\tif (theta<0) theta <- log(-theta)\n",
                     "\tif (theta<0) theta <- log(-theta)\n        iniTheta <- theta\n")
        t = sub_once(t, "        iniTheta <- theta\n\tif (theta[2]<0) theta[2] <- log(-theta[2])\n",
                     "\tif (theta[2]<0) theta[2] <- log(-theta[2])\n        iniTheta <- theta\n")
        return t
    return {"R/efam.r": fix}


def p14():  # bam.r: qr_up uses subsety, the families' name
    return {"R/bam.r": lambda t: sub_once(
        t, "y <- if (is.null(arg$family$subset)) arg$G$y[ind] else arg$family$subset(arg$G$y,ind)",
        'y <- if (is.null(arg$family[["subsety"]])) arg$G$y[ind] else arg$family$subsety(arg$G$y,ind)')}


def p15():  # bam.r: object$scale is the estimate, not scale.estimated
    return {"R/bam.r": lambda t: sub_once(
        t, "if (scale < 0) { object$scale.estimated <- TRUE;object$scale <- object$scale.est} else {",
        "if (scale < 0) { object$scale.estimated <- TRUE;object$scale <- object$sig2} else {")}


def p16():  # efam.r: cpois Fisher weights (EDmu2) must be positive
    def fix(t):
        e = "2*wt[ii]/mu[ii]" if "r <- list(Dmu=-2*wt*(f1-1)" in t else "2/mu[ii]"  # after 07: weighted
        return sub_once(t, "; r$EDmu2 = r$Dmu2\n",
                        "; r$EDmu2 = r$Dmu2\n"
                        "      ## Fisher weights (bam()'s chunked fit, gam()'s edf and Vp) must be positive, but the\n"
                        "      ## observed Dmu2 is 0 at y = 0: use the expected Poisson value for uncensored observations\n"
                        "      ## (and for left censoring below 1, which means y = 0)\n"
                        "      ii <- c(iu, il[y[il] < 1])\n"
                        f"      if (length(ii)) r$EDmu2[ii] <- {e}\n",
                        within=CPOIS)
    return {"R/efam.r": fix}


PATCHES = [("01-discrete-bam-coef-index", p01), ("02-bam-nested-smooths", p02),
           ("03-bam-tw-fixed-p-scale", p03), ("04-bcg-fixed-theta", p04), ("05-censored-aic", p05),
           ("06-clog-log1pexp", p06), ("07-cpois-weights", p07), ("08-bam-step-check", p08),
           ("09-ml-zero-weight-gradient", p09), ("10-bam-known-scale", p10),
           ("11-bam-working-residuals", p11), ("12-cnorm-bcg-start-values", p12),
           ("14-qr-up-subsety", p14), ("15-bam-scale-element", p15), ("16-cpois-fisher-weights", p16)]


def udiff(path, a, b):
    return "".join(difflib.unified_diff(a.splitlines(True), b.splitlines(True),
                                        f"a/mgcv/{path}", f"b/mgcv/{path}", n=3))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", type=pathlib.Path, default=HERE.parents[1] / "reference" / "mgcv-1.9-5",
                    help="the pristine mgcv 1.9-5 sources (default: %(default)s)")
    ap.add_argument("--tree", type=pathlib.Path, help="also write the patched sources to this new directory")
    a = ap.parse_args(argv)
    desc = a.src / "DESCRIPTION"
    if not desc.is_file() or not re.search(r"^Version:\s*1\.9-5\s*$", read(desc), re.M):
        sys.exit(f"{a.src}: not the source of mgcv 1.9-5 (no DESCRIPTION with Version: 1.9-5)")
    if a.tree is not None and a.tree.exists():
        sys.exit(f"{a.tree} exists: remove it or name a new directory")
    pristine = {p: read(a.src / p) for p in FILES}
    OUT.mkdir(exist_ok=True)
    combined = dict(pristine)
    for name, mk in PATCHES:
        diff = ""
        for path, fn in mk().items():
            diff += udiff(path, pristine[path], fn(pristine[path]))  # alone, against the pristine sources
            combined[path] = fn(combined[path])
        write(OUT / f"{name}.diff", diff)
        print(f"{name}.diff: {diff.count(chr(10) + '+') - diff.count(chr(10) + '+++')} lines added")
    write(OUT / "mgcv-1.9-5-fixes.diff",
          "".join(udiff(p, pristine[p], combined[p]) for p in FILES if combined[p] != pristine[p]))
    print("mgcv-1.9-5-fixes.diff: all of them")
    if a.tree is not None:
        shutil.copytree(a.src, a.tree)
        for p, t in combined.items():
            write(a.tree / p, t)
        print("patched sources:", a.tree)


if __name__ == "__main__":
    main()
