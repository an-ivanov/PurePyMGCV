"""Build index.html: the mgcv 1.9-5 issue report, from the example scripts (examples/), their
output with mgcv 1.9-5 (output/) and with the proposed patches (output-patched/), and the
patches (patches/). Standard library only:  python3 build_report.py
"""

import html
import pathlib
import re

HERE = pathlib.Path(__file__).resolve().parent
MAINTAINER = "Simon Wood &lt;simon.wood@r-project.org&gt;"

SEV_ORDER = {"Critical": 0, "High": 1, "Medium": 2, "Low": 3}
PORT_LABEL = {"fixed": "Fixed (deliberate deviation)", "replicated": "Same as mgcv (replicated)",
              "unaffected": "Not affected", "na": "Not applicable"}

ISSUES = [
    dict(
        id="01", slug="01_discrete_bam_coef_index", patch="01-discrete-bam-coef-index",
        title="bam(discrete = TRUE) misplaces the coefficients of terms that follow a tensor smooth from which gam.side() deleted columns",
        short="Discrete bam(): wrong fit when a smooth follows a tensor term with identifiability deletions",
        severity="Critical",
        where=["R/bam.r, bam(), discrete set-up of <code>lpip</code>: line 2489 "
               "<code>lp0 &lt;- G$smooth[[i]]$first.para -1</code> (compare line 2525)"],
        effect="Silently wrong fit (deviance 190 times too large in the example); fitted values disagree with the model's own non-discrete predictions.",
        body="""
<p>In the discrete design a tensor term's marginal matrices produce all of its columns, including
those that <code>gam.side()</code> deleted to make the model identifiable (for example when
<code>s(x0)</code> is nested in <code>te(x0, x1)</code>). The deleted columns are listed in
<code>drop</code>, numbered in the coefficient vector <em>before</em> the deletions (line 2525 adds
<code>length(drop)</code> for this), and <code>lpip[[k]]</code>, the coefficient indices of discrete term
<em>k</em> used to form X'WX, X'Wy and X&beta; term by term, must use the same numbering. For smooths,
line 2489 starts it at <code>first.para - 1</code>, which counts coefficients <em>after</em> the
deletions. Every smooth that follows a tensor with deletions is therefore shifted by the number of
columns deleted so far: in the example <code>s(x2)</code> gets indices 34..42, overlapping the tensor's
deleted column 34, instead of 35..43.</p>
<p>The fit mixes up the two terms' coefficients and is badly wrong, but nothing warns: the fitted
values agree with discrete predictions (which use the same indices) and disagree with
<code>predict(b, discrete = FALSE)</code> and with <code>gam()</code>. Models whose tensor terms
with deletions come last are not affected.</p>""",
        fix="<p>Count the deleted columns: <code>lp0 &lt;- G$smooth[[i]]$first.para - 1 + length(drop)</code>.</p>",
        port="fixed",
        port_text="PurePyMGCV places the coefficients correctly (since its first release). On the example its fit agrees with the patched mgcv to 2e-12.",
        report="""In bam(..., discrete = TRUE), the coefficient indices (dinfo$lpip) of smooth terms that come after a tensor term from which gam.side() deleted columns are not shifted by the number of deleted columns: in bam() (bam.r, discrete set-up) lp0 is taken from first.para, which counts coefficients after the deletions, while lpip and drop use the numbering before them (drop does add length(drop)). The coefficients of the two terms get mixed up and the fit is badly wrong, without any warning. In the example below s(x2) gets indices 34..42 instead of 35..43; the deviance is 345276 against 1816 for gam(), and fitted values differ by up to 41 from predict(b, discrete = FALSE).""",
    ),
    dict(
        id="02", slug="02_bam_nested_smooths_error", patch="02-bam-nested-smooths",
        title="bam() (not discrete) fails for models whose smooths need gam.side() identifiability constraints",
        short="bam(): \"incorrect number of dimensions\" for nested smooths such as s(x0) + s(x1) + te(x0, x1)",
        severity="High",
        where=["R/bam.r, bam(): <code>sparse.cons &lt;- -1</code> for non-discrete fits (line 2410)",
               "R/smooth.r, smoothCon(): sweep and drop branch sets <code>sm$Cp &lt;- sm$C &lt;- 0</code> (line 4465)",
               "R/mgcv.r, gam.side(): <code>if (!is.null(sm[[i]]$C)) sm[[i]]$C &lt;- sm[[i]]$C[,-ind,drop=FALSE]</code> (line 694)"],
        effect="Error: such models cannot be fitted by bam() unless discrete = TRUE (gam() and discrete bam() work).",
        body="""
<p>For non-discrete fits <code>bam()</code> sets the smooths up with <code>sparse.cons = -1</code>, "sweep
and drop" constraints. After absorbing such a constraint <code>smoothCon()</code> leaves it as the number
<code>0</code> rather than <code>NULL</code> (the QR constraint path leaves <code>NULL</code>). When a model
needs <code>gam.side()</code> to delete columns from a smooth, it drops the same columns from the
smooth's constraint matrix if that is not <code>NULL</code>, and indexing the number <code>0</code> as a
matrix fails: <em>Error in sm[[i]]$C[, -ind, drop = FALSE]: incorrect number of dimensions</em>.</p>""",
        fix="<p>In <code>gam.side()</code>, subset the constraint only when it is a matrix: "
            "<code>if (is.matrix(sm[[i]]$C)) ...</code>. With that, the example fits, with the same deviance as "
            "<code>bam(discrete = TRUE)</code> (6021.955; gam() 6021.571).</p>",
        port="unaffected",
        port_text="PurePyMGCV fits these models; on the example its fit agrees with the patched mgcv to 1e-11.",
        report="""bam() without discrete = TRUE fails with "Error in sm[[i]]$C[, -ind, drop = FALSE]: incorrect number of dimensions" for any model in which gam.side() has to delete columns to make smooths identifiable, e.g. y ~ s(x0) + s(x1) + te(x0, x1). gam() and bam(discrete = TRUE) fit the same model. Cause: bam() calls gam.setup(..., sparse.cons = -1) for non-discrete fits; after absorbing a "sweep and drop" constraint smoothCon() sets sm$C <- 0 (smooth.r line 4465), not NULL, and gam.side() (mgcv.r line 694) then subsets sm[[i]]$C as a matrix because it is not NULL.""",
    ),
    dict(
        id="03", slug="03_bam_tw_fixed_p_scale", patch="03-bam-tw-fixed-p-scale",
        title="bam() with a fixed Tweedie power never estimates the scale: phi = (p - a)/(b - p)",
        short="bam(family = tw(theta = p)): scale fixed at (p - a)/(b - p), whatever the data",
        severity="High",
        where=["R/bam.r, bgam.fit(): lines 1219&ndash;1220 <code>theta[family$n.theta+1]</code>",
               "R/bam.r, bgam.fitd(): line 627 <code>theta[family$n.theta+1]</code>"],
        effect="Silently wrong scale (sig2), hence wrong standard errors, intervals, p-values and AIC; chunked and discrete fits.",
        body="""
<p>Between coefficient updates bam() calls <code>estimate.theta()</code>, which returns the family's
parameters followed by the log scale when the scale is estimated, and reads the log scale as
<code>theta[family$n.theta + 1]</code>. With a fixed power, <code>tw(theta = p)</code>,
<code>family$n.theta</code> is 0 but <code>theta</code> still holds p's working parameter, so element 1 is
p's parameter, not the log scale, and the scale becomes its exponential, (p - a)/(b - p): 0.42029 for
p = 1.3 with the default a = 1.01, b = 1.99, whatever the data. When p is estimated n.theta is 1 and
element 2 is the log scale, so that case works.</p>""",
        fix="<p>The log scale is the last element: <code>theta[length(theta)]</code> (three places).</p>",
        port="fixed",
        port_text="PurePyMGCV estimates the scale (deliberate deviation since its bam() supports extended families); its parity tests use mgcv patched as here.",
        report="""With a fixed Tweedie power, bam(..., family = tw(theta = 1.3)) never estimates the scale: sig2 is (p - a)/(b - p) = 0.4202899 for any data (chunked and discrete). bgam.fit() (bam.r lines 1219-1220) and bgam.fitd() (line 627) read the log scale from estimate.theta()'s result as theta[family$n.theta + 1]; with a fixed power n.theta is 0 but theta still holds p's working parameter, so they take that parameter instead of the log scale, which estimate.theta() appends last.""",
    ),
    dict(
        id="05", slug="05_censored_aic", patch="05-censored-aic",
        title="AIC, logLik and likelihood ratio tests are wrong for cnorm, bcg and clog",
        short="cnorm, bcg, clog: AIC (and logLik, anova Chisq tests) barely reflect the fit",
        severity="High",
        where=["R/efam.r, cnorm(): <code>aic</code> (lines 1068&ndash;1089)",
               "R/efam.r, bcg(): <code>aic</code> (lines 2030&ndash;2073)",
               "R/efam.r, clog(): <code>aic</code> (lines 2462&ndash;2515)"],
        effect="Silently wrong logLik(), AIC(), anova(..., test = \"Chisq\") and the score bam() reports (gcv.ubre is derived from the AIC); model comparisons are misled. Fitting (REML/ML) is not affected.",
        body="""
<p>These families define their deviance as twice the saturated minus the fitted log likelihood, with the
saturated part in <code>ls()</code>, so -2 log likelihood is <code>sum(dev.resids) - 2 ls</code>. Their
<code>aic()</code> functions compute something else:</p>
<ul>
<li><b>cnorm</b>: -2 log dnorm(z) for uncensored observations, leaving out 2 log &sigma;<sub>i</sub>; and its
left censoring test is <code>yat &lt;= 0</code> (copied from bcg, where a second column of 0 means left
censored) instead of <code>yat == -Inf</code>, so uncensored y &le; 0, and intervals whose upper end is
&le; 0, are scored as left censored (example (d)).</li>
<li><b>bcg</b>: the same, also without the Box-Cox Jacobian (&lambda; - 1) log y (example (e)).</li>
<li><b>clog</b>: -2 times the saturated log likelihood plus log scale terms; it does not use the fitted
values at all (example (c)).</li>
</ul>
<p>Without censoring cnorm is the Gaussian model, but its logLik is -559 against the Gaussian family's
-846; with the log &sigma; terms it is -846.1. Because the missing terms depend on the fitted
&sigma;, AIC prefers a model with residual sd 3.76 over one with sd 2.05, and the likelihood ratio test
between them gives p = 0.60 (example (b)).</p>""",
        fix="<p>Make <code>aic()</code> -2 log likelihood, <code>sum(dev.resids(y, mu, wt, theta)) - 2 * ls(y, wt, theta, 1)$ls</code>, "
            "in the three families. The patch defines it so, and leaves <code>aic</code> out of the "
            "<code>environment(...) &lt;- env</code> assignment so that it can see <code>dev.resids</code> and <code>ls</code>.</p>",
        port="fixed",
        port_text="PurePyMGCV's AIC for these families is -2 log likelihood (deliberate deviation); its parity tests use mgcv with each family's aic replaced so.",
        report="""The aic() functions of cnorm, bcg and clog are not -2 log likelihood, so logLik(), AIC(), anova(..., test = "Chisq") and the score bam() reports (derived from the AIC) barely reflect the fit. cnorm's leaves out 2 log(sigma) for uncensored observations and treats every censoring value <= 0 as left censoring (the test yat <= 0 is copied from bcg); bcg's also leaves out the Box-Cox Jacobian (lambda - 1) log y; clog's does not use mu at all. As these families' deviance is 2 (saturated - fitted log likelihood), with the saturated part in ls(), -2 log likelihood is sum(dev.resids) - 2 ls. Example: without censoring, cnorm's logLik is -559 against -846 for gaussian (-846.1 with the log sigma terms), and AIC prefers a much worse model.""",
    ),
    dict(
        id="06", slug="06_clog_log1pexp", patch="06-clog-log1pexp",
        title="clog: log1pexp() returns exp(x) for 33.3 < x <= 37, which breaks fits to data whose scale is well above 1",
        short="clog: fits to data with a scale well above 1 fail or give deviances of 1e15 and more",
        severity="High",
        where=["R/efam.r, <code>log1pexp()</code>, four copies (lines 2178, 2236, 2465, 2521): "
               "<code>ii &lt;- which(x&lt;=37); result[ii] &lt;- exp(x[ii])</code>"],
        effect="Fits to data whose scale is well above 1 fail or are nonsense: in the example (logistic data with scale 5, 10 and 20) gam() fails twice (\"inner loop 3; can't correct step size\") and once stops at scale 1 with deviance 2e15, and bam(discrete = TRUE) twice returns the scale 1 fit with deviance 6e15 or 3e16, without a warning.",
        body="""
<p><code>log1pexp(x) = log(1 + e<sup>x</sup>)</code> is computed piecewise: e<sup>x</sup> for very negative x,
<code>log1p(exp(x))</code> in the middle, x + e<sup>-x</sup> above 18, and x itself above 33.3. The first
branch should be <code>x &lt;= -37</code> but is <code>x &lt;= 37</code>; the later branches overwrite it
for -37 &lt; x &le; 33.3, which leaves e<sup>x</sup> for 33.3 &lt; x &le; 37 (5.8e14 instead of 34 for x = 34).
clog's deviance for an uncensored observation uses <code>log1pexp(-(y - mu)/s)</code>, so an observation
33.3 to 37 scale units below its fitted value gets a deviance of order 1e15 (2.3e15 instead of 65.2 at 34
units).</p>
<p>This matters well beyond outliers. clog fits start at theta = 0, i.e. scale 1, so when the data's scale
is s the first iterations see residuals of about s scale units, and for s of 5 or more some observations
fall in the faulty range. The penalized deviance then jumps by 1e15 or more and step halving cannot bring
it down: <code>gam()</code> stops with an error, or with a warning and the scale still 1, and
<code>bam(discrete = TRUE)</code> returns the fit at scale 1 without a warning. In the example the same data
multiplied by s = 1, 5, 10 and 20 should give scales of about s and the same deviance; <code>gam()</code>
works only for s = 1, and <code>bam(discrete = TRUE)</code> for s = 1 and 5.</p>""",
        fix="<p>Use <code>x &lt;= -37</code> in the four copies. With that, every fit in the example gives a "
            "scale close to s and the same deviance.</p>",
        port="fixed",
        port_text="PurePyMGCV computes log(1 + e<sup>x</sup>) for every x (deliberate deviation); its parity tests use mgcv patched as here. On the example's data its gam() and discrete bam() fits give the patched output above digit for digit, and for s = 20 (a parity test case) they agree with the patched mgcv to 1e-12.",
        report="""clog's helper log1pexp(x) = log(1 + exp(x)) starts with ii <- which(x<=37); result[ii] <- exp(x[ii]) instead of x <= -37 (efam.r, four copies). Later branches overwrite the result for -37 < x <= 33.3, which leaves exp(x) for 33.3 < x <= 37, so an observation 33.3 to 37 scale units below its fitted value gets a deviance of order 1e15 (2.3e15 instead of 65.2 for 34 units). As clog fits start at scale 1 (theta = 0), with data on a larger scale the first iterations put observations in that range. In the example below, logistic data with scale 5, 10 and 20: gam() fails with "inner loop 3; can't correct step size" or stops at scale 1 with a deviance of 2e15 (warning "Fitting terminated with step failure"), and bam(discrete = TRUE) returns deviances of 6e15 and 3e16 with the scale left at 1, without a warning.""",
    ),
    dict(
        id="07", slug="07_cpois_weights_ignored", patch="07-cpois-weights",
        title="cpois ignores prior weights",
        short="cpois: prior weights have no effect",
        severity="Medium",
        where=["R/efam.r, cpois(): <code>dev.resids</code>, <code>Dd</code>, <code>aic</code> and <code>ls</code> never use the weights"],
        effect="Silently ignored weights: gam(..., family = cpois(), weights = w) fits as if all weights were 1.",
        body="""
<p>None of cpois's functions uses its weight argument, so the fit, deviance, AIC and saturated log
likelihood are those of unit weights. For poisson() the same weights change the coefficients by up to 1.4
in the example, and weights of 2 are equivalent to every observation appearing twice; for cpois they
change nothing.</p>""",
        fix="<p>Multiply each observation's contribution by its weight in <code>dev.resids</code>, <code>Dd</code>, "
            "<code>aic</code> and <code>ls</code> (six lines). With that, weights act as for poisson(), and "
            "weights of 2 give the fit of the duplicated data to 7e-15.</p>",
        port="fixed",
        port_text="PurePyMGCV uses the weights as the patch does (deliberate deviation); its parity tests use mgcv patched as here. Its weighted gam() and chunked and discrete bam() fits agree with the patched mgcv to 1e-13, and weights of 2 give its fit to the duplicated data.",
        report="""cpois ignores prior weights: its dev.resids, Dd, aic and ls never use the weight argument, so gam(..., family = cpois(), weights = w) gives exactly the fit without weights (poisson() with the same weights changes the coefficients by up to 1.4), and weights of 2 do not reproduce the fit to the duplicated data.""",
    ),
    dict(
        id="08", slug="08_bam_step_check_parameterization", patch="08-bam-step-check",
        title="bam(): the step-halving check computes the penalty in the wrong parameterization",
        short="bam() (chunked, fREML): step halving decided with a meaningless penalty for tensor terms",
        severity="Medium",
        where=["R/bam.r, bgam.fit(): line 1176 <code>pcoef &lt;- fit$beta</code>, line 1178 "
               "<code>Sl.Sb(um$Sl, ..., pcoef)</code>, line 1205 <code>pcoef0 &lt;- ... fit$beta ...</code>"],
        effect="Non-Gaussian chunked bam() fits with multi-penalty blocks (tensors) halve good steps and may accept bad ones: slower or unreliable convergence, and results that depend on rounding.",
        body="""
<p><code>fast.REML.fit()</code> returns <code>beta</code> in its internal stabilizing reparameterization
(<code>fit$rp</code>: for blocks with several penalties a rotation from <code>gam.reparam()</code>), which
<code>Sl.postproc()</code> undoes with <code>Sl.repara(fit$rp, fit$beta, inverse = TRUE)</code>. The
step-halving check uses <code>fit$beta</code> directly with the penalties of <code>um$Sl</code>, which are
not rotated. For single-penalty blocks the rotation is the identity, and for a tensor it sometimes is
(then nothing shows); otherwise the "penalty" compared is unrelated to the real one: 80,800 to 5.1
million instead of 1.9 to 2.7 in the example. Step halving is then decided by that number rather than
by the penalized deviance: the example's nb fit takes 16 iterations (11 with the fix), its poisson fit 11
(9), and the result differs at the convergence tolerance (coefficients by 7e-7) in a way that depends on
the rotation, that is on rounding.</p>""",
        fix="<p>Map the coefficients back first: <code>pcoef &lt;- Sl.repara(fit$rp, fit$beta, inverse = TRUE)</code> (and the same for <code>pcoef0</code>).</p>",
        port="fixed",
        port_text="PurePyMGCV maps the coefficients back as the patch does (deliberate deviation); its parity tests use mgcv patched likewise. On the example data its nb and poisson fits take the patched mgcv's 11 and 9 iterations and agree with it to 1e-13. (While it followed mgcv here, its chunked fits with tensor terms agreed with mgcv's only to about 1e-6: the rotation's basis of repeated eigenvalues differs at rounding level, and with it the steps taken.)",
        report="""In bgam.fit(), the step-halving check computes the penalty b'Sb as sum(pcoef * Sl.Sb(um$Sl, ..., pcoef)) with pcoef <- fit$beta (bam.r lines 1176-1178, 1205). fast.REML.fit() returns beta in its internal reparameterization (fit$rp; a rotation from gam.reparam() for multi-penalty blocks), which Sl.postproc() undoes with Sl.repara(fit$rp, fit$beta, inverse = TRUE), while um$Sl's penalties are not rotated. For tensor terms the penalty used in the check is then unrelated to the real one (80,800 to 5.1 million instead of 1.9 to 2.7 in the example below), so step halving is driven by noise: the example needs 16 iterations instead of 11, and the result depends on rounding.""",
    ),
    dict(
        id="09", slug="09_ml_zero_weight_gradient", patch="09-ml-zero-weight-gradient",
        title="method = \"ML\": wrong gradient of the score while a working weight is exactly 0",
        short="ML: gdi2/MLpenalty1 gradient disagrees with the ML score when a weight is 0",
        severity="Medium",
        where=["src/gdi.c, MLpenalty1(), type 1 branch: lines 1588&ndash;1592 (X<sub>U1</sub>), 1632 and 1648 "
               "(<code>K = XU1 P</code>)",
               "src/gdi.c, gdiPK(): line 1789 (<code>mgcv_qr()</code> called with <code>pivot1</code> not zeroed)"],
        effect="Wrong Newton steps for the smoothing (and family) parameters; if a zero weight remains at convergence the search can stop away from the ML optimum. REML is not affected.",
        body="""
<p><code>gdi2()</code> switches to its "type 1" method when a working weight is exactly 0, as happens
for example when a censored observation lies far in the tail (in the example a left censored observation
51 sd above the start value). For ML, <code>MLpenalty1()</code> then needs log|X'WX + S| restricted to the
penalty range space and its derivatives. It forms P = R<sup>-1</sup> from a column-pivoted QR of R<sub>U1</sub>
(the range space columns of R) and K = X<sub>U1</sub> P, but X<sub>U1</sub> is not given that column pivoting,
so K is right only if the pivoting happens to be the identity. Here it is not, and the gradient of the ML
score disagrees with the score itself: with respect to log &sigma; -42,079 against -41,906 from finite
differences (REML agrees to 6e-8).</p>
<p>The pivoting is not the identity partly because of a second, harmless quirk: <code>gdiPK()</code> calls
<code>mgcv_qr()</code> for its final QR with <code>pivot1</code> still holding the previous QR's pivots, and
dgeqp3 reads non-zero entries as fixed leading columns, so that QR is unpivoted (apart from moving one
column last) and leaves the range space columns in an order that <code>MLpenalty1()</code>'s QR then
pivots.</p>""",
        fix="<p>Pivot X<sub>U1</sub>'s columns as R<sub>U1</sub>'s: one call to <code>pivoter()</code> after "
            "<code>drop_cols()</code>. With it the ML gradient agrees with finite differences to 6e-8.</p>",
        port="fixed",
        port_text="PurePyMGCV pivots X<sub>U1</sub> (deliberate deviation): its ML gradient agrees with finite differences, and on the example fit it agrees with the patched mgcv to 1e-11. Against stock mgcv it reaches the same optimum by a different path (one flat log smoothing parameter differs by 1e-3). It keeps gdiPK's unpivoted final QR, which is harmless, so that rounding follows mgcv's.",
        report="""With method = "ML", when a working weight is exactly 0 gdi2() uses its type 1 method, and MLpenalty1() (gdi.c) forms K = X_U1 P with P = R^-1 from a column-pivoted QR of R_U1, without pivoting X_U1's columns the same way. Unless the pivoting is the identity, the gradient of the ML score it returns disagrees with the score: in the example below the derivative with respect to log sigma is -42079 against -41906 from finite differences (REML: agreement to 6e-8). Newton steps for the smoothing parameters are then wrong. (gdiPK's final mgcv_qr() call reuses pivot1 without zeroing it, so that QR is unpivoted; harmless by itself, but it is why MLpenalty1's QR pivots here.)""",
    ),
    dict(
        id="13", slug="13_fs_blas_threads", patch=None,
        title="fs smooths: the fitted model depends on the number of BLAS threads",
        short="fs smooths: different fits with 1, 2 or 24 BLAS threads",
        severity="Medium",
        where=["R/smooth.r, smooth.construct.fs.smooth.spec(): line 2102 "
               "<code>nat.param(object$X, object$S[[1]], rank = object$rank, type = 1)</code> and lines 2105&ndash;2110 (one penalty per null space direction)",
               "R/smooth.r, nat.param(): <code>eigen(S)</code> (line 38)"],
        effect="Results are not reproducible across machines or BLAS settings: smoothing parameters, edf and the criterion change with OPENBLAS_NUM_THREADS.",
        body="""
<p>An fs smooth reparameterizes its basis with <code>nat.param()</code>, which takes the eigenvectors of
the penalty, and then gives each direction of the penalty's null space its own penalty (its own
smoothing parameter). The null space is a repeated zero eigenvalue, so <code>eigen()</code> may return any
orthonormal basis of it; which one depends on rounding, and rounding depends on the BLAS and on its number
of threads. The directions that get separate penalties, and so the model itself, change: in the example
the smoothing parameters are (2.14, 2.8e5, 0.19, 3.96) with 1 OpenBLAS thread, (2.13, 0.19, 93, 3.95) with 2 and
(2.10, 2.77, 0.20, 3.99) with 24, with edf 86.8, 89.4 and 109.2.</p>""",
        fix="<p>No patch proposed. A deterministic null space basis would fix it, e.g. one derived from a fixed "
            "set of functions (such as the polynomials spanning the null space) by QR, or a penalty on the null "
            "space that does not depend on the choice of basis.</p>",
        port="na",
        port_text="PurePyMGCV builds bases with one BLAS thread, so its results do not depend on the thread count; they equal mgcv's with OPENBLAS_NUM_THREADS=1.",
        report="""The fit of a model with an fs smooth depends on the number of BLAS threads. smooth.construct.fs.smooth.spec() reparameterizes with nat.param(), i.e. eigen() of the penalty, and gives each direction of the penalty's null space its own penalty. The null space is a repeated zero eigenvalue, so the basis eigen() returns for it is determined by rounding, which changes with the BLAS and its thread count; the penalties, and so the model, change with it. With the example below, OPENBLAS_NUM_THREADS=1, 2 and 24 give smoothing parameters (2.14, 2.8e5, 0.19, 3.96), (2.13, 0.19, 93, 3.95) and (2.10, 2.77, 0.20, 3.99), and edf 86.8, 89.4 and 109.2.""",
    ),
    dict(
        id="04", slug="04_bcg_fixed_theta", patch="04-bcg-fixed-theta",
        title="bcg(theta = c(lambda, sigma)) cannot be used: gam() fails with \"subscript out of bounds\"",
        short="bcg with fixed theta: three stored values, gam() fails",
        severity="Medium",
        where=["R/efam.r, bcg(): line 1495 <code>iniTheta &lt;- c(theta[1],log(theta))</code>"],
        effect="Documented feature unusable (error); getTheta(TRUE) reports sigma = lambda.",
        body="""
<p><code>log(theta)</code> takes the log of both elements, so the stored theta has three values,
&lambda;, log &lambda; and log &sigma;, and <code>getTheta(TRUE)</code> reports &sigma; = &lambda;. Fitting then
indexes 2&times;2 matrices with three family parameters and fails.</p>""",
        fix="<p><code>iniTheta &lt;- c(theta[1], log(theta[2]))</code>.</p>",
        port="fixed",
        port_text="PurePyMGCV stores (&lambda;, log &sigma;) (deliberate deviation).",
        report="""bcg(theta = c(lambda, sigma)) with sigma > 0, documented as fixing theta, stores three values: iniTheta <- c(theta[1], log(theta)) (efam.r line 1495) takes the log of both elements. getTheta(TRUE) then reports sigma = lambda, and gam() fails with "subscript out of bounds".""",
    ),
    dict(
        id="10", slug="10_bam_scale_estimated", patch="10-bam-known-scale",
        title="bam() treats the scale of extended families as estimated (nb, cnorm, cpois, ...)",
        short="bam() with nb, cnorm, ...: t/F tests; logLik 1 too high, with one more df",
        severity="Low",
        where=["R/bam.r, bam(): line 2227 "
               "<code>if (scale==0) { if (family$family %in% c(\"poisson\",\"binomial\")) scale &lt;- 1 else scale &lt;- -1}</code>; line 2743"],
        effect="summary() and anova() use t and F tests where gam() uses z and chi-squared ones; logLik() is 1 too high, with one more df (AIC() is unchanged: the two cancel); GCV.Cp fits are labelled GCV rather than UBRE.",
        body="""
<p>The fit itself uses the family's own scale (1 for these families), but bam()'s scale argument stays -1
for every family other than poisson and binomial, so the returned object says
<code>scale.estimated = TRUE</code>. Inference then differs from gam()'s for the same family: t and F instead
of z and chi-squared tests in summary() and anova(). logLik.gam() adds the scale parameter to its value as well
as to its df (it assumes the family's aic counted it, as gaussian()'s does), so logLik() is 1 higher than the
log likelihood computed directly, with one more degree of freedom; AIC() is unchanged, as the two cancel.</p>""",
        fix="<p>Treat extended families that have no <code>scale</code> element as having a known scale.</p>",
        port="fixed",
        port_text="PurePyMGCV treats the scale as known, as the patch does (deliberate deviation); its parity tests use mgcv patched likewise. On the example its logLik, df and AIC agree with the patched mgcv to 1e-14, and the summary tables of its bam() fits of extended families agree to 1e-10.",
        report="""bam() reports scale.estimated = TRUE for extended families whose scale is known (nb, cnorm, cpois, ...), because bam()'s own scale is -1 for every family other than poisson and binomial (bam.r line 2227). The fit uses scale 1, but summary() then uses t and F tests where gam() uses z and chi-squared tests, and logLik() counts an extra parameter: its value is 1 higher than the log likelihood computed directly, and its df 1 larger (AIC() is unchanged, as the two cancel).""",
    ),
    dict(
        id="15", slug="15_bam_scale_element", patch="15-bam-scale-element",
        title="bam(): object$scale is TRUE for every fit with an estimated scale",
        short="bam(): documented object$scale holds TRUE instead of the scale",
        severity="Low",
        where=["R/bam.r, bam(): line 2743 <code>object$scale.estimated &lt;- TRUE;object$scale &lt;- object$scale.est</code>"],
        effect="The documented field (\"scale: when present, the scale (as sig2)\", ?gamObject) is wrong for user code; mgcv's own functions use sig2.",
        body="""
<p>The fitted object has no <code>scale.est</code> element, so <code>object$scale.est</code> partially
matches <code>scale.estimated</code>, set to <code>TRUE</code> just before, and the scale that
<code>bam.fit()</code>, <code>bgam.fit()</code> and <code>bgam.fitd()</code> had stored in
<code>object$scale</code> is overwritten with <code>TRUE</code>. gam() does the same in the opposite order,
and its fit has <code>scale.est</code>.</p>""",
        fix="<p><code>object$scale &lt;- object$sig2</code>.</p>",
        port="fixed",
        port_text="PurePyMGCV stores the scale.",
        report="""For every bam() fit with an estimated scale (gaussian included), object$scale is TRUE instead of the scale estimate (?gamObject: "scale: when present, the scale (as sig2)"). bam() runs object$scale.estimated <- TRUE; object$scale <- object$scale.est (bam.r line 2743), and as the fit has no scale.est element, $ partial matching returns scale.estimated.""",
    ),
    dict(
        id="11", slug="11_bam_working_residuals", patch="11-bam-working-residuals",
        title="residuals(b, \"working\") returns deviance residuals for bam() fits",
        short="bam(): working residuals are deviance residuals (also in partial residual plots)",
        severity="Low",
        where=["R/bam.r, bam(): lines 2807&ndash;2811 (<code>object$residuals</code>)"],
        effect="residuals(b, \"working\") and plot(b, residuals = TRUE) use deviance residuals for bam() fits but working residuals for gam() fits.",
        body="""
<p>bam() stores deviance residuals in <code>object$residuals</code>, uses them for the deviance and the AR1
standardized residuals, and <code>residuals.gam(type = "working")</code> returns them, as
<code>plot.gam()</code>'s partial residuals do. gam() stores working residuals, (y - &mu;) g'(&mu;), there.</p>""",
        fix="<p>Keep the deviance residuals in a local variable for their uses, and store working residuals in "
            "<code>object$residuals</code>: (y - &mu;) g'(&mu;), or -&part;D/&part;&eta; / &part;&sup2;D/&part;&eta;&sup2; "
            "for extended families, as gam.fit4() does.</p>",
        port="fixed",
        port_text="PurePyMGCV stores working residuals as the patch does (deliberate deviation); its parity tests use mgcv patched likewise, and the working residuals of its bam() fits, extended families included, agree with the patched mgcv's to 3e-11 or better.",
        report="""For bam() fits, residuals(b, "working") returns the deviance residuals: bam() stores deviance residuals in object$residuals (bam.r lines 2807-2811), which residuals.gam(type = "working") returns and plot.gam() uses for partial residuals; gam() stores working residuals (y - mu) g'(mu) there.""",
    ),
    dict(
        id="12", slug="12_cnorm_bcg_start_values", patch="12-cnorm-bcg-start-values",
        title="cnorm() and bcg(): a negative theta is not used as documented",
        short="cnorm, bcg: negative theta used as the initial log sd itself",
        severity="Low",
        where=["R/efam.r, cnorm(): lines 746&ndash;748", "R/efam.r, bcg(): lines 1491&ndash;1493"],
        effect="Different starting value than documented (the fit converges to the same optimum).",
        body="""
<p>?cnorm: "If supplied and negative taken as negative of initial value for standard deviation (not its
log)". The code copies theta into <code>iniTheta</code> before transforming it, so the negative number
itself becomes the initial log sd: <code>cnorm(theta = -2)</code> starts at sd e<sup>-2</sup> = 0.14, not 2.
clog() does it as documented.</p>""",
        fix="<p>Transform before copying (swap the two lines).</p>",
        port="fixed",
        port_text="PurePyMGCV transforms a negative theta as documented (deliberate deviation); its parity tests use mgcv patched likewise: its cnorm(theta = -3) and bcg(theta = c(0.5, -3)) fits take the patched mgcv's iterations and agree with it to 2e-10.",
        report="""cnorm(theta = -2) and bcg(theta = c(1, -2)) start from log sd = -2, while ?cnorm says a negative value is minus the initial standard deviation (not its log). In both functions iniTheta <- theta comes before theta <- log(-theta) (efam.r lines 746-748 and 1491-1493). clog() does it as documented.""",
    ),
    dict(
        id="14", slug="14_subset_partial_matching", patch="14-qr-up-subsety",
        title="bam() with a cluster: qr_up() finds the response subsetting function only by $ partial matching",
        short="bam(cluster = ...): censored responses rely on $ partial matching",
        severity="Low",
        where=["R/bam.r, qr_up(): line 89 <code>arg$family$subset</code>"],
        effect="Results are correct today (verified: cnorm fits with and without a two-node cluster agree to 1e-14), but break if partial matching is avoided; R warns under options(warnPartialMatchDollar = TRUE).",
        body="""
<p>No family has a <code>subset</code> element: the censored families' function is <code>subsety</code>,
which bgam.fit()'s serial loop uses. <code>arg$family$subset</code> finds it only because <code>$</code>
partially matches names, so that a censored response keeps its censoring information on the cluster
nodes.</p>""",
        fix="<p>Use <code>subsety</code> by its name.</p>",
        port="na", show_patched=False,
        port_text="Not applicable: PurePyMGCV's threaded chunked fits subset the censoring explicitly.",
        report="""qr_up() (bam.r line 89), used by bam() with a cluster, subsets the response with arg$family$subset, a name no family defines; the censored families define subsety, which $ partial matching finds. The censoring information therefore survives only by partial matching (options(warnPartialMatchDollar = TRUE) warns).""",
    ),
    dict(
        id="16", slug="16_cpois_fisher_weights", patch="16-cpois-fisher-weights",
        title="cpois: the Fisher weights of zero counts are 0, so chunked bam() never converges and gam()'s standard errors leave the zeros out",
        short="cpois: bam() (not discrete) does not converge for counts with zeros; gam()'s edf and standard errors are off",
        severity="High",
        where=["R/efam.r, cpois(), <code>Dd</code>: <code>r$EDmu2 = r$Dmu2</code> (line 439)",
               "R/bam.r, bgam.fit(): Fisher weights <code>w &lt;- dd$EDeta2 * .5</code>, observations with non-finite "
               "<code>z</code> dropped (lines 1078&ndash;1094)",
               "R/gam.fit4.r, gam.fit4(): <code>wf &lt;- pmax(0,dd$EDeta2 * .5)</code> (line 564), used for the edf and Vp"],
        effect="bam() without discrete = TRUE (its default) leaves out every zero count and stops after 200 iterations (\"algorithm did not converge\") far from the optimum: deviance 686.8 instead of 652.0 in the example. gam() fits correctly, but its edf and standard errors leave out the zeros' information (edf 12.75 instead of 12.80, prediction standard errors up to 2% off). Discrete bam() is not affected (except with AR1 errors).",
        body="""
<p>Extended families supply <code>EDmu2</code>, the expected second derivative of the deviance with respect to
mu, for Fisher scoring. cpois sets it to the observed one, <code>Dmu2</code>, which for an uncensored count y is
2y/mu<sup>2</sup>: 0 for every zero count, where the expected value is 2/mu. Left censoring below 1 (which
means y = 0) also gives 0.</p>
<p><code>bgam.fit()</code>, the fitting loop of <code>bam()</code> without <code>discrete = TRUE</code>, uses the Fisher weights
<code>w = EDeta2/2</code> with pseudodata <code>z = eta - Deta/EDeta2</code>, and drops observations whose z is not
finite (its comment: "no handling of infinities and wz case yet"). Every zero count is therefore missing from
the working model, which pulls the fit towards that of the data without the zeros, while the step control
uses the full penalized deviance and keeps halving those steps. The deviance creeps from iteration to
iteration until the limit of 200, far from the optimum. In the example, with 69 zero counts out of 600 and no
censoring, cpois's fit has deviance 686.8 and edf 11.0, against 652.0 and 12.8 for poisson().</p>
<p><code>gam()</code> (<code>gam.fit4()</code>) fits with full Newton weights, which for the log link are positive at zero
counts, so its coefficients and smoothing parameters are right; but it computes the edf and the covariance
matrix Vp from the Fisher weights, in which zero counts have weight 0. Without censoring cpois is the Poisson
model, yet its edf and standard errors differ from poisson()'s. Discrete <code>bam()</code> uses Newton weights
(Fisher weights only with AR1 errors).</p>""",
        fix="<p>In cpois's <code>Dd</code>, use the expected value 2/mu for uncensored observations (and for left "
            "censoring below 1), so that the Fisher weights are poisson()'s. Then cpois without censoring gives "
            "poisson()'s chunked bam() fit (same iterations and deviance), edf and standard errors, and with censoring "
            "chunked bam() converges to the gam() and discrete bam() fits. Patch 07 changes the line before (with it, "
            "<code>2*wt/mu</code>): apply both with the combined diff.</p>",
        port="fixed",
        port_text="PurePyMGCV uses the expected Fisher weights (deliberate deviation); its parity tests use mgcv patched as here. Its chunked bam() fits of the censored count data (with and without weights) and its gam() edf and covariance matrices agree with the patched mgcv to 1e-13, with the same iteration counts.",
        report="""cpois's Dd() sets EDmu2 (the expected second derivative of the deviance, used for Fisher weights) to the observed Dmu2, which for an uncensored count y is 2y/mu^2: 0 for every zero count, where the expected value is 2/mu (left censoring below 1 also gives 0). bam() without discrete = TRUE (bgam.fit) uses the Fisher weights w = EDeta2/2 with pseudodata z = eta - Deta/EDeta2 and drops observations with non-finite z, so it leaves out every zero count; its step control, which uses the full penalized deviance, keeps halving the resulting steps, and the fit stops at 200 iterations ("algorithm did not converge") far from the optimum. In the example below (uncensored Poisson data, 69 zeros in 600), cpois's chunked bam() fit has deviance 686.8 and edf 11.0, against 652.0 and 12.8 for poisson(). gam() fits correctly (Newton weights), but computes the edf and Vp from the Fisher weights, so without censoring cpois's edf (12.75) and prediction standard errors (up to 2% off) differ from poisson()'s.""",
    ),
]

MINOR = [
    ("bcg's local <code>bc()</code> (efam.r, e.g. line 1530, three copies): "
     "<code>if (any(ii)) z[ii] -1/l[ii]</code> is an expression without assignment, so it does nothing (the "
     "general formula already gives -1/&lambda; there)."),
    ("bcg's <code>bc()</code> overwrites <code>ylly</code> with a subset in the |&lambda;| &lt; 1e-7 branch, "
     "after which <code>ylly[ii]</code> indexes the shorter vector with the full-length logical. It works only "
     "because &lambda; is one value, so the subset is all of it."),
    ("<code>gdiPK()</code> (gdi.c line 1789) calls <code>mgcv_qr()</code> with <code>pivot1</code> still "
     "holding the previous QR's pivots; <code>mgcv_qr()</code> expects a zeroed array. dgeqp3 treats the entries "
     "as fixed leading columns, so the final QR is unpivoted except for one column moved last. Harmless (the "
     "matrix has full column rank), but see issue 09."),
]


def read(p):
    return p.read_text() if p.exists() else ""


def esc(s):
    return html.escape(s, quote=False)


def code_block(text, cls="code", lang=""):
    return f'<pre class="{cls}"><code>{esc(text.rstrip())}</code></pre>'


def copy_block(text, title):
    bid = re.sub(r"\W", "", title)
    return (f'<div class="copywrap"><button class="copy" data-target="{bid}">Copy</button>'
            f'<pre class="report" id="{bid}"><code>{esc(text.rstrip())}</code></pre></div>')


def strip_header(out):
    lines = out.splitlines()
    return "\n".join(lines[1:]).strip("\n") if lines and lines[0].startswith("mgcv ") else out.strip("\n")


def report_text(it, ex, out, out_p, diff, sess_short):
    parts = [f"Subject: mgcv 1.9-5: {it['title']}", "", it["report"], "",
             f"Reproducible example ({it['slug']}.R):", "", ex.strip(), "",
             f"Output with mgcv 1.9-5 ({sess_short}):", "", out.strip()]
    if diff:
        parts += ["", "Suggested fix (patch against mgcv 1.9-5):", "", diff.strip()]
    if out_p and diff:
        parts += ["", "Output with the patch:", "", strip_header(out_p)]
    return "\n".join(parts)


def main():
    sess = read(HERE / "output" / "sessionInfo.txt")
    sess = sess.split(" zlib")[0].rstrip()  # keep the R / BLAS part
    m = re.search(r"R version (\S+)", sess)
    rver = m.group(1) if m else "?"
    m = re.search(r"openblas\S*?(r?\d[\d.]*)\.so", sess, re.I)
    blas = f"OpenBLAS {m.group(1).lstrip('r')}" if m else "?"
    sess_short = f"R {rver}, x86_64 Linux, {blas} with OPENBLAS_NUM_THREADS=1"

    items = sorted(ISSUES, key=lambda it: (SEV_ORDER[it["severity"]], it["id"]))
    rows, sections = [], []
    for it in items:
        ex = read(HERE / "examples" / f"{it['slug']}.R")
        out = read(HERE / "output" / f"{it['slug']}.Rout")
        out_p = read(HERE / "output-patched" / f"{it['slug']}.Rout")
        diff = read(HERE / "patches" / f"{it['patch']}.diff") if it["patch"] else ""
        sev = it["severity"]
        port = it["port"]
        plink = f'<a href="patches/{it["patch"]}.diff">patch</a>' if it["patch"] else "&mdash;"
        rows.append(
            f'<tr><td class="num">{it["id"]}</td><td><a href="#issue-{it["id"]}">{esc(it["short"])}</a></td>'
            f'<td><span class="sev sev-{sev.lower()}">{sev}</span></td>'
            f'<td>{plink}</td>'
            f'<td><span class="port port-{port}">{PORT_LABEL[port]}</span></td></tr>')
        where = "".join(f"<li>{w}</li>" for w in it["where"])
        patched = ""
        if diff and it.get("show_patched", True) is False:
            out_p = ""
        if diff:
            patched = (f'<details><summary>Proposed patch <a href="patches/{it["patch"]}.diff">'
                       f'patches/{it["patch"]}.diff</a></summary>{code_block(diff, "code diff")}</details>')
            if out_p:
                patched += (f'<details open><summary>Output with the patch</summary>'
                            f'{code_block(strip_header(out_p), "code out patched")}</details>')
        sections.append(f"""
<section class="issue sev-border-{sev.lower()}" id="issue-{it['id']}">
<h2><span class="idnum">{it['id']}</span> {esc(it['title'])}</h2>
<p class="meta"><span class="sev sev-{sev.lower()}">{sev}</span>
<span class="port port-{port}">PurePyMGCV: {PORT_LABEL[port]}</span></p>
<p class="effect"><b>Effect.</b> {esc(it['effect'])}</p>
<div class="where"><b>Where</b> (mgcv 1.9-5 sources)<ul>{where}</ul></div>
<h3>What happens</h3>{it['body']}
<h3>Example</h3>
<p><a href="examples/{it['slug']}.R">examples/{it['slug']}.R</a>; output with mgcv 1.9-5:</p>
{code_block(strip_header(out), "code out")}
<details><summary>Example script</summary>{code_block(ex, "code r")}</details>
<h3>Fix</h3>{it['fix']}
{patched}
<h3>PurePyMGCV</h3><p>{it['port_text']}</p>
<details class="bugreport"><summary>Bug report text (ready to send)</summary>
{copy_block(report_text(it, ex, out, out_p, diff, sess_short), "report" + it['id'])}</details>
</section>""")

    counts = {s: sum(1 for it in ISSUES if it["severity"] == s) for s in SEV_ORDER}
    n_patch = sum(1 for it in ISSUES if it["patch"])
    minor = "".join(f"<li>{m}</li>" for m in MINOR)
    page = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Issues found in mgcv 1.9-5</title>
<style>
:root {{ --bg:#fbfbfa; --fg:#1d1d1f; --muted:#5f6368; --card:#ffffff; --line:#e3e3e0; --code:#f4f4f2;
  --crit:#b3261e; --high:#c2410c; --med:#a16207; --low:#2f6f8f; --fix:#1e7d4f; --rep:#6b5ca5; --na:#6b7280;
  --link:#1a5fb4; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141416; --fg:#e8e8ea; --muted:#a3a3ab; --card:#1c1c20;
  --line:#2e2e34; --code:#232328; --crit:#ff7a6e; --high:#ff9f5a; --med:#e0b341; --low:#7cc0e0;
  --fix:#5fd39a; --rep:#b2a6ec; --na:#a3a3ab; --link:#8ab4f8; }} }}
* {{ box-sizing: border-box; }}
body {{ margin:0; background:var(--bg); color:var(--fg); font:16px/1.55 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }}
main {{ max-width: 980px; margin: 0 auto; padding: 32px 20px 80px; }}
h1 {{ font-size: 1.9rem; line-height: 1.25; margin: 0 0 6px; }}
h2 {{ font-size: 1.3rem; line-height: 1.3; margin: 0 0 8px; }}
h3 {{ font-size: 1.02rem; margin: 22px 0 6px; }}
a {{ color: var(--link); }}
.sub {{ color: var(--muted); margin: 0 0 22px; }}
.card, section.issue {{ background: var(--card); border: 1px solid var(--line); border-radius: 10px; padding: 20px 24px; margin: 22px 0; }}
section.issue {{ border-left-width: 5px; }}
.sev-border-critical {{ border-left-color: var(--crit); }} .sev-border-high {{ border-left-color: var(--high); }}
.sev-border-medium {{ border-left-color: var(--med); }} .sev-border-low {{ border-left-color: var(--low); }}
.idnum {{ display:inline-block; min-width: 2.2em; color: var(--muted); font-variant-numeric: tabular-nums; }}
.sev, .port {{ display:inline-block; font-size:.78rem; font-weight:600; padding:1px 8px; border-radius:999px;
  border:1px solid currentColor; margin-right:6px; white-space: nowrap; }}
.sev-critical {{ color: var(--crit); }} .sev-high {{ color: var(--high); }} .sev-medium {{ color: var(--med); }}
.sev-low {{ color: var(--low); }}
.port-fixed {{ color: var(--fix); }} .port-replicated {{ color: var(--rep); }}
.port-unaffected, .port-na {{ color: var(--na); }}
.meta {{ margin: 0 0 10px; }}
.effect {{ margin: 8px 0; }}
.where ul {{ margin: 4px 0 0; padding-left: 20px; }}
code {{ font-family: ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size: .88em; }}
pre.code, pre.report {{ background: var(--code); border: 1px solid var(--line); border-radius: 8px; padding: 12px 14px;
  overflow-x: auto; font-size: .84rem; line-height: 1.45; margin: 8px 0; }}
pre.code code, pre.report code {{ font-size: inherit; }}
pre.patched {{ border-left: 3px solid var(--fix); }}
pre.out {{ border-left: 3px solid var(--line); }}
details {{ margin: 8px 0; }}
summary {{ cursor: pointer; color: var(--muted); font-weight: 600; }}
table {{ width: 100%; border-collapse: collapse; font-size: .93rem; }}
th, td {{ text-align: left; padding: 8px 8px; border-bottom: 1px solid var(--line); vertical-align: top; }}
th {{ color: var(--muted); font-weight: 600; font-size: .82rem; text-transform: uppercase; letter-spacing: .03em; }}
td.num {{ color: var(--muted); font-variant-numeric: tabular-nums; }}
.stats {{ display:flex; gap: 12px; flex-wrap: wrap; margin: 10px 0 4px; }}
.stat {{ background: var(--card); border:1px solid var(--line); border-radius: 10px; padding: 10px 14px; min-width: 120px; }}
.stat b {{ display:block; font-size: 1.5rem; line-height: 1.1; }}
.stat span {{ color: var(--muted); font-size: .85rem; }}
.copywrap {{ position: relative; }}
button.copy {{ position:absolute; right:8px; top:8px; font: 600 .78rem system-ui,sans-serif; padding: 3px 10px;
  border-radius: 6px; border: 1px solid var(--line); background: var(--card); color: var(--fg); cursor: pointer; }}
ul.minor li {{ margin: 6px 0; }}
.note {{ color: var(--muted); font-size: .92rem; }}
</style>
</head>
<body><main>
<h1>Issues found in R's mgcv 1.9-5</h1>
<p class="sub">Found while porting mgcv to Python (PurePyMGCV) and checking every result against R.
Each issue has a runnable example with its actual output, and most have a proposed patch, tested on a
patched build. Compiled 2026-12-04.</p>

<div class="stats">
<div class="stat"><b>{len(ISSUES)}</b><span>issues</span></div>
<div class="stat"><b>{counts['Critical'] + counts['High']}</b><span>critical or high</span></div>
<div class="stat"><b>{n_patch}</b><span>with a tested patch</span></div>
<div class="stat"><b>{len(MINOR)}</b><span>minor code notes</span></div>
</div>

<div class="card">
<h2>Summary</h2>
<table><thead><tr><th>#</th><th>Issue</th><th>Severity</th><th>Fix</th><th>PurePyMGCV</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table>
<p class="note">Severity: <b>critical</b> silently wrong fits for common models; <b>high</b> wrong results
or errors for documented uses; <b>medium</b> wrong results in narrower cases, or irreproducible results;
<b>low</b> inconsistencies and fragile code. Numbers refer to the files under <code>examples/</code> and
<code>patches/</code>.</p>
</div>

<div class="card">
<h2>Filing the reports</h2>
<p>mgcv has no public issue tracker: its DESCRIPTION names the maintainer, {MAINTAINER}, and has no
BugReports field. In R, <code>utils::bug.report(package = "mgcv")</code> opens an email to that address.
Each issue below has a <b>bug report text</b> with a subject line, a description, the example, its output
and the patch; attach the example script and, where there is one, the patch file.</p>
<ul>
<li><b>Environment</b> (all outputs): {esc(sess_short)}; mgcv 1.9-5 built from the CRAN source. Messages in English
(<code>LANGUAGE=en</code>), locale <code>C.UTF-8</code>, time zone UTC. Full session information is at the end.</li>
<li><b>Reproduce:</b> <code>./run_examples.sh</code> runs every example and writes <code>output/</code>
(<code>RSCRIPT=/path/to/Rscript</code> selects R).</li>
<li><b>Patched build:</b> from the directory holding the unpacked <code>mgcv</code> source,
<code>patch -p1 &lt; patches/mgcv-1.9-5-fixes.diff</code>, then <code>R CMD INSTALL --library=LIB mgcv</code> and
<code>./run_examples.sh LIB</code> (writes <code>output-patched/</code>). Each <code>patches/NN-*.diff</code> also
applies alone to the pristine sources; 05 and 06 both change clog's <code>aic</code>, and 07 and 16 neighbouring lines
of cpois's <code>Dd</code>, so use the combined diff to apply both.</li>
<li><b>Checks of the patches:</b> they apply to the pristine sources alone and together; on the patched build every example
gives the expected output (shown under each issue). All 14 fixture scripts of PurePyMGCV's test suite were also rerun
with the patched mgcv (16 result files): every value is identical to stock mgcv's except those the patches are meant to
change: bam() fits of extended families (issues 10 and 11: test statistics, logLik and its df, working residuals, and
"UBRE" instead of "GCV" as the method name of an nb GCV.Cp fit), one chunked tensor fit (08: 11 iterations instead of
16, the same optimum), the cnorm and bcg fits started from a negative theta (12), one ML fit (09), and two values the
scripts deliberately record from stock mgcv (03, 05). gam() fits of other families, smooth constructors, fast REML,
magic and the discrete kernels are unchanged. PurePyMGCV, an independent implementation, makes every fix that applies
to it (02 never affected it; 13 and 14 do not apply), and agrees with the patched mgcv to about 1e-10 or better on
issues 01, 02, 06 to 12 and 16. (Its fixture scripts now apply the fixes of 03 to 08, 10 to 12 and 16 to stock mgcv themselves, by editing
mgcv's R functions, and skip each edit when mgcv already has it: on the patched build their values change only through
patch 09, which is in C, and in the values recorded from stock mgcv.)</li>
</ul>
</div>

{''.join(sections)}

<section class="card" id="minor">
<h2>Minor code notes</h2>
<p>No effect on results, noted for completeness.</p>
<ul class="minor">{minor}</ul>
</section>

<section class="card" id="session">
<h2>Session information</h2>
{code_block(sess, "code out")}
</section>
</main>
<script>
document.querySelectorAll('button.copy').forEach(function (b) {{
  b.addEventListener('click', function () {{
    var t = document.getElementById(b.dataset.target).innerText;
    function done() {{ b.textContent = 'Copied'; setTimeout(function () {{ b.textContent = 'Copy'; }}, 1500); }}
    function fallback() {{
      var a = document.createElement('textarea'); a.value = t; document.body.appendChild(a); a.select();
      try {{ if (document.execCommand('copy')) done(); else b.textContent = 'Select and copy'; }}
      finally {{ document.body.removeChild(a); }}
    }}
    if (navigator.clipboard && window.isSecureContext) {{ navigator.clipboard.writeText(t).then(done, fallback); }}
    else fallback();
  }});
}});
</script>
</body></html>
"""
    (HERE / "index.html").write_text(page)
    print("wrote", HERE / "index.html", len(page), "bytes")


if __name__ == "__main__":
    main()
