"""PurePyMGCV: a pure-Python port of R's mgcv (generalized additive models).

Main entry points mirror mgcv::

    import purepymgcv as mg
    m = mg.gam("y ~ s(x0) + s(x1, bs='cr') + te(x2, x3)", data=df,
               family=mg.poisson(), method="REML")
    print(m.summary())
    m.predict(newdf, type="response", se_fit=True)
    b = mg.bam("y ~ s(x) + s(id, bs='re')", data=big, discrete=True, nthreads=8)

mgcv is Copyright (C) Simon N. Wood; this port is distributed under the
GPL (>= 2), like mgcv itself.
"""

from ._options import mgcv_options, set_mgcv_options
from ._version import MGCV_VERSION, __version__
from .api import gam
from .bamfit.driver import bam
from .control import GamControl, gam_control
from .families import (
    Family,
    Gamma,
    binomial,
    gaussian,
    inverse_gaussian,
    poisson,
    quasi,
    quasibinomial,
    quasipoisson,
)
from .families.censored import bcg, clog, cnorm, cpois
from .families.extended import CensoredResponse, betar, nb, ocat, scat, tw, ziP
from .inference.model import GAM
from .smooths.spec import s, te, ti

__all__ = [
    "CensoredResponse", "GAM", "Family", "GamControl", "Gamma", "MGCV_VERSION", "__version__", "bam", "bcg",
    "betar", "binomial", "clog", "cnorm", "cpois", "gam",
    "gam_control", "gaussian", "inverse_gaussian", "mgcv_options", "nb", "ocat", "poisson", "quasi",
    "quasibinomial", "quasipoisson", "s", "scat", "set_mgcv_options", "te", "ti", "tw", "ziP",
]
