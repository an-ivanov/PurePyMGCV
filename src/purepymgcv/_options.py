"""Package-wide defaults, a port of mgcv's ``set.mgcv.options`` (mgcv 1.9-5).

``set_mgcv_options()`` mirrors the R function; values left as ``None`` keep the
built-in mgcv defaults. Extensions: ``nthreads``, the default number of threads
used by ``gam``/``bam`` when not given explicitly (mgcv's default is 1), and
``limit_blas``: while its calls run PurePyMGCV limits BLAS (whose thread count is
one setting for the whole process with the OpenBLAS of numpy's and scipy's wheels)
to one thread, or to ``nthreads`` when fitting, which makes results independent of
the machine; set it to ``False`` to leave BLAS alone (see the README's Threads
section).
"""

from __future__ import annotations

from contextlib import contextmanager

_DEFAULTS = {
    "vc_logrange": 25.0,
    "s_bs": None,         # default basis for s() (None -> "tp")
    "xt": None,
    "te_bs": None,        # default marginal basis for te()/ti() (None -> "cr")
    "te_np": None,        # None -> True
    "ti_mc": None,
    "gam_method": None,   # None -> "GCV.Cp"
    "gam_optimizer": None,  # None -> ("outer", "newton")
    "bam_discrete": None,  # None -> False
    "plot_scheme": None,
    "nthreads": 1,
    "limit_blas": True,
}

_options = dict(_DEFAULTS)


def set_mgcv_options(vc_logrange=25.0, s_bs=None, xt=None, te_bs=None, te_np=None, ti_mc=None,
                     gam_method=None, gam_optimizer=None, bam_discrete=None, plot_scheme=None,
                     nthreads=None, limit_blas=None):
    """Set mgcv-style options (as in mgcv's ``set.mgcv.options``, plus the extensions
    ``nthreads`` and ``limit_blas``, which keep their values unless given)."""
    _options.update(vc_logrange=vc_logrange, s_bs=s_bs, xt=xt, te_bs=te_bs, te_np=te_np,
                    ti_mc=ti_mc, gam_method=gam_method, gam_optimizer=gam_optimizer,
                    bam_discrete=bam_discrete, plot_scheme=plot_scheme)
    if nthreads is not None:
        _options["nthreads"] = int(nthreads)
    if limit_blas is not None:
        _options["limit_blas"] = bool(limit_blas)


def get_option(name: str, default=None):
    v = _options.get(name)
    return default if v is None else v


@contextmanager
def mgcv_options(**kw):
    """Temporarily change options: ``with mgcv_options(s_bs="cr"): ...``."""
    old = dict(_options)
    _options.update(kw)
    try:
        yield
    finally:
        _options.clear()
        _options.update(old)
