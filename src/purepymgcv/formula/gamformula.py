"""Split a GAM formula into parametric and smooth parts: port of mgcv
``interpret.gam0`` (``mgcv.r``) for single linear predictor models.

``y ~ x + fac + s(z, k = 20) + te(u, v) + offset(log(e))`` becomes:

* ``pf``: the parametric formula ``y ~ x + fac + offset(log(e))``,
* ``smooth_specs``: one spec per s()/te()/ti() term (in term order),
* ``fake_names``: every variable expression the model frame must contain
  (parametric variables, smooth covariates and ``by`` variables),
* ``pred_names``: the underlying data column names (for prediction checks).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .parser import Call, Name, Node, deparse, parse, parse_formula
from .terms import TermsInfo, terms_formula

__all__ = ["SplitGamFormula", "interpret_gam"]

SPECIALS = ("s", "te", "ti", "t2")


@dataclass
class SplitGamFormula:
    response: Node | None
    response_label: str | None
    pf: str
    pfok: bool
    pterms: TermsInfo
    smooth_specs: list = field(default_factory=list)
    fake_names: list = field(default_factory=list)
    pred_names: list = field(default_factory=list)
    offset_labels: list = field(default_factory=list)
    formula: str = ""

    @property
    def model_frame_variables(self) -> list[str]:
        """Labels of every variable needed in the model frame (response first)."""
        out = []
        if self.response_label is not None:
            out.append(self.response_label)
        for lab in self.pterms.var_labels:
            if lab not in out:
                out.append(lab)
        for lab in self.fake_names:
            if lab not in out:
                out.append(lab)
        return out


def _all_vars(node: Node, out: list):
    """R ``all.vars``: names of variables in an expression (no function names)."""
    from .parser import Arg, BinOp, Index, Paren, UnaryOp

    if isinstance(node, Name):
        if node.id not in out and node.id != ".":
            out.append(node.id)
    elif isinstance(node, Call):
        for a in node.args:
            _all_vars(a.value, out)
    elif isinstance(node, BinOp):
        if node.op == "$":
            _all_vars(node.left, out)
        else:
            _all_vars(node.left, out)
            _all_vars(node.right, out)
    elif isinstance(node, (UnaryOp,)):
        _all_vars(node.operand, out)
    elif isinstance(node, Paren):
        _all_vars(node.expr, out)
    elif isinstance(node, Index):
        _all_vars(node.obj, out)
        for a in node.args:
            _all_vars(a.value, out)
    _ = Arg
    return out


def interpret_gam(formula, env=None, data_names=None) -> SplitGamFormula:
    """Port of mgcv ``interpret.gam0`` for a formula string."""
    from ..smooths.spec import smooth_spec_from_call

    if isinstance(formula, SplitGamFormula):
        return formula
    ftxt = str(formula)
    tf = terms_formula(ftxt, specials=SPECIALS, data_names=data_names)
    nt = len(tf.terms)
    response = tf.response
    response_label = deparse(response) if response is not None else None
    special_vars = set()
    for sp in SPECIALS:
        special_vars.update(tf.specials.get(sp, []))
    av: list[str] = []
    smooth_specs = []
    for i in range(nt):
        t = tf.terms[i]
        smooth_var = [j for j in t if j in special_vars]
        if smooth_var:
            if len(t) > 1:
                raise ValueError(f"smooth term {tf.term_labels[i]} can not appear in an interaction")
            node = tf.variables[smooth_var[0]]
            if node.fname == "t2":
                raise NotImplementedError("t2() terms are not supported yet")
            smooth_specs.append(smooth_spec_from_call(node, env))
        else:
            av.append(tf.term_labels[i])
    offset_labels = [tf.var_labels[j] for j in tf.offset]
    for lab in offset_labels:
        av.append(lab)
    resp_txt = "" if response_label is None else response_label
    pf = f"{resp_txt} ~ " + " + ".join(av) if av else f"{resp_txt} ~ "
    kp = len(av) + 1
    if not tf.intercept:
        pf = pf + "-1"
        pfok = kp > 1
    else:
        pfok = True
        if kp == 1:
            pf = pf + "1"
    pf = pf.strip()
    pterms = terms_formula(pf)
    fake = list(av)
    for spec in smooth_specs:
        fake.extend(spec.term)
        if spec.by != "NA":
            fake.append(spec.by)
    pred = []
    for lab in fake:
        _all_vars(parse(lab), pred)
    return SplitGamFormula(response=response, response_label=response_label, pf=pf, pfok=pfok,
                           pterms=pterms, smooth_specs=smooth_specs, fake_names=fake,
                           pred_names=pred, offset_labels=offset_labels, formula=ftxt)


_ = parse_formula
