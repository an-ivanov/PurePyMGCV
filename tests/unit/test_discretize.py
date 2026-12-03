"""Unit tests for the bam(discrete=TRUE) discretization helpers (bam/discretize.py).

Bit-level agreement of the whole discretization with mgcv is covered by
tests/parity/test_bam_discrete.py; these check the building blocks.
"""

import numpy as np
import pandas as pd
import pytest

from purepymgcv._rrng import RRandom
from purepymgcv.bamfit.discretize import (
    check_term,
    compress_df,
    r_as_character,
    tens2matrix,
    terms2tensor,
    tero,
    uniquecombs_ordered,
)
from purepymgcv.formula.design import model_matrix
from purepymgcv.formula.evaluate import Factor
from purepymgcv.formula.frame import model_frame
from purepymgcv.formula.terms import terms_formula
from purepymgcv.smooths.spec import make_te


def test_r_as_character_matches_r():
    # expected strings produced by R 4.5 as.character()
    x = [0.1 + 0.2, 1 / 3, 1e5, 123456, 1e-4, 0.0012, 1e15, 123456789012345678, 2 / 3 * 1e-5,
         100000.1, -0.5, 0.0, 5e-324, 0.000123456789012345678]
    assert r_as_character(x) == [
        "0.3", "0.333333333333333", "1e+05", "123456", "1e-04", "0.0012", "1e+15",
        "123456789012345680", "6.66666666666667e-06", "100000.1", "-0.5", "0",
        "4.94065645841247e-324", "0.000123456789012346"]


def test_uniquecombs_ordered_uses_text_order():
    # R orders multi-column unique rows by paste0(x1, "*", x2) in the C locale: "10*1" < "9*2"
    xu, idx = uniquecombs_ordered([np.array([9.0, 10.0, 9.0, 10.0]), np.array([2.0, 1.0, 2.0, 1.0])])
    assert xu[0].tolist() == [10.0, 9.0] and xu[1].tolist() == [1.0, 2.0]
    assert idx.tolist() == [1, 0, 1, 0]
    xu, idx = uniquecombs_ordered([np.array([3.0, 1.0, 2.0, 1.0])])
    assert xu[0].tolist() == [1.0, 2.0, 3.0] and idx.tolist() == [2, 0, 1, 0]


def test_compress_df_all_unique_returns_data():
    x = np.array([0.3, 0.1, 0.2])
    cols, idx, nu = compress_df([x], rng=RRandom(1))
    assert nu == 3 and idx.tolist() == [0, 1, 2]
    assert np.array_equal(cols[0], x)


def test_compress_df_index_reconstructs_values_and_rounds():
    rng = np.random.default_rng(0)
    x = rng.uniform(size=5000)
    cols, idx, nu = compress_df([x], m=50, rng=RRandom(8547))
    assert nu <= 50
    grid = np.linspace(x.min(), x.max(), 50)
    # every observation maps to the nearest grid point
    assert np.max(np.abs(cols[0][idx] - x)) <= (grid[1] - grid[0]) / 2 + 1e-12
    # few unique values: kept exactly, shuffled
    z = np.repeat([1.5, -2.0, 7.0], 10)
    cols, idx, nu = compress_df([z], rng=RRandom(8547))
    assert nu == 3 and np.array_equal(cols[0][idx], z)
    assert sorted(cols[0].tolist()) == [-2.0, 1.5, 7.0]


def test_compress_df_factor_and_joint():
    f = Factor(np.array([2, 0, 2, 1, 0], dtype=np.int32), ["a", "b", "c"])
    x = np.array([1.0, 2.0, 1.0, 3.0, 2.0])
    cols, idx, nu = compress_df([f, x], rng=RRandom(8547))
    assert nu == 3
    assert isinstance(cols[0], Factor) and cols[0].levels == ["a", "b", "c"]
    assert np.array_equal(cols[0].codes[idx], f.codes)
    assert np.array_equal(cols[1][idx], x)


def test_check_term():
    rec = {"vnames": ["x", "z", "w"], "ki": [1, 1, 2], "d": [2, 2, 1]}
    assert check_term(["x", "z"], rec) == 1
    assert check_term(["w"], rec) == 2
    assert check_term(["v"], rec) == 0
    with pytest.raises(ValueError):
        check_term(["x"], rec)


def test_tero_moves_largest_margin_last():
    s = make_te("x", "z", k=[8, 5])
    s = tero(s)
    assert [mg.term for mg in s.margin] == [["z"], ["x"]]
    assert s.term == ["z", "x"] and s.label == "te(z,x)"
    s2 = tero(make_te("x", "z", k=[5, 8]))
    assert s2.term == ["x", "z"] and s2.label == "te(x,z)"


def test_terms2tensor_reproduces_model_matrix():
    rng = np.random.default_rng(1)
    n = 40
    df = pd.DataFrame({"x": rng.uniform(size=n), "u": rng.uniform(size=n),
                       "fac": pd.Categorical(rng.choice(["a", "b", "c"], n)),
                       "g": pd.Categorical(rng.choice(["p", "q"], n))})
    for f in ["~ x + fac + x:fac", "~ fac:g + u", "~ x + u - 1", "~ fac + g + fac:g"]:
        tf = terms_formula(f)
        mf = model_frame(tf.var_labels, df)
        X, spec = model_matrix(tf, mf)
        tt = terms2tensor(spec, mf)
        assert np.allclose(tens2matrix(tt.X, tt.ts, tt.dt), X), f
        assert sum(tt.p) == X.shape[1]
