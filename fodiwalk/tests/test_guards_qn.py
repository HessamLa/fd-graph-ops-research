"""test_guards_qn.py -- the guards and a short run of `anderson`, `lbfgs_m`."""
from __future__ import annotations

import numpy as np
import pytest

from fodiwalk import Fodiwalk


def _model(optim, **kw):
    base = dict(n_dim=8, seed=42, verbosity=0, walks=3, walk_len=8,
                pairs="walk", weight="min_gap", force="fdlinear",
                random_drop_rate=0.0, optim=optim)
    base.update(kw)
    return Fodiwalk(**base)


@pytest.mark.parametrize("optim", ["anderson", "lbfgs_m"])
def test_drop_guard(optim):
    with pytest.raises(ValueError, match="random_drop_rate"):
        _model(optim, random_drop_rate=0.5)


def test_pairs_guard():
    with pytest.raises(ValueError, match="pairs"):
        _model("lbfgs_m", pairs="nbr_walk")


@pytest.mark.parametrize("optim", ["anderson", "lbfgs_m"])
def test_runs_on_cora(cora, optim):
    A, _ = cora
    Z = _model(optim).embed(A, epochs=3)
    assert np.isfinite(np.asarray(Z)).all()
