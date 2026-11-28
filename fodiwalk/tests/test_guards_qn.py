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


def test_guard_after_set_rule():
    m = _model("plain", random_drop_rate=0.5)
    m.set_rule("anderson")
    with pytest.raises(ValueError, match="random_drop_rate"):
        m.augment_graph(None)


def test_guard_after_cfg_change(tiny):
    m = _model("anderson")
    try:
        m.cfg.random_drop_rate = 0.5
    except Exception:
        pytest.skip("cfg is frozen")
    with pytest.raises(ValueError, match="random_drop_rate"):
        m.augment_graph(tiny)


def test_memory_guard():
    with pytest.raises(ValueError, match="qn_memory"):
        _model("anderson", qn_memory=0)


def test_state_reset_on_new_D(cora):
    A, _ = cora
    m = _model("anderson")
    m.embed(A, epochs=3)
    assert m.opt_state
    m.augment_graph(A)
    assert m.opt_state == {}
    assert np.isfinite(np.asarray(m.embed(A, epochs=3))).all()
