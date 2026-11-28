"""test_rules_qn.py -- unit tests of the rules `anderson` and `lbfgs_m`.

Small synthetic problems only. No graph data is needed.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from forcedirected import optim


@pytest.fixture
def x64():
    """Run a test in float64, then restore the old setting."""
    old = jax.config.jax_enable_x64
    jax.config.update("jax_enable_x64", True)
    yield
    jax.config.update("jax_enable_x64", old)


def _count_arrays(state, shape):
    """Count the arrays of shape `shape` in a rule state, lists included."""
    num = 0
    for v in state.values():
        for a in (v if isinstance(v, list) else [v]):
            if hasattr(a, "shape") and tuple(a.shape) == tuple(shape):
                num += 1
    return num


def _run(rule, F, Z, steps, lr=1.0, lr_fn=None, **kw):
    """Iterate `rule` and return the list of residual norms |F(Z)|."""
    state, res = {}, []
    for ep in range(steps):
        dZ = F(Z)
        res.append(float(jnp.linalg.norm(dZ)))
        step_lr = lr if lr_fn is None else lr_fn(ep)
        Z, state = rule(Z, dZ, step_lr, state, ep, **kw)
    return res, Z, state


def _first_below(res, tol):
    """Index of the first residual below `tol`, else `len(res)`."""
    return next((i for i, r in enumerate(res) if r < tol), len(res))


def _lin_problem(dtype=np.float64):
    """`F(Z) = B - A Z`, with a non-symmetric A of eigenvalues in [0.02, 1]."""
    rng = np.random.default_rng(0)
    n, d = 30, 2
    D = np.diag(np.linspace(0.02, 1.0, n))
    K = rng.standard_normal((n, n))
    A = D + 0.05 * (K - K.T)                      # skew part: not symmetric
    B = rng.standard_normal((n, d))
    A, B = jnp.asarray(A.astype(dtype)), jnp.asarray(B.astype(dtype))
    Z0 = jnp.zeros((n, d), dtype=dtype)
    return (lambda Z: B - A @ Z), Z0


# 1. two_loop against a dense BFGS matrix --------------------------------

def test_two_loop_dense_bfgs(x64):
    """`two_loop` equals the dense BFGS inverse matrix in metric `M`."""
    rng = np.random.default_rng(3)
    n, d = 6, 2
    N = n * d
    w = rng.uniform(1, 9, (n, 1))
    M = np.diag(np.repeat(w[:, 0], d))
    Q = rng.standard_normal((N, N))
    Q = Q @ Q.T + N * np.eye(N)                   # SPD Hessian of U
    P = np.linalg.inv(M) @ Q                      # y = M^-1 Q s
    S = [rng.standard_normal(N) for _ in range(3)]
    Y = [P @ s for s in S]
    H = (S[-1] @ M @ Y[-1]) / (Y[-1] @ M @ Y[-1]) * np.linalg.inv(M)
    I = np.eye(N)
    for s, y in zip(S, Y):                        # oldest to newest
        r = 1.0 / (y @ M @ s)
        H = (I - r * np.outer(s, y @ M)) @ H @ (I - r * np.outer(M @ y, s)) \
            + r * np.outer(s, s)
    g = rng.standard_normal(N)
    q_ref = H @ (M @ g)                           # the slope is M g
    to2 = lambda v: jnp.asarray(v.reshape(n, d))
    S2, Y2 = [to2(s) for s in S], [to2(y) for y in Y]

    q = np.asarray(optim.two_loop(to2(g), S2, Y2, jnp.asarray(w))).ravel()
    assert np.linalg.norm(q - q_ref) / np.linalg.norm(q_ref) < 1e-10

    q1 = np.asarray(optim.two_loop(to2(g), S2, Y2, jnp.ones((n, 1)))).ravel()
    assert np.linalg.norm(q1 - q_ref) / np.linalg.norm(q_ref) > 0.1


# 2. anderson ------------------------------------------------------------

def test_anderson_beats_plain(x64):
    F, Z0 = _lin_problem()
    r_plain, _, _ = _run(optim.step_plain, F, Z0, 400)
    r_and, _, _ = _run(optim.step_anderson, F, Z0, 400)
    tol = 1e-4
    i_and, i_plain = _first_below(r_and, tol), _first_below(r_plain, tol)
    assert i_and < 400
    assert i_and < i_plain


def test_anderson_zero_residual(x64):
    Z = jnp.ones((5, 2))
    state = {}
    for ep in range(4):
        Z, state = optim.step_anderson(Z, jnp.zeros_like(Z), 1.0, state, ep)
    assert bool(jnp.all(jnp.isfinite(Z)))
    np.testing.assert_array_equal(np.asarray(Z), np.ones((5, 2)))


def test_anderson_float32():
    F, Z0 = _lin_problem(np.float32)
    assert Z0.dtype == jnp.float32
    res, Z, _ = _run(optim.step_anderson, F, Z0, 10)
    assert Z.dtype == jnp.float32
    assert bool(jnp.all(jnp.isfinite(Z)))


# 3. lbfgs_m -------------------------------------------------------------

def _quad_problem(zero_deg=False):
    """`F(Z) = -M^-1 Q Z`, with Q SPD and `M = diag(deg)`."""
    rng = np.random.default_rng(1)
    n, d = 30, 2
    deg = rng.uniform(1, 20, n)
    if zero_deg:
        deg[0] = 0.0
    K = rng.standard_normal((n, n))
    Q = K @ K.T / n + 0.1 * np.eye(n)
    if zero_deg:
        Q[0, :] = Q[:, 0] = 0.0                   # isolated node
    w = np.where(deg > 0, deg, 1.0)
    Q, w = jnp.asarray(Q), jnp.asarray(w)
    F = lambda Z: -(Q @ Z) / w[:, None]
    Z0 = jnp.asarray(rng.standard_normal((n, d)))
    return F, Z0, jnp.asarray(deg)


def test_lbfgs_m_beats_plain(x64):
    F, Z0, deg = _quad_problem()
    steps = 300
    r_plain, _, _ = _run(optim.step_plain, F, Z0, steps, lr=1.0)
    r_lb, _, _ = _run(optim.step_lbfgs_m, F, Z0, steps, deg=deg)
    tol = 1e-6 * r_lb[0]
    i_lb, i_plain = _first_below(r_lb, tol), _first_below(r_plain, tol)
    assert i_lb < steps
    assert i_lb < i_plain


def test_lbfgs_m_zero_deg(x64):
    F, Z0, deg = _quad_problem(zero_deg=True)
    assert float(deg[0]) == 0.0
    res, Z, _ = _run(optim.step_lbfgs_m, F, Z0, 30, deg=deg)
    assert bool(jnp.all(jnp.isfinite(Z)))
    assert np.all(np.isfinite(res))


@pytest.mark.parametrize("rule, kw", [
    (optim.step_lbfgs_m, {}), (optim.step_anderson, {})])
@pytest.mark.parametrize("memory", [2, 3])
def test_state_size(x64, rule, kw, memory):
    F, Z0, deg = _quad_problem()
    if rule is optim.step_lbfgs_m:
        kw = {"deg": deg}
    _, Z, state = _run(rule, F, Z0, 3 * memory + 5, memory=memory, **kw)
    assert _count_arrays(state, Z.shape) <= 2 * memory + 2


# 4. registry ------------------------------------------------------------

def test_state_arrays_and_rules():
    assert optim.state_arrays("anderson", 3) == 8
    assert optim.state_arrays("lbfgs_m", 5) == 12
    assert "anderson" in optim.RULES and "lbfgs_m" in optim.RULES


# 5. anderson with lr != 1 -----------------------------------------------

@pytest.mark.parametrize("lr_fn", [
    lambda ep: 0.5,
    lambda ep: 1.0 / (1 + 0.1 * ep),              # lr changes between calls
    lambda ep: 0.8 if ep % 2 else 0.4])
def test_anderson_lr(x64, lr_fn):
    F, Z0 = _lin_problem()
    res, _, _ = _run(optim.step_anderson, F, Z0, 150, lr_fn=lr_fn)
    assert np.all(np.isfinite(res))
    assert res[-1] < 1e-2 * res[0]
