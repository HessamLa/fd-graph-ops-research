#!/bin/env python3
"""optim.py -- axis C of the experiment: how a step becomes a new position.

`ForceDirected.updateZ` is the seam. The base class does `Z = Z + lr * dZ`, and
every rule here replaces that one line. The state of a rule lives in a dict
that the caller keeps, thus the functions stay pure.

  plain     `Z = Z + lr * dZ`. The rule of fodined today.
  momentum  heavy ball, `m = beta * m + dZ` [13]. One state array.
  nesterov  the look-ahead form of the same [13]. One state array.
  adam      `m` and `v`, with the bias correction [11]. TWO state arrays,
            thus 1.16 GB more at 1.13M nodes and 128 dimensions. That is
            hypothesis H6, and it is arithmetic, not a guess.
  fa2       the local speed of ForceAtlas2 [10]. Each node gets its own step
            size, from its "swinging": a node that changes direction at
            every epoch is going too fast, thus its step decreases. It is
            the force-directed answer to the problem that Adam solves.
  anderson  Anderson mixing on the root problem `dZ = 0`. Valid for every
            pair policy. `2*memory + 2` state arrays.
  lbfgs_m   L-BFGS in the degree-weighted metric. Valid ONLY for a
            gradient field, thus `pairs="walk"`. `2*memory + 2` arrays.
            Both need `random_drop_rate = 0`.

`dZ` here is a FORCE, and not the gradient of a loss. Thus a large `dZ`
means "this node must move far", and a rule that divides by the size of
`dZ` throws that information away. Adam does exactly that, and hypothesis
H5 says that it will cost quality.
"""
# Provenance: moved VERBATIM from `fodiwalk/misc/optim.py` on 2026-08-26,
# with the engine that dispatches through it: `ForceDirected.set_rule` is
# at the repository root now and a relative import cannot reach `fodiwalk`.
# `fodiwalk/misc/optim.py` was a forwarder and is deleted (2026-08-27).
# `fodiwalk.misc` still re-exports RULES and STATE_ARRAYS from here.
# Provenance: moved from `experiments/fdwalk/optim.py` on 2026-08-19.
# Verbatim: not one line of a body changed.
from __future__ import annotations

import jax
import jax.numpy as jnp


def step_plain(Z, dZ, lr, state, epoch):
    return Z + lr * dZ, state


def step_momentum(Z, dZ, lr, state, epoch, beta: float = 0.9):
    m = state.get("m")
    m = dZ if m is None else beta * m + dZ
    state["m"] = m
    return Z + lr * m, state


def step_nesterov(Z, dZ, lr, state, epoch, beta: float = 0.9):
    """The look-ahead form: the step uses `dZ` one more time.

    `Z + lr * (dZ + beta * m_new)`. The gradient is the one of the current
    position, thus this is the practical form, and not the exact original.
    """
    m = state.get("m")
    m = dZ if m is None else beta * m + dZ
    state["m"] = m
    return Z + lr * (dZ + beta * m), state


def step_adam(Z, dZ, lr, state, epoch, b1: float = 0.9, b2: float = 0.999,
              eps: float = 1e-8):
    m, v = state.get("m"), state.get("v")
    m = (1 - b1) * dZ if m is None else b1 * m + (1 - b1) * dZ
    v = (1 - b2) * dZ ** 2 if v is None else b2 * v + (1 - b2) * dZ ** 2
    state["m"], state["v"] = m, v
    t = epoch + 1
    mh = m / (1 - b1 ** t)
    vh = v / (1 - b2 ** t)
    return Z + lr * mh / (jnp.sqrt(vh) + eps), state


def step_fa2(Z, dZ, lr, state, epoch, k_s: float = 0.1, k_max: float = 10.0):
    """The local speed of ForceAtlas2 [10], for each node.

    swinging  = |dZ - dZ_previous|, thus how much the direction changes.
    traction  = |dZ + dZ_previous| / 2, thus how much it goes one way.
    speed     = k_s * traction / (1 + sqrt(swinging)), and a ceiling holds
                one node from a jump.

    A node that swings gets a small step, and a node that goes one way gets
    a large one. The size of the force stays in the step, thus this rule
    keeps the physics that Adam removes.
    """
    prev = state.get("prev")
    if prev is None:
        state["prev"] = dZ
        return Z + lr * dZ, state
    swing = jnp.linalg.norm(dZ - prev, axis=1, keepdims=True)
    tract = jnp.linalg.norm(dZ + prev, axis=1, keepdims=True) / 2.0
    speed = k_s * tract / (1.0 + jnp.sqrt(swing))
    speed = jnp.minimum(speed, k_max)
    state["prev"] = dZ
    return Z + lr * speed * dZ, state


# ---------------------------------------------------------------------------
# UPDATE 2026-08-18 -- the roster that CLAUDE.md asks for
# ---------------------------------------------------------------------------
# Nothing above is removed. Three rules are added, because the instruction
# names five and only three of the five existed:
#
#   "No optimizer"  -> `plain`, above. Already present.
#   "Velocity"      -> `velocity`, below. NOT the same as `momentum` above.
#   "SGD"           -> `sgd`, below. See the note on what it means here.
#   "Adam"          -> `adam`, above. Already present.
#   "SQN"           -> `sqn`, below.


def step_velocity(Z, dZ, lr, state, epoch, eta: float = 0.3):
    """`v = eta*dZ + (1-eta)*v0` ; `Z = Z + lr*v` ; `v0 = v`.

    This is an EXPONENTIAL MOVING AVERAGE of the force, and it is NOT the
    `momentum` rule above. The difference is the steady-state gain, and it
    is not a detail:

        momentum  `m = beta*m + dZ`        -> m -> dZ/(1-beta),  gain 10 at
                                              beta = 0.9
        velocity  `v = eta*dZ + (1-eta)*v` -> v -> dZ,           gain 1

    Thus `momentum` multiplies the effective learning rate by `1/(1-beta)`
    and `velocity` does not. A learning rate tuned for one is wrong for the
    other, and the two must never be read as the same rule.

    One state array.
    """
    v = state.get("v")
    v = dZ if v is None else eta * dZ + (1.0 - eta) * v
    state["v"] = v
    return Z + lr * v, state


def step_sgd(Z, dZ, lr, state, epoch, frac: float = 0.5, seed: int = 0):
    """A stochastic ROW schedule: update a random `frac` of the rows.

    **This is an interpretation, and the instruction is ambiguous.** The
    list in `CLAUDE.md` names "No optimizer: Z = Z + lr*dZ" AND "SGD" as
    two different entries, thus "SGD" must mean something that `plain` does
    not. The engine is already full-batch over one plan, thus the only
    stochastic element available is WHICH ROWS move. That is the reading
    taken here, and it is the one with evidence behind it:
    `../drop_strategies/REPORT.md` drops half of the rows of each epoch and
    loses no AUC.

    The rule is unbiased over the epochs -- every row moves in expectation
    -- which is exactly the property that PLAN.md's axis E note says a
    non-symmetric `D` does NOT have. Thus this rule also serves as the
    control for that argument.

    Zero state arrays. The mask is drawn from `epoch`, thus a run repeats.
    """
    key = jax.random.PRNGKey(seed + epoch)
    keep = jax.random.bernoulli(key, frac, (Z.shape[0], 1))
    return Z + lr * jnp.where(keep, dZ, 0.0), state


def step_sqn(Z, dZ, lr, state, epoch, memory: int = 3, eps: float = 1e-10):
    """Stochastic Quasi-Newton, L-BFGS two-loop recursion.

    **The justification, which must be stated because it is not obvious.**
    `dZ` here is a FORCE and not the gradient of a loss, thus there is no
    objective for a curvature pair `(s, y)` to approximate -- and a
    quasi-Newton method exists only relative to an objective. The step is
    defensible for ONE reason: a force-directed layout IS the negative
    gradient of a layout energy `U`, thus `g = -dZ` is a gradient, of `U`,
    and the pairs `(s, y)` approximate the Hessian of `U`.

    **The reservation, and it is real.** That identity holds only when the
    force field is CONSERVATIVE. Ours is not exactly: the law's `1/deg(u)` is a
    per-ROW normalisation. The row sum of `u` is divided by `deg(u)` and
    the row sum of `v` by `deg(v)`, thus the force from `v` on `u` and from
    `u` on `v` differ, and a non-reciprocal field has no scalar potential.
    Thus `g = -dZ` is an APPROXIMATE gradient, and `sqn` here is a
    heuristic and not a method with a convergence proof. It is run because the
    instruction asks for it, and this docstring is the honest statement of
    what it is.

    **The curvature guard.** A pair with `s . y <= 0` is SKIPPED, which is
    the standard safeguard for a non-convex objective. Without it the
    approximated inverse Hessian stops being positive definite and the step
    can point uphill.

    **Memory, and it is the reason this may not reach 1.13M nodes.**
    `2 * memory` arrays of the shape of `Z`, plus the previous `Z` and `g`.
    At n = 1,134,890 and d = 64 one array is 290 MB, thus `memory = 3`
    costs 6 * 290 = 1.74 GB, and `memory = 5` costs 2.9 GB. That is
    hypothesis H6 measured rather than assumed.
    """
    g = -dZ                                   # the approximate gradient
    Zp, gp = state.get("Zp"), state.get("gp")
    S, Y = state.get("S", []), state.get("Y", [])

    if Zp is not None:
        s, y = Z - Zp, g - gp
        sy = jnp.vdot(s, y)
        if float(sy) > eps:                   # the curvature guard
            S.append(s); Y.append(y)
            if len(S) > memory:
                S.pop(0); Y.pop(0)
    state["Zp"], state["gp"], state["S"], state["Y"] = Z, g, S, Y

    if not S:
        return Z + lr * dZ, state             # no curvature yet: plain

    # two-loop recursion on `q = g`
    q = g
    alpha, rho = [], []
    for s, y in zip(reversed(S), reversed(Y)):
        r = 1.0 / jnp.vdot(y, s)
        a = r * jnp.vdot(s, q)
        q = q - a * y
        alpha.append(a); rho.append(r)
    s_l, y_l = S[-1], Y[-1]
    q = q * (jnp.vdot(s_l, y_l) / jnp.vdot(y_l, y_l))     # H0 scaling
    for (s, y), a, r in zip(zip(S, Y), reversed(alpha), reversed(rho)):
        b = r * jnp.vdot(y, q)
        q = q + s * (a - b)
    return Z - lr * q, state                  # q approximates H^-1 g


# ---------------------------------------------------------------------------
# UPDATE 2026-11-28 -- stage 3: solvers for `F(Z) = dZ = 0`
# ---------------------------------------------------------------------------
# Nothing above is changed. Two rules are added. Both treat the embedding as
# the root problem `F(Z) = 0`, with `F` the output of the force kernel.
#
#   anderson  Anderson mixing, type II. Needs no energy and no symmetric
#             Jacobian, thus it is valid for EVERY pair policy.
#   lbfgs_m   L-BFGS in the degree-weighted metric. Valid ONLY when `F` is a
#             gradient field, thus `pairs="walk"`. `pairs="nbr_walk"` is
#             not a gradient field (measured).
#
# Both need `random_drop_rate = 0`: a row mask changes `dZ` without a move
# of `Z`, thus a history pair then records the mask and not the problem.
# Both hold `2*memory + 2` arrays of the shape of `Z`.


def step_anderson(Z, dZ, lr, state, epoch, memory: int = 3,
                  rcond: float = 1e-6):
    """Anderson mixing, type II, with mixing factor `lr`.

    The plain step is the fixed-point map `G(Z) = Z + lr*F(Z)`. The last
    `memory` moves `dS = Z - Z_prev` and force changes `dF = dZ - dZ_prev`
    give `gamma = argmin |dZ - dF gamma|`, and then
    `Z_new = Z + lr*dZ - (dS + lr*dF) gamma`. With no history this is the
    plain step. `gamma` does not change with `lr`, thus an `lr_schedule`
    does not spoil the history.

    `gamma` comes from the `m x m` Gram matrix `dF^T dF` and not from a
    least-squares solve on the `(n*d) x m` stack: no stack is built, thus
    the peak memory stays at the state. An eigenvalue at or below
    `rcond * max eigenvalue` is dropped (a singular value below
    `sqrt(rcond)` of the largest). Thus `rcond = 1e-6` stays above the
    float32 round-off of the Gram matrix. A zero `dF` gives `gamma = 0`,
    thus the plain step. No host sync.

    State: `S`, `dF` (each `memory` arrays), `Zp`, `Fp`.
    """
    S, dF = state.setdefault("S", []), state.setdefault("dF", [])
    if "Zp" in state:
        if len(S) >= memory:                  # drop the oldest pair first,
            S.pop(0); dF.pop(0)               # thus never memory+1 pairs
        S.append(Z - state["Zp"]); dF.append(dZ - state["Fp"])
    state["Zp"], state["Fp"] = Z, dZ
    if not S:
        return Z + lr * dZ, state
    G = jnp.array([[jnp.vdot(a, b) for b in dF] for a in dF])
    rhs = jnp.array([jnp.vdot(a, dZ) for a in dF])
    e, V = jnp.linalg.eigh(G)
    keep = e > rcond * e.max()               # all False when dF = 0
    inv = jnp.where(keep, 1.0 / jnp.where(keep, e, 1.0), 0.0)
    gamma = V @ (inv * (V.T @ rhs))
    step = lr * dZ
    for c, s, f in zip(gamma, S, dF):
        step = step - c * (s + lr * f)
    return Z + step, state


def two_loop(g, S, Y, w):
    """`H g`, with `H` the L-BFGS inverse-Hessian estimate in metric `w`.

    The inner product is `<a, b> = sum(w * a * b)`, with `w` of shape
    `(n, 1)`. The start matrix is `(<s,y>/<y,y>) I` of the newest pair.
    Every pair must have `<s, y> > 0`; `step_lbfgs_m` makes sure of it.
    """
    ip = lambda a, b: jnp.sum(w * a * b)
    q, al, rho = g, [], []
    for s, y in zip(reversed(S), reversed(Y)):      # newest to oldest
        r = 1.0 / ip(y, s)
        a = r * ip(s, q)
        q = q - a * y
        al.append(a); rho.append(r)
    s, y = S[-1], Y[-1]
    q = q * (ip(s, y) / ip(y, y))                   # start matrix
    for (s, y), a, r in zip(zip(S, Y), reversed(al), reversed(rho)):
        b = r * ip(y, q)                            # oldest to newest
        q = q + s * (a - b)
    return q


def step_lbfgs_m(Z, dZ, lr, state, epoch, deg, memory: int = 3,
                 eps: float = 1e-6):
    """L-BFGS in the degree-weighted metric `M = diag(deg) (x) I`.

    For `pairs="walk"` the law gives `dZ = -M^-1 grad U`, thus `g = -dZ`
    is the slope of the energy `U` measured with `M`. Every inner product
    here uses `M`: `<a, b> = sum_u deg_u * a_u . b_u`. Then `<s, y>` is the
    true curvature of `U`, and the two-loop result is a quasi-Newton step.
    The old `sqn` rule uses the Euclidean product, thus its `<s, y>` mixes
    the curvature with the `1/deg` of the law.

    `deg` is the divisor of the force law, shape `(n,)`. A row with
    `deg = 0` gets the weight 1, thus no inner product is zero by force.

    No line search: the kernel gives no value of `U`. Two guards replace it.
    A pair is kept only if `<s,y> > eps * <s,s>` (one host sync per epoch;
    a non-finite pair also fails it). A direction that does not point
    downhill, or is not finite, is replaced by the plain step on the device,
    with no host sync; `n_uphill` counts them as a device scalar.

    State: `S`, `Y` (each `memory` arrays), `Zp`, `gp`.
    """
    w = jnp.where(deg > 0, deg, 1).astype(Z.dtype).reshape(-1, 1)
    g = -dZ
    S, Y = state.setdefault("S", []), state.setdefault("Y", [])
    if "Zp" in state:
        s, y = Z - state["Zp"], g - state["gp"]
        if float(jnp.sum(w * s * y)) > eps * float(jnp.sum(w * s * s)):
            if len(S) >= memory:              # drop the oldest pair first
                S.pop(0); Y.pop(0)
            S.append(s); Y.append(y)
        else:
            state["n_skip"] = state.get("n_skip", 0) + 1
    state["Zp"], state["gp"] = Z, g
    if not S:
        return Z + lr * dZ, state
    q = two_loop(g, S, Y, w)
    ok = jnp.sum(w * g * q) > 0               # False when NaN
    state["n_uphill"] = state.get("n_uphill", 0) + (~ok).astype(jnp.int32)
    return jnp.where(ok, Z - lr * q, Z + lr * dZ), state


RULES = {"plain": step_plain, "momentum": step_momentum,
         "nesterov": step_nesterov, "adam": step_adam, "fa2": step_fa2,
         "velocity": step_velocity, "sgd": step_sgd, "sqn": step_sqn,
         "anderson": step_anderson, "lbfgs_m": step_lbfgs_m}

# How many arrays of the size of `Z` each rule holds. The report needs this
# number at 1M nodes, where it decides what fits on the card.
STATE_ARRAYS = {"plain": 0, "momentum": 1, "nesterov": 1, "adam": 2,
                "fa2": 1, "velocity": 1, "sgd": 0, "sqn": 8,
                "anderson": 8, "lbfgs_m": 8}
# `sqn`, `anderson` and `lbfgs_m` at the default memory = 3 hold 2*3
# history arrays plus the previous `Z` and `dZ` (or `g`), thus 8. They are
# the only rules whose cost depends on a parameter.

_MEMORY_RULES = ("sqn", "anderson", "lbfgs_m")


def state_arrays(name: str, memory: int = 3) -> int:
    """How many arrays of the shape of `Z` a rule holds.

    `sqn`, `anderson` and `lbfgs_m` depend on a parameter: `2*memory`
    history arrays, plus the previous `Z` and `dZ` (or `g`).
    """
    return 2 * memory + 2 if name in _MEMORY_RULES else STATE_ARRAYS[name]
