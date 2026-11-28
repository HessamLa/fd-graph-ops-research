"""One benchmark run: one method x pair policy x seed, in its own process.

Own process, thus `ru_maxrss` is the peak memory of this run alone.
Prints one JSON line and appends it to `results/{pairs}_{method}[_control]_s{seed}.jsonl`.
"""
import argparse, json, os, resource, subprocess, sys, time
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SCRATCH = ("/tmp/claude-0/-home-user-fd-graph-ops-research/"
           "ddb2a9cf-1301-5034-ae2b-12e4a3011788/scratchpad")
sys.path.insert(0, ROOT)
import numpy as np
import jax, jax.numpy as jnp
from fodiwalk import Fodiwalk
from fodiwalk.make_graph import load
from forcedirected import optim

p = argparse.ArgumentParser()
p.add_argument("--method", required=True, choices=["forcedirected", "plain_drop0", "sqn_old", "lbfgs_m", "anderson"])
p.add_argument("--pairs", required=True, choices=["walk", "nbr_walk"])
p.add_argument("--seed", type=int, required=True)
p.add_argument("--epochs", type=int, default=200)
p.add_argument("--lr", type=float, default=1.0)
p.add_argument("--graph", default="cora")
p.add_argument("--control", action="store_true", help="lbfgs_m on a non-gradient field")
a = p.parse_args()
MEM, D_DIM, N_1P13M = 3, 64, 1134890
CK = (50, 100, 150, 200)

# Rule lookup. FALLBACK: until `optim.py` holds `anderson` and `lbfgs_m`,
# import the drafts from the scratchpad.
name = {"forcedirected": "plain", "plain_drop0": "plain", "sqn_old": "sqn"}.get(a.method, a.method)
if name in optim.RULES:
    rule = optim.RULES[name]
else:
    sys.path.insert(0, SCRATCH)
    from anderson import step_anderson
    from lbfgs_m import step_lbfgs_m
    rule = {"anderson": step_anderson, "lbfgs_m": step_lbfgs_m}[name]
src = "optim" if name in optim.RULES else "scratchpad_draft"

A, n = load(a.graph)
drop = 0.5 if a.method == "forcedirected" else 0.0
cfg = dict(n_dim=D_DIM, seed=a.seed, lr=a.lr, pairs=a.pairs, weight="min_gap", force="fdlinear")
fw = Fodiwalk(**cfg, random_drop_rate=drop)   # T3 guards: see report
D = fw.augment_graph(A)
fw0 = Fodiwalk(**cfg, random_drop_rate=0.0)   # drop-0 twin: full force `F`
D0 = fw0.augment_graph(A)
assert D.indptr[-1] == D0.indptr[-1]
kw = {"sqn": {"memory": MEM}, "anderson": {"memory": MEM},
      "lbfgs_m": {"memory": MEM, "deg": jnp.asarray(fw0._build_degrees(D0, A), jnp.float32)}}.get(name, {})

try:
    arrays = 0 if name == "plain" else optim.state_arrays(name, MEM)
except KeyError:
    arrays = 2 * MEM + 2
Z = jax.random.normal(jax.random.PRNGKey(a.seed), (n, D_DIM), dtype=jnp.float32)
state, ts, conv = {}, [], []
gsub = "" if a.graph == "cora" else f"-{a.graph}"      # cora keeps its old paths
sub = "" if a.lr == 1.0 else f"-lr{a.lr}"
ckdir = os.path.join(ROOT, "data_cache", f"anderson-bench{gsub}{sub}")
os.makedirs(ckdir, exist_ok=True)
t_all = time.perf_counter()
for ep in range(1, a.epochs + 1):
    t0 = time.perf_counter()
    dZ = fw.forces(Z, D, 0, n, key=jax.random.PRNGKey(a.seed * 100003 + ep))
    Z, state = rule(Z, dZ, a.lr, state, ep, **kw)
    Z.block_until_ready()
    ts.append(time.perf_counter() - t0)
    if ep % 10 == 0:    # outside the timed part
        F = fw0.forces(Z, D0, 0, n, key=jax.random.PRNGKey(0))
        conv.append([ep, float(jnp.sqrt((F ** 2).sum(1).mean()))])
    if ep in CK:
        np.savez(f"{ckdir}/{a.pairs}_{a.method}_s{a.seed}_e{ep}.npz", Z=np.asarray(Z, np.float32))
total_s = float(sum(ts))
git = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
date = subprocess.run(["date", "+%Y-%m-%dT%H:%M:%S%z"], capture_output=True, text=True).stdout.strip()
res = dict(graph=a.graph, method=a.method, pairs=a.pairs, seed=a.seed, control=a.control, epochs=a.epochs,
           rule_src=src, lr=a.lr, n_dim=D_DIM, device=jax.devices()[0].platform,
           python=sys.version.split()[0], jax=jax.__version__, n=n, drop=drop,
           ms_per_epoch=1000 * float(np.mean(ts[1:])) if len(ts) > 1 else None, total_s=total_s,
           peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
           rule_state_arrays=arrays, rule_state_mb=arrays * n * D_DIM * 4 / 1e6,
           projected_state_gb_1p13M=arrays * N_1P13M * D_DIM * 4 / 1e9,
           conv=conv, git=git, date=date)
rdir = f"{os.path.dirname(os.path.abspath(__file__))}/results" + ("" if a.graph == "cora" else f"/{a.graph}") + ("" if a.lr == 1.0 else f"/lr{a.lr}")
os.makedirs(rdir, exist_ok=True)
tag = f"{a.pairs}_{a.method}{'_control' if a.control else ''}_s{a.seed}"
with open(f"{rdir}/{tag}.jsonl", "a") as f:
    f.write(json.dumps(res) + "\n")
print(json.dumps(res))
