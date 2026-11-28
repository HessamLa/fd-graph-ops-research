"""Write summary.md in a results dir: duration, memory, quality, effects.

Use: .venv/bin/python -I experiments/anderson-bench/summarize.py [RESULTS_DIR]
Default dir: results/lr0.5. Values: mean ± std over seeds (ddof=1).
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else HERE / "results" / "lr0.5"
FD, P0 = "forcedirected", "plain_drop0"
EPOCHS = [100, 150, 200]
runs, scores = {}, {}
for f in RES.glob("*_s4?.jsonl"):
    r = json.loads(f.read_text().splitlines()[0])
    runs[r["pairs"], r["method"], r["seed"]] = r
for line in (RES / "scores.jsonl").read_text().splitlines():
    r = json.loads(line)
    scores[r["pairs"], r["method"], r["seed"], r["epoch"]] = r
SEEDS = sorted({k[2] for k in runs})
LR = sorted({r["lr"] for r in runs.values() if "lr" in r}) or ["1.0 (not recorded)"]


def ms(x, p=2):
    """mean ± std; the std is left out when it is exactly 0."""
    x = np.asarray(x, float)
    sd = x.std(ddof=1) if len(x) > 1 else 0.0
    return f"{x.mean():.{p}f}" + (f" ± {sd:.{p}f}" if sd > 0 else " (all equal)")


def label(pairs, m):
    return m + " (CONTROL)" if m == "lbfgs_m" and pairs == "nbr_walk" else m


def get(pairs, m, key):
    return [runs[pairs, m, s][key] for s in SEEDS]


def rms(pairs, m, s):
    return runs[pairs, m, s]["conv"][-1][1]


def val(fn):
    return lambda pairs, m, s, ep: fn(scores[pairs, m, s, ep])


AUC = val(lambda r: r["lp"]["auc"])
F1 = val(lambda r: r["lp"]["f1_score"])
RHO = val(lambda r: r["rho"])


def reach(pairs, m, base):
    """Epochs and seconds to the 200-epoch RMS of `base` (same seed). Grid of 10 epochs."""
    ep, sec = [], []
    for s in SEEDS:
        hit = [e for e, v in runs[pairs, m, s]["conv"] if v <= rms(pairs, base, s)]
        if hit:
            ep.append(hit[0]); sec.append(hit[0] * runs[pairs, m, s]["ms_per_epoch"] / 1000)
    if not ep:
        return "not reached", "not reached"
    k = "" if len(ep) == len(SEEDS) else f" ({len(ep)}/{len(SEEDS)} seeds)"
    return ms(ep, 0) + k, ms(sec, 2) + k


has0 = any(k[1] == P0 for k in runs)
METHODS = [FD] + ([P0] if has0 else []) + ["sqn_old", "lbfgs_m", "anderson"]
GRAPH = next((r["graph"] for r in runs.values() if "graph" in r), "cora")
out = [f"# anderson-bench summary: {GRAPH}", "",
       f"Dir `{RES.relative_to(HERE)}`. Graph {GRAPH}, lr {LR}, seeds {SEEDS}, 64 dims, 200 epochs. "
       f"Values: mean ± std (n={len(SEEDS)}, ddof=1). `(all equal)` = std exactly 0."]
if not has0:
    out.append("This matrix has no `plain_drop0` run, so rule effect and drop effect cannot be separated.")
out.append("")
t1 = ["## Table 1. Duration", "",
      "`ms/epoch` excludes the first (compile) epoch. `total s` includes it. "
      "Ratio = per-seed `ms/epoch` over the baseline of the same seed. "
      "Target = 200-epoch force RMS of the baseline (same seed); RMS is logged on a grid of 10 epochs, "
      "so `epochs to target` is the first grid point at or below the target. "
      "Seconds to target = epoch x `ms/epoch`.", ""]
t2 = ["## Table 2. Memory", "",
      "Process RSS on this graph is dominated by the libraries. Its noise is about 10 times the rule state. "
      "It cannot separate the rules. Projection: float32, excludes temporaries.", ""]
t3 = ["## Table 3. Quality", "",
      "Diff = per-seed value minus `forcedirected` at the same epoch and seed. "
      "`rho` also lists the 3 seed values. Epoch 50 is not shown (no quality claim).", ""]
t4 = ["## Table 4. Rule effect and drop effect", "",
      "Per-seed paired differences. Drop effect = `plain_drop0` - `forcedirected`. "
      "Rule effect = (rule at drop 0) - `plain_drop0`.", ""]
for pairs in ("walk", "nbr_walk"):
    h = [f"### pairs = {pairs}", ""]
    t1 += h + ["| method | ms/epoch | total s (200 ep) | ratio to forcedirected | ratio to plain_drop0 "
               "| epochs to fd target | s to fd target | epochs to plain_drop0 target | s to plain_drop0 target |",
               "|---|---|---|---|---|---|---|---|---|"]
    t2 += h + ["| method | state arrays | state MB | projected state GB (n=1,134,890 x 64) | peak RSS MB |",
               "|---|---|---|---|---|"]
    t3 += h + ["| method | epoch | AUC | AUC diff | F1 | F1 diff | rho | rho per seed | rho diff | final RMS force |",
               "|---|---|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        L = label(pairs, m)
        r_fd = ms([runs[pairs, m, s]["ms_per_epoch"] / runs[pairs, FD, s]["ms_per_epoch"] for s in SEEDS])
        r_p0 = ms([runs[pairs, m, s]["ms_per_epoch"] / runs[pairs, P0, s]["ms_per_epoch"] for s in SEEDS]) if has0 else "-"
        e1, s1 = reach(pairs, m, FD)
        e2, s2 = reach(pairs, m, P0) if has0 else ("-", "-")
        t1.append(f"| {L} | {ms(get(pairs, m, 'ms_per_epoch'))} | {ms(get(pairs, m, 'total_s'))} "
                  f"| {r_fd} | {r_p0} | {e1} | {s1} | {e2} | {s2} |")
        arr = "/".join(map(str, sorted(set(get(pairs, m, "rule_state_arrays")))))
        t2.append(f"| {L} | {arr} | {ms(get(pairs, m, 'rule_state_mb'))} "
                  f"| {ms(get(pairs, m, 'projected_state_gb_1p13M'), 3)} | {ms(get(pairs, m, 'peak_rss_mb'), 0)} |")
        for ep in EPOCHS:
            c = {}
            for nm, fn in (("auc", AUC), ("f1", F1), ("rho", RHO)):
                v = [fn(pairs, m, s, ep) for s in SEEDS]
                d = [a - fn(pairs, FD, s, ep) for s, a in zip(SEEDS, v)]
                c[nm] = (ms(v, 4), "-" if m == FD else ms(d, 4), v)
            seeds = ", ".join(f"{x:.4f}" for x in c["rho"][2])
            t3.append(f"| {L if ep == EPOCHS[0] else ''} | {ep} | {c['auc'][0]} | {c['auc'][1]} "
                      f"| {c['f1'][0]} | {c['f1'][1]} | {c['rho'][0]} | {seeds} | {c['rho'][1]} "
                      f"| {ms([rms(pairs, m, s) for s in SEEDS], 3) if ep == 200 else ''} |")
    if has0:
        t4 += h + ["| effect | rho@100 | rho@150 | rho@200 | AUC@200 | final RMS force |", "|---|---|---|---|---|---|"]

        def row(name, a, b):
            d = lambda fn, ep: ms([fn(pairs, a, s, ep) - fn(pairs, b, s, ep) for s in SEEDS], 4)
            r = ms([rms(pairs, a, s) - rms(pairs, b, s) for s in SEEDS], 3)
            t4.append(f"| {name} | {d(RHO, 100)} | {d(RHO, 150)} | {d(RHO, 200)} | {d(AUC, 200)} | {r} |")
        row("drop effect: plain_drop0 - forcedirected", P0, FD)
        for m in ("sqn_old", "lbfgs_m", "anderson"):
            row(f"rule effect: {label(pairs, m)} - plain_drop0", m, P0)
    for t in (t1, t2, t3, t4):
        t.append("")
out += t1 + t2 + t3 + (t4 if has0 else [])
(RES / "summary.md").write_text("\n".join(out) + "\n")
print("wrote", RES / "summary.md")
