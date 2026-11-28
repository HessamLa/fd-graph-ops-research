"""Write results/summary.md: duration, memory, quality tables, mean +- std over seeds.

Use: .venv/bin/python -I experiments/anderson-bench/summarize.py
"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parent / "results"
BASE = "forcedirected"
METHODS = ["forcedirected", "sqn_old", "lbfgs_m", "anderson"]
EPOCHS = [50, 100, 150, 200]
runs, scores = {}, {}
for f in RES.glob("*_s4?.jsonl"):
    r = json.loads(f.read_text().splitlines()[0])
    runs[r["pairs"], r["method"], r["seed"]] = r
for line in (RES / "scores.jsonl").read_text().splitlines():
    r = json.loads(line)
    scores[r["pairs"], r["method"], r["seed"], r["epoch"]] = r
SEEDS = sorted({k[2] for k in runs})


def ms(x, p=2):
    x = np.asarray(x, float)
    return f"{x.mean():.{p}f} ± {x.std(ddof=1):.{p}f}" if len(x) > 1 else f"{x[0]:.{p}f}"


def label(pairs, m):
    return m + " (CONTROL)" if m == "lbfgs_m" and pairs == "nbr_walk" else m


def get(pairs, m, key):
    return [runs[pairs, m, s][key] for s in SEEDS]


def final_rms(pairs, m, s):
    return runs[pairs, m, s]["conv"][-1][1]


def reach(pairs, m):
    """Epochs and seconds to the forcedirected 200-epoch RMS, per seed."""
    ep, sec = [], []
    for s in SEEDS:
        tgt = final_rms(pairs, BASE, s)
        hit = [e for e, v in runs[pairs, m, s]["conv"] if v <= tgt]
        if hit:
            ep.append(hit[0]); sec.append(hit[0] * runs[pairs, m, s]["ms_per_epoch"] / 1000)
    if not ep:
        return "not reached", "not reached"
    k = "" if len(ep) == len(SEEDS) else f" ({len(ep)}/{len(SEEDS)} seeds)"
    return ms(ep, 0) + k, ms(sec, 2) + k


out = ["# anderson-bench summary", "",
       f"Cora, seeds {SEEDS}, 64 dims, 200 epochs. Values: mean ± std (n={len(SEEDS)}, ddof=1).", ""]
t1, t2, t3 = ["## Table 1. Duration", ""], ["## Table 2. Memory", ""], ["## Table 3. Quality", ""]
t1 += ["Ratio = per-seed ms/epoch over `forcedirected` ms/epoch of the same seed. "
       "Target = `forcedirected` RMS force at epoch 200 of the same seed. "
       "Seconds to target = epoch x ms/epoch.", ""]
t2 += ["Process RSS on Cora is dominated by the libraries (JAX runtime), not by the rule state.", ""]
t3 += ["Diff = per-seed value minus `forcedirected` value at the same epoch and seed. "
       "Epoch 50 is shown for completeness. It carries no quality claim.", ""]
for pairs in ("walk", "nbr_walk"):
    t1 += [f"### pairs = {pairs}", "",
           "| method | ms/epoch | total s (200 ep) | ratio to forcedirected | epochs to target | s to target |",
           "|---|---|---|---|---|---|"]
    t2 += [f"### pairs = {pairs}", "",
           "| method | rule state arrays | state MB (Cora) | projected state GB (n=1,134,890 x 64) | peak RSS MB |",
           "|---|---|---|---|---|"]
    t3 += [f"### pairs = {pairs}", "",
           "| method | epoch | AUC | AUC diff | F1 | F1 diff | rho | rho diff | final RMS force |",
           "|---|---|---|---|---|---|---|---|---|"]
    for m in METHODS:
        L = label(pairs, m)
        ratio = [runs[pairs, m, s]["ms_per_epoch"] / runs[pairs, BASE, s]["ms_per_epoch"] for s in SEEDS]
        e, sc = reach(pairs, m)
        t1.append(f"| {L} | {ms(get(pairs, m, 'ms_per_epoch'))} | {ms(get(pairs, m, 'total_s'))} "
                  f"| {ms(ratio)} | {e} | {sc} |")
        arr = sorted(set(get(pairs, m, "rule_state_arrays")))
        t2.append(f"| {L} | {'/'.join(map(str, arr))} | {ms(get(pairs, m, 'rule_state_mb'))} "
                  f"| {ms(get(pairs, m, 'projected_state_gb_1p13M'), 3)} | {ms(get(pairs, m, 'peak_rss_mb'), 0)} |")
        rms = ms([final_rms(pairs, m, s) for s in SEEDS], 3)
        for ep in EPOCHS:
            def col(fn, p):
                v = [fn(scores[pairs, m, s, ep]) for s in SEEDS]
                d = [a - fn(scores[pairs, BASE, s, ep]) for s, a in zip(SEEDS, v)]
                return ms(v, p), ("-" if m == BASE else ms(d, p))
            auc, dauc = col(lambda r: r["lp"]["auc"], 4)
            f1, df1 = col(lambda r: r["lp"]["f1_score"], 4)
            rho, drho = col(lambda r: r["rho"], 4)
            t3.append(f"| {L if ep == 50 else ''} | {ep} | {auc} | {dauc} | {f1} | {df1} | {rho} | {drho} "
                      f"| {rms if ep == 200 else ''} |")
    for t in (t1, t2, t3):
        t.append("")
out += t1 + t2 + t3
(RES / "summary.md").write_text("\n".join(out) + "\n")
print("wrote", RES / "summary.md")
