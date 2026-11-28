"""Score saved embeddings with `evaluator/` and write one JSONL row per file.

Use: .venv/bin/python experiments/anderson-bench/score.py DIR_OR_GLOB --out FILE.jsonl

File name: {pairs}_{method}_s{seed}_e{ep}.npz, key `Z`. Eval seed = file seed.

Two scores per file, both from `evaluator/` code only:
  lp   `ev.link_prediction`, protocol LP_PROTO (recorded baseline of Fodiwalk).
  rho  Spearman rho of the Z distance against the true hop distance.
       `dist_approx` has no rank score and the `dist_rank` task is not built
       yet (only `DRCfg` exists in `evaluator/config.py`). So this script
       runs the `dist_approx` pair steps 1-4 and calls `evaluator.rank`.
       Settings come from `DRCfg` of protocol RHO_PROTO.
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import evaluator as ev  # noqa: E402
from evaluator import config, hops, metrics, pairs, rank  # noqa: E402

LP_PROTO = "fodiwalk_dist"   # recorded Fodiwalk baseline: 50,000 pairs, 200 trees
RHO_PROTO = "metrology_h"    # only protocol that sets DRCfg: 200 sources, 20,000 pairs
NAME = re.compile(r"^(nbr_walk|walk)_(.+)_s(\d+)_e(\d+)$")


def hop_sample(A, n, seed, cfg):
    """Pairs and true hops for one seed. Same steps as `dist_approx` 1-4."""
    rng = np.random.default_rng(seed)
    src = rng.choice(n, size=min(cfg.n_sources, n), replace=False) if cfg.n_sources else None
    pr = pairs.pairs_for_hops(A, n, cfg.n_pairs, rng, src, cfg.pair_draw)
    be = hops.choose_backend(n, int(np.unique(pr[:, 0]).size)) if cfg.hops == "auto" else cfg.hops
    h = hops.hop_distance(A, n, pr, be, rng)
    ok = np.isfinite(h) & (h >= cfg.min_hop)
    return pr[ok], h[ok], be


def find_files(spec):
    p = Path(spec)
    files = sorted(p.glob("*.npz")) if p.is_dir() else [Path(f) for f in sorted(glob.glob(spec))]
    if not files:
        raise SystemExit(f"error: no .npz file for {spec!r}")
    return files


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", help="directory or glob of .npz files")
    ap.add_argument("--graph", default="cora")
    ap.add_argument("--out", required=True, help="JSONL file, appended")
    a = ap.parse_args()

    from fodiwalk.make_graph import load
    A, n = load(a.graph)
    gr = ev.load_graph(A)                       # (A, n, info), read once
    dr = config.protocol(RHO_PROTO).dr
    cache = {}                                  # seed -> pairs, hops: same for every file

    with open(a.out, "a") as out:
        for f in find_files(a.src):
            m = NAME.match(f.stem)
            if not m:
                raise SystemExit(f"error: bad file name {f.name!r}; want {{pairs}}_{{method}}_s{{seed}}_e{{ep}}.npz")
            pairs_name, method, seed, ep = m[1], m[2], int(m[3]), int(m[4])
            Z = np.load(f)["Z"]
            lp = ev.link_prediction(gr, Z, protocol=LP_PROTO, seed=seed)
            if seed not in cache:
                cache[seed] = hop_sample(A, n, seed, dr)
            pr, h, be = cache[seed]
            x = metrics.distance(Z, pr[:, 0], pr[:, 1], dr.metric)
            row = {
                "pairs": pairs_name, "method": method, "seed": seed, "epoch": ep,
                "graph": a.graph, "file": f.name,
                "lp_protocol": LP_PROTO, "lp_modified": lp.protocol_modified,
                "lp": lp.scores, "lp_warnings": lp.warnings,
                "rho_protocol": RHO_PROTO, "rho_n_pairs": int(h.size),
                "rho_hops": be, "rho_metric": dr.metric,
                "rho": rank.spearman(x, h), "rho_tie_frac": rank.tie_frac(h),
            }
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(f"{f.name}: auc={lp.scores['auc']:.4f} rho={row['rho']:.4f}", flush=True)


if __name__ == "__main__":
    main()
