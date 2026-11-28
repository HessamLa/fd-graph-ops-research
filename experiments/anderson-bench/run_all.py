"""Run the whole matrix, one subprocess per run. Skips runs whose result exists."""
import os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
PY = os.path.join(HERE, "..", "..", ".venv", "bin", "python")
LR = sys.argv[sys.argv.index("--lr") + 1] if "--lr" in sys.argv else "1.0"
GR = sys.argv[sys.argv.index("--graph") + 1] if "--graph" in sys.argv else "cora"
RD = f"{HERE}/results" + ("" if GR == "cora" else f"/{GR}") + ("" if float(LR) == 1.0 else f"/lr{float(LR)}")
env = dict(os.environ, JAX_PLATFORMS="cpu")
for pairs in ("walk", "nbr_walk"):
    for method in ("forcedirected", "plain_drop0", "sqn_old", "lbfgs_m", "anderson"):
        ctl = method == "lbfgs_m" and pairs == "nbr_walk"   # control: not a gradient field
        for seed in (42, 43, 44):
            tag = f"{pairs}_{method}{'_control' if ctl else ''}_s{seed}"
            if os.path.exists(f"{RD}/{tag}.jsonl"):
                print("skip", tag, flush=True); continue
            cmd = [PY, "-I", f"{HERE}/bench.py", "--method", method, "--pairs", pairs,
                   "--seed", str(seed)] + (["--control"] if ctl else []) + sys.argv[1:]
            print("run ", tag, flush=True)
            subprocess.run(cmd, env=env, check=False)
