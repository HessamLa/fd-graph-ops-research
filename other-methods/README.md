# other-methods — comparison embedding methods

Extra embedding methods to compare against fodiwalk, from the plan in
`evaluator/recommended-comparisons.md`. Each method uses a **published**
implementation (pip package or source build), not a from-scratch rewrite.

Every method writes to the SHARED store
(`data_cache/embeddings/<graph>/<dim>/<run>/`) through
`other-methods/common/store.py`, so a number from a new method compares to
a fodiwalk, deepwalk or node2vec number with no adjustment:

- one node numbering — every method loads the graph through
  `fodiwalk.make_graph.load`, so row `i` of `Z` is the same node;
- one scoring path — `evaluator` link-prediction + dist-approx, protocol
  `fodiwalk_dist`, `lp_max_pairs=50_000`, the same as this session's
  fodiwalk and baseline runs;
- one report — `other-methods/score_report.py` reads the store and prints
  the seven columns (rho, hop R2, recall@10, LP AUC, LP f1, NMI, ARI).

Priority graphs: **cora, citeseer, pubmed** (dim 128).

All commands below run from the project root,
`/home/h/gm/fd-graph-ops-research`. The scripts hold that path as `ROOT`.

## Flow

One flow for every method. Steps 3 to 5 are safe to run twice: each step
skips work that is already done.

```
0. install      .venv, .venv-karate, Force2Vec binary        (once)
1. adjacency    results/adj/<graph>.npz                      (once)
2. embed        one embedding at a time -> store, scored      run_all.sh / run_expand_11seed.sh
3. evaluate     rho, recall@10, NMI, ARI -> <run>/eval.json   eval_sequencer.py
4. collect      store -> results/collect_runlist.txt          collect_store.py
5. report       run list -> results/comparison_tables_*.md    score_report.py
6. parameters   results/eval_params.json                      gen_eval_params.py
```

### 0. Install

Three environments. The machine: Ubuntu 24.04 on WSL2, Python 3.12.3,
g++ 13.3.

**Shared `.venv`** (project root). It holds `evaluator`, `fodiwalk`,
landmark MDS, deepwalk and node2vec (gensim), and all scoring. It already
exists for the project. The packages this directory uses, with the versions
that made the tables:

```bash
.venv/bin/pip install numpy==2.5.3 scipy==1.18.1 networkx==3.6.1 \
    scikit-learn==1.9.1 gensim==4.4.0
```

**`.venv-karate`** (karateclub, nodevectors). karateclub pins an old numpy,
so it gets its own venv, and karateclub, nodevectors and csrgraph install
with `--no-deps`:

```bash
K=other-methods/karateclub/.venv-karate
python3.12 -m venv "$K"
"$K/bin/pip" install numpy==1.26.4 scipy==1.17.1 networkx==3.7 \
    scikit-learn==1.9.1 pandas==3.0.6 gensim==4.4.0 numba==0.67.0 \
    tqdm==4.70.1 decorator==5.3.1 PyGSP==0.6.1
"$K/bin/pip" install --no-deps karateclub==1.3.3 nodevectors==0.2.0 \
    csrgraph==0.1.28
```

This venv only builds `Z`. It has no `fodiwalk` and no `evaluator`.
Scoring happens later in the shared `.venv` (`common/store_handoff.py`).

**Force2Vec binary** (HipGraph/Force2Vec, commit `125899c`, 2022-05-30):

```bash
git clone https://github.com/HipGraph/Force2Vec.git other-methods/force2vec/src
git -C other-methods/force2vec/src checkout 125899c
make -C other-methods/force2vec/src        # -> src/bin/Force2Vec
```

The Makefile uses `g++ -O3 -fopenmp`. Add `AVX512=true` to `make` only on a
CPU with AVX-512. `force2vec/run.py` stops with `binary missing` if
`src/bin/Force2Vec` does not exist.

`.venv-karate/` and `force2vec/src/` are gitignored. Rebuild them with the
commands above.

### 1. Adjacency files

`.venv-karate` cannot load graphs itself (no `fodiwalk`). The shared `.venv`
writes each graph once, in fodiwalk node order:

```bash
mkdir -p other-methods/results/adj
.venv/bin/python -c "
import sys; sys.path.insert(0, 'other-methods')
import scipy.sparse as sp
from common.store import load_graph
for g in ('cora', 'citeseer', 'pubmed'):
    sp.save_npz(f'other-methods/results/adj/{g}.npz', load_graph(g)[0])"
```

Checked 2026-09-30: the output is identical to the stored `cora.npz`.

### 2. Embed

Run ONE embedding at a time (7 GB RAM; runs that overlap compete for
memory). Each run is scored when it is saved (LP and hop R2, in
`config.json`) and its directory is added to a run list.

| script | what it runs | seeds |
|---|---|---|
| `run_all.sh [pid]` | landmark MDS, karateclub methods, Force2Vec family | 42–44 |
| `run_expand_11seed.sh [pid]` | all methods and the deepwalk, node2vec and fodiwalk anchors | 45–52 |
| `integrate_loop.sh` | a fixed job list; per job: embed, steps 3–5, git commit, push, merge to `main` | per job |

The optional `pid` makes the script wait until that process stops.
Each call has a `timeout`, so one run that hangs cannot stop the queue.

One run by hand, per method type:

```bash
# shared .venv
.venv/bin/python other-methods/landmark_mds/run.py --graph cora --seed 42 --dim 128
.venv/bin/python other-methods/force2vec/run.py --graph cora --option 5 \
    --dim 128 --iter 1200 --threads 8 --seed 42

# karateclub: build Z in .venv-karate, then score and save in .venv
H=$(mktemp -d)
other-methods/karateclub/.venv-karate/bin/python other-methods/karateclub/run.py \
    --emit --method prone --graph cora --seed 42 --dim 128 \
    --out "$H" --adj other-methods/results/adj/cora.npz
.venv/bin/python other-methods/common/store_handoff.py "$H"; rm -rf "$H"
```

The anchor commands (deepwalk, node2vec, fodiwalk) are the `dw`, `n2v` and
`fw` functions in `run_expand_11seed.sh`.

### 3. Evaluate

```bash
.venv/bin/python other-methods/eval_sequencer.py [graph ...]   # default: all three
```

Prepares each graph one time (hop pairs, Louvain, neighbour lists), then
scores every stored embedding of that graph against the same preparation,
with a fixed eval seed of 42. It writes `<run>/eval.json`, keyed to the
sha256 of `Z`, and skips an embedding it already scored.

### 4. Collect

```bash
.venv/bin/python other-methods/collect_store.py other-methods/results/collect_runlist.txt
```

Scans the dim-128 store, keeps the labels in the comparison set (other
fodiwalk variants are left out), keeps one record per
(graph, label, seed), and prints the seed count of each row.
`assemble_runlist.py` did this job before and made
`results/final_runlist.txt` (3 seeds). `collect_store.py` replaces it.

### 5. Report

```bash
.venv/bin/python other-methods/score_report.py \
    other-methods/results/collect_runlist.txt \
    other-methods/results/comparison_tables_11seed.md
```

Writes the `.md` tables and a `.json` beside them: mean ± std over seeds,
per graph and method. Without the second argument, it prints to stdout.

### 6. Evaluation parameters

```bash
.venv/bin/python other-methods/gen_eval_params.py
```

Reads the LP and hop-regression settings from the `fodiwalk_dist` protocol
at run time, adds the step 3 settings, and writes
`results/eval_params.json`. Run it again when the protocol changes.

Two facts for anyone who cites these numbers:

- LP is edge reconstruction, not held-out prediction: the embedding saw
  every edge.
- Each stored record has `protocol_modified: true`. The cause: 
  `make_embedding.py` always passes `max_pairs=50_000` explicitly, and
  `evaluator.config.override` sets the flag for any explicit value. 50,000
  is also the `fodiwalk_dist` default, so no setting is different.

## Method catalog

| method | label | source | install | graphs | status |
|---|---|---|---|---|---|
| Laplacian Eigenmaps | `laplacian_eigenmaps` | karateclub `LaplacianEigenmaps` | `.venv-karate` | cora, citeseer, pubmed | RUN |
| Landmark shortest-path MDS | `landmark_mds` | own, to the doc's spec (scipy BFS + classical MDS) | shared `.venv` | cora, citeseer, pubmed | RUN |
| ProNE | `prone` | nodevectors | `.venv-karate` (`--no-deps`) | cora, citeseer, pubmed | RUN |
| RandNE | `randne` | karateclub | `.venv-karate` | cora, citeseer, pubmed | RUN |
| LINE | `line` | karateclub `FirstOrderLINE`+`SecondOrderLINE` | `.venv-karate` | cora, citeseer, pubmed | RUN |
| NetMF | `netmf` | karateclub | `.venv-karate` | cora, citeseer (dense n×n OOMs pubmed) | RUN small |
| GraRep | `grarep` | karateclub | `.venv-karate` | cora, citeseer (dense n×n OOMs pubmed) | RUN small |
| HOPE | `hope` | karateclub | `.venv-karate` | cora, citeseer (dense n×n OOMs pubmed) | RUN small |
| tForce2Vec | `tforce2vec` | HipGraph/Force2Vec, option 5 | C++ build | cora, citeseer, pubmed | RUN |
| rForce2Vec | `rforce2vec` | HipGraph/Force2Vec, option 7 | C++ build | cora, citeseer, pubmed | RUN |
| Force2Vec (base) | `force2vec` | HipGraph/Force2Vec, option 1 | C++ build | cora, citeseer (O(n²) impractical on pubmed) | RUN small |
| NetSMF | — | — | — | — | NOT RUN — C++ build (THUDM), not attempted this pass; NetMF stands in |
| GOSH | — | — | — | — | NOT RUN — GPU/CUDA only; this box has a 6 GB card and no CUDA build |

Reasons for NOT RUN follow the doc's rule: record why a result is missing
(unsupported size, memory, build cost, hardware), never drop the row.

`laplacian_eigenmaps/run.py` (a scikit-learn `SpectralEmbedding` version)
is kept but superseded: sklearn's arpack solver hangs on these graphs' many
disconnected components (citeseer has 48 isolated nodes). The karateclub
Laplacian Eigenmaps solves the same graphs in seconds, so the run pipeline
uses it. LINE became available (karateclub) and is RUN, not the "no CPU
build" it first looked like.

Force2Vec has no seed flag and gives the same output on every run. Its
`--seed` changes the node order (42 = original order), so seeds measure how
stable the method is. See [force2vec/run.py](force2vec/run.py).

### Anchors (added 2026-09-30)

Reason: the tables compare against these rows, but this catalog did not
record their settings. Another machine got pubmed node2vec rho 0.36 against
our 0.68, because its runs used gensim `epochs 1` and ours used 5. Adopted
at commit `b7fe7fd`. Settings from `config.json` of all 66 anchor runs
(3 graphs × 11 seeds).

| anchor | label | walks × length | window | word2vec | epochs | command |
|---|---|---|---|---|---|---|
| DeepWalk | `deepwalk` | 80 × 40 | 10 | skip-gram, hierarchical softmax (`hs 1`, `negative 0`) | 5 | `dw` in [run_expand_11seed.sh](run_expand_11seed.sh) |
| node2vec | `node2vec` | 10 × 80 | 10 | skip-gram, `hs 0`, `negative 5`, `p = q = 1` | 5 | `n2v` in [run_expand_11seed.sh](run_expand_11seed.sh) |
| fodiwalk | `fodiwalk fdhop walk_edges sqn` | 10 × 20 | 5 | — (fdhop force, `sqn` optimizer, lr 0.999 const, `min_gap` weight) | 200 | `fw` in [run_expand_11seed.sh](run_expand_11seed.sh) |

All three: gensim 4.4.0 where used, lr 0.025 linear decay for word2vec,
dim 128. Citeseer fodiwalk runs use `--deg-source A`
([citeseer-complications.md](citeseer-complications.md)).

`run_nbr_far.sh` is a fodiwalk study, not a comparison method: `nbr_walk`
with and without far pairs, seeds 42–44. Output:
`results/nbr_far_tables.md`.

**Results:** `evaluator/reports/260922-other-methods-comparison.md`
(3 seeds), `results/comparison_tables_11seed.md` (11 seeds).

## Machine limits that shaped the choices

7 GB RAM total (~4 GB free), 8 cores, GTX 1060 6 GB, no CUDA jaxlib. So:
dense `n × n` methods (GraRep, NetMF) run on the small graphs only; the
O(n²) Force2Vec base skips pubmed; GPU-only methods are out. Every skip is
recorded, not hidden.

## Layout

```
common/store.py            load graph, score with evaluator, save a record
common/store_handoff.py    score a Z built in another venv (karateclub)
landmark_mds/run.py        shared .venv (scipy)
laplacian_eigenmaps/run.py superseded sklearn version (see note above)
karateclub/run.py          lapeig / prone / randne / line / netmf / grarep / hope, in .venv-karate
force2vec/run.py           wraps the HipGraph/Force2Vec binary
force2vec/src/             the cloned + built C++ source (gitignored)
run_all.sh                 step 2, seeds 42-44
run_expand_11seed.sh       step 2, seeds 45-52, with anchors
integrate_loop.sh          steps 2-5 per job, then git commit, push, merge
run_nbr_far.sh             fodiwalk nbr_walk far-pairs study
eval_sequencer.py          step 3
collect_store.py           step 4
assemble_runlist.py        step 4, old version (3 seeds)
score_report.py            step 5
gen_eval_params.py         step 6
citeseer-complications.md  citeseer problems and fixes
results/                   run lists, logs, adj/, tables, eval_params.json
```

## Update log

| date | change | reason | code version |
|---|---|---|---|
| 2026-09-30 | Added Flow, Install, Anchors sections, Force2Vec seed note, the `protocol_modified` note; more rows in Layout. Catalog rows kept as they were. | One documented flow for the project; install steps were missing. | `b7fe7fd` (branch `other-comparisons`) |
