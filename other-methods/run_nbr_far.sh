#!/bin/bash
# nbr_walk with and without far pairs, in the walk_edges anchor config
# (fdhop, min_gap, 10x20 win 5, k4=1 kr=1, sqn/const lr 0.999, 200 ep,
# dim 128), 3 seeds (42-44), 3 graphs. One embedding at a time.
#   plain nbr_walk : --far 0  (policy default: no far pairs)
#   nbr_walk_far   : --far -1 (n*log10(n), the walk_edges far count)
# citeseer runs with --deg-source A, as the anchor does (48 isolated nodes).
set -u
ROOT=/home/h/gm/fd-graph-ops-research
cd "$ROOT"
PY="$ROOT/.venv/bin/python"
STAMP=$(date -u +%Y%m%dT%H%M%SZ)
RL="$ROOT/other-methods/results/nbr_far_runlist_${STAMP}.txt"
: > "$RL"
echo "=== nbr_far start $(date -u)  runlist=$RL ==="
for S in 42 43 44; do
  for G in cora citeseer pubmed; do
    DS=""; [ "$G" = citeseer ] && DS="--deg-source A"
    for FAR in 0 -1; do
      W=nbr_walk; [ "$FAR" = -1 ] && W=nbr_walk_far
      # skip a run already in the store (same graph, walker, seed, sqn)
      if "$PY" -c "
import glob,json,sys
for d in glob.glob('data_cache/embeddings/$G/128/*fodiwalk_precomp*'):
    c=json.load(open(d+'/config.json'))
    if c['walker']['name']=='$W' and c['run']['seed']==$S and c['optimizer']['rule']=='sqn' and c['force']['law']=='fdhop': sys.exit(0)
sys.exit(1)"; then echo "=== skip $W $G seed=$S (exists) ==="; continue; fi
      echo "=== $(date -u +%H:%M:%SZ) $W $G seed=$S ==="
      timeout 2400 "$PY" experiments/embeddings/make_embedding.py --method fodiwalk \
        --graph "$G" --dim 128 --epochs 200 --pairs nbr_walk --weight min_gap \
        --force fdhop --optim sqn --lr 0.999 --lr-decay const --k1 0.999 --k4 1.0 \
        --kr 1.0 --walks 10 --walk-len 20 --window 5 --far "$FAR" $DS \
        --seed "$S" --device cpu --protocol fodiwalk_dist --score 2>&1 \
        | grep -v CUDA | grep -oE 'stored .*' \
        | sed "s#^stored #$ROOT/#" >> "$RL"
    done
  done
done
echo "=== nbr_far DONE $(date -u)  records: $(wc -l < "$RL") ==="
