#!/usr/bin/env bash
# Compute-matched training sweep + test-site murk evaluation.
# Usage: scripts/run_sweep.sh [steps]   (runs sequentially for clean timing)
set -uo pipefail
STEPS=${1:-10000}
export PYTHONPATH=src
COMMON="steps=$STEPS batch=256 num_workers=16 eval_every=500 log_every=50"
EVAL="--config configs/feasibility.yaml --sites qdch0ftq --protocol pairwise --severities 0 1 2 3 4 5 6 7 8 \
      --batch 128 --device cuda --size 160 --frame full --iou-thresholds 0.1 --pose-dists 5 \
      --cache-dir results/murk_full160/cache"
run() { # name config overrides...
  local name=$1 cfg=$2; shift 2
  echo "=== train $name start $(date +%T)"
  .venv/bin/python scripts/train.py --config "$cfg" $COMMON out=runs/$name "$@" < /dev/null 2>&1 | grep -iv warn | tail -3
  echo "=== eval $name start $(date +%T)"
  .venv/bin/python scripts/feasibility.py $EVAL --extractor "ckpt:runs/$name/best.pt" --out results/murk_full160/$name \
    < /dev/null 2>&1 | grep -E "^ *overall .*footprint|Traceback|Error" | head -12
  echo "=== done $name $(date +%T)"
}
run jepa_vicreg  configs/train_jepa.yaml reg=vicreg
run contrastive  configs/train_contrastive.yaml
run jepa_sigreg  configs/train_jepa.yaml reg=sigreg
run triplet      configs/train_triplet.yaml
run temporal     configs/train_temporal.yaml
echo ALL_DONE
