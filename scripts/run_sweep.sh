#!/usr/bin/env bash
# Compute-matched training sweep + test-site murk evaluation.
# Usage: WORKERS=8 METHODS="triplet temporal" scripts/run_sweep.sh [steps]   (sequential for clean timing)
set -uo pipefail
STEPS=${1:-10000}
export PYTHONPATH=src HF_HUB_OFFLINE=1
WORKERS=${WORKERS:-8}
COMMON="steps=$STEPS batch=256 num_workers=$WORKERS eval_every=500 log_every=50"
EVAL="--config configs/feasibility.yaml --sites qdch0ftq --protocol pairwise --severities 0 1 2 3 4 5 6 7 8 \
      --batch 128 --num-workers $WORKERS --device cuda --size 160 --frame full --iou-thresholds 0.1 --pose-dists 5 \
      --cache-dir results/murk_full160/cache"
run() { # name config overrides...
  local name=$1 cfg=$2; shift 2
  echo "=== train $name start $(date +%T)"
  .venv/bin/python scripts/train.py --config "$cfg" $COMMON out=runs/$name "$@" < /dev/null 2>&1 | grep -iv warn | tail -3
  echo "=== eval $name start $(date +%T)"
  .venv/bin/python scripts/feasibility.py $EVAL --extractor "ckpt:runs/$name/best.pt" --out results/murk_full160/$name \
    < /dev/null 2>&1 | grep -E "^ *overall .*footprint|Traceback|Error" | head -12
  if [[ $name == distill_jepa* ]]; then
    echo "=== eval ${name}_pred start $(date +%T)"
    .venv/bin/python scripts/feasibility.py $EVAL --extractor "ckpt_pred:runs/$name/best.pt" --out results/murk_full160/${name}_pred \
      < /dev/null 2>&1 | grep -E "^ *overall .*footprint|Traceback|Error" | head -12
  fi
  echo "=== done $name $(date +%T)"
}
declare -A CFG=([jepa_vicreg]="configs/train_jepa.yaml reg=vicreg" [contrastive]="configs/train_contrastive.yaml"
                [jepa_sigreg]="configs/train_jepa.yaml reg=sigreg" [triplet]="configs/train_triplet.yaml"
                [temporal]="configs/train_temporal.yaml"
                [distill_jepa]="configs/train_distill_jepa.yaml" [distill_contrastive]="configs/train_distill_contrastive.yaml")
for m in ${METHODS:-jepa_vicreg contrastive jepa_sigreg triplet temporal}; do run $m ${CFG[$m]}; done
echo ALL_DONE
