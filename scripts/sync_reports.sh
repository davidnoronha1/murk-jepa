#!/usr/bin/env bash
# Copy small result summaries (tables, plots, metrics) from results/ and runs/ into tracked reports/.
set -euo pipefail
cd "$(dirname "$0")/.."
FILTER=(--prune-empty-dirs --max-size=5m
  --exclude='cache*/' --exclude='features/' --exclude='*_died_*/' --exclude='*_killed_*/' --exclude='*_collapsed_*/'
  --include='*/' --include='*.md' --include='*.csv' --include='*.json' --include='*.png' --include='*.html' --exclude='*')
mkdir -p reports/results reports/runs
rsync -a --delete --delete-excluded "${FILTER[@]}" results/ reports/results/
rsync -a --delete --delete-excluded "${FILTER[@]}" --include='*.sh' runs/ reports/runs/
du -sh reports
