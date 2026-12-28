#!/usr/bin/env bash
# Addendum from download to report: about 2.5 hours on 4 CPU cores and 8 GB of RAM. The extra test access is logged.
set -euo pipefail
python -m fraudval download
FRAUDVAL_RESULTS="$(mktemp -d)" python -m fraudval prepare   # results/ of the first study is left untouched
for step in champion select train train_full explain "evaluate --reproduce" latency; do
  echo "== $step"; python -m challengers $step
done
python -m serving export
python -m serving check
python -m challengers report
