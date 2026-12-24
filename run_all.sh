#!/usr/bin/env bash
# Full reproduction, from download to report. --reproduce logs the extra test-set access.
set -euo pipefail
for step in download prepare train sensitivity "evaluate --reproduce" report; do
  echo "== $step"; python -m fraudval $step
done
