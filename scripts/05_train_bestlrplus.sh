#!/bin/bash
# Best-LR+ (Schmucker et al., JEDM 2022) re-implemented on the pyKT question-level protocol; CPU.
set -e
source "$(dirname "$0")/common.sh"
export TS_SHIFT=3                     # the same causal timestamps as the probe
for f in 0 1 2 3 4; do
  for ds in $CORE $EXTRA; do for s in "" _gt70 _r70; do
    if [ -d ours_data/$ds$s ]; then $PY -I -X utf8 "$REPO/models/kt25_bestlrplus.py" ours_data $ds$s --folds $f --kinds test --out ours_results/gt_bestlr; fi
  done; done
done
