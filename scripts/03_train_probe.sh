#!/bin/bash
# Tree-based population-statistics probe (XGBoost on population transition features; key "ours" in the analysis),
# and its two ablations: population-only features and item difficulty only. CPU XGBoost; one run = one arm x one fold.
# Usage: bash scripts/03_train_probe.sh [arm suffixes...]   (default: every arm built by 01_build_splits.sh)
set -e
source "$(dirname "$0")/common.sh"
export XGB_DEVICE=${XGB_DEVICE:-cpu} OMP_NUM_THREADS=${OMP_NUM_THREADS:-8}
export TS_SHIFT=3 NO_IDORDER=1 KT_KINDS=test      # strictly causal timing; id order blanked; plain test file only
POP="q_te:pt1:pn1:pt2:pn2:pt4:pn4:pt1_d"
SUFFIXES="${*:-_gt60 _gt70 _gt80 _r60 _r70 _r70b _r70c _r80 _p70 _pg70u _v70f0 _v70f1 _v70f2 _v70f3 _v70f4}"
run() {  # <data dir name> <out dir> <fold>
  FOLDS=$3 $PY -I -X utf8 "$REPO/models/kt12b_generic.py" ours_data "$1" --out "$2" --tag s_full
  FOLDS=$3 KEEP_ONLY=$POP $PY -I -X utf8 "$REPO/models/kt12b_generic.py" ours_data "$1" --out ours_results/gt --tag pop_only
  FOLDS=$3 KEEP_ONLY=q_te $PY -I -X utf8 "$REPO/models/kt12b_generic.py" ours_data "$1" --out ours_results/gt --tag marginal
}
for f in 0 1 2 3 4; do
  for ds in $CORE $EXTRA; do run $ds ours_results/strict $f; done                     # standard split
  for ds in $CORE; do for s in $SUFFIXES; do if [ -d ours_data/$ds$s ]; then run $ds$s ours_results/gt $f; fi; done; done
  for ds in $EXTRA; do for s in _gt70 _r70; do run $ds$s ours_results/gt $f; done; done
  for a in assist2009_schA assist2017_sch1 assist2017_sch3; do for g in grp rnd; do run ${a}_$g ours_results/gt $f; done; done
done
