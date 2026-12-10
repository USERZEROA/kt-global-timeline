#!/bin/bash
# pyKT sequence models (AKT, simpleKT, sparseKT, qDKT) on every arm: pyKT model classes and defaults, 200 epochs with
# early stopping on the validation fold, per-position test predictions saved for the paired analysis.
# One GPU per run. EVAL_BS lowers the evaluation batch for large-vocabulary qDKT runs (memory only; evaluation is
# deterministic), e.g. EVAL_BS=32 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True.
# Usage: bash scripts/04_train_pykt.sh [models...]
set -e
source "$(dirname "$0")/common.sh"
OUT="$KIT/ours_results/gt"
MODELS="${*:-$SEQ}"
SUFFIXES="_gt60 _gt70 _gt80 _r60 _r70 _r70b _r70c _r80 _p70 _pg70u _v70f0 _v70f1 _v70f2 _v70f3 _v70f4"
run() {  # <config name> <model> <fold> [extra args]
  $PY -I -X utf8 "$REPO/models/kt17_plugin.py" "$KIT/pykt-toolkit" "$1" "$2" "$3" --prior none --epochs 200 --save_pred --out "$OUT" "${@:4}"
}
for f in 0 1 2 3 4; do for m in $MODELS; do
  for ds in $CORE $EXTRA; do run $ds $m $f; done
  for ds in $CORE; do for s in $SUFFIXES; do if [ -d pykt-toolkit/data/$ds$s ]; then run $ds$s $m $f; fi; done; done
  for ds in $EXTRA; do for s in _gt70 _r70; do run $ds$s $m $f; done; done
  for a in assist2009_schA assist2017_sch1 assist2017_sch3; do for g in grp rnd; do run ${a}_$g $m $f; done; done
done; done
# training replicates: seeds 1 and 2 for AKT and simpleKT on the standard and gt70 arms
for f in 0 1 2 3 4; do for m in akt simplekt; do for s in 1 2; do
  for ds in $CORE; do run $ds $m $f --seed $s --tag _s$s; run ${ds}_gt70 $m $f --seed $s --tag _s$s; done
done; done; done
