#!/bin/bash
# Invariant checks on every arm directory, recomputed from the source files independently of the builders
# (test files identical, training and test learners disjoint, gt rows are maximal pre-T prefixes, r rows are whole
# unchanged source rows of the same amount, held-out schools absent from grp training, ...). Each check prints PASS/FAIL.
set -e
source "$(dirname "$0")/common.sh"
for ds in $CORE $EXTRA; do
  KIT="$KIT" $PY -I "$REPO/checks/n24_invariants.py" ours_results/p1n/n24_$ds.json $ds
done
