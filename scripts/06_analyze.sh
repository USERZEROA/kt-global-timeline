#!/bin/bash
# Paired analysis on identical post-T test events. FREEZE_BEFORE="YYYY-mm-dd HH:MM" (optional) ignores prediction files
# written after that time, so a frozen set of results can be re-analysed while other runs continue.
set -e
source "$(dirname "$0")/common.sh"
mkdir -p ours_results/p1n
for q in 60 70 80; do
  $PY -I "$REPO/analysis/gt_analyze3.py" "$KIT" $q 1000 > ours_results/gt/gt_an3_q$q.txt      # gap, decomposition, cold start
done
$PY -I "$REPO/analysis/p1_rank_horizon.py" "$KIT" 70 500        # -> ours_results/p1n/p1_rank_horizon_q70.json
$PY -I "$REPO/analysis/school_summary.py" "$KIT" ours_results/p1n/school.json
