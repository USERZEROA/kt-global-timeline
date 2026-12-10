#!/bin/bash
# LaTeX tables and every number quoted in the paper text (as macros), then a check of each directional claim.
set -e
source "$(dirname "$0")/common.sh"
OUT="$KIT/paper_tables"; mkdir -p "$OUT"
R=ours_results
$PY -I "$REPO/paper/gen_tables.py" $R/gt/gt_an3_q70.txt $R/p1n/p1_rank_horizon_q70.json "$OUT/tables.tex" $R/p1n/school.json
$PY -I "$REPO/paper/gen_cutoff.py" "$OUT/cutoff.tex" $R/gt/gt_an3_q60.txt $R/gt/gt_an3_q70.txt $R/gt/gt_an3_q80.txt
$PY -I "$REPO/paper/gen_fig1.py" $R/gt/gt_an3_q70.txt "$OUT/fig1.pdf"
$PY -I "$REPO/paper/verify_claims.py" $R/gt/gt_an3_q70.txt $R/p1n/p1_rank_horizon_q70.json $R/p1n/school.json "$OUT/cutoff_numbers.tex"
