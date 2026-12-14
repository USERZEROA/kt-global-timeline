#!/bin/bash
# Retry of the 30 X1 Best-LR+ fits of Addendum v2.3 under section 4.2(b) of Addendum v2.2 (coordinator decision of
# 2026-12-13, 'X1 Best-LR+ 未写出与冻结判定缺口'; decisions D-40 to D-42). PREPARED, NOT RUN: it is timestamped (DigiCert,
# OpenTimestamps) before the coordinator releases it.
#
# Each array task runs exactly one of the 30 registered commands of wq/staging_r1/p1x/x1/cpu_bestlr_submit.sh
#   kt25_bestlrplus.py ../ours_data nips_task34_<rs>[_pg70u] --folds <f> --kinds test --out <dir>
# from ours/, with kt25_bestlrplus.py 027f079e unchanged, TS_SHIFT=3, 8 threads (--cpus-per-task=8), 48G, as registered.
# Changes, all outside the command: the output folder is created first (kt25 does not create it; its absence is why
# the first attempt wrote nothing); the command's exit status is the job's (the first attempt's wrapper ended in an echo);
# the command is wrapped by the write-time attestation (D02, checks/write_attest.py of Addendum v2.4a-2, db642832...,
# ledger p1n/attest/blind_ledger.jsonl), as the section 13.2 refits were; lines with "auc" or "acc" are removed before
# they reach the log (section 1.2 item 5).
# Output folder: V2_FREEZE is recorded, so section 5.5 / 9.3 ("runs that continue after V2_FREEZE write to new paths")
# and the attestation's guard (exit 4 under a registered output root) put the output under ours_results_postfreeze/,
# the redirect of checks/freeze_time.py (decision D-42): ../ours_results_postfreeze/p1x/rs/gt_bestlr.
# Inputs: the two split files kt25 reads with --kinds test (l.202-203: train_valid_sequences_quelevel.csv and
# test_sequences_quelevel.csv in ours_data/<dataset>/) must have the SHA-256 of the V2_FREEZE capture record; otherwise
# the task stops before running. (First submission, job 14228575: the check took every *.csv of the folder, including
# test_quelevel.csv, which kt25 does not read and the capture did not take; all 30 tasks were refused before running.)
# After the array: the summary JSON files (they hold test metrics) are sealed with the registered sealing tool, and the
# predictions are recorded by checks/capture_addendum.py (names, sizes, times, SHA-256; nothing opened).
#
# Plain array job on compsci, no --hold, 2 hours per task (first attempt: 7.5-9 minutes).
#SBATCH --job-name=p1x_blr_retry
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --array=0-29
#SBATCH --output=/usr/xtmp/hy263/kt_duke/logs/p1x_blr_retry_%A_%a.out
set -u
K=${X1_KIT:-/usr/xtmp/hy263/kt_duke}
V=${X1_V24A2:-$K/p1n/v24a2}
CAP=${X1_CAPTURE_RECORD:-$K/p1n/freeze/snapshot_V2FREEZE/capture_record.tsv}
LEDGER=${X1_LEDGER:-$K/p1n/attest/blind_ledger.jsonl}
PY=${X1_PY:-$K/env/bin/python}
KT25_SHA=027f079e6afdad954f3105282489c3981a747089c64bf2f16458cdcbba029dc5
WA_SHA=db642832c272d1d27d79c55f8e53421d362b9ae9e6bd9e5f30f34ffb00be7592
OUT_REL=ours_results_postfreeze/p1x/rs/gt_bestlr
I=${SLURM_ARRAY_TASK_ID:?array index}
DSETS=(nips_task34_rs1 nips_task34_rs1_pg70u nips_task34_rs2 nips_task34_rs2_pg70u nips_task34_rs3 nips_task34_rs3_pg70u)
DS=${DSETS[$((I / 5))]}; F=$((I % 5))
TAG=${DS#nips_task34_}
echo "$(date) X1 Best-LR+ retry, task $I: $DS fold $F"
( cd $V && grep -v "^#" receipt_v24a2_manifest.txt | sha256sum -c --quiet ) || { echo "HASH MISMATCH of the v2.4a-2 install: refused"; exit 2; }
echo "$WA_SHA  $V/checks/write_attest.py" | sha256sum -c --quiet || { echo "write_attest.py is not the registered version: refused"; exit 2; }
echo "$KT25_SHA  $K/ours/kt25_bestlrplus.py" | sha256sum -c --quiet || { echo "ours/kt25_bestlrplus.py is not 027f079e: refused"; exit 2; }
n=0
for f in $K/ours_data/$DS/train_valid_sequences_quelevel.csv $K/ours_data/$DS/test_sequences_quelevel.csv; do
  rel=${f#$K/}
  [ -f "$f" ] || { echo "input $rel is missing: refused"; exit 2; }
  want=$(awk -F'\t' -v p="$rel" '$1==p {print $4}' $CAP)
  have=$(sha256sum "$f" | cut -d' ' -f1)
  [ -n "$want" ] && [ "$want" = "$have" ] || { echo "input $rel differs from the V2_FREEZE capture (or is not in it): refused"; exit 2; }
  n=$((n + 1))
done
[ $n -eq 2 ] || { echo "input files for $DS not checked: refused"; exit 2; }
mkdir -p $K/$OUT_REL
cd $K/ours
export TS_SHIFT=3 OMP_NUM_THREADS=8 NUMBA_CACHE_DIR=/tmp/numba_${SLURM_JOB_ID:-x1}_$I PYTHONUNBUFFERED=1
$PY -I -X utf8 $V/checks/write_attest.py run --kit $K --ledger $LEDGER --name p1x_blr_retry_${TAG}_f$F -- \
  kt25_bestlrplus.py ../ours_data $DS --folds $F --kinds test --out ../$OUT_REL \
  2>&1 | grep -v -i -E "auc|acc"
rc=${PIPESTATUS[0]}
echo "$(date) finished rc=$rc"
exit $rc
