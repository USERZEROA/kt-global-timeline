#!/bin/bash
# D09 manifest job (Addendum v2.2 sections 1.6 step 4, 9.2, 9.3, 17; item D09 of the v2.4 work plan). PREPARED, NOT RUN.
# Submit only after the coordinator has confirmed that all T1 code is final and has installed it, with its hashes, in
# $V (written there as receipt_v24b_manifest.txt) and has written $V/T1_FINAL_CONFIRMED (one line: who, when).
# CPU, plain sbatch on compsci, no --hold. It re-hashes the 25,448 captured files (648.6 GB) and the score digests of the
# predictions; the capture of the same bytes took 32.5 minutes (job 14227481), so 6 hours leave ample room.
#SBATCH --job-name=p1_d09_manifest
#SBATCH --partition=compsci
#SBATCH --cpus-per-task=2
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=/usr/xtmp/hy263/kt_duke/p1n/freeze/manifest_%j.out
set -u
K=/usr/xtmp/hy263/kt_duke
F=$K/p1n/freeze
C=$F/snapshot_V2FREEZE
V=$K/p1n/v24b                                   # installed v2.4b code (checks/, analysis/, registration/)
OUT=$F/manifest_v2freeze
PY=$K/env/bin/python
ATTEST_DEPLOYED=2026-12-13T09:03:22-05:00       # start of the v2.4a deployment job 14227283 (p1n/attest created); no paper-1
                                                # file was written between the push (07:56:55) and then (decision D-22)
[ -f $V/T1_FINAL_CONFIRMED ] || { echo "refused: the coordinator has not confirmed that the T1 code is final"; exit 2; }
cd $V && grep -v "^#" receipt_v24b_manifest.txt | sha256sum -c --quiet || { echo "HASH MISMATCH of the installed code: refused"; exit 2; }
[ -e $OUT ] && { echo "refused: $OUT exists already"; exit 2; }
echo "41b38f22a30ea4882dd35d139063bf06dad5be153f1221d9729995ad288c5dd4  $C/capture_record.tsv" | sha256sum -c --quiet \
  || { echo "refused: capture_record.tsv is not the one timestamped at 10:38:03"; exit 2; }
echo "f22e90330e3c5f2257c74938a7e1e8578269a1c92b4f1189e39597c89e20c89c  $F/V2_FREEZE.json" | sha256sum -c --quiet \
  || { echo "refused: V2_FREEZE.json differs from the freeze record"; exit 2; }
echo "5ae3b0f14c50eabe6e2007f9e195ac5a127d33e248a05f50383844f900ecbe5c  $C/blind_ledger_at_capture.jsonl" | sha256sum -c --quiet \
  || { echo "refused: the ledger copy differs from the one taken at capture"; exit 2; }
for f in registration/v24_binding_rules.tsv registration/v24_writers.tsv registration/v24_extra_inputs.tsv; do
  [ -s $V/$f ] || { echo "refused: $V/$f missing or empty"; exit 2; }
done
echo "== manifest job start $(date '+%F %T.%N %Z') on $(hostname)"
$PY -I $V/checks/make_manifest.py --snapshot $C/files --capture $C --freeze-record $F/V2_FREEZE.json \
  --ledger $C/blind_ledger_at_capture.jsonl --attest-deployed $ATTEST_DEPLOYED \
  --rules $V/registration/v24_binding_rules.tsv --writers $V/registration/v24_writers.tsv \
  --extra-inputs $V/registration/v24_extra_inputs.tsv --kit $K --repo $V --runs $V/registration/v24_runs.tsv \
  --out $OUT
rc=$?
echo "== manifest job end $(date '+%F %T.%N %Z') rc=$rc"
[ $rc -eq 0 ] || exit $rc
chmod -R a-w $OUT
cd $OUT && sha256sum manifest_v2freeze.json manifest_v2freeze.tsv binding.json manifest_p1x.json manifest_postfreeze.json \
  awaiting_validation.tsv manifest_job.json
$PY -I -c "
import json; j = json.load(open('$OUT/manifest_job.json')); print(json.dumps(j['counts'], sort_keys=True))
m = json.load(open('$OUT/manifest_v2freeze.json'))
print('timing to be verified:', len(m['timing_to_be_verified'])); [print('  ', t['path'], '|', t['reason']) for t in m['timing_to_be_verified'][:50]]
print('extra inputs:', [(r['file'], r['status']) for r in m['extra_inputs']])"
