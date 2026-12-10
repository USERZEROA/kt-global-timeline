#!/bin/bash
# Build every protocol arm as a pyKT data directory, register it in pyKT's data_config.json and build pyKT's caches.
# Arms (q = 0.7 unless noted):
#   gt<q>   global timeline: training learners keep only their events before T (q-quantile of training event times)
#   r<q>    same amount of whole training rows drawn at random from all times (draws r70, r70b, r70c: seeds 11, 12, 13)
#   p70     every training learner keeps the first 70% of their own events (all calendar time)
#   pg70u   pure global: gt70 plus the test learners' own events before T, one fold per learner
#   v70f<k> validation fold k cut at T, other folds unchanged
#   sch*    school-grouped split (grp) and its same-amount random control (rnd)
# Test files are never changed; every arm is scored on the same test events.
set -e
source "$(dirname "$0")/common.sh"
G=pykt-toolkit/data
ARMS=()
for ds in $CORE; do s=$(srcdir $ds)
  for q in 60 70 80; do
    $PY -I "$REPO/splits/make_gt.py" "$s" $G/${ds}_gt$q 0.$q
    $PY -I "$REPO/splits/make_sub.py" "$s" $G/${ds}_gt$q $G/${ds}_r$q 11
    ARMS+=(${ds}_gt$q ${ds}_r$q)
  done
  $PY -I "$REPO/splits/make_sub.py" "$s" $G/${ds}_gt70 $G/${ds}_r70b 12
  $PY -I "$REPO/splits/make_sub.py" "$s" $G/${ds}_gt70 $G/${ds}_r70c 13
  $PY -I "$REPO/splits/make_variants.py" "$s" $G/${ds}_gt70 $G/${ds}_p70 prefix
  $PY -I "$REPO/splits/make_pg_learner_folds.py" "$s" $G/${ds}_gt70 $G/${ds}_pg70u
  for f in 0 1 2 3 4; do $PY -I "$REPO/splits/make_variants.py" "$s" $G/${ds}_gt70 $G/${ds}_v70f$f valcut $f; ARMS+=(${ds}_v70f$f); done
  ARMS+=(${ds}_r70b ${ds}_r70c ${ds}_p70 ${ds}_pg70u)
done
for ds in $EXTRA; do s=$(srcdir $ds)
  $PY -I "$REPO/splits/make_gt.py" "$s" $G/${ds}_gt70 0.7
  $PY -I "$REPO/splits/make_sub.py" "$s" $G/${ds}_gt70 $G/${ds}_r70 11
  ARMS+=(${ds}_gt70 ${ds}_r70)
done

# school-grouped split: AS2009 holds out 26 schools, AS2017 holds out one school at a time (schools 1 and 3)
$PY -I "$REPO/splits/make_school.py" assist2009 ours_data/assist2009_asof raw/assist2009/skill_builder_data_corrected_collapsed.csv \
  $G/assist2009_schA "$(cat "$REPO/configs/assist2009_schA_schools.txt")"
for h in 1 3; do
  $PY -I "$REPO/splits/make_school.py" assist2017 ours_data/assist2017 raw/assist2017/as17_student_school.csv $G/assist2017_sch$h $h
done
ARMS+=(assist2009_schA_grp assist2009_schA_rnd assist2017_sch1_grp assist2017_sch1_rnd assist2017_sch3_grp assist2017_sch3_rnd)

for a in "${ARMS[@]}"; do ln -sfn ../pykt-toolkit/data/$a ours_data/$a; done
$PY -I "$REPO/splits/add_arm_configs.py" pykt-toolkit "${ARMS[@]}"
# build pyKT's dataset caches one directory at a time (concurrent jobs must not write the same cache file)
$PY -I "$REPO/models/warm_cache.py" pykt-toolkit $CORE $EXTRA "${ARMS[@]}"
echo "built ${#ARMS[@]} arm directories"
