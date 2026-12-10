#!/bin/bash
# Prepare the work directory after pyKT's own preprocessing (see README, Data).
# Expects $KIT/pykt-toolkit/data/<dataset>/ with pyKT's question-level files, and the raw files
#   $KIT/pykt-toolkit/data/assist2009/skill_builder_data_corrected_collapsed.csv
#   $KIT/pykt-toolkit/data/assist2017/anonymized_full_release_competition_dataset.csv
set -e
source "$(dirname "$0")/common.sh"
mkdir -p ours_data ours_results/gt ours_results/strict ours_results/gt_bestlr ours_results/p1n raw/assist2009 raw/assist2017
for ds in $CORE $EXTRA; do ln -sfn "../pykt-toolkit/data/$ds" "ours_data/$ds"; done

# AS2009: time order from the raw order_id (checked position by position against pyKT's files)
ln -sfn "../../pykt-toolkit/data/assist2009/skill_builder_data_corrected_collapsed.csv" raw/assist2009/skill_builder_data_corrected_collapsed.csv
$PY -I "$REPO/splits/as09_asof_map.py" raw/assist2009/skill_builder_data_corrected_collapsed.csv pykt-toolkit/data/assist2009 ours_data/assist2009_asof

# AS2017: learner -> school map for the school-grouped split
$PY -I -c "
import pandas as pd, sys
d = pd.read_csv(sys.argv[1], usecols=['studentId', 'MiddleSchoolId'], dtype=str).drop_duplicates()
d.to_csv(sys.argv[2], index=False)
print(len(d), 'learner-school pairs')" pykt-toolkit/data/assist2017/anonymized_full_release_competition_dataset.csv raw/assist2017/as17_student_school.csv
echo setup done
