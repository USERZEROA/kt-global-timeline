"""School of each test learner of ASSISTments 2009 and 2017, for the school-cluster bootstrap of gt_analyze3.py
(CLUSTER_CI=school SCHOOL_MAP=<csv>). Same sources and rule as the school check in checks/n24_invariants.py:
- ASSISTments 2009: school_id from the raw skill-builder file, a learner's most frequent school_id;
- ASSISTments 2017: MiddleSchoolId from the learner-school file;
pyKT's learner indices are mapped back to the raw ids through keyid2idx.json. Test learners without a school are left
out of the map; gt_analyze3.py then treats each of them as a cluster of its own and reports how many there are.

KIT=<work dir> python -I make_school_map.py <out csv>          -> columns dataset, uid, school
"""
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(os.environ.get("KIT", "."))
DATA = ROOT / "pykt-toolkit" / "data"
rows = []
for ds in ("assist2009", "assist2017"):
    src = ROOT / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)
    k2i = json.load(open((src if (src / "keyid2idx.json").exists() else DATA / ds) / "keyid2idx.json"))
    idx2orig = {str(v): k for k, v in k2i["uid"].items()}
    if ds == "assist2009":
        m = {}
        for p in sorted((ROOT / "raw" / "assist2009").glob("*.csv")):
            try:
                raw = pd.read_csv(p, encoding="ISO-8859-1", dtype=str, usecols=["user_id", "school_id"]).dropna()
            except Exception:                                   # noqa
                continue
            m = raw.groupby("user_id")["school_id"].agg(lambda s: s.value_counts().index[0]).to_dict()
            break
    else:
        raw = pd.read_csv(ROOT / "raw" / "assist2017" / "as17_student_school.csv", dtype=str, header=None,
                          names=["studentId", "MiddleSchoolId"])
        raw = raw[raw["studentId"] != "studentId"]
        m = dict(zip(raw["studentId"], raw["MiddleSchoolId"]))
    if not m:
        raise SystemExit(f"{ds}: school file not found under {ROOT / 'raw'}")
    test_uids = sorted(pd.read_csv(src / "test_sequences_quelevel.csv", usecols=["uid"])["uid"].astype(str).unique(), key=int)
    n_none = 0
    for u in test_uids:
        s = m.get(idx2orig.get(u))
        if s is None:
            n_none += 1
        else:
            rows.append((ds, u, s))
    n_sch = len({s for d, _, s in rows if d == ds})
    print(f"{ds}: {len(test_uids)} test learners, {len(test_uids) - n_none} with a school, {n_sch} schools, {n_none} without a school")
pd.DataFrame(rows, columns=["dataset", "uid", "school"]).to_csv(sys.argv[1], index=False)
print("SCHOOL_MAP_DONE")
