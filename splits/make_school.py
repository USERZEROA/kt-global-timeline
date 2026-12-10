"""School-grouped split, amount-matched.

Held-out schools H; evaluation = the pyKT test learners whose school is in H (test files unchanged; the analysis
filters by uid). Two training arms on the standard training / validation rows:
  grp : only learners from schools NOT in H (no classmate or same-school learner of any evaluated learner)
  rnd : random whole rows from all schools (same-school learners included), as many positions as grp (seed 11)
pyKT uid index -> original learner id via keyid2idx.json; learner -> school from the raw file (most frequent value).

python -I make_school.py <dataset> <source dir> <mapping: as09 raw csv | as17 student,school csv> <out prefix> <H: comma list
of school ids, or frac:<x> for random schools covering about x of the learners>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ds, src, mp, outp, hspec = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
k2i = json.load(open(src / "keyid2idx.json")) if (src / "keyid2idx.json").exists() else json.load(open(Path(str(src).replace("_asof", "")) / "keyid2idx.json"))
idx2orig = {v: k for k, v in k2i["uid"].items()}
if ds == "assist2009":
    raw = pd.read_csv(mp, encoding="ISO-8859-1", dtype=str, usecols=["user_id", "school_id"]).dropna()
    school = raw.groupby("user_id")["school_id"].agg(lambda s: s.value_counts().index[0]).to_dict()
else:
    raw = pd.read_csv(mp, dtype=str, header=None, names=["studentId", "MiddleSchoolId"])   # drop any header row
    raw = raw[raw["studentId"] != "studentId"]
    school = dict(zip(raw["studentId"], raw["MiddleSchoolId"]))
tv = pd.read_csv(src / "train_valid_sequences_quelevel.csv")
te = pd.read_csv(src / "test_sequences_quelevel.csv", usecols=["uid"])
sch_tv = np.array([school.get(idx2orig.get(int(u)), "NA") for u in tv["uid"]])
sch_te = {int(u): school.get(idx2orig.get(int(u)), "NA") for u in te["uid"].unique()}
learners = pd.Series({**{int(u): s for u, s in zip(tv["uid"], sch_tv)}, **sch_te})
if hspec.startswith("frac:"):
    frac = float(hspec[5:]); cnt = learners.value_counts(); rng = np.random.default_rng(5)
    order = rng.permutation(cnt.index.to_numpy()); H, acc = [], 0
    for s in order:
        if s == "NA":
            continue
        H.append(s); acc += cnt[s]
        if acc >= frac * len(learners):
            break
else:
    H = hspec.split(",")
H = set(H)
npos = np.array([sum(1 for v in str(x).split(",") if v != "-1") for x in tv["questions"]])
grp = ~np.isin(sch_tv, list(H)) & (sch_tv != "NA")
target = int(npos[grp].sum())
order = np.random.default_rng(11).permutation(len(tv))
rnd = np.sort(order[: int(np.searchsorted(np.cumsum(npos[order]), target)) + 1])
eval_uids = sorted(u for u, s in sch_te.items() if s in H)
for arm, rows in (("grp", np.flatnonzero(grp)), ("rnd", rnd)):
    out = Path(f"{outp}_{arm}"); out.mkdir(parents=True, exist_ok=True)
    tv.iloc[rows].reset_index(drop=True).to_csv(out / "train_valid_sequences_quelevel.csv", index=False)
    for f in ("test_sequences_quelevel.csv", "test_window_sequences_quelevel.csv", "test_quelevel.csv"):
        s_ = src / f
        if not s_.exists():
            s_ = Path(str(src).replace("_asof", "")) / f
        if s_.exists() and not (out / f).exists():
            os.symlink(s_.resolve(), out / f)
    info = {"dataset": ds, "arm": arm, "held_out_schools": sorted(H), "eval_test_uids": eval_uids, "rows": int(len(rows)),
            "positions": int(npos[rows].sum()), "same_school_rows_in_training": int(np.isin(sch_tv[rows], list(H)).sum()),
            "n_schools": int(learners[learners != "NA"].nunique()), "learners_without_school": int((learners == "NA").sum())}
    json.dump(info, open(out / "school_info.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in info.items() if k != "eval_test_uids"} | {"n_eval_test_learners": len(eval_uids)}))
