"""Pure-global (PG) arm, the chronological split used by DyGKT and CaRe-KT, with one fold per learner.

Construction: the <ds>_gt<q> training/validation rows (training learners cut at T) plus the test learners'
own events before T (each test-file row cut at its first position with time >= T or missing; rows with < 3 positions
dropped); every test learner gets ONE fold, drawn uniformly at random (seed 13) per learner. Test files linked unchanged;
scoring stays on test events at or after T.

python -I make_pg_learner_folds.py <source dataset dir> <gt dir> <out dir>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src, gtd, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
T = json.load(open(gtd / "gt_info.json"))["T"]
g = pd.read_csv(gtd / "train_valid_sequences_quelevel.csv")
te = pd.read_csv(src / "test_sequences_quelevel.csv")
col = "asof_time" if "asof_time" in te.columns else "timestamps"
cols = list(g.columns)
seq = [c for c in cols if c not in ("fold", "uid")]
uids = sorted(te["uid"].unique())
fold_of = dict(zip(uids, np.random.default_rng(13).integers(0, 5, size=len(uids)).tolist()))
rows = []
for _, row in te.iterrows():
    q = np.array([float(v) for v in str(row["questions"]).split(",")]); t = np.array([float(v) for v in str(row[col]).split(",")])
    bad = np.flatnonzero((q >= 0) & ((t >= T) | (t < 0)))
    L = int(bad[0]) if len(bad) else int((q >= 0).sum())
    if L < 3:
        continue
    r = {"fold": fold_of[row["uid"]], "uid": row["uid"]}
    qs = str(row["questions"]).split(",")
    for c in seq:
        vals = str(row[c]).split(",") if c in te.columns and not pd.isna(row[c]) else ["1" if x != "-1" else "-1" for x in qs]
        r[c] = ",".join(vals[:L] + ["-1"] * (len(vals) - L))
    rows.append(r)
o = pd.concat([g, pd.DataFrame(rows)[cols]], ignore_index=True)
o.to_csv(out / "train_valid_sequences_quelevel.csv", index=False)
for f in ("test_sequences_quelevel.csv", "test_window_sequences_quelevel.csv", "test_quelevel.csv"):
    s = src / f
    if not s.exists() and (gtd / f).exists():
        s = gtd / f
    if s.exists() and not (out / f).exists():
        os.symlink(s.resolve(), out / f)
multi = int(o.groupby("uid")["fold"].nunique().gt(1).sum())
info = {"source": str(src), "mode": "pure_learner_folds", "T": T, "rows": len(o), "gt_rows": len(g), "test_learner_rows": len(rows),
        "positions": int(sum(sum(1 for v in str(x).split(",") if v != "-1") for x in o["questions"])), "uids_multi_fold": multi}
assert multi == 0, "a learner has rows in more than one fold"
json.dump(info, open(out / "variant_info.json", "w"), indent=1)
print(json.dumps(info))
