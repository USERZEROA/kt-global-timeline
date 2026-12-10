"""Further protocol arms for the symmetric global-timeline test.

Modes (T and the position target come from the matching <ds>_gt<q> directory):
  prefix : every training/validation LEARNER keeps the first q of their own sequence (same amount and same prefix
           shape as the global arm, but spread over all calendar time) -> separates calendar time from extrapolation
           to later positions.
  valcut : the standard training data, but validation fold <fold> is cut at T (pre-T validation for early stopping,
           as in the global arm). One directory per fold.
Rows left with fewer than 3 positions are dropped. Test files are linked unchanged. The pure-global arm is built by
make_pg_learner_folds.py.

python -I make_variants.py <source dataset dir> <gt dir> <out dir> <mode> [fold]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src, gtd, out, mode = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
fold = int(sys.argv[5]) if len(sys.argv) > 5 else None
out.mkdir(parents=True, exist_ok=True)
info_gt = json.load(open(gtd / "gt_info.json"))
T, q = info_gt["T"], info_gt["quantile"]
tv = pd.read_csv(src / "train_valid_sequences_quelevel.csv")
col = "asof_time" if "asof_time" in tv.columns else "timestamps"
seq_cols = [c for c in tv.columns if c not in ("fold", "uid")]


def nvalid(s):
    return sum(1 for v in str(s).split(",") if v != "-1")


def cut_row(row, L):
    r = dict(row)
    qs = str(row["questions"]).split(",")
    for c in seq_cols:
        if c in row.index and not pd.isna(row[c]):
            vals = str(row[c]).split(",")
        else:                       # column missing in this row: 1 on real positions
            vals = ["1" if x != "-1" else "-1" for x in qs]
        r[c] = ",".join(vals[:L] + ["-1"] * (len(vals) - L))
    return r


def cut_at_T(row):
    t = np.array([float(v) for v in str(row[col]).split(",")]); qq = np.array([float(v) for v in str(row["questions"]).split(",")])
    bad = np.flatnonzero((qq >= 0) & ((t >= T) | (t < 0)))
    return int(bad[0]) if len(bad) else int((qq >= 0).sum())


rows = []
if mode == "prefix":
    lens = tv.groupby("uid", sort=False)["questions"].apply(lambda s: sum(nvalid(x) for x in s)).to_dict()
    used = {}
    for _, row in tv.iterrows():
        u = row["uid"]; keep_u = int(np.floor(q * lens[u])); done = used.get(u, 0); n = nvalid(row["questions"])
        L = max(0, min(n, keep_u - done)); used[u] = done + n
        if L >= 3:
            rows.append(cut_row(row, L))
elif mode == "valcut":
    for _, row in tv.iterrows():
        if int(row["fold"]) == fold:
            L = cut_at_T(row)
            if L >= 3:
                rows.append(cut_row(row, L))
        else:
            rows.append(dict(row))
else:
    raise SystemExit(f"unknown mode {mode}")
o = pd.DataFrame(rows)[list(tv.columns)]
o.to_csv(out / "train_valid_sequences_quelevel.csv", index=False)
for f in ("test_sequences_quelevel.csv", "test_window_sequences_quelevel.csv", "test_quelevel.csv"):
    s = src / f
    if not s.exists() and (gtd / f).exists():
        s = gtd / f
    if s.exists() and not (out / f).exists():
        os.symlink(s.resolve(), out / f)
info = {"source": str(src), "mode": mode, "fold": fold, "T": T, "quantile": q, "rows": len(o),
        "positions": int(sum(nvalid(x) for x in o["questions"]))}
json.dump(info, open(out / "variant_info.json", "w"), indent=1)
print(json.dumps(info))
