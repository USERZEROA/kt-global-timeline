"""Global-timeline (G) arm of a pyKT question-level dataset.

T = the q-quantile of the training/validation events' times (timestamps, or the asof_time column where present, e.g.
AS2009 order_id). Every training/validation row is cut at its first position whose time is >= T (or missing); rows left
with fewer than 3 positions are dropped. Test files are linked unchanged (test learners keep their full histories; only
their events at or after T are scored later). Models trained on the new directory therefore never see any training
learner's interaction at or after T -- a symmetric global-timeline split for every model family.

python -I make_gt.py <source dataset dir> <out dir> <q>
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src, out, q = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
tv = pd.read_csv(src / "train_valid_sequences_quelevel.csv")
col = "asof_time" if "asof_time" in tv.columns else "timestamps"
seq_cols = [c for c in tv.columns if c not in ("fold", "uid")]


def arr(s):
    return np.array([float(v) for v in str(s).split(",")])


times = [arr(s) for s in tv[col]]
qs = [arr(s) for s in tv["questions"]]
rs = [arr(s) for s in tv["responses"]]
ev = np.concatenate([t[(qq >= 0) & (r >= 0) & (t >= 0)] for t, qq, r in zip(times, qs, rs)])
T = float(np.quantile(ev, q))
keep_rows, new = [], {c: [] for c in seq_cols}
n_before = n_after = 0
for i, t in enumerate(times):
    valid = qs[i] >= 0
    n_before += int(valid.sum())
    bad = np.flatnonzero(valid & ((t >= T) | (t < 0)))
    L = int(bad[0]) if len(bad) else int(valid.sum())
    if L < 3:
        continue
    keep_rows.append(i); n_after += L
    for c in seq_cols:
        vals = str(tv.at[i, c]).split(",")
        new[c].append(",".join(vals[:L] + ["-1"] * (len(vals) - L)))
o = tv.loc[keep_rows, ["fold", "uid"]].reset_index(drop=True)
for c in seq_cols:
    o[c] = new[c]
o = o[list(tv.columns)]
o.to_csv(out / "train_valid_sequences_quelevel.csv", index=False)
for f in ("test_sequences_quelevel.csv", "test_window_sequences_quelevel.csv", "test_quelevel.csv"):
    if (src / f).exists() and not (out / f).exists():
        os.symlink((src / f).resolve(), out / f)
info = {"source": str(src), "time_column": col, "quantile": q, "T": T, "rows_before": len(tv), "rows_after": len(o),
        "positions_before": n_before, "positions_after": n_after}
json.dump(info, open(out / "gt_info.json", "w"), indent=1)
print(json.dumps(info))
