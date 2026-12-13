"""Two extra protocol arms, built from the source directory and the <ds>_gt70 directory.

mode lenperm (length-permutation control, arm lp70): every training learner keeps the first k positions of their own
  sequence (all calendar time), with k drawn (seed 17, with replacement) from the gt70 arm's kept lengths of the learners
  in the same total-length stratum (10 quantile strata of total length) and capped at the learner's own length. The kept
  lengths follow those of the global arm, with no time cut. Rows with < 3 kept positions are dropped; with the cap, the
  total amount can fall below the global arm's (checks/n24_invariants.py reports the ratio). -> <ds>_lp70
mode refold (arm gt70rf): the gt70 training/validation rows unchanged, folds re-drawn per learner (seed 101).
  -> <ds>_gt70rf
Test files are linked unchanged.

python -I make_extra_arms.py <source dir> <gt70 dir> <out dir> <lenperm|refold>
"""
import json, os, sys
from pathlib import Path
import numpy as np
import pandas as pd

src, gtd, out, mode = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
out.mkdir(parents=True, exist_ok=True)
g = pd.read_csv(gtd / "train_valid_sequences_quelevel.csv")


def nvalid(s):
    return sum(1 for v in str(s).split(",") if v != "-1")


if mode == "refold":
    uids = sorted(g["uid"].unique())
    f = dict(zip(uids, np.random.default_rng(101).integers(0, 5, size=len(uids)).tolist()))
    o = g.copy(); o["fold"] = o["uid"].map(f)
    info = {"mode": "refold", "seed": 101, "rows": len(o), "positions": int(sum(nvalid(x) for x in o["questions"])),
            "rows_changed_fold": int((o["fold"] != g["fold"]).sum())}
else:
    tv = pd.read_csv(src / "train_valid_sequences_quelevel.csv")
    cols = list(tv.columns); seq = [c for c in cols if c not in ("fold", "uid")]
    L = tv.groupby("uid", sort=False)["questions"].apply(lambda s: sum(nvalid(x) for x in s))
    K = g.groupby("uid")["questions"].apply(lambda s: sum(nvalid(x) for x in s)).reindex(L.index).fillna(0).astype(int)
    edges = np.unique(np.quantile(L.to_numpy(), np.linspace(0, 1, 11)))
    strat = np.clip(np.searchsorted(edges, L.to_numpy(), side="right") - 1, 0, len(edges) - 2)
    rng = np.random.default_rng(17)
    keep = {}
    for s in np.unique(strat):
        us = L.index[strat == s]; pool = K.loc[us].to_numpy()
        draws = rng.choice(pool, size=len(us), replace=True)
        for u, k in zip(us, draws):
            keep[u] = int(min(k, L.loc[u]))
    rows, used = [], {}
    for _, row in tv.iterrows():
        u = row["uid"]; n = nvalid(row["questions"]); done = used.get(u, 0); Lr = max(0, min(n, keep[u] - done)); used[u] = done + n
        if Lr < 3:
            continue
        r = dict(row)
        for c in seq:
            vals = str(row[c]).split(","); r[c] = ",".join(vals[:Lr] + ["-1"] * (len(vals) - Lr))
        rows.append(r)
    o = pd.DataFrame(rows)[cols]
    info = {"mode": "lenperm", "seed": 17, "strata": len(edges) - 1, "rows": len(o), "positions": int(sum(nvalid(x) for x in o["questions"])),
            "gt70_positions": int(K.sum())}
o.to_csv(out / "train_valid_sequences_quelevel.csv", index=False)
for fn in ("test_sequences_quelevel.csv", "test_window_sequences_quelevel.csv", "test_quelevel.csv"):
    s_ = src / fn
    if not s_.exists() and (gtd / fn).exists():
        s_ = gtd / fn
    if s_.exists() and not (out / fn).exists():
        os.symlink(s_.resolve(), out / fn)
assert o.groupby("uid")["fold"].nunique().max() == 1, "a learner spans two folds"
info["source"] = str(src)
json.dump(info, open(out / "variant_info.json", "w"), indent=1)
print(json.dumps(info))
