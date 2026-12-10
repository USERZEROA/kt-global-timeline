"""Same-amount control for the global-timeline test: keep a random subset of WHOLE training/validation rows (any time,
future included) holding about the same number of positions as the <ds>_gt<q> directory. Test files are linked
unchanged. AUC(standard) - AUC(this) = effect of less data; AUC(this) - AUC(global) = effect of the time position.

python -I make_sub.py <source dataset dir> <matching gt dir (for its gt_info.json)> <out dir> [seed=11]
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

src, gtd, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
seed = int(sys.argv[4]) if len(sys.argv) > 4 else 11
out.mkdir(parents=True, exist_ok=True)
target = json.load(open(gtd / "gt_info.json"))["positions_after"]
tv = pd.read_csv(src / "train_valid_sequences_quelevel.csv")
npos = np.array([sum(1 for v in str(s).split(",") if v != "-1") for s in tv["questions"]])
order = np.random.default_rng(seed).permutation(len(tv))
keep = order[: int(np.searchsorted(np.cumsum(npos[order]), target)) + 1]
o = tv.iloc[np.sort(keep)].reset_index(drop=True)
o.to_csv(out / "train_valid_sequences_quelevel.csv", index=False)
for f in ("test_sequences_quelevel.csv", "test_window_sequences_quelevel.csv", "test_quelevel.csv"):
    s = src / f
    if not s.exists() and (gtd / f).exists():
        s = gtd / f
    if s.exists() and not (out / f).exists():
        os.symlink(s.resolve(), out / f)
info = {"source": str(src), "matched_to": str(gtd), "seed": seed, "rows_before": len(tv), "rows_after": len(o),
        "positions_target": int(target), "positions_after": int(npos[keep].sum())}
json.dump(info, open(out / "sub_info.json", "w"), indent=1)
print(json.dumps(info))
