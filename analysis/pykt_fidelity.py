"""pyKT fidelity check (last item of Addendum v2, item 3 of Addendum v2.1): the S AUC of each pyKT model on all of its
scored test events (before and after T), as the mean over the five folds of the per-fold AUC of the seed-0 run, next to
the question-level AUC published for the same model and benchmark (analysis/pykt_reference_auc.csv). A model is marked
when its AUC is more than 1.5 points below the published value. Pairs without a published value under the same protocol
are listed as having no reference.

Labels are checked against the test file, as in the other analysis scripts. FREEZE_BEFORE="YYYY-mm-dd HH:MM" (local time)
ignores prediction files written later. A benchmark-model pair needs all five folds.

python -I pykt_fidelity.py <kit> [reference csv] [out json]
"""
import csv
import datetime
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kt_eval_common as SG  # noqa: E402

kit = Path(sys.argv[1])
ref_p = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parent / "pykt_reference_auc.csv"
outp = Path(sys.argv[3]) if len(sys.argv) > 3 else kit / "ours_results" / "p1n" / "pykt_fidelity.json"
FREEZE = datetime.datetime.strptime(os.environ["FREEZE_BEFORE"], "%Y-%m-%d %H:%M").timestamp() if os.environ.get("FREEZE_BEFORE") else None
MARGIN = 1.5                                                     # points of AUC x 100
MODELS = ["akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer"]
DS = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m"]
DS += [d for d in os.environ.get("EXTRA_DS", "").split(",") if d]
REF = {(r["model"], r["dataset"]): r for r in csv.DictReader(open(ref_p, encoding="utf-8"))}
R = kit / "ours_results" / "gt" / "plugin_pred"

out = {"margin_points": MARGIN, "reference_file": ref_p.name, "benchmarks": {}}
for ds in DS:
    tf = kit / "ours_data" / ds / "test_sequences_quelevel.csv"
    if not tf.exists():
        continue
    Yt = [np.array([int(v) for v in s.split(",")]) for s in pd.read_csv(tf, usecols=["responses"])["responses"].astype(str)]
    res = {}
    for m in MODELS:
        paths = [R / f"{ds}_{m}_none_test_fold{f}.npy" for f in range(5)]
        ok = [p.exists() and (FREEZE is None or p.stat().st_mtime < FREEZE) for p in paths]
        if not all(ok):
            if any(ok):
                res[m] = {"folds_present": [f for f in range(5) if ok[f]], "complete": False}
            continue
        aucs, n = [], []
        for p in paths:
            A = np.load(p); ro, po = A[0].astype(np.int64), A[1].astype(np.int64); s, y = A[2].astype(np.float64), A[3].astype(np.float64)
            assert (np.array([Yt[r][q] for r, q in zip(ro, po)]) == y).all(), f"{p.name}: labels differ from the test file"
            o = np.argsort(s, kind="mergesort"); aucs.append(100 * SG.wauc(o, s, y, np.ones(len(y)))); n.append(int(len(y)))
        e = {"complete": True, "auc_per_fold": aucs, "auc": float(np.mean(aucs)), "events_per_fold": n}
        r_ = REF.get((m, ds))
        if r_:
            e["reference"] = 100 * float(r_["auc"]); e["reference_source"] = r_["source"]
            e["difference"] = e["auc"] - e["reference"]; e["marked"] = bool(e["difference"] < -MARGIN)
        else:
            e["reference"] = None; e["marked"] = None
        res[m] = e
        print(f"{ds:20s} {m:13s} S AUC on all test events {e['auc']:.2f}"
              + (f"  published {e['reference']:.2f}  difference {e['difference']:+.2f}{'  MARKED' if e['marked'] else ''}" if e["reference"] is not None
                 else "  no published value under the same protocol"))
    out["benchmarks"][ds] = res
out["marked"] = sorted(f"{m}|{ds}" for ds, r in out["benchmarks"].items() for m, e in r.items() if e.get("marked"))
outp.parent.mkdir(parents=True, exist_ok=True)
json.dump(out, open(outp, "w"), indent=1)
print("marked:", ", ".join(out["marked"]) or "none")
print("PYKT_FIDELITY_DONE")
