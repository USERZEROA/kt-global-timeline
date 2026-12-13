"""H5 (addendum v2.2): the gap S-G in the first seven days after the cut-off, pooled over q = 0.5, 0.6, 0.7, 0.8, 0.9.

Reads ours_results/p1n/h5_q{q}{suffix}.json and h5_q{q}{suffix}_boot.npz, written by p1_rank_horizon.py with H5=1 or
H5_ONLY=1 (one run per cut-off). For each benchmark and model:
- A window (the first seven days after one cut-off) is used only if it has at least 2,000 scored events from at least
  50 test learners.
- The pooled gap is the mean of the per-window gaps S-G weighted by the number of scored events in the window.
- Its interval is the 95% percentile interval of the same weighted mean over the bootstrap draws. The draws are
  stratified by cut-off: each cut-off resamples its own training replicates. They share one learner resample: every run
  draws the learner weights from the same seed over the same test learners, and this script stops if the SHA-256 of the
  test-learner list or of the weights differs between cut-offs.
- Weights are the observed event counts of the windows and are held fixed across draws.
- The later-time part R-G, the less-data part S-R and D = (R-G) - (S-R) are pooled over q = 0.6, 0.7 and 0.8 only, where
  R exists; one draw of R enters both parts.
- Bootstrap draws that are NaN are dropped from the percentiles and counted.
- Sensitivity (addendum v2.2): runs with H5_SHARED_S=1 draw the S replicates once for every cut-off (S files do not depend
  on the cut-off); pool them under their own suffix. The script stops if the cut-offs mix runs with and without it.
A model is "complete" only if all five cut-offs have S and G files; missing cut-offs are listed, not imputed.

python -I h5_pool.py <kit> [suffix]      -> ours_results/p1n/h5_pooled{suffix}.json
"""
import json
import sys
from pathlib import Path

import numpy as np

kit = Path(sys.argv[1]); suffix = sys.argv[2] if len(sys.argv) > 2 else ""
P = kit / "ours_results" / "p1n"
QS = ["50", "60", "70", "80", "90"]
QD = ["60", "70", "80"]


def ci(v):
    v = np.asarray(v, dtype=np.float64); ok = ~np.isnan(v)
    if not ok.any():
        return [None, None], int(len(v))
    return [float(np.percentile(v[ok], 2.5)), float(np.percentile(v[ok], 97.5))], int((~ok).sum())


def fmt(c):
    return "[nan, nan]" if c[0] is None else f"[{c[0]:+.2f}, {c[1]:+.2f}]"


J, V = {}, {}
for q in QS:
    f = P / f"h5_q{q}{suffix}.json"
    if f.exists():
        J[q] = json.load(open(f))
        V[q] = np.load(P / f"h5_q{q}{suffix}_boot.npz")
print(f"cut-offs found: {list(J)}")

out = {"cut_offs": QS, "decomposition_cut_offs": QD, "rule": {"days": 7, "min_events": 2000, "min_learners": 50}, "benchmarks": {},
       "shared_s": sorted({J[q][d].get("shared_s", False) for q in J for d in J[q] if isinstance(J[q][d], dict)})}
datasets = []
for q in J:
    datasets += [d for d in J[q] if d not in datasets]
for ds in datasets:
    qs = [q for q in QS if q in J and ds in J[q]]
    if any(J[q][ds].get("skipped") for q in qs):
        out["benchmarks"][ds] = {"skipped": J[qs[0]][ds].get("skipped")}
        print(f"\n=== {ds}: skipped ({J[qs[0]][ds].get('skipped')})")
        continue
    for key in ("test_learners_sha256", "learner_resample_sha256", "B", "shared_s"):
        vals = {J[q][ds].get(key, False) for q in qs}
        if len(vals) != 1:
            raise SystemExit(f"{ds}: the cut-offs do not share one learner resample ({key} differs: {vals})")
    models = []
    for q in qs:
        models += [m for m in J[q][ds]["models"] if m not in models]
    res = {}
    print(f"\n=== {ds}: first 7 days after the cut-off, pooled over q (event-weighted), B={J[qs[0]][ds]['B']}")
    for m in models:
        have = [q for q in qs if m in J[q][ds]["models"]]
        W_ = {q: J[q][ds]["models"][m] for q in have}
        used = [q for q in have if W_[q]["passes_rule"]]
        e = {"cut_offs_with_files": have, "cut_offs_missing": [q for q in QS if q not in have],
             "cut_offs_below_rule": [q for q in have if q not in used], "cut_offs_used": used, "complete": len(have) == len(QS),
             "windows": {q: {"n_events": W_[q]["n_events"], "n_learners": W_[q]["n_learners"], "gap": W_[q]["gap"]} for q in have}}
        if used:
            w = np.array([W_[q]["n_events"] for q in used], dtype=np.float64)
            g = np.array([W_[q]["gap"] for q in used])
            vb = np.stack([100 * (V[q][f"{ds}__{m}__std"] - V[q][f"{ds}__{m}__gt"]) for q in used])     # [cut-offs, B]
            e["gap"] = float(w @ g / w.sum()); e["gap_ci"], e["gap_boot_nan"] = ci(w @ vb / w.sum())
            ud = [q for q in used if q in QD and "later_time" in W_[q]]
            e["decomposition_cut_offs_used"] = ud
            if ud:
                wd = np.array([W_[q]["n_events"] for q in ud], dtype=np.float64)
                lt = np.stack([100 * (V[q][f"{ds}__{m}__r"] - V[q][f"{ds}__{m}__gt"]) for q in ud])
                ld = np.stack([100 * (V[q][f"{ds}__{m}__std"] - V[q][f"{ds}__{m}__r"]) for q in ud])
                e["later_time"] = float(wd @ np.array([W_[q]["later_time"] for q in ud]) / wd.sum())
                e["less_data"] = float(wd @ np.array([W_[q]["less_data"] for q in ud]) / wd.sum())
                e["D"] = e["later_time"] - e["less_data"]
                for name, vec in (("later_time", wd @ lt / wd.sum()), ("less_data", wd @ ld / wd.sum()), ("D", wd @ (lt - ld) / wd.sum())):
                    e[name + "_ci"], e[name + "_boot_nan"] = ci(vec)
            line = f"  {m:12s} gap {e['gap']:+.2f} {fmt(e['gap_ci'])} over q {used}"
            if ud:
                line += f"; later {e['later_time']:+.2f} less {e['less_data']:+.2f} D {e['D']:+.2f} {fmt(e['D_ci'])} over q {ud}"
        else:
            line = f"  {m:12s} no window passes the rule"
        if not e["complete"]:
            line += f"  (missing cut-offs {e['cut_offs_missing']})"
        if e["cut_offs_below_rule"]:
            line += f"  (below the rule: {e['cut_offs_below_rule']})"
        print(line)
        res[m] = e
    out["benchmarks"][ds] = res
json.dump(out, open(P / f"h5_pooled{suffix}.json", "w"), indent=1)
print("\nH5_POOL_DONE")
