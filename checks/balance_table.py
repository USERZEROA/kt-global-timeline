"""Table 10.2 of Addendum v2.2 (U5): balance of the LP and P arms against G at q = 0.7, from split metadata only
(train_valid_sequences_quelevel.csv of each arm; no prediction, log or result file is opened).

Per benchmark and fold f (validation fold f, fitting folds != f): counts under G (gt70), LP (lp70), P (p70) and the R draws
(r70, r70b, r70c where they exist) of non-empty rows, non-padding positions, labelled targets (row positions t >= 1 with
responses[t-1] != -1, responses[t] != -1 and selectmasks[t] != -1, the loss / validation mask of the wrappers) and kept
learners, with the ratios LP/G, P/G and R/G. Strata: ten quantile strata of each learner's total length in the source
(S) arm, built exactly as splits/make_extra_arms.py does; within each stratum the largest difference between the
empirical distributions (Kolmogorov-Smirnov distance) of kept length per learner under LP and under G, and under P and
under G, zero lengths included, over all learners and over the fitting learners of each fold.
Tolerance (Addendum v2.2, section 10.2): every per-fold ratio in [0.95, 1.05] and every stratum distance <= 0.05.

python -I balance.py <kit>   -> table102_folds.tsv, table102_strata.tsv, table102_summary.tsv
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

kit = Path(sys.argv[1]); D = kit / "pykt-toolkit" / "data"
DS = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m",
      "junyi2015", "slepemapy"]


def load(d):
    tv = pd.read_csv(d / "train_valid_sequences_quelevel.csv", usecols=["fold", "uid", "questions", "responses", "selectmasks"])
    npos, ntgt = [], []
    for qs, rs, sm in zip(tv["questions"].astype(str), tv["responses"].astype(str), tv["selectmasks"].astype(str)):
        q = np.array(qs.split(","), dtype=np.int64); r = np.array(rs.split(","), dtype=np.int64); s = np.array(sm.split(","), dtype=np.int64)
        npos.append(int((q != -1).sum()))
        ntgt.append(int(((r[:-1] != -1) & (r[1:] != -1) & (s[1:] != -1)).sum()))
    tv = tv[["fold", "uid"]].copy(); tv["npos"] = npos; tv["ntgt"] = ntgt
    return tv


def ks(a, b):
    a = np.sort(a); b = np.sort(b)
    if not len(a) or not len(b):
        return float("nan")
    x = np.unique(np.concatenate([a, b]))
    return float(np.max(np.abs(np.searchsorted(a, x, side="right") / len(a) - np.searchsorted(b, x, side="right") / len(b))))


fold_rows, strata_rows, summ = [], [], []
for ds in DS:
    arms = {"G": D / f"{ds}_gt70", "LP": D / f"{ds}_lp70", "P": D / f"{ds}_p70", "R": D / f"{ds}_r70", "Rb": D / f"{ds}_r70b", "Rc": D / f"{ds}_r70c"}
    arms = {k: v for k, v in arms.items() if (v / "train_valid_sequences_quelevel.csv").exists()}
    tab = {k: load(v) for k, v in arms.items()}
    # source (S) arm and strata of total length, as in make_extra_arms.py
    src = None
    if "LP" in arms and (arms["LP"] / "variant_info.json").exists():
        src = Path(json.load(open(arms["LP"] / "variant_info.json"))["source"])
        if not src.is_absolute():
            src = kit / src
    if src is None or not (src / "train_valid_sequences_quelevel.csv").exists():
        src = kit / "ours_data" / ds
    S = load(src)
    L = S.groupby("uid", sort=False)["npos"].sum()
    fold_of = S.groupby("uid", sort=False)["fold"].first()
    edges = np.unique(np.quantile(L.to_numpy(), np.linspace(0, 1, 11)))
    strat = pd.Series(np.clip(np.searchsorted(edges, L.to_numpy(), side="right") - 1, 0, len(edges) - 2), index=L.index)
    kept = {k: v.groupby("uid")["npos"].sum().reindex(L.index).fillna(0).to_numpy() for k, v in tab.items()}
    for f in range(5):
        for part, sel in (("fit", lambda t: t["fold"] != f), ("valid", lambda t: t["fold"] == f)):
            g = tab["G"][sel(tab["G"])]
            base = {"rows": len(g), "positions": int(g["npos"].sum()), "targets": int(g["ntgt"].sum()), "learners": int(g["uid"].nunique())}
            row = {"benchmark": ds, "fold": f, "partition": part, **{f"G_{k}": v for k, v in base.items()}}
            for arm in [a for a in ("LP", "P", "R", "Rb", "Rc") if a in tab]:
                x = tab[arm][sel(tab[arm])]
                for k, v in (("rows", len(x)), ("positions", int(x["npos"].sum())), ("targets", int(x["ntgt"].sum())), ("learners", int(x["uid"].nunique()))):
                    row[f"{arm}/G_{k}"] = round(v / base[k], 4) if base[k] else ""
            fold_rows.append(row)
    worst = {}
    for arm in [a for a in ("LP", "P") if a in tab]:
        dmax, dmax_fold = 0.0, 0.0
        for s in range(len(edges) - 1):
            m = (strat == s).to_numpy()
            d_all = ks(kept[arm][m], kept["G"][m])
            dfs = [ks(kept[arm][m & (fold_of != f).to_numpy()], kept["G"][m & (fold_of != f).to_numpy()]) for f in range(5)]
            dmax = max(dmax, d_all); dmax_fold = max([dmax_fold] + [x for x in dfs if x == x])
            strata_rows.append({"benchmark": ds, "arm": arm, "stratum": s, "learners": int(m.sum()),
                                "total_length_range": f"[{edges[s]:.0f}, {edges[s + 1]:.0f}{']' if s == len(edges) - 2 else ')'}",
                                "mean_kept_G": round(float(kept["G"][m].mean()), 2), f"mean_kept_{arm}": round(float(kept[arm][m].mean()), 2),
                                "share_zero_G": round(float((kept["G"][m] == 0).mean()), 4), f"share_zero_{arm}": round(float((kept[arm][m] == 0).mean()), 4),
                                "ks_all_learners": round(d_all, 4), "ks_max_over_fold_fitting_sets": round(max(x for x in dfs if x == x), 4)})
        ratios = [r[f"{arm}/G_{k}"] for r in fold_rows if r["benchmark"] == ds for k in ("positions", "targets", "learners") if r.get(f"{arm}/G_{k}", "") != ""]
        rmin, rmax = min(ratios), max(ratios)
        ok = rmin >= 0.95 and rmax <= 1.05 and dmax_fold <= 0.05 and dmax <= 0.05
        summ.append({"benchmark": ds, "arm": arm, "strata": len(edges) - 1, "min_ratio": rmin, "max_ratio": rmax,
                     "max_stratum_ks_all": round(dmax, 4), "max_stratum_ks_fold_fitting": round(dmax_fold, 4),
                     "within_tolerance": "yes" if ok else "no"})
    if not any(a in tab for a in ("LP", "P")):
        summ.append({"benchmark": ds, "arm": "LP,P", "strata": "", "min_ratio": "", "max_ratio": "", "max_stratum_ks_all": "",
                     "max_stratum_ks_fold_fitting": "", "within_tolerance": "no LP or P arm by design"})
for name, rows in (("table102_folds.tsv", fold_rows), ("table102_strata.tsv", strata_rows), ("table102_summary.tsv", summ)):
    cols = []
    for r in rows:
        for k in r:
            if k not in cols:
                cols.append(k)
    with open(name, "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, delimiter="\t"); w.writeheader(); w.writerows(rows)
for r in summ:
    print(r)
