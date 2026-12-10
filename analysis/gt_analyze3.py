"""Paired analysis of the protocol arms on identical post-T test events.

- Each contrast uses only the folds present for the arms it involves (std-gt, std-r, r-gt, std-p, std-pg, std-v, ...).
- All reported AUCs, gaps and parts are point estimates (mean over replicates of per-replicate point values).
- Replicates = folds x training seeds (files with _s1 / _s2) x same-amount draws (r, rb, rc); intervals come from a
  two-level bootstrap: test learners resampled (same resample for every arm / model / replicate) and replicates
  resampled with replacement within each arm.
- Every prediction file is checked against the test file: labels and item ids at every scored (row, position) must
  match, and the scored keys must be identical across arms and models (assertion, per fold).
- Item cold start: scored events are stratified by how often their item occurs in the training rows the fold-f model
  was trained on (folds != f of that arm): 0 / 1-9 / 10-99 / 100+; AUC per stratum and arm.
- Log-loss and expected calibration error (10 bins) per arm; AUC by history-length bin (position in the learner's
  sequence: < 50, 50-199, 200-999, 1000+).

python -I gt_analyze3.py <kit> [q=70] [B=1000]
"""
import json
import sys
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kt_eval_common as SG  # noqa: E402

import os, datetime  # FREEZE_BEFORE="YYYY-mm-dd HH:MM" (local time): ignore result files written later
FREEZE = datetime.datetime.strptime(os.environ["FREEZE_BEFORE"], "%Y-%m-%d %H:%M").timestamp() if os.environ.get("FREEZE_BEFORE") else None
kit = Path(sys.argv[1]); q = sys.argv[2] if len(sys.argv) > 2 else "70"; B = int(sys.argv[3]) if len(sys.argv) > 3 else 1000
R = kit / "ours_results"
DS = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m"]
CROSS = {"ours": "s_full", "pop_only": "pop_only", "marginal": "marginal"}
SEQ = ["akt", "simplekt", "sparsekt", "qdkt"]
SEQ += [m for m in os.environ.get("EXTRA_MODELS", "").split(",") if m]   # addendum v2.1: models added under change 1
SEEDS = ("",) if os.environ.get("GT_SEEDS") == "0" else ("", "_s1", "_s2")   # addendum v2.1: GT_SEEDS=0 keeps seed 0 only
ARMS = {"std": [""], "gt": [f"_gt{q}"], "r": [f"_r{q}", f"_r{q}b", f"_r{q}c"], "p": [f"_p{q}"], "pg": [f"_pg{q}"], "pgu": [f"_pg{q}u"], "v": [f"_v{q}f{{f}}"]}   # pgu: pure-global arm with one fold per learner (splits/make_pg_learner_folds.py); "pg" (an
# earlier pure-global variant with folds per row) is not built by the released scripts, so its contrasts find no files
CONTRASTS = [("std", "gt"), ("std", "r"), ("r", "gt"), ("std", "p"), ("p", "gt"), ("std", "pg"), ("pg", "gt"), ("std", "pgu"), ("pgu", "gt"), ("std", "v"), ("v", "gt")]
STRATA = [(0, 0, "unseen"), (1, 9, "1-9"), (10, 99, "10-99"), (100, 10 ** 12, "100+")]
LBINS = [(0, 49, "<50"), (50, 199, "50-199"), (200, 999, "200-999"), (1000, 10 ** 9, "1000+")]


@nb.njit(parallel=True, cache=True)
def auc_b(order, s, y, lidx, W):
    out = np.empty(W.shape[0])
    for b in nb.prange(W.shape[0]):
        out[b] = SG.wauc(order, s, y, W[b][lidx].astype(np.float64))
    return out


def files(ds, model, arm, f):
    """all replicate files (seeds, draws) of one model / arm / fold"""
    out = []
    for suf in ARMS[arm]:
        suf = suf.format(f=f)
        for st in SEEDS:
            if model in CROSS:
                if st:
                    continue
                tag = CROSS[model]
                p = (R / ("strict" if tag == "s_full" else "gt") / f"{ds}_question_{tag}_test_fold{f}.npy") if arm == "std" else \
                    (R / "gt" / f"{ds}{suf}_question_{tag}_test_fold{f}.npy")
                cands = [p]
            else:
                cands = [R / "gt" / "plugin_pred" / f"{ds}{suf}_{model}_none{st}_test_fold{f}.npy"]
            p = next((c for c in cands if c.exists() and (FREEZE is None or c.stat().st_mtime < FREEZE)), None)
            if p:
                out.append(p)
    return out


def ece(p, y, bins=10):
    e = np.clip((p * bins).astype(int), 0, bins - 1); tot = 0.0
    for k in range(bins):
        m = e == k
        if m.any():
            tot += m.sum() * abs(p[m].mean() - y[m].mean())
    return tot / len(p)


out_all = {}
for ds in DS:
    info = kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json"
    if not info.exists():
        continue
    T = json.load(open(info))["T"]
    src = kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)
    te = pd.read_csv(src / "test_sequences_quelevel.csv")
    col = "asof_time" if "asof_time" in te.columns else "timestamps"
    Tt = [np.array([float(v) for v in s.split(",")]) for s in te[col].astype(str)]
    Qt = [np.array([int(v) for v in s.split(",")]) for s in te["questions"].astype(str)]
    Yt = [np.array([int(v) for v in s.split(",")]) for s in te["responses"].astype(str)]
    uid_row = te["uid"].to_numpy()
    off = np.zeros(len(te), np.int64); seen_u = {}
    for i, u in enumerate(uid_row):
        off[i] = seen_u.get(u, 0); seen_u[u] = off[i] + 200
    ul = np.unique(uid_row); uix = {u: i for i, u in enumerate(ul)}
    rng = np.random.default_rng(2026)
    W = rng.multinomial(len(ul), np.full(len(ul), 1.0 / len(ul)), size=B).astype(np.int32)
    item_counts = {}

    def counts(arm, f):
        """item frequency in the training rows (folds != f) of this arm (first directory of the arm)"""
        key = (arm, f)
        if key not in item_counts:
            d = kit / "pykt-toolkit" / "data" / (ds + ARMS[arm][0].format(f=f)) if arm != "std" else kit / "ours_data" / ds
            tv = pd.read_csv(d / "train_valid_sequences_quelevel.csv", usecols=["fold", "questions"])
            c = {}
            for fo, s in zip(tv["fold"], tv["questions"].astype(str)):
                if fo == f:
                    continue
                for v in s.split(","):
                    if v != "-1":
                        c[int(v)] = c.get(int(v), 0) + 1
            item_counts[key] = c
        return item_counts[key]

    cache = {}
    ref_keys = {}

    overlap = {}

    def load(path, f, m=None):
        if path not in cache:
            A = np.load(path); ro, po = A[0].astype(np.int64), A[1].astype(np.int64)
            t = np.array([Tt[r][p_] for r, p_ in zip(ro, po)]); mk = t >= T
            ro, po, p, y = ro[mk], po[mk], A[2][mk].astype(np.float64), A[3][mk].astype(np.float64)
            k = ro * 1000 + po; o = np.argsort(k); ro, po, p, y, k = ro[o], po[o], p[o], y[o], k[o]
            qq = np.array([Qt[r][p_] for r, p_ in zip(ro, po)]); yy = np.array([Yt[r][p_] for r, p_ in zip(ro, po)])
            assert (yy == y).all(), f"{path.name}: labels differ from the test file"
            if (m, f) not in ref_keys:                     # same model: scored events must be identical across arms
                ref_keys[(m, f)] = k
            assert len(k) == len(ref_keys[(m, f)]) and (k == ref_keys[(m, f)]).all(), f"{path.name}: scored events differ across arms"
            if f not in ref_keys:                          # across models: report the overlap with the first model
                ref_keys[f] = k
            overlap[(m, f)] = float(np.isin(k, ref_keys[f]).mean())
            li = np.array([uix[uid_row[r]] for r in ro], np.int64)
            o2 = np.argsort(p, kind="mergesort")
            cache[path] = {"p": p, "y": y, "q": qq, "li": li, "g": off[ro] + po, "pt": SG.wauc(o2, p, y, np.ones(len(y))),
                           "bv": auc_b(o2, p, y, li, W)}
        return cache[path]

    res = {"T": T, "models": {}}
    print(f"\n=== {ds} (q={q}%, T={T:.0f}); post-T test events; AUC x100; 95% two-level bootstrap (learners x replicates, B={B})")
    for m in list(CROSS) + SEQ:
        avail = {a: {f: files(ds, m, a, f) for f in range(5)} for a in ARMS}
        rm = {"arms": {}, "contrasts": {}}
        for a in ARMS:
            reps = [(f, p) for f in range(5) for p in avail[a][f]]
            if not reps:
                continue
            L = [load(p, f, m) for f, p in reps]
            rm["arms"][a] = {"replicates": len(reps), "folds": sorted({f for f, _ in reps}), "auc": 100 * float(np.mean([x["pt"] for x in L])),
                             "logloss": float(np.mean([-np.mean(x["y"] * np.log(np.clip(x["p"], 1e-7, 1)) + (1 - x["y"]) * np.log(np.clip(1 - x["p"], 1e-7, 1))) for x in L])),
                             "ece": float(np.mean([ece(x["p"], x["y"]) for x in L]))}
        for a1, a2 in CONTRASTS:
            folds = [f for f in range(5) if avail[a1][f] and avail[a2][f]]
            if not folds:
                continue
            def arm_vec(a):
                reps = [(f, p) for f in folds for p in avail[a][f]]
                L = [load(p, f, m) for f, p in reps]
                pts = np.array([x["pt"] for x in L]); bv = np.stack([x["bv"] for x in L])       # [n_rep, B]
                pick = rng.integers(0, len(L), size=(B, len(L)))                                # replicate resampling
                return pts.mean(), bv[pick, np.arange(B)[:, None]].mean(1)
            p1, v1 = arm_vec(a1); p2, v2 = arm_vec(a2)
            d = v1 - v2
            rm["contrasts"][f"{a1}-{a2}"] = {"folds": folds, "value": 100 * float(p1 - p2),
                                             "ci": [100 * float(np.percentile(d, 2.5)), 100 * float(np.percentile(d, 97.5))]}
        # cold-start strata and history-length bins (std vs gt, point estimates over common folds)
        folds = [f for f in range(5) if avail["std"][f] and avail["gt"][f]]
        strat = {}
        for lo, hi, name in STRATA:
            vals = {"std": [], "gt": []}; share = []
            for f in folds:
                cnt = counts("gt", f)
                for a in ("std", "gt"):
                    for p_ in avail[a][f]:
                        x = load(p_, f, m); c = np.array([cnt.get(int(v), 0) for v in x["q"]]); sel = (c >= lo) & (c <= hi)
                        if a == "gt":
                            share.append(sel.mean())
                        if sel.sum() > 100 and len(np.unique(x["y"][sel])) == 2:
                            o = np.argsort(x["p"][sel], kind="mergesort"); vals[a].append(SG.wauc(o, x["p"][sel], x["y"][sel], np.ones(int(sel.sum()))))
            if vals["std"] and vals["gt"]:
                strat[name] = {"share_of_events": float(np.mean(share)), "std": 100 * float(np.mean(vals["std"])), "gt": 100 * float(np.mean(vals["gt"])),
                               "delta": 100 * float(np.mean(vals["std"]) - np.mean(vals["gt"]))}
        hist = {}
        for lo, hi, name in LBINS:
            vals = {"std": [], "gt": []}
            for f in folds:
                for a in ("std", "gt"):
                    for p_ in avail[a][f]:
                        x = load(p_, f, m); sel = (x["g"] >= lo) & (x["g"] <= hi)
                        if sel.sum() > 100 and len(np.unique(x["y"][sel])) == 2:
                            o = np.argsort(x["p"][sel], kind="mergesort"); vals[a].append(SG.wauc(o, x["p"][sel], x["y"][sel], np.ones(int(sel.sum()))))
            if vals["std"] and vals["gt"]:
                hist[name] = {"std": 100 * float(np.mean(vals["std"])), "gt": 100 * float(np.mean(vals["gt"])), "delta": 100 * float(np.mean(vals["std"]) - np.mean(vals["gt"]))}
        rm["cold_start"] = strat; rm["history_length"] = hist
        rm["event_overlap_with_first_model"] = float(np.mean([v for (mm, ff), v in overlap.items() if mm == m])) if any(mm == m for mm, _ in overlap) else None
        if rm["arms"]:
            res["models"][m] = rm
            line = f"  {m:9s} " + "  ".join(f"{a} {v['auc']:.2f}({v['replicates']})" for a, v in rm["arms"].items())
            print(line)
            for c, v in rm["contrasts"].items():
                print(f"      {c:7s} {v['value']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] folds {v['folds']}")
            if strat:
                print("      cold start (std/gt/delta, share): " + "; ".join(f"{k} {v['std']:.1f}/{v['gt']:.1f}/{v['delta']:+.2f} ({100 * v['share_of_events']:.0f}%)" for k, v in strat.items()))
    out_all[ds] = res
(R / "gt").mkdir(exist_ok=True)
json.dump(out_all, open(R / "gt" / f"gt_paired3_q{q}.json", "w"), indent=1)
print("\nGT_ANALYZE3_DONE")
