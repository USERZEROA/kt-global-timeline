"""School-grouped split summary: AS2009 schA, AS2017 sch1 / sch3, grp (no learner from a
held-out school in training) vs rnd (same amount, random rows from all schools). Scored events = every test event of
the evaluated test learners (school_info.json eval_test_uids). Per model: AUC per arm (mean over the folds present in
both arms), the paired difference grp - rnd, and a 95% learner-bootstrap interval (B=1000, same resample for both arms).
Labels are checked against the test file. Optional env FREEZE_BEFORE="YYYY-mm-dd HH:MM" ignores result files written
later.
python -I school_summary.py <kit> <out json>"""
import datetime, json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

kit, outp = Path(sys.argv[1]), Path(sys.argv[2]); R = kit / "ours_results"; DATA = kit / "pykt-toolkit" / "data"
FREEZE = datetime.datetime.strptime(os.environ["FREEZE_BEFORE"], "%Y-%m-%d %H:%M").timestamp() if os.environ.get("FREEZE_BEFORE") else None
B = 1000
PAIRS = [("assist2009_schA_grp", "assist2009_schA_rnd"), ("assist2017_sch1_grp", "assist2017_sch1_rnd"), ("assist2017_sch3_grp", "assist2017_sch3_rnd")]
MODELS = {"ours": "s_full", "pop_only": "pop_only", "marginal": "marginal", "akt": None, "simplekt": None, "sparsekt": None, "qdkt": None}


def path(d, m, f):
    p = (R / "gt" / f"{d}_question_{MODELS[m]}_test_fold{f}.npy") if MODELS[m] else (R / "gt" / "plugin_pred" / f"{d}_{m}_none_test_fold{f}.npy")
    return p if p.exists() and (FREEZE is None or p.stat().st_mtime < FREEZE) else None


def wauc_boot(p, y, li, W):
    o = np.argsort(p, kind="mergesort"); p, y, li = p[o], y[o], li[o]
    # tie groups
    _, start = np.unique(p, return_index=True); grp = np.zeros(len(p), np.int64); grp[start[1:]] = 1; grp = np.cumsum(grp)
    out = np.empty(W.shape[0] + 1)
    for b in range(W.shape[0] + 1):
        w = np.ones(len(p)) if b == W.shape[0] else W[b][li].astype(float)
        wp, wn = w * (y == 1), w * (y == 0)
        gn = np.bincount(grp, wn); gp = np.bincount(grp, wp)
        below = np.cumsum(gn) - gn
        num = (gp * (below + 0.5 * gn)).sum(); den = wp.sum() * wn.sum()
        out[b] = num / den if den > 0 else np.nan
    return out[:-1], out[-1]


res = {}
for g, r in PAIRS:
    info = json.load(open(DATA / g / "school_info.json")); ev = set(str(u) for u in info["eval_test_uids"])
    te = pd.read_csv(DATA / g / "test_sequences_quelevel.csv", usecols=["uid", "responses"])
    uid = te["uid"].astype(str).to_numpy(); Y = [np.array(s.split(","), dtype=np.int64) for s in te["responses"].astype(str)]
    ul = sorted(ev); uix = {u: i for i, u in enumerate(ul)}
    W = np.random.default_rng(2026).multinomial(len(ul), np.full(len(ul), 1.0 / len(ul)), size=B)
    out = {"held_out_schools": len(info["held_out_schools"]), "eval_learners": len(ul), "models": {}}
    for m in MODELS:
        folds = [f for f in range(5) if path(g, m, f) and path(r, m, f)]
        if not folds:
            continue
        pts = {"grp": [], "rnd": []}; bvs = {"grp": [], "rnd": []}; n_ev = 0
        for f in folds:
            for arm, d in (("grp", g), ("rnd", r)):
                A = np.load(path(d, m, f)); ro, po = A[0].astype(np.int64), A[1].astype(np.int64)
                keep = np.array([uid[x] in ev for x in ro]); ro, po, p, y = ro[keep], po[keep], A[2][keep], A[3][keep]
                assert (np.array([Y[a][b] for a, b in zip(ro, po)]) == y).all(), f"labels differ {d} {m} f{f}"
                li = np.array([uix[uid[x]] for x in ro]); bv, pt = wauc_boot(p.astype(float), y.astype(int), li, W)
                pts[arm].append(pt); bvs[arm].append(bv); n_ev = len(y)
        dg = np.mean(bvs["grp"], 0) - np.mean(bvs["rnd"], 0)
        out["models"][m] = {"folds": folds, "n_events_per_fold": n_ev, "auc_grp": 100 * float(np.mean(pts["grp"])), "auc_rnd": 100 * float(np.mean(pts["rnd"])),
                            "grp_minus_rnd": 100 * float(np.mean(pts["grp"]) - np.mean(pts["rnd"])),
                            "ci": [100 * float(np.nanpercentile(dg, 2.5)), 100 * float(np.nanpercentile(dg, 97.5))]}
        v = out["models"][m]
        print(f"{g[:-4]} {m:9s} folds {folds} grp {v['auc_grp']:.2f} rnd {v['auc_rnd']:.2f} diff {v['grp_minus_rnd']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}]", flush=True)
    res[g[:-4]] = out
json.dump(res, open(outp, "w"), indent=1)
print("SCHOOL_DONE")
