"""Paper 1: ranking agreement across protocols (P1-23) and where the gap sits (N1.3 horizon, N1.9 dose-response,
N1.6 learner cohort). Same scored events, files and checks as gt_analyze3.py (post-T test events of the q-arm's T;
labels checked against the test file; scored keys identical across arms of a model). Nothing here is tuned.

P1-23  For each dataset and each protocol X in {gt, r, p, pg, v}: models ranked by AUC under the standard split vs
       under X, on the folds every included model has for both arms. Kendall tau-b and, for every model pair, whether
       the sign of the AUC difference flips; 95% intervals from a learner bootstrap (same resample for all models/arms,
       replicates = seeds / draws averaged inside each fold).
N1.3   Gap std-gt, later-time part r-gt, less-data part std-r and the share of new items (unseen in the gt arm's
       training folds) by time since T: first 7 days, days 7-30, after 30 days (millisecond timestamps; AS2009 has
       only an order id, so it gets thirds of its post-T order range instead and is marked).
N1.9   The same three quantities by decile of time since T (dose-response).
N1.6   The same by test-learner cohort: learners with any event before T (continuing) vs none (new learners).
P1-29  (scoring side) the same decomposition on first attempts vs immediate repeats of the same item (AS2017 and
       Junyi have about half / three quarters immediate repeats; same-batch duplicate rows are < 1% everywhere).
N3.1   Pre-T negative control: the same decomposition on the test events BEFORE T (time >= 0); the difference between
       the post-T and pre-T gaps (difference-in-differences) isolates what happens after T.

python -I p1_rank_horizon.py <kit> [q=70] [B=500]
"""
import json
import sys
from itertools import combinations
from pathlib import Path

import numba as nb
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

kit = Path(sys.argv[1]); q = sys.argv[2] if len(sys.argv) > 2 else "70"; B = int(sys.argv[3]) if len(sys.argv) > 3 else 500
import os, datetime  # noqa: E402  FREEZE_BEFORE="2026-12-10 12:00" (server local time): ignore result files written later
FREEZE = datetime.datetime.strptime(os.environ["FREEZE_BEFORE"], "%Y-%m-%d %H:%M").timestamp() if os.environ.get("FREEZE_BEFORE") else None
OUT_SUFFIX = os.environ.get("OUT_SUFFIX", "")
sys.path.insert(0, str(kit / "ours"))
import kt26_significance as SG  # noqa: E402

R = kit / "ours_results"
DS = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m"]
CROSS = {"ours": "s_full", "pop_only": "pop_only", "marginal": "marginal", "bestlrplus": "bestlrplus"}
SEQ = ["akt", "simplekt", "sparsekt", "qdkt"]
SEQ += [m for m in os.environ.get("EXTRA_MODELS", "").split(",") if m]   # addendum v2.1: models added under change 1
SEEDS = ("",) if os.environ.get("GT_SEEDS") == "0" else ("", "_s1", "_s2")   # addendum v2.1: GT_SEEDS=0 keeps seed 0 only
ARMS = {"std": [""], "gt": [f"_gt{q}"], "r": [f"_r{q}", f"_r{q}b", f"_r{q}c"], "p": [f"_p{q}"], "pg": [f"_pg{q}u"], "v": [f"_v{q}f{{f}}"]}
DAY = 86400000.0


@nb.njit(parallel=True, cache=True)
def auc_b(order, s, y, lidx, W):
    out = np.empty(W.shape[0])
    for b in nb.prange(W.shape[0]):
        out[b] = SG.wauc(order, s, y, W[b][lidx].astype(np.float64))
    return out


def files(ds, model, arm, f):
    out = []
    for suf in ARMS[arm]:
        suf = suf.format(f=f)
        for st in SEEDS:
            if model in CROSS:
                if st:
                    continue
                tag = CROSS[model]
                if tag == "bestlrplus":
                    cands = [R / "gt_bestlr" / f"{ds}{suf}_question_bestlrplus_test_fold{f}.npy"]
                elif arm == "std":
                    cands = [R / ("strict" if tag == "s_full" else "gt") / f"{ds}_question_{tag}_test_fold{f}.npy"]
                else:
                    cands = [R / "gt" / f"{ds}{suf}_question_{tag}_test_fold{f}.npy"]
            else:
                cands = [R / "gt" / "plugin_pred" / f"{ds}{suf}_{model}_none{st}_test_fold{f}.npy"]
            p = next((c for c in cands if c.exists() and (FREEZE is None or c.stat().st_mtime < FREEZE)), None)
            if p:
                out.append(p)
    return out


def ci(v):
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


out_all = {}
for ds in DS:
    info = kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json"
    if not info.exists():
        continue
    T = json.load(open(info))["T"]
    src = kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)
    te = pd.read_csv(src / "test_sequences_quelevel.csv")
    col = "asof_time" if "asof_time" in te.columns else "timestamps"
    is_ms = col == "timestamps"
    Tt = [np.array([float(v) for v in s.split(",")]) for s in te[col].astype(str)]
    Qt = [np.array([int(v) for v in s.split(",")]) for s in te["questions"].astype(str)]
    Yt = [np.array([int(v) for v in s.split(",")]) for s in te["responses"].astype(str)]
    uid_row = te["uid"].to_numpy()
    ul = np.unique(uid_row); uix = {u: i for i, u in enumerate(ul)}
    pre = {u: False for u in ul}
    for r_, u in enumerate(uid_row):
        tt, qq = Tt[r_], Qt[r_]
        if ((qq >= 0) & (tt >= 0) & (tt < T)).any():
            pre[u] = True
    post_all = np.concatenate([Tt[r_][(Qt[r_] >= 0) & (Tt[r_] >= T)] for r_ in range(len(te))])
    tmax = float(post_all.max())
    if is_ms:
        hb = [(0, 7, "0-7d"), (7, 30, "7-30d"), (30, 1e9, "30d+")]
    else:
        span = tmax - T
        hb = [(0, span / 3, "first third (order id)"), (span / 3, 2 * span / 3, "second third"), (2 * span / 3, 1e18, "last third")]
    dec = np.quantile(post_all - T, np.linspace(0, 1, 11))
    rng = np.random.default_rng(2026)
    W = rng.multinomial(len(ul), np.full(len(ul), 1.0 / len(ul)), size=B).astype(np.int32)
    cache, ref_keys, item_counts = {}, {}, {}

    def counts(f):
        if f not in item_counts:
            tv = pd.read_csv(kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "train_valid_sequences_quelevel.csv", usecols=["fold", "questions"])
            c = {}
            for fo, s in zip(tv["fold"], tv["questions"].astype(str)):
                if fo != f:
                    for v in s.split(","):
                        if v != "-1":
                            c[int(v)] = c.get(int(v), 0) + 1
            item_counts[f] = c
        return item_counts[f]

    def load(path, f, m, side="post"):
        key = (path, side)
        if key not in cache:
            A = np.load(path); ro, po = A[0].astype(np.int64), A[1].astype(np.int64)
            t = np.array([Tt[r_][p_] for r_, p_ in zip(ro, po)]); mk = (t >= T) if side == "post" else ((t >= 0) & (t < T))
            ro, po, p, y, t = ro[mk], po[mk], A[2][mk].astype(np.float64), A[3][mk].astype(np.float64), t[mk]
            k = ro * 1000 + po; o = np.argsort(k); ro, po, p, y, k, t = ro[o], po[o], p[o], y[o], k[o], t[o]
            yy = np.array([Yt[r_][p_] for r_, p_ in zip(ro, po)]); qq = np.array([Qt[r_][p_] for r_, p_ in zip(ro, po)])
            assert (yy == y).all(), f"{path.name}: labels differ from the test file"
            if (m, f, side) not in ref_keys:
                ref_keys[(m, f, side)] = k
            assert len(k) == len(ref_keys[(m, f, side)]) and (k == ref_keys[(m, f, side)]).all(), f"{path.name}: scored events differ across arms"
            li = np.array([uix[uid_row[r_]] for r_ in ro], np.int64)
            rep = np.array([p_ > 0 and Qt[r_][p_] == Qt[r_][p_ - 1] for r_, p_ in zip(ro, po)])   # immediate repeat of the same item
            cache[key] = {"p": p, "y": y, "q": qq, "t": t - T, "li": li, "pre": np.array([pre[uid_row[r_]] for r_ in ro]), "k": k, "rep": rep}
        return cache[key]

    def auc_sel(x, sel, boot):
        if sel.sum() < 100 or len(np.unique(x["y"][sel])) < 2:
            return None
        p, y, li = x["p"][sel], x["y"][sel], x["li"][sel]
        o = np.argsort(p, kind="mergesort")
        if boot:
            return auc_b(o, p, y, li, W)
        return SG.wauc(o, p, y, np.ones(len(y)))

    models = list(CROSS) + SEQ
    avail = {m: {a: {f: files(ds, m, a, f) for f in range(5)} for a in ARMS} for m in models}
    for m in list(models):                      # drop a model whose files do not pass the checks (format, keys)
        try:
            for a in ARMS:
                for f in range(5):
                    for p_ in avail[m][a][f]:
                        load(p_, f, m)
        except Exception as e:                  # noqa
            print(f"  skip {m}: {str(e)[:120]}"); models.remove(m)
    REQ = [m for m in os.environ.get("RANK_REQUIRE", "").split(",") if m]   # addendum v2.1, change 2: stop, do not drop
    REQ_ARMS = os.environ.get("RANK_REQUIRE_ARMS", "std,gt,pg").split(",")
    miss = [(m, a, f) for m in REQ for a in REQ_ARMS for f in range(5) if m not in models or not avail[m][a][f]]
    if miss:
        raise SystemExit(f"{ds}: required models lack files (model, arm, fold): {miss[:30]}")
    res = {"T": T, "time_column": col, "ranking": {}, "horizon": {}, "deciles": {}, "cohort": {}}
    print(f"\n=== {ds} (q={q}%, T={T:.0f}, {col}); post-T test events")

    # ---------- P1-23 ranking agreement ----------
    for X in ("gt", "r", "p", "pg", "v"):
        inc = [m for m in models if any(avail[m]["std"][f] and avail[m][X][f] for f in range(5))]
        while inc:
            F = [f for f in range(5) if all(avail[m]["std"][f] and avail[m][X][f] for m in inc)]
            if F:
                break
            inc.remove(min(inc, key=lambda m: sum(bool(avail[m]["std"][f] and avail[m][X][f]) for f in range(5))))
        if len(inc) < 3 or not F:
            continue

        def arm_auc(m, a, boot):
            vals = []
            for f in F:
                v = [auc_sel(load(p_, f, m), np.ones(len(load(p_, f, m)["y"]), bool), boot) for p_ in avail[m][a][f]]
                v = [x for x in v if x is not None]
                vals.append(np.mean(v, axis=0))
            return np.mean(vals, axis=0)
        pt = {a: np.array([arm_auc(m, a, False) for m in inc]) for a in ("std", X)}
        bv = {a: np.stack([arm_auc(m, a, True) for m in inc]) for a in ("std", X)}       # [models, B]
        tau = kendalltau(pt["std"], pt[X])[0]
        tau_b = np.array([kendalltau(bv["std"][:, b], bv[X][:, b])[0] for b in range(B)])
        pairs = {}
        for i, j in combinations(range(len(inc)), 2):
            s0 = np.sign(pt["std"][i] - pt["std"][j]); s1 = np.sign(pt[X][i] - pt[X][j])
            fb = np.mean(np.sign(bv["std"][i] - bv["std"][j]) != np.sign(bv[X][i] - bv[X][j]))
            pairs[f"{inc[i]}|{inc[j]}"] = {"flip_point": bool(s0 != s1), "flip_prob_boot": float(fb),
                                           "d_std": 100 * float(pt["std"][i] - pt["std"][j]), "d_X": 100 * float(pt[X][i] - pt[X][j])}
        nflip = sum(v["flip_point"] for v in pairs.values())
        res["ranking"][X] = {"models": inc, "folds": F, "auc_std": dict(zip(inc, (100 * pt["std"]).round(2).tolist())),
                             f"auc_{X}": dict(zip(inc, (100 * pt[X]).round(2).tolist())), "kendall_tau": float(tau),
                             "tau_ci": ci(tau_b), "pairs_flipped_point": nflip, "pairs": pairs}
        print(f"  rank std vs {X}: {len(inc)} models, folds {F}, tau {tau:.3f} [{ci(tau_b)[0]:.3f}, {ci(tau_b)[1]:.3f}], "
              f"flipped pairs {nflip}/{len(pairs)}; std order {[inc[i] for i in np.argsort(-pt['std'])]}; {X} order {[inc[i] for i in np.argsort(-pt[X])]}")

    # ---------- N1.3 / N1.9 / N1.6: decomposition by subset ----------
    def decompose(m, selector, side="post"):
        folds = [f for f in range(5) if avail[m]["std"][f] and avail[m]["gt"][f] and avail[m]["r"][f]]
        if not folds:
            return None
        out = {"folds": folds}
        for a in ("std", "gt", "r"):
            pts, bvs = [], []
            for f in folds:
                v, vb = [], []
                for p_ in avail[m][a][f]:
                    x = load(p_, f, m, side); sel = selector(x)
                    a0 = auc_sel(x, sel, False); a1 = auc_sel(x, sel, True)
                    if a0 is not None:
                        v.append(a0); vb.append(a1)
                if v:
                    pts.append(np.mean(v)); bvs.append(np.mean(vb, axis=0))
            if len(pts) != len(folds):
                return None
            out[a] = (np.mean(pts), np.mean(bvs, axis=0))
        g = out["std"][0] - out["gt"][0]; lt = out["r"][0] - out["gt"][0]; ld = out["std"][0] - out["r"][0]
        f0 = folds[0]; x = load(avail[m]["gt"][f0][0], f0, m, side); sel = selector(x); cnt = counts(f0)
        new_share = float(np.mean([cnt.get(int(v), 0) == 0 for v in x["q"][sel]])) if sel.any() else None
        return {"n_events": int(sel.sum()), "auc_std": 100 * float(out["std"][0]), "gap": 100 * float(g),
                "gap_ci": ci(100 * (out["std"][1] - out["gt"][1])), "later_time": 100 * float(lt),
                "later_time_ci": ci(100 * (out["r"][1] - out["gt"][1])), "less_data": 100 * float(ld),
                "new_item_share_fold0": new_share, "folds": folds}

    for m in ("ours", "akt", "simplekt", "sparsekt", "qdkt"):
        hz = {}
        for lo, hi, name in hb:
            lo_, hi_ = (lo * DAY, hi * DAY) if is_ms else (lo, hi)
            r_ = decompose(m, lambda x, lo_=lo_, hi_=hi_: (x["t"] >= lo_) & (x["t"] < hi_))
            if r_:
                hz[name] = r_
        dc = {}
        for i in range(10):
            lo_, hi_ = dec[i], dec[i + 1] + (1 if i == 9 else 0)
            r_ = decompose(m, lambda x, lo_=lo_, hi_=hi_: (x["t"] >= lo_) & (x["t"] < hi_))
            if r_:
                dc[f"d{i + 1}"] = r_
        co = {}
        for name, flag in (("continuing (has pre-T events)", True), ("new learner (no pre-T event)", False)):
            r_ = decompose(m, lambda x, flag=flag: x["pre"] == flag)
            if r_:
                co[name] = r_
        try:
            prt = decompose(m, lambda x: np.ones(len(x["y"]), bool), side="pre")
            pst = decompose(m, lambda x: np.ones(len(x["y"]), bool), side="post")
        except AssertionError as e:
            prt = pst = None; print(f"  {m}: pre-T control skipped: {e}")
        if prt and pst:
            res.setdefault("pre_T_control", {})[m] = {"pre_T": prt, "post_T": pst, "did_gap": pst["gap"] - prt["gap"],
                                                     "did_later_time": pst["later_time"] - prt["later_time"]}
            print(f"  {m:9s} pre-T control: gap pre {prt['gap']:+.2f} (n={prt['n_events']}) vs post {pst['gap']:+.2f}; "
                  f"later-time pre {prt['later_time']:+.2f} vs post {pst['later_time']:+.2f}")
        ra = {}
        for name, flag in (("first attempt (item differs from previous position)", False), ("immediate repeat of the same item", True)):
            r_ = decompose(m, lambda x, flag=flag: x["rep"] == flag)
            if r_:
                ra[name] = r_
        res.setdefault("repeat_split", {})[m] = ra
        if ra:
            print(f"  {m:9s} repeats: " + "; ".join(f"{k[:14]}: gap {v['gap']:+.2f} later {v['later_time']:+.2f} n={v['n_events']}" for k, v in ra.items()))
        res["horizon"][m], res["deciles"][m], res["cohort"][m] = hz, dc, co
        if hz:
            print(f"  {m:9s} horizon: " + "; ".join(f"{k}: gap {v['gap']:+.2f} later {v['later_time']:+.2f} new {100 * (v['new_item_share_fold0'] or 0):.0f}% n={v['n_events']}" for k, v in hz.items()))
        if co:
            print(f"  {m:9s} cohort : " + "; ".join(f"{k}: gap {v['gap']:+.2f} later {v['later_time']:+.2f} n={v['n_events']}" for k, v in co.items()))
        if dc:
            print(f"  {m:9s} deciles gap: " + " ".join(f"{v['gap']:+.1f}" for v in dc.values()))
    out_all[ds] = res
(R / "p1n").mkdir(exist_ok=True)
json.dump(out_all, open(R / "p1n" / f"p1_rank_horizon_q{q}{OUT_SUFFIX}.json", "w"), indent=1, default=float)
print("\nP1_RANK_HORIZON_DONE")
