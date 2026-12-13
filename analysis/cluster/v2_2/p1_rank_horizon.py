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

Addendum v2.2 switches (all off by default; off = the version 2.1 code paths): EXTRA_DS, ONLY_DS, ASSERT_KEYS, RANK_PAIR_CI
[RANK_PAIR_MODELS, RANK_PAIR_MASK, RANK_PAIR_STRATA, RANK_PAIR_FOLDBOOT], H5 / H5_ONLY [H5_SHARED_S], SEGMENTS [CLOSURE_MS],
FIRST_ATTEMPT, HORIZON_ALL, NAN_SAFE_CI, CELL_RULE, V22_B. See ADDENDUM_v2_2.md.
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
# ---- addendum v2.2: every switch below is off by default; with none set, the version 2.1 code paths run unchanged ----
import hashlib  # noqa: E402
DS += [d for d in os.environ.get("EXTRA_DS", "").split(",") if d]                    # (a) e.g. junyi2015,slepemapy
DS = [d for d in DS if d in os.environ["ONLY_DS"].split(",")] if os.environ.get("ONLY_DS") else DS   # run a subset of the benchmarks
ASSERT_KEYS = os.environ.get("ASSERT_KEYS") == "1"                                   # (e) same scored keys and labels for every model
PAIR_X = [x for x in os.environ.get("RANK_PAIR_CI", "").split(",") if x]             # (d) e.g. pg
PAIR_MODELS = [m for m in os.environ.get("RANK_PAIR_MODELS", "").split(",") if m]    # default: every model
H5_ONLY = os.environ.get("H5_ONLY") == "1"                                           # (c) only the H5 windows (arms std, gt, r)
H5 = os.environ.get("H5") == "1" or H5_ONLY
H5_DAYS, MIN_EVENTS, MIN_LEARNERS = 7.0, 2000, 50                                    # window and the 2,000-event / 50-learner rule
FIRST_ATTEMPT = os.environ.get("FIRST_ATTEMPT") == "1"
HORIZON_ALL = os.environ.get("HORIZON_ALL") == "1"
NAN_SAFE = os.environ.get("NAN_SAFE_CI") == "1"
CELL_RULE = os.environ.get("CELL_RULE") == "1"
B22 = int(os.environ.get("V22_B", "2000"))                                           # bootstrap draws of the v2.2 statistics
HZ_MODELS = ("ours", *SEQ) if HORIZON_ALL else ("ours", "akt", "simplekt", "sparsekt", "qdkt")
if H5_ONLY:
    ARMS = {a: ARMS[a] for a in ("std", "gt", "r")}
assert all(x in ARMS for x in PAIR_X), f"RANK_PAIR_CI names an arm that is not read: {PAIR_X}"
import zlib  # noqa: E402
H5_SHARED_S = os.environ.get("H5_SHARED_S") == "1"                                   # H5 sensitivity: S replicates drawn once for all cut-offs
PAIR_MASK = os.environ.get("RANK_PAIR_MASK", "")                                     # seen10: the H6 rule on the events of the H4 mask
PAIR_STRATA = os.environ.get("RANK_PAIR_STRATA") == "1"                              # Best-LR+ pairs by item occurrences (0, 1-9, >= 10)
PAIR_FOLDBOOT = os.environ.get("RANK_PAIR_FOLDBOOT") == "1"                          # the H6 rule with folds resampled as well
SEGMENTS = [s_ for s_ in os.environ.get("SEGMENTS", "").split(",") if s_]            # closure (2020-03-20), week1, horizon (0-7/7-30/30+ d)
CLOSURE_MS = float(os.environ.get("CLOSURE_MS", "1584662400000"))                  # 2020-03-20 00:00 UTC in ms (set only by the fixture test)
assert PAIR_MASK in ("", "seen10") and all(s_ in ("closure", "week1", "horizon") for s_ in SEGMENTS), "RANK_PAIR_MASK / SEGMENTS"


def rng_for(*parts):
    """random stream of one v2.2 statistic of one model, seeded by the benchmark, the statistic and the model name"""
    return np.random.default_rng([2026, 22] + [zlib.crc32(str(p).encode()) for p in parts])
h5_all, h5_vec = {}, {}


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


def ci_v22(v):
    """95% percentile interval of the bootstrap values that are not NaN, and how many were NaN"""
    v = np.asarray(v, dtype=np.float64); ok = ~np.isnan(v)
    if not ok.any():
        return [None, None], int(len(v))
    return [float(np.percentile(v[ok], 2.5)), float(np.percentile(v[ok], 97.5))], int((~ok).sum())


def fmt_ci(c):
    return "[nan, nan]" if c[0] is None else f"[{c[0]:+.2f}, {c[1]:+.2f}]"


if NAN_SAFE:                                       # addendum v2.2: the v2.1 intervals, ignoring NaN bootstrap values
    def ci(v):  # noqa: F811
        return ci_v22(v)[0]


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
    if PAIR_X or H5 or FIRST_ATTEMPT or SEGMENTS:      # addendum v2.2: one learner resample for the v2.2 statistics; it depends only on
        W22 = np.random.default_rng([2026, 22]).multinomial(len(ul), np.full(len(ul), 1.0 / len(ul)), size=B22).astype(np.int32)  # the test learners, so every cut-off shares it
    cache, ref_keys, item_counts = {}, {}, {}
    if FIRST_ATTEMPT:                                  # addendum v2.2: learner-level flags over all of a learner's rows, in file order
        Lmax = max(len(s) for s in Qt); REPX = np.zeros((len(te), Lmax), bool); SEENB = np.zeros((len(te), Lmax), bool); st_u = {}
        for r_, u in enumerate(uid_row):
            prev_q, seen_q = st_u.setdefault(u, [None, set()])
            for p_, v in enumerate(Qt[r_]):
                if v < 0:
                    continue
                REPX[r_, p_] = v == prev_q; SEENB[r_, p_] = v in seen_q; prev_q = v; seen_q.add(v)
            st_u[u][0] = prev_q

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
            if ASSERT_KEYS:                             # addendum v2.2 (e): every model scores the same events, same labels (not caught below)
                rk = ref_keys.setdefault(("__all_models__", f, side), (k, y))
                if len(k) != len(rk[0]) or not (k == rk[0]).all() or not (y == rk[1]).all():
                    raise SystemExit(f"{ds} fold {f} ({side}-T): {path.name} (model {m}) scores other events or labels than the first file loaded")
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
            if ASSERT_KEYS:                     # addendum v2.2: in a registered run, a file that fails a check stops the run
                raise SystemExit(f"{ds}: model {m} fails a file check: {str(e)[:300]}")
            print(f"  skip {m}: {str(e)[:120]}"); models.remove(m)
    REQ = [m for m in os.environ.get("RANK_REQUIRE", "").split(",") if m]   # addendum v2.1, change 2: stop, do not drop
    REQ_ARMS = os.environ.get("RANK_REQUIRE_ARMS", "std,gt,pg").split(",")
    miss = [(m, a, f) for m in REQ for a in REQ_ARMS for f in range(5) if m not in models or not avail[m][a][f]]
    if miss:
        raise SystemExit(f"{ds}: required models lack files (model, arm, fold): {miss[:30]}")
    res = {"T": T, "time_column": col, "ranking": {}, "horizon": {}, "deciles": {}, "cohort": {}}
    print(f"\n=== {ds} (q={q}%, T={T:.0f}, {col}); post-T test events")

    # ---------- P1-23 ranking agreement ----------
    for X in (() if H5_ONLY else ("gt", "r", "p", "pg", "v")):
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

    # ---------- addendum v2.2 statistics ----------
    def gap2(m, selector, rng_, rng_std=None, G="gt", S="std"):
        """S-G on the events chosen by selector, two-level bootstrap (learner weights W22, shared by every arm, model and
        cut-off; replicates resampled with replacement within each arm). Where R exists on the same folds, also R-G, S-R and
        D=(R-G)-(S-R) with one draw of R in both parts. Returns (summary, {arm: bootstrap values}) or (None, None).
        rng_std: a separate stream for the replicates of the first arm (H5_SHARED_S); S, G: the two arms compared (default
        std and gt; std-pg and pg-gt in the segments)."""
        folds = [f for f in range(5) if S in avail[m] and G in avail[m] and avail[m][S][f] and avail[m][G][f]]
        if not folds:
            return None, None
        arms = ("std", "gt", "r") if (S, G) == ("std", "gt") and "r" in avail[m] and all(avail[m]["r"][f] for f in folds) else (S, G)
        pt_, vec, nrep = {}, {}, {}
        for a in arms:
            pts, bvs = [], []
            for f in folds:
                for p_ in avail[m][a][f]:
                    x = load(p_, f, m); s = selector(x); p, y, li = x["p"][s], x["y"][s], x["li"][s]
                    o = np.argsort(p, kind="mergesort")
                    pts.append(SG.wauc(o, p, y, np.ones(len(y)))); bvs.append(auc_b(o, p, y, li, W22))
            bv = np.stack(bvs); pick = (rng_std if (a == S and rng_std is not None) else rng_).integers(0, len(pts), size=(B22, len(pts)))
            pt_[a], vec[a], nrep[a] = float(np.mean(pts)), bv[pick, np.arange(B22)[:, None]].mean(1), len(pts)
        x = load(avail[m][G][folds[0]][0], folds[0], m); s = selector(x)
        out = {"folds": folds, "replicates": nrep, "n_events": int(s.sum()), "n_learners": int(len(np.unique(x["li"][s])))}
        out["passes_rule"] = bool(out["n_events"] >= MIN_EVENTS and out["n_learners"] >= MIN_LEARNERS)
        out["auc"] = {a: 100 * pt_[a] for a in arms}
        out["gap"] = 100 * (pt_[S] - pt_[G]); out["gap_ci"], out["gap_boot_nan"] = ci_v22(100 * (vec[S] - vec[G]))
        if "r" in arms:
            lt, ld = vec["r"] - vec["gt"], vec["std"] - vec["r"]
            out["later_time"] = 100 * (pt_["r"] - pt_["gt"]); out["less_data"] = 100 * (pt_["std"] - pt_["r"])
            out["D"] = out["later_time"] - out["less_data"]
            for name, v in (("later_time", lt), ("less_data", ld), ("D", lt - ld)):
                out[name + "_ci"], out[name + "_boot_nan"] = ci_v22(100 * v)
        return out, vec

    if PAIR_X:                                         # (d) H6: paired AUC differences, 95% learner-bootstrap intervals, B = V22_B
        pm = [m for m in models if not PAIR_MODELS or m in PAIR_MODELS]
        fa_cache = {}

        def fold_auc(m, a, f, sel=None, sname=""):
            """AUC of model m, arm a, fold f on all its scored events (replicates averaged inside the fold): point, W22 draws;
            sel(f, x) restricts the events (addendum v2.2 secondary analyses), sname names that subset in the cache"""
            if (m, a, f, sname) not in fa_cache:
                pts, bvs = [], []
                for p_ in avail[m][a][f]:
                    x = load(p_, f, m)
                    if sel is None:
                        o = np.argsort(x["p"], kind="mergesort")
                        pts.append(SG.wauc(o, x["p"], x["y"], np.ones(len(x["y"])))); bvs.append(auc_b(o, x["p"], x["y"], x["li"], W22))
                    else:
                        s = sel(f, x); p, y, li = x["p"][s], x["y"][s], x["li"][s]; o = np.argsort(p, kind="mergesort")
                        pts.append(SG.wauc(o, p, y, np.ones(len(y)))); bvs.append(auc_b(o, p, y, li, W22))
                fa_cache[(m, a, f, sname)] = (float(np.mean(pts)), np.mean(bvs, axis=0))
            return fa_cache[(m, a, f, sname)]
        res["pair_ci"] = {}
        for X in PAIR_X:
            pairs22 = {}
            for i, j in combinations(pm, 2):
                Fp = [f for f in range(5) if all(avail[mm]["std"][f] and avail[mm][X][f] for mm in (i, j))]   # folds common to both
                if not Fp:
                    continue
                e = {"folds": Fp}
                for a, tag in (("std", "d_std"), (X, "d_X")):
                    di = [fold_auc(i, a, f) for f in Fp]; dj = [fold_auc(j, a, f) for f in Fp]
                    e[tag] = 100 * (float(np.mean([u[0] for u in di])) - float(np.mean([u[0] for u in dj])))
                    e[tag + "_ci"], e[tag + "_boot_nan"] = ci_v22(100 * (np.mean([u[1] for u in di], axis=0) - np.mean([u[1] for u in dj], axis=0)))
                excl = [c[0] is not None and (c[0] > 0 or c[1] < 0) for c in (e["d_std_ci"], e["d_X_ci"])]
                e["flipped"] = bool(np.sign(e["d_std"]) * np.sign(e["d_X"]) < 0 and all(excl))   # opposite signs, both intervals exclude 0
                pairs22[f"{i}|{j}"] = e
            res["pair_ci"][X] = {"B": B22, "models": pm, "pairs_flipped": int(sum(e["flipped"] for e in pairs22.values())), "pairs": pairs22}
            print(f"  paired intervals std vs {X} (B={B22}, {len(pairs22)} pairs): flipped by the registered rule: "
                  + (", ".join(k_ for k_, e in pairs22.items() if e["flipped"]) or "none"))

        occ_arr = {}

        def occ_sel(lo, hi):                           # events whose item occurs lo..hi times in the fold's G training rows
            def sel(f, x):
                if f not in occ_arr:
                    c = counts(f); a_ = np.zeros(max(c) + 1 if c else 1, np.int64)
                    for k_, v_ in c.items():
                        a_[k_] = v_
                    occ_arr[f] = a_
                a_ = occ_arr[f]; qq = x["q"].astype(np.int64); ok = (qq >= 0) & (qq < len(a_))
                n_ = np.where(ok, a_[np.where(ok, qq, 0)], 0)
                return (n_ >= lo) & (n_ <= hi)
            return sel

        def pair_table(X, sel, sname, pairs, foldboot=False):
            """the H6 rule on a subset of events (sel) or with folds resampled as well (foldboot, same fold draw for both
            models and both arms of a pair)"""
            out = {}
            for i, j in pairs:
                Fp = [f for f in range(5) if all(avail[mm]["std"][f] and avail[mm][X][f] for mm in (i, j))]
                if not Fp:
                    continue
                e = {"folds": Fp}
                fpick = rng_for(ds, "foldboot", X, i, j).integers(0, len(Fp), size=(B22, len(Fp))) if foldboot else None
                for a, tag in (("std", "d_std"), (X, "d_X")):
                    di = [fold_auc(i, a, f, sel, sname) for f in Fp]; dj = [fold_auc(j, a, f, sel, sname) for f in Fp]
                    e[tag] = 100 * (float(np.mean([u[0] for u in di])) - float(np.mean([u[0] for u in dj])))
                    dd = np.stack([u[1] for u in di]) - np.stack([u[1] for u in dj])          # [folds, B22]
                    vb = dd[fpick, np.arange(B22)[:, None]].mean(1) if foldboot else dd.mean(0)
                    e[tag + "_ci"], e[tag + "_boot_nan"] = ci_v22(100 * vb)
                excl = [c[0] is not None and (c[0] > 0 or c[1] < 0) for c in (e["d_std_ci"], e["d_X_ci"])]
                e["flipped"] = bool(np.sign(e["d_std"]) * np.sign(e["d_X"]) < 0 and all(excl))
                out[f"{i}|{j}"] = e
            return out

        allpairs = list(combinations(pm, 2))
        for X in PAIR_X:
            if PAIR_MASK == "seen10":                  # secondary 3: the H6 rule on the events of the H4 mask
                pt = pair_table(X, occ_sel(10, 10 ** 12), "seen10", allpairs)
                res.setdefault("pair_ci_seen10", {})[X] = {"B": B22, "pairs_flipped": int(sum(e["flipped"] for e in pt.values())), "pairs": pt}
                print(f"  paired intervals std vs {X}, items seen >= 10 times: flipped " + (", ".join(k_ for k_, e in pt.items() if e["flipped"]) or "none"))
            if PAIR_STRATA:                            # secondary 4: Best-LR+ pairs by item occurrences in the G training rows
                bp = [p_ for p_ in allpairs if "bestlrplus" in p_]
                res.setdefault("pair_ci_strata", {})[X] = {nm: pair_table(X, occ_sel(lo, hi), nm, bp)
                                                          for lo, hi, nm in ((0, 0, "0"), (1, 9, "1-9"), (10, 10 ** 12, "10+"))}
            if PAIR_FOLDBOOT:                          # secondary 6: two-level flip rule
                pt = pair_table(X, None, "", allpairs, foldboot=True)
                res.setdefault("pair_ci_foldboot", {})[X] = {"B": B22, "pairs_flipped": int(sum(e["flipped"] for e in pt.values())), "pairs": pt}
                print(f"  paired intervals std vs {X}, folds resampled too: flipped " + (", ".join(k_ for k_, e in pt.items() if e["flipped"]) or "none"))

    if SEGMENTS and is_ms:                             # addendum v2.2: gaps, Best-LR+ pairs, flips and tau on subsets of the post-T events
        segs = {}
        if "closure" in SEGMENTS:
            segs["before 2020-03-20"] = lambda x: (x["t"] + T) < CLOSURE_MS
            segs["from 2020-03-20"] = lambda x: (x["t"] + T) >= CLOSURE_MS
        if "week1" in SEGMENTS:
            segs["first 7 days"] = lambda x: (x["t"] >= 0) & (x["t"] < H5_DAYS * DAY)
        if "horizon" in SEGMENTS:
            for lo_, hi_, nm_ in ((0, 7, "0-7 days"), (7, 30, "7-30 days"), (30, 1e9, "30 days or more")):
                segs[nm_] = lambda x, lo_=lo_, hi_=hi_: (x["t"] >= lo_ * DAY) & (x["t"] < hi_ * DAY)
        sfa = {}

        def seg_fold_auc(m, a, f, sname, sel):
            """point and W22 draws of model m, arm a, fold f on the segment's events (replicates averaged in the fold)"""
            if (m, a, f, sname) not in sfa:
                pts, bvs = [], []
                for p_ in avail[m][a][f]:
                    x = load(p_, f, m); s = sel(x); p, y, li = x["p"][s], x["y"][s], x["li"][s]; o = np.argsort(p, kind="mergesort")
                    pts.append(SG.wauc(o, p, y, np.ones(len(y)))); bvs.append(auc_b(o, p, y, li, W22))
                sfa[(m, a, f, sname)] = (float(np.mean(pts)), np.mean(bvs, axis=0))
            return sfa[(m, a, f, sname)]
        res["segments"] = {}
        for sname, sel in segs.items():
            ref_m = next((m for m in models if any(avail[m]["gt"][f] for f in range(5))), None)
            if ref_m is None:
                continue
            f0 = next(f for f in range(5) if avail[ref_m]["gt"][f]); x0 = load(avail[ref_m]["gt"][f0][0], f0, ref_m); s0 = sel(x0)
            sd = {"n_events": int(s0.sum()), "n_learners": int(len(np.unique(x0["li"][s0])))}
            sd["passes_rule"] = bool(sd["n_events"] >= MIN_EVENTS and sd["n_learners"] >= MIN_LEARNERS)
            sd["gaps"] = {}
            for m in models:
                g = {}
                for S_, G_ in (("std", "gt"), ("std", "pg"), ("pg", "gt")):
                    r_, _ = gap2(m, sel, rng_for(ds, "segment", sname, f"{S_}-{G_}", m), None, G_, S_)
                    if r_:
                        g[f"{S_}-{G_}"] = {k_: r_[k_] for k_ in ("folds", "replicates", "auc", "gap", "gap_ci", "gap_boot_nan")}
                sd["gaps"][m] = g
            sd["pairs"], sd["tau"] = {}, {}
            pm_ = [m for m in models if not PAIR_MODELS or m in PAIR_MODELS]
            for X in [x_ for x_ in ("gt", "pg") if x_ in ARMS]:
                pairs_s = {}
                for i, j in combinations(pm_, 2):
                    Fp = [f for f in range(5) if all(avail[mm]["std"][f] and avail[mm][X][f] for mm in (i, j))]
                    if not Fp:
                        continue
                    e = {"folds": Fp}
                    for a, tag in (("std", "d_std"), (X, "d_X")):
                        di = [seg_fold_auc(i, a, f, sname, sel) for f in Fp]; dj = [seg_fold_auc(j, a, f, sname, sel) for f in Fp]
                        e[tag] = 100 * (float(np.mean([u[0] for u in di])) - float(np.mean([u[0] for u in dj])))
                        e[tag + "_ci"], e[tag + "_boot_nan"] = ci_v22(100 * (np.mean([u[1] for u in di], axis=0) - np.mean([u[1] for u in dj], axis=0)))
                    excl = [c[0] is not None and (c[0] > 0 or c[1] < 0) for c in (e["d_std_ci"], e["d_X_ci"])]
                    e["flipped"] = bool(np.sign(e["d_std"]) * np.sign(e["d_X"]) < 0 and all(excl))
                    pairs_s[f"{i}|{j}"] = e
                if pairs_s:
                    sd["pairs"][X] = {"pairs_flipped": int(sum(e["flipped"] for e in pairs_s.values())), "pairs": pairs_s}
                inc = [m for m in pm_ if any(avail[m]["std"][f] and avail[m][X][f] for f in range(5))]
                F = []
                while inc:                             # as in the ranking: drop the model with the fewest folds until a fold is common
                    F = [f for f in range(5) if all(avail[m]["std"][f] and avail[m][X][f] for m in inc)]
                    if F:
                        break
                    inc.remove(min(inc, key=lambda m: sum(bool(avail[m]["std"][f] and avail[m][X][f]) for f in range(5))))
                if len(inc) >= 3 and F:
                    pt = {a: np.array([np.mean([seg_fold_auc(m, a, f, sname, sel)[0] for f in F]) for m in inc]) for a in ("std", X)}
                    bv = {a: np.stack([np.mean([seg_fold_auc(m, a, f, sname, sel)[1] for f in F], axis=0) for m in inc]) for a in ("std", X)}
                    tb = np.array([kendalltau(bv["std"][:, b], bv[X][:, b])[0] for b in range(B22)])
                    c, nn = ci_v22(tb)
                    sd["tau"][X] = {"models": inc, "folds": F, "tau": float(kendalltau(pt["std"], pt[X])[0]), "tau_ci": c, "tau_boot_nan": nn}
            res["segments"][sname] = sd
            print(f"  segment {sname}: n={sd['n_events']} learners={sd['n_learners']}{'' if sd['passes_rule'] else ' (below the 2,000-event / 50-learner rule)'}; "
                  + "; ".join(f"{X}: flipped {v['pairs_flipped']}" for X, v in sd["pairs"].items())
                  + "; " + "; ".join(f"tau {X} {v['tau']:.3f} {fmt_ci(v['tau_ci'])}" for X, v in sd["tau"].items()))

    if H5:                                             # (c) H5: S-G in the first 7 days after T, without R (pooled by h5_pool.py)
        h5 = {"q": q, "T": T, "time_column": col, "B": B22, "n_test_learners": int(len(ul)),
              "test_learners_sha256": hashlib.sha256("\n".join(map(str, ul)).encode()).hexdigest(),
              "learner_resample_sha256": hashlib.sha256(W22.tobytes()).hexdigest(), "shared_s": H5_SHARED_S, "models": {}}
        if not is_ms:
            h5["skipped"] = "no millisecond timestamps"
        else:
            for m in models:
                rng5 = rng_for(ds, "h5", q, m)                                  # per model: no dependence on the other models
                rs5 = rng_for(ds, "h5_std", m) if H5_SHARED_S else None        # sensitivity: S replicates drawn once for every cut-off
                r_, vec = gap2(m, lambda x: (x["t"] >= 0) & (x["t"] < H5_DAYS * DAY), rng5, rs5)
                if r_:
                    h5["models"][m] = r_
                    for a, v in vec.items():
                        h5_vec[f"{ds}__{m}__{a}"] = v
                    print(f"  {m:9s} H5 first {H5_DAYS:.0f} days: gap {r_['gap']:+.2f} {fmt_ci(r_['gap_ci'])} n={r_['n_events']} "
                          f"learners={r_['n_learners']} {'' if r_['passes_rule'] else '(below the 2,000-event / 50-learner rule)'}")
        h5_all[ds] = h5

    if FIRST_ATTEMPT and not H5_ONLY:                  # S-G on first attempts with learner-level definitions
        res["first_attempt_v22"] = {}
        for m in [m_ for m_ in HZ_MODELS if m_ in models]:
            d = {}
            for name, fn in (("first event of the learner on the item", lambda x: ~SEENB[x["k"] // 1000, x["k"] % 1000]),
                             ("item seen before by the learner", lambda x: SEENB[x["k"] // 1000, x["k"] % 1000]),
                             ("not an immediate repeat (learner level)", lambda x: ~REPX[x["k"] // 1000, x["k"] % 1000]),
                             ("immediate repeat (learner level)", lambda x: REPX[x["k"] // 1000, x["k"] % 1000])):
                r_, _ = gap2(m, fn, rng_for(ds, "first_attempt", m, name))
                if r_:
                    d[name] = r_
            res["first_attempt_v22"][m] = d
            if d:
                print(f"  {m:9s} first attempts (v2.2): " + "; ".join(f"{k_[:22]}: gap {v['gap']:+.2f} {fmt_ci(v['gap_ci'])} n={v['n_events']}" for k_, v in d.items()))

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

    if CELL_RULE:                                      # addendum v2.2: learners per cell and the 2,000-event / 50-learner flag
        _decompose = decompose

        def decompose(m, selector, side="post"):  # noqa: F811
            r_ = _decompose(m, selector, side)
            if r_:
                f0 = r_["folds"][0]; x = load(avail[m]["gt"][f0][0], f0, m, side); sel = selector(x)
                r_["n_learners"] = int(len(np.unique(x["li"][sel])))
                r_["passes_rule"] = bool(r_["n_events"] >= MIN_EVENTS and r_["n_learners"] >= MIN_LEARNERS)
            return r_

    for m in (() if H5_ONLY else [m_ for m_ in HZ_MODELS if not HORIZON_ALL or m_ in models]):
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
if not H5_ONLY:
    json.dump(out_all, open(R / "p1n" / f"p1_rank_horizon_q{q}{OUT_SUFFIX}.json", "w"), indent=1, default=float)
if H5:                                             # addendum v2.2 (c): one file per cut-off; h5_pool.py pools them
    json.dump(h5_all, open(R / "p1n" / f"h5_q{q}{OUT_SUFFIX}.json", "w"), indent=1, default=float)
    np.savez_compressed(R / "p1n" / f"h5_q{q}{OUT_SUFFIX}_boot.npz", **h5_vec)
print("\nP1_RANK_HORIZON_DONE")
