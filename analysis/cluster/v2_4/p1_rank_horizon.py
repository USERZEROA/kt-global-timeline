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

Addendum v2.4 switches (all off by default; off = the v2.2 code paths and outputs): FITDRAWS_OUT (with H5 or
H5_ONLY: per-fit window draws for h5_pool.py), RANK_PAIR_DIR, RANK_PAIR_STEPS, RANK_PAIR_XSTRATA, RANK_PAIR_PREFIX
[RANK_PAIR_PREFIX_UNKNOWN], RANK_PAIR_SEEDS, RANK_PAIR_PUBLISHED=<tsv>, V24_MANIFEST [V24_BINDING, V24_RUN_ID,
V24_SNAPSHOT, V24_DROPPED, V24_GUARD_REPORT] (analysis/manifest_guard.py). RANK_PAIR_FOLDBOOT=1 now takes one fold draw per benchmark and draw, shared by
both arms and every model (Addendum v2.2 sections 6.4 and 8.6).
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
# ---- addendum v2.4: every switch below is off by default; with none set, the v2.2 code paths and outputs are unchanged ----
# (RANK_PAIR_FOLDBOOT=1 itself changes, as section 8.6 of Addendum v2.2 registers: one fold draw per benchmark and draw.)
import re  # noqa: E402
FITDRAWS_OUT = os.environ.get("FITDRAWS_OUT", "")                                   # H5 path: per-fit draws of S and G (interface S3)
PAIR_DIR = os.environ.get("RANK_PAIR_DIR") == "1"                                    # directional flip fields next to `flipped` (section 4.5)
PAIR_STEPS = os.environ.get("RANK_PAIR_STEPS") == "1"                                # H6 steps through G (section 6.4, item 35)
PAIR_XSTRATA = os.environ.get("RANK_PAIR_XSTRATA") == "1"                            # H6 S x PG exposure strata and interactions (6.4, item 4)
PAIR_PREFIX = os.environ.get("RANK_PAIR_PREFIX") == "1"                              # H6 by use of the PG prefixes (6.4, item 36)
PAIR_SEEDS = os.environ.get("RANK_PAIR_SEEDS") == "1"                                # H6 all-seed, common-seed and per-seed columns (item 37)
PREFIX_UNKNOWN = [m for m in os.environ.get("RANK_PAIR_PREFIX_UNKNOWN", "").split(",") if m]   # models whose prefix use is unknown
PUBLISHED = os.environ.get("RANK_PAIR_PUBLISHED", "")                               # registration/published_rankings.tsv: three-step attribution (6.4)
H6_PAIRS = [("bestlrplus", "qdkt"), ("bestlrplus", "qdktb")]                         # section 4.5: Best-LR+ minus the comparison model
GUARD, ROLE, PENDING = None, {}, []                                                  # V24_MANIFEST: prediction files read through the manifest guard (S8)
if os.environ.get("V24_MANIFEST"):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import manifest_guard  # noqa: E402
    GUARD = manifest_guard.from_env()
IDENT_TOL = 1e-8                                                                     # section 8.7: identity tolerance (AUC)


H6_K = len(H6_PAIRS)                                                                 # Bonferroni over both H6 interactions (l.327), fixed


def bonf_joint(v, K=H6_K):
    """joint 95% bounds of one of the K interactions: percentiles 2.5/K and 100 - 2.5/K of the valid draws; K stays 2 when only
    one H6 pair has a supported interaction (coordinator decision on C-9)"""
    v = np.asarray(v, np.float64); ok = ~np.isnan(v)
    return [float(np.percentile(v[ok], 2.5 / K)), float(np.percentile(v[ok], 100 - 2.5 / K))] if ok.any() else [None, None]


def seed_of(path):
    """seed of a prediction file: '_none_s<k>_test' -> k, deterministic models and seed 0 -> 0"""
    m_ = re.search(r"_none(_s(\d+))?_test_fold", path.name)
    return int(m_.group(2)) if m_ and m_.group(2) else 0


def dir_flip(e):
    """section 4.5 and the census (item 34): 'S<0<X' when d_std < 0 with its upper end below zero and d_X > 0 with its lower
    end above zero; 'S>0>X' for the mirror; None otherwise (a missing end or an end exactly at zero does not pass)"""
    cs, cx = e.get("d_std_ci"), e.get("d_X_ci")
    if not cs or not cx or cs[0] is None or cx[0] is None:
        return None
    if e["d_std"] < 0 and cs[1] < 0 and e["d_X"] > 0 and cx[0] > 0:
        return "S<0<X"
    if e["d_std"] > 0 and cs[0] > 0 and e["d_X"] < 0 and cx[1] < 0:
        return "S>0>X"
    return None


def add_dir(pairs):
    """adds flip_dir and flipped_dir to every pair entry (RANK_PAIR_DIR); the v2.2 `flipped` is kept"""
    for k_, e in pairs.items():
        if "d_std" in e:
            e["flip_dir"] = dir_flip(e); e["flipped_dir"] = e["flip_dir"] is not None
            e["h6_rule"] = e["flip_dir"] == "S<0<X" if k_.split("|")[0] == "bestlrplus" else None
    return pairs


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


@nb.njit(parallel=True, cache=True)
def auc_b_li(order, s, y, lidx, iidx, WL, WI):
    """addendum v2.4: AUC under learner x item weights, event weight = learner multiplicity x item multiplicity"""
    out = np.empty(WL.shape[0])
    for b in nb.prange(WL.shape[0]):
        out[b] = SG.wauc(order, s, y, WL[b][lidx].astype(np.float64) * WI[b][iidx].astype(np.float64))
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
            if p and GUARD is not None:                # addendum v2.4: the S8 role each file is read as
                ROLE[p] = {"benchmark": ds, "model_variant": model, "canonical_arm": {"std": "S", "gt": "G", "r": "R", "p": "P", "pg": "PG",
                           "v": "V"}[arm], "q": None if arm == "std" else q, "fold": f, "seed": {"": 0, "_s1": 1, "_s2": 2}[st],
                           "R_draw": suf[1:] if arm == "r" else None}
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
    if PAIR_X or H5 or FIRST_ATTEMPT or SEGMENTS or PUBLISHED:      # addendum v2.2: one learner resample for the v2.2 statistics; it depends only on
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

    arm_counts = {}

    def counts_arm(f, d):                              # addendum v2.4: item occurrences in the fitting rows (folds other than f) of split d
        if (f, d) not in arm_counts:
            tv = pd.read_csv(kit / "pykt-toolkit" / "data" / d / "train_valid_sequences_quelevel.csv", usecols=["fold", "questions"])
            v_ = np.concatenate([np.array(s.split(","), np.int64) for fo, s in zip(tv["fold"], tv["questions"].astype(str)) if fo != f])
            v_ = v_[v_ >= 0]
            arm_counts[(f, d)] = np.bincount(v_) if len(v_) else np.zeros(1, np.int64)
        return arm_counts[(f, d)]

    def occ_of(f, d, x):                               # occurrences of each event's target item in those rows
        a_ = counts_arm(f, d); qq = x["q"].astype(np.int64); ok = (qq >= 0) & (qq < len(a_))
        return np.where(ok, a_[np.where(ok, qq, 0)], 0)

    def load(path, f, m, side="post"):
        key = (path, side)
        if key not in cache:
            if GUARD is None:
                A = np.load(path)
            else:                                      # addendum v2.4: the bytes used are the bytes whose SHA-256 was checked
                import io
                A = np.load(io.BytesIO(GUARD.read_bytes(path, ROLE[path])[1]))
            ro, po = A[0].astype(np.int64), A[1].astype(np.int64)
            t = np.array([Tt[r_][p_] for r_, p_ in zip(ro, po)]); mk = (t >= T) if side == "post" else (np.ones(len(t), bool) if side == "all" else ((t >= 0) & (t < T)))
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
    for X in (() if H5_ONLY or PUBLISHED else ("gt", "r", "p", "pg", "v")):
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
                    if PAIR_DIR:                       # addendum v2.4: tail shares of section 6.9 on the valid draws (<= 0 and >= 0)
                        v_ = 100 * (np.mean([u[1] for u in di], axis=0) - np.mean([u[1] for u in dj], axis=0)); v_ = v_[~np.isnan(v_)]
                        e[tag + "_tail_le0"] = float(np.mean(v_ <= 0)) if len(v_) else None
                        e[tag + "_tail_ge0"] = float(np.mean(v_ >= 0)) if len(v_) else None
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

        fb_draw = {}

        def pair_table(X, sel, sname, pairs, foldboot=False):
            """the H6 rule on a subset of events (sel) or with folds resampled as well (foldboot). Addendum v2.4 (section 6.4,
            item 6, registered by Addendum v2.2 section 8.6): each draw takes one draw of the five original fold indices per
            benchmark, from the stream of the benchmark and the statistic, shared by both arms and by every model; a pair
            that lacks one of the five original folds is not evaluable in this version"""
            out = {}
            if foldboot and X not in fb_draw:
                fb_draw[X] = rng_for(ds, "v24.h6.foldboot", X).integers(0, 5, size=(B22, 5))
            for i, j in pairs:
                Fp = [f for f in range(5) if all(avail[mm]["std"][f] and avail[mm][X][f] for mm in (i, j))]
                if not Fp:
                    continue
                e = {"folds": Fp}
                if foldboot and Fp != [0, 1, 2, 3, 4]:
                    e["foldboot_evaluable"] = False; e["reason"] = "missing_fold"
                for a, tag in (("std", "d_std"), (X, "d_X")):
                    di = [fold_auc(i, a, f, sel, sname) for f in Fp]; dj = [fold_auc(j, a, f, sel, sname) for f in Fp]
                    e[tag] = 100 * (float(np.mean([u[0] for u in di])) - float(np.mean([u[0] for u in dj])))
                    dd = np.stack([u[1] for u in di]) - np.stack([u[1] for u in dj])          # [folds, B22]
                    if foldboot and Fp != [0, 1, 2, 3, 4]:
                        e[tag + "_ci"], e[tag + "_boot_nan"] = [None, None], B22
                        continue
                    vb = dd[fb_draw[X], np.arange(B22)[:, None]].mean(1) if foldboot else dd.mean(0)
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
                res.setdefault("pair_ci_foldboot", {})[X] = {"B": B22, "pairs_flipped": int(sum(e["flipped"] for e in pt.values())), "pairs": pt,
                                                            "fold_stream": f"v24.h6.foldboot|{X}",
                                                            "fold_draw_sha256": hashlib.sha256(np.ascontiguousarray(fb_draw[X]).tobytes()).hexdigest()}
                print(f"  paired intervals std vs {X}, folds resampled too: flipped " + (", ".join(k_ for k_, e in pt.items() if e["flipped"]) or "none"))

        # ---------- addendum v2.4: H6 additions (section 6.4; secondary analyses 4, 35, 36, 37); each behind its own switch ----------
        if PAIR_DIR:                                   # directional flip fields (section 4.5); `flipped` keeps the v2 wording
            for key_ in ("pair_ci", "pair_ci_seen10", "pair_ci_foldboot"):
                for v_ in res.get(key_, {}).values():
                    add_dir(v_["pairs"]); v_["pairs_flipped_dir"] = int(sum(e.get("flipped_dir", False) for e in v_["pairs"].values()))
            for v_ in res.get("pair_ci_strata", {}).values():
                for pt_ in v_.values():
                    add_dir(pt_)
        h6p = [(i, j) for i, j in H6_PAIRS if i in pm and j in pm]

        def margin(i, j, a, F, sel=None, sname=""):
            """model i minus model j under arm a on folds F (equal weights, replicates averaged in the fold): point and draws, points"""
            di = [fold_auc(i, a, f, sel, sname) for f in F]; dj = [fold_auc(j, a, f, sel, sname) for f in F]
            return (100 * (float(np.mean([u[0] for u in di])) - float(np.mean([u[0] for u in dj]))),
                    100 * (np.mean([u[1] for u in di], axis=0) - np.mean([u[1] for u in dj], axis=0)))

        def put(e, name, pt_, v_):
            e[name] = pt_; e[name + "_ci"], e[name + "_boot_nan"] = ci_v22(v_)

        def passes_dir(pS, cS, pX, cX):                # Best-LR+ below zero under S and above zero under X (section 4.5)
            return bool(cS[0] is not None and cX[0] is not None and pS < 0 and cS[1] < 0 and pX > 0 and cX[0] > 0)

        def support(m, F, sel, a="std"):               # events de-duplicated across folds, learners, both classes in every fold
            ks, ls, both, per = set(), set(), True, {}
            for f in F:
                x = load(avail[m][a][f][0], f, m); s = sel(f, x)
                ks.update(x["k"][s].tolist()); ls.update(x["li"][s].tolist()); both &= len(np.unique(x["y"][s])) == 2
                per[f] = {"n_events": int(s.sum()), "n_pos": int((x["y"][s] == 1).sum()), "n_neg": int((x["y"][s] == 0).sum())}
            return {"n_events_dedup": len(ks), "n_learners": len(ls), "both_classes_every_fold": bool(both), "per_fold": per,
                    "supported": bool(len(ks) >= MIN_EVENTS and len(ls) >= MIN_LEARNERS and both)}
        F5 = [0, 1, 2, 3, 4]

        if PAIR_STEPS and "gt" in ARMS:                # steps through G: dG - dS and dX - dG on the same post-T keys
            res["pair_steps_v24"] = {}
            for X in PAIR_X:
                st_ = {}
                for i, j in h6p:
                    F = [f for f in range(5) if all(avail[mm][a][f] for mm in (i, j) for a in ("std", "gt", X))]
                    if not F:
                        st_[f"{i}|{j}"] = {"folds": [], "evaluable": False, "reason": "missing_fold"}
                        continue
                    (pS, vS), (pG, vG), (pX, vX) = (margin(i, j, a, F) for a in ("std", "gt", X))
                    e = {"folds": F, "evaluable": True}
                    for nm, pt_, v_ in (("d_S", pS, vS), ("d_G", pG, vG), ("d_X", pX, vX), ("step1_G_minus_S", pG - pS, vG - vS),
                                        ("step2_X_minus_G", pX - pG, vX - vG), ("total_X_minus_S", pX - pS, vX - vS)):
                        put(e, nm, pt_, v_)
                    ok = ~(np.isnan(vS) | np.isnan(vG) | np.isnan(vX))
                    err = float(np.max(np.abs(((vG - vS) + (vX - vG) - (vX - vS))[ok]))) if ok.any() else 0.0
                    e["steps_sum_max_abs_err_points"] = err; e["steps_sum_within_1e-8"] = bool(err <= 100 * IDENT_TOL)
                    cG = e["d_G_ci"]
                    e["wording"] = (None if not passes_dir(pS, e["d_S_ci"], pX, e["d_X_ci"]) else
                                    "already reversed under G" if cG[0] is not None and cG[0] > 0 else
                                    "reversed after the test learners' prefixes are added" if cG[1] is not None and cG[1] < 0 else
                                    "intermediate order undetermined")
                    st_[f"{i}|{j}"] = e
                res["pair_steps_v24"][X] = {"B": B22, "pairs": st_}
                print(f"  H6 steps through G ({X}): " + "; ".join(f"{k_}: {v_.get('wording')}" for k_, v_ in st_.items()))

        if PAIR_XSTRATA:                               # exposure: occurrences of the target item in the S and PG fitting rows of the fold
            CLS = ((0, 0, "0"), (1, 9, "1-9"), (10, 10 ** 12, "10+"))

            def xsel(lo1, hi1, lo2, hi2, d1, d2):
                def sel(f, x):
                    n1, n2 = occ_of(f, d1, x), occ_of(f, d2, x)
                    return (n1 >= lo1) & (n1 <= hi1) & (n2 >= lo2) & (n2 <= hi2)
                return sel
            res["pair_xstrata_v24"] = {}
            for X in [x_ for x_ in PAIR_X if x_ == "pg"]:
                d1, d2 = ds, f"{ds}_pg{q}u"
                strata = {f"S{a}|PG{b}": xsel(la, ha, lb, hb, d1, d2) for la, ha, a in CLS for lb, hb, b in CLS}
                strata["seenS_unseenPG"] = xsel(1, 10 ** 12, 0, 0, d1, d2); strata["seen_both"] = xsel(1, 10 ** 12, 1, 10 ** 12, d1, d2)
                xo, inter = {}, {}
                for i, j in h6p:
                    if not all(avail[mm][a][f] for mm in (i, j) for a in ("std", X) for f in F5):
                        xo[f"{i}|{j}"] = {"evaluable": False, "reason": "missing_fold"}
                        continue
                    e_, dv = {}, {}
                    for sn, sel in strata.items():
                        sp = support(i, F5, sel); e = {"support": sp}
                        if sp["supported"]:
                            (pS, vS), (pX, vX) = margin(i, j, "std", F5, sel, "xs:" + sn), margin(i, j, X, F5, sel, "xs:" + sn)
                            put(e, "d_std", pS, vS); put(e, "d_X", pX, vX); put(e, "change", pX - pS, vX - vS); dv[sn] = (pX - pS, vX - vS)
                        else:
                            e["reason"] = "below_support"
                        e_[sn] = e
                    if "seenS_unseenPG" in dv and "seen_both" in dv:
                        inter[f"{i}|{j}"] = (dv["seenS_unseenPG"][0] - dv["seen_both"][0], dv["seenS_unseenPG"][1] - dv["seen_both"][1])
                    xo[f"{i}|{j}"] = {"strata": e_}
                for k_, (pt_, v_) in inter.items():
                    e = {"definition": "(dX - dS) on seenS_unseenPG minus (dX - dS) on seen_both"}; put(e, "interaction", pt_, v_)
                    e["bonferroni_K"], e["interaction_joint_ci"] = H6_K, bonf_joint(v_)
                    xo[k_]["interaction"] = e
                res["pair_xstrata_v24"][X] = {"B": B22, "classes": ["0", "1-9", "10+"], "pairs": xo}

        if PAIR_PREFIX:                                # learners classed by how both models of a pair used their PG prefixes
            res["pair_prefix_v24"] = {}
            for X in [x_ for x_ in PAIR_X if x_ == "pg"]:
                tvp = pd.read_csv(kit / "pykt-toolkit" / "data" / f"{ds}_pg{q}u" / "train_valid_sequences_quelevel.csv", usecols=["fold", "uid"])
                sx = {str(u): i_ for u, i_ in uix.items()}; pfs = {}
                for u, fo in zip(tvp["uid"].astype(str), tvp["fold"]):
                    if u in sx:
                        pfs.setdefault(sx[u], set()).add(int(fo))
                pfold = np.full(len(ul), -1, np.int64)                       # -1: no PG prefix row; -2: rows in several folds
                for li_, s_ in pfs.items():
                    pfold[li_] = next(iter(s_)) if len(s_) == 1 else -2

                def use(m, f):                         # per learner: fit / valid / none / unknown for the fold-f fit of model m
                    u_ = np.where(pfold == -1, "none", np.where(pfold == f, "valid", "fit")).astype(object)
                    u_[pfold == -2] = "unknown"
                    if m in PREFIX_UNKNOWN:
                        u_[:] = "unknown"
                    return u_
                po = {}
                for i, j in h6p:
                    if not all(avail[mm][a][f] for mm in (i, j) for a in ("std", X) for f in F5):
                        po[f"{i}|{j}"] = {"evaluable": False, "reason": "missing_fold"}
                        continue
                    cls_f = {}
                    for f in F5:
                        ui, uj = use(i, f), use(j, f)
                        c_ = np.where(ui == uj, np.char.add(ui.astype(str), "_both"), "differently").astype(object)
                        c_[(ui == "unknown") | (uj == "unknown")] = "unknown"
                        cls_f[f] = c_
                    e_ = {}
                    for cn in ("fit_both", "valid_both", "none_both", "differently", "unknown"):
                        sel = (lambda cn_: (lambda f, x: cls_f[f][x["li"]] == cn_))(cn)
                        sp = support(i, F5, sel); e = {"support": sp}
                        if sp["supported"]:
                            (pS, vS), (pX, vX) = margin(i, j, "std", F5, sel, "pf:" + cn), margin(i, j, X, F5, sel, "pf:" + cn)
                            put(e, "d_std", pS, vS); put(e, "d_X", pX, vX); put(e, "change", pX - pS, vX - vS)
                            e["n_valid_draws"] = int(np.sum(~(np.isnan(vS) | np.isnan(vX))))
                        else:
                            e["reason"] = "below_support"
                        e_[cn] = e
                    tot = {f: int(len(load(avail[i]["std"][f][0], f, i)["y"])) for f in F5}
                    add = {f: sum(e_[cn]["support"]["per_fold"][f]["n_events"] for cn in e_) for f in F5}
                    po[f"{i}|{j}"] = {"classes": e_, "fold_events": tot, "classes_add_up": add == tot}
                res["pair_prefix_v24"][X] = {"B": B22, "unknown_models": PREFIX_UNKNOWN,
                                             "rule": "per fold f: a test learner's PG prefix rows in fold f -> validation of the fold-f fit; "
                                                     "in another fold -> fitting; no PG row -> none; rows in several folds -> unknown",
                                             "pairs": po}

        if PAIR_SEEDS:                                 # all-seed, common-seed and per-seed columns of the comparison models
            sfa2 = {}

            def seed_auc(m, a, f, s):                  # point and W22 draws of the one file of seed s, or None
                if (m, a, f, s) not in sfa2:
                    p_ = next((p for p in avail[m][a][f] if seed_of(p) == s), None)
                    if p_ is None:
                        sfa2[(m, a, f, s)] = None
                    else:
                        x = load(p_, f, m); o = np.argsort(x["p"], kind="mergesort")
                        sfa2[(m, a, f, s)] = (SG.wauc(o, x["p"], x["y"], np.ones(len(x["y"]))), auc_b(o, x["p"], x["y"], x["li"], W22))
                return sfa2[(m, a, f, s)]

            def seed_margin(i, j, a, seeds_):          # Best-LR+ minus the mean over seeds_ of model j's per-seed AUC, folds equal
                bi = [fold_auc(i, a, f) for f in F5]; bj = [[seed_auc(j, a, f, s) for s in seeds_] for f in F5]
                return (100 * float(np.mean([bi[k][0] - np.mean([u[0] for u in bj[k]]) for k in range(5)])),
                        100 * np.mean([bi[k][1] - np.mean([u[1] for u in bj[k]], axis=0) for k in range(5)], axis=0))
            res["pair_seeds_v24"] = {}
            for X in PAIR_X:
                so = {}
                for i, j in h6p:
                    if not all(avail[mm][a][f] for mm in (i, j) for a in ("std", X) for f in F5):
                        so[f"{i}|{j}"] = {"evaluable": False, "reason": "missing_fold"}
                        continue
                    lst = {a: {str(f): sorted(seed_of(p) for p in avail[j][a][f]) for f in F5} for a in ("std", X)}
                    common = sorted(set.intersection(*[set(v_) for a in lst for v_ in lst[a].values()]))
                    e = {"seeds": lst, "common_seeds": common, "memberships_agree": len({tuple(v_) for a in lst for v_ in lst[a].values()}) == 1,
                         "seed_ensemble": "not available: every output is a single run (no averaged-probability file)"}
                    ca = {}
                    (pS, vS), (pX, vX) = margin(i, j, "std", F5), margin(i, j, X, F5)
                    put(ca, "d_std", pS, vS); put(ca, "d_X", pX, vX); ca["h6_rule"] = passes_dir(pS, ca["d_std_ci"], pX, ca["d_X_ci"])
                    e["all_seed"] = ca
                    if not common:
                        e["common_seed"] = {"evaluable": False, "reason": "empty_seed_intersection"}
                    else:
                        cc = {"evaluable": True, "note": "no further seed" if common == [0] else ""}
                        (pS, vS), (pX, vX) = seed_margin(i, j, "std", common), seed_margin(i, j, X, common)
                        put(cc, "d_std", pS, vS); put(cc, "d_X", pX, vX); cc["h6_rule"] = passes_dir(pS, cc["d_std_ci"], pX, cc["d_X_ci"])
                        e["common_seed"] = cc
                    ps = {}
                    for s in (0, 1, 2):
                        if all(seed_auc(j, a, f, s) is not None for a in ("std", X) for f in F5):
                            c1 = {}; (pS, vS), (pX, vX) = seed_margin(i, j, "std", [s]), seed_margin(i, j, X, [s])
                            put(c1, "d_std", pS, vS); put(c1, "d_X", pX, vX); c1["h6_rule"] = passes_dir(pS, c1["d_std_ci"], pX, c1["d_X_ci"])
                            ps[str(s)] = c1
                        else:
                            ps[str(s)] = {"evaluable": False, "reason": "missing_fold"}
                    e["per_seed"] = ps
                    e["reproduced_on_three_seeds"] = all(ps[str(s)].get("h6_rule", False) for s in (0, 1, 2))
                    e["seeds_missing_or_disagreeing"] = [s for s in (0, 1, 2) if not ps[str(s)].get("h6_rule", False)]
                    so[f"{i}|{j}"] = e
                res["pair_seeds_v24"][X] = {"B": B22, "pairs": so}

    if PUBLISHED:                                      # addendum v2.4 (section 6.4, published rankings): A - B in three steps
        import csv as _csv
        NAME = {"DKT": "dkt", "SAKT": "sakt", "AKT": "akt", "simpleKT": "simplekt", "sparseKT": "sparsekt", "DTransformer": "dtransformer",
                "base qDKT": "qdkt"}
        BENCH = {"ASSISTments 2009": "assist2009", "Algebra 2005": "algebra2005", "Bridge to Algebra 2006": "bridge2algebra2006",
                 "NeurIPS 2020 tasks 3-4": "nips_task34", "XES3G5M": "xes3g5m", "EdNet": "ednet", "ASSISTments 2017": "assist2017"}
        sa_ = {}

        def side_auc(m, a, f, side):                   # replicates averaged in the fold; all-event AUC computed per fold directly
            if (m, a, f, side) not in sa_:
                pts, bvs = [], []
                for p_ in avail[m][a][f]:
                    x = load(p_, f, m, side); o = np.argsort(x["p"], kind="mergesort")
                    pts.append(SG.wauc(o, x["p"], x["y"], np.ones(len(x["y"])))); bvs.append(auc_b(o, x["p"], x["y"], x["li"], W22))
                sa_[(m, a, f, side)] = (float(np.mean(pts)), np.mean(bvs, axis=0))
            return sa_[(m, a, f, side)]

        def supports(d, c):                            # the interval lies on the side of zero of direction d
            return bool(c[0] is not None and ((d > 0 and c[0] > 0) or (d < 0 and c[1] < 0)))
        pub = []
        with open(PUBLISHED if Path(PUBLISHED).is_absolute() or Path(PUBLISHED).exists() else Path(__file__).resolve().parent.parent / PUBLISHED, encoding="utf-8", newline="") as fh_:
            for r0 in _csv.DictReader(fh_, delimiter="\t"):
                if BENCH.get(r0["benchmark"]) != ds:
                    continue
                A_, B_ = NAME.get(r0["model_A"]), NAME.get(r0["model_B"]); d0 = {"A > B": 1, "B > A": -1}.get(r0["original_direction"].strip())
                e = {"paper": r0["paper"], "model_A": r0["model_A"], "model_B": r0["model_B"], "original_direction": r0["original_direction"]}
                if A_ is None or B_ is None or A_ not in models or B_ not in models:
                    e.update(evaluable=False, reason="model not in this run"); pub.append(e); continue
                if not all(avail[mm][a][f] for mm in (A_, B_) for a in ("std", "pg") for f in range(5)):
                    e.update(evaluable=False, reason="missing_fold"); pub.append(e); continue
                st = {}
                for nm, a, side in (("S_all", "std", "all"), ("S_post", "std", "post"), ("PG_post", "pg", "post")):
                    u = [side_auc(A_, a, f, side) for f in range(5)]; v = [side_auc(B_, a, f, side) for f in range(5)]
                    st[nm] = (100 * float(np.mean([x[0] - y[0] for x, y in zip(u, v)])), 100 * np.mean([x[1] - y[1] for x, y in zip(u, v)], axis=0))
                e["evaluable"] = True
                for nm, (pt_, v_) in st.items():
                    e[nm] = pt_; e[nm + "_ci"], e[nm + "_boot_nan"] = ci_v22(v_)
                s1, s2 = st["S_post"][1] - st["S_all"][1], st["PG_post"][1] - st["S_post"][1]
                for nm, pt_, v_ in (("step_population", st["S_post"][0] - st["S_all"][0], s1), ("step_protocol", st["PG_post"][0] - st["S_post"][0], s2)):
                    e[nm] = pt_; e[nm + "_ci"], e[nm + "_boot_nan"] = ci_v22(v_)
                ok_ = ~np.isnan(s1 + s2); tot = st["PG_post"][1] - st["S_all"][1]
                e["steps_sum_within_1e-8"] = bool(np.all(np.abs((s1 + s2 - tot)[ok_]) <= 100 * IDENT_TOL))
                if d0 is None:
                    e["attribution"] = "only the local result (no comparable direction in the source)"
                else:
                    a1, a2, a3 = supports(d0, e["S_all_ci"]), supports(d0, e["S_post_ci"]), supports(-d0, e["PG_post_ci"])
                    e["attribution"] = ("reversed by the training protocol" if a1 and a2 and a3 else
                                        "direction changes with the scored population (step: all events -> post-T events)" if a1 and not a2 else
                                        "not attributed")
                pub.append(e)
        res["published_rankings_v24"] = {"B": B22, "source": Path(PUBLISHED).name, "comparisons": pub}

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
                    if PAIR_DIR:                       # addendum v2.4: directional fields (rule 5 judges each segment by the H6 rule)
                        add_dir(pairs_s); sd["pairs"][X]["pairs_flipped_dir"] = int(sum(e["flipped_dir"] for e in pairs_s.values()))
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

    def h5_fitdraws(h5):
        """addendum v2.4: for every model of the H5 output, every S and G file of every fold, the AUC on the window with unit
        weights (index 0) and in each draw (1..B22), written in the layout of interface S3. Family v22: the W22 learner draws
        of the registered interval. Family learner_item: learners from default_rng([2026, 23]) and one item resample from
        the stream of the benchmark and 'v24.h5.items', over the item IDs of every eligible first-week window of the
        benchmark (scored test positions, 2,000 events / 50 learners), so that the item draw is the same at every cut-off
        (section 6.7); items outside that set keep weight 1 (they occur only in ineligible windows). Positive and negative
        counts per fit and fold are in the sidecar (section 6.3, single-class windows)."""
        SMt = [np.array([int(v) for v in s.split(",")]) for s in te["selectmasks"].astype(str)]
        elig, its = [], set()
        for qq in ("50", "60", "70", "80", "90"):
            inf_ = kit / "pykt-toolkit" / "data" / f"{ds}_gt{qq}" / "gt_info.json"
            if not inf_.exists():
                continue
            Tq = json.load(open(inf_))["T"]; n_, ls_, iw = 0, set(), []
            for r_ in range(len(te)):
                yy, tt, qv, sm = Yt[r_], Tt[r_], Qt[r_], SMt[r_]
                ok = (yy[:-1] != -1) & (yy[1:] != -1) & (sm[1:] != -1) & (tt[1:] >= Tq) & (tt[1:] < Tq + H5_DAYS * DAY)
                if ok.any():
                    n_ += int(ok.sum()); ls_.add(uid_row[r_]); iw.append(qv[1:][ok])
            if n_ >= MIN_EVENTS and len(ls_) >= MIN_LEARNERS:
                elig.append(qq); its.update(np.concatenate(iw).tolist())
        IT = np.array(sorted(its), np.int64)
        WL = np.random.default_rng([2026, 23]).multinomial(len(ul), np.full(len(ul), 1.0 / len(ul)), size=B22).astype(np.int32)
        WI = (rng_for(ds, "v24.h5.items").multinomial(len(IT), np.full(len(IT), 1.0 / len(IT)), size=B22).astype(np.int32)
              if len(IT) else np.zeros((B22, 0), np.int32))
        WIx = np.concatenate([WI, np.ones((B22, 1), np.int32)], axis=1)   # last column: items outside the set
        sha = lambda a_: hashlib.sha256(np.ascontiguousarray(a_).tobytes()).hexdigest()   # noqa: E731
        run_id = f"h5_q{q}{OUT_SUFFIX}"                # not V24_RUN_ID: the launcher sets that for every run
        arr = {"v22": {}, "learner_item": {}}; ent = {}
        for m in h5["models"]:
            for a in ("std", "gt"):
                for f in range(5):
                    for p_ in avail[m][a][f]:
                        x = load(p_, f, m); s = (x["t"] >= 0) & (x["t"] < H5_DAYS * DAY)
                        p, y, li, it_ = x["p"][s], x["y"][s], x["li"][s], x["q"][s].astype(np.int64)
                        if len(IT):
                            pos_ = np.minimum(np.searchsorted(IT, it_), len(IT) - 1); ii = np.where(IT[pos_] == it_, pos_, len(IT))
                        else:
                            ii = np.zeros(len(it_), np.int64)
                        o = np.argsort(p, kind="mergesort"); pt = SG.wauc(o, p, y, np.ones(len(y)))
                        k_ = f"{ds}|{m}|{'S' if a == 'std' else 'G'}|q{q}|f{f}|s{seed_of(p_)}|week1"
                        arr["v22"][k_] = np.concatenate([[pt], auc_b(o, p, y, li, W22)])
                        arr["learner_item"][k_] = np.concatenate([[pt], auc_b_li(o, p, y, li, ii.astype(np.int64), WL, WIx)])
                        ent[k_] = {"model": m, "arm": "S" if a == "std" else "G", "q": q, "fold": f, "rep": f"s{seed_of(p_)}",
                                   "seed": seed_of(p_), "rdraw": None, "mask": "week1", "n_events": int(s.sum()),
                                   "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()), "n_learners": int(len(np.unique(li))),
                                   "entry_id": None, "file": str(p_.relative_to(kit)) if kit in p_.parents else p_.name,
                                   "file_sha256": hashlib.sha256(p_.read_bytes()).hexdigest()}
        od = Path(FITDRAWS_OUT) if Path(FITDRAWS_OUT).is_absolute() else kit / FITDRAWS_OUT   # relative: under the kit
        for fam, W_ in (("v22", W22), ("learner_item", WL)):
            base = od / f"fitdraws__{run_id}__{ds}__{fam}"
            side = {"schema": "S3/1", "run_id": run_id, "benchmark": ds, "family": fam, "B": B22, "q": q, "T": T,
                    "learner_resample_sha256": sha(W_), "test_learners_sha256": h5["test_learners_sha256"], "entries": ent,
                    "extra": {"item_set": IT.tolist(), "item_set_sha256": sha(IT), "item_draw_sha256": sha(WI),
                              "item_stream": "v24.h5.items", "eligible_windows_from_test_file": elig} if fam == "learner_item" else {}}
            PENDING.append((base, arr[fam], side))     # written after the guard's count check, with the other outputs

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
            if FITDRAWS_OUT:                           # addendum v2.4 (section 6.3, rule 1): per-fit draws on the window for h5_pool.py
                h5_fitdraws(h5)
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

    for m in (() if H5_ONLY or PUBLISHED else [m_ for m_ in HZ_MODELS if not HORIZON_ALL or m_ in models]):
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
if GUARD is not None:                                  # addendum v2.4: files read = the run's expected entries, before any output
    GUARD.finish()
for base, arr_, side in PENDING:                       # addendum v2.4: per-fit draws (FITDRAWS_OUT)
    base.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(base.with_suffix(".npz"), **arr_)
    with open(base.with_suffix(".json"), "w") as fo:
        json.dump(side, fo, indent=1, sort_keys=True)
(R / "p1n").mkdir(exist_ok=True)
if not H5_ONLY:
    json.dump(out_all, open(R / "p1n" / f"p1_rank_horizon_q{q}{OUT_SUFFIX}.json", "w"), indent=1, default=float)
if H5:                                             # addendum v2.2 (c): one file per cut-off; h5_pool.py pools them
    json.dump(h5_all, open(R / "p1n" / f"h5_q{q}{OUT_SUFFIX}.json", "w"), indent=1, default=float)
    np.savez_compressed(R / "p1n" / f"h5_q{q}{OUT_SUFFIX}_boot.npz", **h5_vec)
print("\nP1_RANK_HORIZON_DONE")
