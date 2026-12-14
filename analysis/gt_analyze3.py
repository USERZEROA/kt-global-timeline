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

Addendum v2.2 switches (all off by default; off = the version 2.1 code paths): EXTRA_DS, ONLY_DS, ASSERT_KEYS, H4,
H4_UNSEEN, H4_DECOMP, DECOMP_CI, EXTRA_ARMS, OUT_SUFFIX, BESTLR, RETUNED, WITHIN_ITEM, CLUSTER_CI [CL_B, SCHOOL_MAP].
See ADDENDUM_v2_2.md.
Addendum v2.4 switch (off by default; off = no change to any output byte): FITDRAWS_OUT=<dir> [V24_RUN_ID,
FITDRAWS_MASKS, FITDRAWS_BLOCKS] writes the per-fit draw cache read by paired_v24.py (analysis/v24_interfaces.md, S3);
V24_REG_OUT=<file> writes S4 mirror records (v24.reg.*) of the registered H1-H3 cells and the v2 H4 interval, with the
points and intervals of the JSON and the section 6.9 tail shares of the same draws.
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
# ---- addendum v2.2: every switch below is off by default; with none set, the version 2.1 code paths run unchanged ----
DS += [d for d in os.environ.get("EXTRA_DS", "").split(",") if d]                    # (a) e.g. junyi2015,slepemapy
DS = [d for d in DS if d in os.environ["ONLY_DS"].split(",")] if os.environ.get("ONLY_DS") else DS   # run a subset of the benchmarks
OUT_SUFFIX = os.environ.get("OUT_SUFFIX", "")                                        # output file name only
ASSERT_KEYS = os.environ.get("ASSERT_KEYS") == "1"                                   # (e) same scored keys and labels for every model
H4 = os.environ.get("H4") == "1"                                                     # (b) S-G on items seen >= H4_MIN times
H4_MIN = int(os.environ.get("H4_MIN", "10"))
DECOMP = [a for a in os.environ.get("DECOMP_CI", "").split(",") if a]                # (f) e.g. r,p,lp
for _a in [a for a in os.environ.get("EXTRA_ARMS", "").split(",") if a]:             # e.g. lp:_lp{q}
    ARMS[_a.split(":")[0]] = [_a.split(":")[1].replace("{q}", q)]
assert all(a in ARMS for a in DECOMP), f"DECOMP_CI names an arm that is not defined: {DECOMP}"
import zlib  # noqa: E402
BESTLR = os.environ.get("BESTLR") == "1"                                             # Best-LR+ (gt_bestlr/) as a model
RETUNED = os.environ.get("RETUNED", "")                                              # selection.json of the runs retuned after v1
RT_SEL = json.load(open(RETUNED)) if RETUNED else {}
RT_MODELS = ["akt_rt", "simplekt_rt"] if RETUNED else []
H4_UNSEEN = os.environ.get("H4_UNSEEN") == "1"                                       # S-G on items never seen in the fold's G training rows
H4_DECOMP = os.environ.get("H4_DECOMP") == "1"                                       # S-R, R-G and D on the events of the H4 mask
WITHIN_ITEM = os.environ.get("WITHIN_ITEM") == "1"                                   # AUC over correct / incorrect pairs of one item
CLUSTER = [c for c in os.environ.get("CLUSTER_CI", "").split(",") if c]              # item (learner x item), school
CL_B = int(os.environ.get("CL_B", "2000"))
SCHOOL_MAP = os.environ.get("SCHOOL_MAP", "")                                        # csv: dataset, uid, school (analysis/make_school_map.py)
assert all(c in ("item", "school") for c in CLUSTER), f"CLUSTER_CI: {CLUSTER}"
assert "school" not in CLUSTER or SCHOOL_MAP, "CLUSTER_CI=school needs SCHOOL_MAP"
V22_MODELS = (["bestlrplus"] if BESTLR else []) + RT_MODELS                         # read after every v2.1 model: the v2.1 stream is unchanged
# ---- addendum v2.4: off by default; when set, the run also writes the per-fit draw cache and changes no other byte ----
FITDRAWS_OUT = os.environ.get("FITDRAWS_OUT", "")                                   # directory of fitdraws__<run>__<ds>__<family>.npz/.json
CLASS_MAP = os.environ.get("CLASS_MAP", "")                                         # with FITDRAWS_OUT: class families (analysis/make_class_map.py)
FMETA = {}                                                                          # path -> (arm suffix, seed tag), filled only when FITDRAWS_OUT is set
ROLE = {}                                                                           # path -> S8 role, filled only when FITDRAWS_OUT or V24_MANIFEST is set
V24_REG_OUT = os.environ.get("V24_REG_OUT", "")                                     # S4 mirror records of the registered cells with their tail shares
REG = []                                                                            # (ds, model, kind, name, draws), kept only when V24_REG_OUT is set
GUARD = None                                                                        # V24_MANIFEST: every prediction file is read through the manifest guard (S8)
if os.environ.get("V24_MANIFEST"):
    import manifest_guard  # noqa: E402
    GUARD = manifest_guard.from_env()
    if RETUNED:                                                                     # the selection is an input as well
        GUARD.read_bytes(RETUNED, None)


def _src(path):
    """addendum v2.4: the path itself (V24_MANIFEST unset), or the bytes read through the manifest guard"""
    if GUARD is None:
        return path
    import io
    return io.BytesIO(GUARD.read_bytes(path, None)[1])


def rng_for(*parts):
    """random stream of one v2.2 statistic of one model, seeded by the benchmark, the statistic and the model name, so an
    interval does not depend on which other models are read or in which order"""
    return np.random.default_rng([2026, 22] + [zlib.crc32(str(p).encode()) for p in parts])


@nb.njit(cache=True)
def wi_auc(order, s, it, y, w):
    """within-item weighted AUC: over every item, the weighted pairs of a correct and an incorrect response to that item
    ranked correctly (ties count 1/2), divided by the weighted pairs; order sorts the events by item, then by score"""
    n = len(order); num = 0.0; den = 0.0; i = 0
    while i < n:
        item = it[order[i]]; j = i; neg_below = 0.0; wp = 0.0; wn = 0.0
        while j < n and it[order[j]] == item:
            k = j; tp = 0.0; tn = 0.0
            while k < n and it[order[k]] == item and s[order[k]] == s[order[j]]:
                e = order[k]
                if y[e] > 0.5:
                    tp += w[e]
                else:
                    tn += w[e]
                k += 1
            num += tp * (neg_below + 0.5 * tn); neg_below += tn; wp += tp; wn += tn
            j = k
        den += wp * wn
        i = j
    return num / den if den > 0 else np.nan


@nb.njit(parallel=True, cache=True)
def wi_auc_b(order, s, it, y, lidx, W):
    out = np.empty(W.shape[0])
    for b in nb.prange(W.shape[0]):
        out[b] = wi_auc(order, s, it, y, W[b][lidx].astype(np.float64))
    return out


@nb.njit(parallel=True, cache=True)
def auc_b2(order, s, y, lidx, WL, iidx, WI):
    """weighted AUC per draw of the learner x item bootstrap: an event's weight is its learner's count times its item's"""
    out = np.empty(WL.shape[0])
    for b in nb.prange(WL.shape[0]):
        out[b] = SG.wauc(order, s, y, WL[b][lidx].astype(np.float64) * WI[b][iidx].astype(np.float64))
    return out


def ci_v22(v):
    """95% percentile interval of the bootstrap values that are not NaN, and how many were NaN"""
    v = np.asarray(v, dtype=np.float64); ok = ~np.isnan(v)
    if not ok.any():
        return [None, None], int(len(v))
    return [float(np.percentile(v[ok], 2.5)), float(np.percentile(v[ok], 97.5))], int((~ok).sum())


def fmt_ci(c):
    return "[nan, nan]" if c[0] is None else f"[{c[0]:+.2f}, {c[1]:+.2f}]"


@nb.njit(parallel=True, cache=True)
def auc_b(order, s, y, lidx, W):
    out = np.empty(W.shape[0])
    for b in nb.prange(W.shape[0]):
        out[b] = SG.wauc(order, s, y, W[b][lidx].astype(np.float64))
    return out


@nb.njit(parallel=True, cache=True)
def blocks_b(order, s, y, cls, lidx, W, K):
    """addendum v2.4 (rule 3): pair blocks of one fit, index 0 with unit weights and 1..B under the learner weights: for
    positive class i and negative class j, [.., i, j, 0] = weighted correctly ordered pairs (ties 1/2), [.., i, j, 1] =
    weighted pairs; summed over the blocks they rebuild the weighted AUC of wauc"""
    nB = W.shape[0]; n = len(order); out = np.zeros((nB + 1, K, K, 2))
    for b in nb.prange(nB + 1):
        w = np.ones(len(s)) if b == 0 else W[b - 1][lidx].astype(np.float64)
        neg_below = np.zeros(K); wp = np.zeros(K); wn = np.zeros(K); tp = np.zeros(K); tn = np.zeros(K)
        i = 0
        while i < n:
            j = i
            tp[:] = 0.0; tn[:] = 0.0
            while j < n and s[order[j]] == s[order[i]]:
                e = order[j]
                if y[e] > 0.5:
                    tp[cls[e]] += w[e]
                else:
                    tn[cls[e]] += w[e]
                j += 1
            for a in range(K):
                if tp[a] > 0:
                    for c in range(K):
                        out[b, a, c, 0] += tp[a] * (neg_below[c] + 0.5 * tn[c])
            for c in range(K):
                neg_below[c] += tn[c]; wp[c] += tp[c]; wn[c] += tn[c]
            i = j
        for a in range(K):
            for c in range(K):
                out[b, a, c, 1] = wp[a] * wn[c]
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
            elif model == "bestlrplus":                     # addendum v2.2 (BESTLR): one training run per fold
                if st:
                    continue
                cands = [R / "gt_bestlr" / f"{ds}{suf}_question_bestlrplus_test_fold{f}.npy"]
            elif model in RT_MODELS:                        # addendum v2.2 (RETUNED): configuration selected for this arm
                t_ = RT_SEL.get(f"{ds}{suf}|{model[:-3]}", {}).get("tag")
                if t_ is None:
                    continue
                cands = [Path(RETUNED).parent / "plugin_pred" / f"{ds}{suf}_{model[:-3]}_none{t_}{st}_test_fold{f}.npy"]
            else:
                cands = [R / "gt" / "plugin_pred" / f"{ds}{suf}_{model}_none{st}_test_fold{f}.npy"]
            p = next((c for c in cands if c.exists() and (FREEZE is None or c.stat().st_mtime < FREEZE)), None)
            if p:
                out.append(p)
            if p and (FITDRAWS_OUT or GUARD is not None):   # addendum v2.4: remember the replicate of each file
                FMETA[p] = (suf, st)
                ROLE[p] = {"benchmark": ds, "model_variant": model, "canonical_arm": {"std": "S", "gt": "G", "pgu": "PG", "pg": "PG_ROW", "r": "R", "p": "P",
                           "lp": "LP", "v": "V"}.get(arm, arm), "q": None if arm == "std" else q, "fold": f, "seed": {"": 0, "_s1": 1, "_s2": 2}[st],
                           "R_draw": suf[1:] if arm == "r" else None}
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
    T = json.load(open(info) if GUARD is None else _src(info))["T"]
    src = kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)
    te = pd.read_csv(_src(src / "test_sequences_quelevel.csv"))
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
            tv = pd.read_csv(_src(d / "train_valid_sequences_quelevel.csv"), usecols=["fold", "questions"])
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
            if GUARD is None:
                A = np.load(path)
            else:                                          # addendum v2.4: the bytes used are the bytes whose SHA-256 was checked
                import io
                A = np.load(io.BytesIO(GUARD.read_bytes(path, ROLE[path])[1]))
            ro, po = A[0].astype(np.int64), A[1].astype(np.int64)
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
            if ASSERT_KEYS:                                # addendum v2.2 (e): every model scores the same events, same labels
                rk = ref_keys.setdefault(("__all_models__", f), (k, y))
                if len(k) != len(rk[0]) or not (k == rk[0]).all() or not (y == rk[1]).all():
                    raise SystemExit(f"{ds} fold {f}: {path.name} (model {m}) scores other events or labels than the first file loaded")
            li = np.array([uix[uid_row[r]] for r in ro], np.int64)
            o2 = np.argsort(p, kind="mergesort")
            cache[path] = {"p": p, "y": y, "q": qq, "li": li, "g": off[ro] + po, "pt": SG.wauc(o2, p, y, np.ones(len(y))),
                           "bv": auc_b(o2, p, y, li, W)}
            if FITDRAWS_OUT:                               # addendum v2.4: event keys for the class and segment masks
                cache[path]["ro"], cache[path]["po"] = ro, po
        return cache[path]

    # ---- addendum v2.2 helpers (used only when H4 or DECOMP_CI is set) ----
    rng22 = np.random.default_rng([2026, 22])          # replicate resampling of the v2.2 statistics; the v2.1 stream rng is not touched
    cnt_arr = {}

    def seen(f, x):
        """events whose item occurs at least H4_MIN times in the training rows of the fold-f model under G (the gt arm's
        rows of the folds other than f; fold f is that model's validation fold)"""
        if f not in cnt_arr:
            c = counts("gt", f); a = np.zeros(max(c) + 1 if c else 1, np.int64)
            for k_, v_ in c.items():
                a[k_] = v_
            cnt_arr[f] = a
        a = cnt_arr[f]; qq = x["q"].astype(np.int64); ok = (qq >= 0) & (qq < len(a))
        return ok & (a[np.where(ok, qq, 0)] >= H4_MIN)

    def unseen(f, x):
        """events whose item does not occur in the training rows of the fold-f model under G"""
        seen(f, x)
        a = cnt_arr[f]; qq = x["q"].astype(np.int64); ok = (qq >= 0) & (qq < len(a))
        return ~ok | (a[np.where(ok, qq, 0)] == 0)

    def two_level(L, masks=None, rng_=None):
        """point AUC (mean over the replicates of one arm) and B two-level bootstrap values: learners weighted by the shared
        W (same for every arm and model), replicates resampled with replacement; masks restrict each replicate's events"""
        pts, bvs = [], []
        for i, x in enumerate(L):
            if masks is None:
                pts.append(x["pt"]); bvs.append(x["bv"])
            else:
                s = masks[i]; p_, y_, l_ = x["p"][s], x["y"][s], x["li"][s]; o = np.argsort(p_, kind="mergesort")
                pts.append(SG.wauc(o, p_, y_, np.ones(len(y_)))); bvs.append(auc_b(o, p_, y_, l_, W))
        bv = np.stack(bvs); pick = (rng22 if rng_ is None else rng_).integers(0, len(L), size=(B, len(L)))
        return float(np.mean(pts)), bv[pick, np.arange(B)[:, None]].mean(1)

    def h4_gap(m, avail, sel=None, name="h4"):
        """(b) H4: S-G restricted to events whose item occurs >= H4_MIN times in the fold's G training rows (one mask per
        fold, applied to both arms), AUC computed directly on those events, two-level interval; sel=unseen gives the same
        statistic on items with no occurrence"""
        sel = seen if sel is None else sel
        folds = [f for f in range(5) if avail["std"][f] and avail["gt"][f]]
        if not folds:
            return None
        v, n_ev, n_l, share, nrep = {}, {}, {}, [], {}
        rng_ = rng_for(ds, name, H4_MIN, m)
        for a in ("std", "gt"):
            reps = [(f, p_) for f in folds for p_ in avail[a][f]]
            L = [load(p_, f, m) for f, p_ in reps]; masks = [sel(f, x) for (f, _), x in zip(reps, L)]
            v[a] = two_level(L, masks, rng_); nrep[a] = len(reps)
            for (f, _), x, s in zip(reps, L, masks):
                n_ev[f] = int(s.sum()); n_l[f] = int(len(np.unique(x["li"][s]))); share.append(float(s.mean()))
        c, nn = ci_v22(100 * (v["std"][1] - v["gt"][1]))
        if V24_REG_OUT and name == "h4" and H4_MIN == 10:                  # addendum v2.4: keep the draws for the mirror record
            REG.append((ds, m, "h4", name, 100 * (v["std"][1] - v["gt"][1])))
        return {"statistic": name, "min_occurrences": H4_MIN, "folds": folds, "replicates": nrep, "std": 100 * v["std"][0],
                "gt": 100 * v["gt"][0],
                "value": 100 * (v["std"][0] - v["gt"][0]), "ci": c, "boot_nan": nn, "share_of_events": float(np.mean(share)),
                "n_events": [n_ev[f] for f in folds], "n_learners": [n_l[f] for f in folds]}

    def decomp(m, avail, M):
        """(f) later-time part M-G, less-data part S-M and D=(M-G)-(S-M) on the folds where S, M and G all exist; the same
        bootstrap draw of M enters both parts"""
        folds = [f for f in range(5) if avail["std"][f] and avail["gt"][f] and avail[M][f]]
        if not folds:
            return None
        rng_ = rng_for(ds, "decomp", M, m)
        v = {a: two_level([load(p_, f, m) for f in folds for p_ in avail[a][f]], None, rng_) for a in ("std", M, "gt")}
        lt, ld = v[M][1] - v["gt"][1], v["std"][1] - v[M][1]
        out = {"folds": folds, "replicates": {a: sum(len(avail[a][f]) for f in folds) for a in ("std", M, "gt")},
               "later_time": 100 * (v[M][0] - v["gt"][0]), "less_data": 100 * (v["std"][0] - v[M][0])}
        out["D"] = out["later_time"] - out["less_data"]
        for name, vec in (("later_time", lt), ("less_data", ld), ("D", lt - ld)):
            out[name + "_ci"], out[name + "_boot_nan"] = ci_v22(100 * vec)
        if V24_REG_OUT and M == "r":                       # addendum v2.4: keep the D draws for the mirror record
            REG.append((ds, m, "decomp", "r", 100 * (lt - ld)))
        return out

    def within_item(m, avail):
        """(secondary 2) AUC over pairs of a correct and an incorrect response to the same item, under S and G on the same
        events (folds where both arms exist), each replicate's value averaged over its arm, two-level interval"""
        folds = [f for f in range(5) if avail["std"][f] and avail["gt"][f]]
        if not folds:
            return None
        rng_ = rng_for(ds, "within_item", m); v, nrep = {}, {}
        for a in ("std", "gt"):
            pts, bvs = [], []
            for f in folds:
                for p_ in avail[a][f]:
                    x = load(p_, f, m); qi = x["q"].astype(np.int64); o = np.lexsort((x["p"], qi))
                    pts.append(wi_auc(o, x["p"], qi, x["y"], np.ones(len(x["y"])))); bvs.append(wi_auc_b(o, x["p"], qi, x["y"], x["li"], W))
            bv = np.stack(bvs); pick = rng_.integers(0, len(pts), size=(B, len(pts)))
            v[a] = (float(np.mean(pts)), bv[pick, np.arange(B)[:, None]].mean(1)); nrep[a] = len(pts)
        c, nn = ci_v22(100 * (v["std"][1] - v["gt"][1]))
        return {"folds": folds, "replicates": nrep, "std": 100 * v["std"][0], "gt": 100 * v["gt"][0],
                "value": 100 * (v["std"][0] - v["gt"][0]), "ci": c, "boot_nan": nn}

    cl = {}
    if CLUSTER:                                        # addendum v2.1 item 2 / v2.2 secondary 1: draws shared by every arm and model
        post_items = np.unique(np.concatenate([Qt[r_][(Qt[r_] >= 0) & (Tt[r_] >= T)] for r_ in range(len(te))]))
        cl["items"] = post_items
        cl["WL"] = np.random.default_rng([2026, 23]).multinomial(len(ul), np.full(len(ul), 1.0 / len(ul)), size=CL_B).astype(np.int32)
        cl["WI"] = np.random.default_rng([2026, 24]).multinomial(len(post_items), np.full(len(post_items), 1.0 / len(post_items)),
                                                                 size=CL_B).astype(np.int32)
        if "school" in CLUSTER:
            smap = pd.read_csv(_src(SCHOOL_MAP), dtype=str); smap = smap[smap["dataset"] == ds]
            if len(smap):
                sch = dict(zip(smap["uid"], smap["school"]))
                lab = [sch.get(str(u), f"none:{u}") for u in ul]       # a learner without a school is a cluster of its own
                sl, sidx = np.unique(lab, return_inverse=True)
                WS = np.random.default_rng([2026, 25]).multinomial(len(sl), np.full(len(sl), 1.0 / len(sl)), size=CL_B).astype(np.int32)
                cl["WSL"] = WS[:, sidx]
                cl["school_info"] = {"schools": int(sum(1 for s_ in sl if not s_.startswith("none:"))),
                                     "learners_without_school": int(sum(1 for s_ in lab if s_.startswith("none:"))), "test_learners": int(len(ul))}
    cl_cache = {}

    def cl_vec(path, f, m, kind, mask_fn=None, mname=""):
        """bootstrap values of one replicate's AUC under the learner x item (kind item) or school-cluster (kind school) draws"""
        key = (path, kind, mname)
        if key not in cl_cache:
            x = load(path, f, m); s = np.ones(len(x["y"]), bool) if mask_fn is None else mask_fn(f, x)
            p_, y_, l_ = x["p"][s], x["y"][s], x["li"][s]; o = np.argsort(p_, kind="mergesort")
            if kind == "item":
                ii = np.searchsorted(cl["items"], x["q"][s].astype(np.int64))
                cl_cache[key] = auc_b2(o, p_, y_, l_, cl["WL"], ii, cl["WI"])
            else:
                cl_cache[key] = auc_b(o, p_, y_, l_, cl["WSL"])
        return cl_cache[key]

    def clustered(m, avail):
        """(secondary 1) 95% intervals of S-G, S-PG (pgu), S-R, R-G, D=(R-G)-(S-R) and the H4 statistic under the learner x
        item bootstrap and the school-cluster bootstrap; training replicates resampled as in the two-level bootstrap"""
        out = {"B": CL_B}
        for kind in CLUSTER:
            if kind == "school" and "WSL" not in cl:
                out[kind] = None
                continue

            def arm_vec(a, folds, rng_, mask_fn=None, mname=""):
                reps = [(f, p_) for f in folds for p_ in avail[a][f]]
                bv = np.stack([cl_vec(p_, f, m, kind, mask_fn, mname) for f, p_ in reps])
                pick = rng_.integers(0, len(reps), size=(CL_B, len(reps)))
                return bv[pick, np.arange(CL_B)[:, None]].mean(1)
            rk = {}
            for a1, a2 in (("std", "gt"), ("std", "pgu"), ("std", "r"), ("r", "gt")):
                folds = [f for f in range(5) if avail[a1][f] and avail[a2][f]]
                if folds:
                    rng_ = rng_for(ds, "cluster", kind, f"{a1}-{a2}", m)
                    c, nn = ci_v22(100 * (arm_vec(a1, folds, rng_) - arm_vec(a2, folds, rng_)))
                    rk[f"{a1}-{a2}"] = {"folds": folds, "ci": c, "boot_nan": nn}
            folds = [f for f in range(5) if avail["std"][f] and avail["gt"][f] and avail["r"][f]]
            if folds:
                rng_ = rng_for(ds, "cluster", kind, "D_r", m)
                vs = arm_vec("std", folds, rng_); vr = arm_vec("r", folds, rng_); vg = arm_vec("gt", folds, rng_)
                c, nn = ci_v22(100 * ((vr - vg) - (vs - vr))); rk["D_r"] = {"folds": folds, "ci": c, "boot_nan": nn}
            folds = [f for f in range(5) if avail["std"][f] and avail["gt"][f]]
            if folds and H4:
                rng_ = rng_for(ds, "cluster", kind, "h4", m)
                c, nn = ci_v22(100 * (arm_vec("std", folds, rng_, seen, "seen") - arm_vec("gt", folds, rng_, seen, "seen")))
                rk["h4_seen"] = {"folds": folds, "ci": c, "boot_nan": nn}
            out[kind] = rk
        if "school_info" in cl:
            out["school_info"] = cl["school_info"]
        return out

    def decomp_seen(m, avail):
        """(secondary 8) S-R, R-G and D=(R-G)-(S-R) on the events of the H4 mask, one draw of R in both parts"""
        folds = [f for f in range(5) if avail["std"][f] and avail["gt"][f] and avail["r"][f]]
        if not folds:
            return None
        rng_ = rng_for(ds, "h4_decomp", H4_MIN, m); v = {}
        for a in ("std", "r", "gt"):
            reps = [(f, p_) for f in folds for p_ in avail[a][f]]
            L = [load(p_, f, m) for f, p_ in reps]; v[a] = two_level(L, [seen(f, x) for (f, _), x in zip(reps, L)], rng_)
        lt, ld = v["r"][1] - v["gt"][1], v["std"][1] - v["r"][1]
        out = {"folds": folds, "later_time": 100 * (v["r"][0] - v["gt"][0]), "less_data": 100 * (v["std"][0] - v["r"][0])}
        out["D"] = out["later_time"] - out["less_data"]
        for name, vec in (("later_time", lt), ("less_data", ld), ("D", lt - ld)):
            out[name + "_ci"], out[name + "_boot_nan"] = ci_v22(100 * vec)
        return out

    fd = {}

    def v24_fitdraws(m, avail):
        """addendum v2.4 (S3): for every replicate file of this model, the point AUC and the B draws under the learner
        weights of this run (family v21: W; learner_item: CL draws; school: school draws) on each mask; reads only the
        files and the cache that the version 2.1 paths already loaded, and draws no random number"""
        import v24_io as V
        import paired_boot as PB
        if not fd:
            rid = os.environ.get("V24_RUN_ID") or f"gt3_q{q}{OUT_SUFFIX}"
            tl = PB.sha256_learners(ul)
            fd["v21"] = (V.FitdrawsWriter(FITDRAWS_OUT, rid, ds, "v21", B, PB.sha256_array(W), tl), None)
            if "WL" in cl:
                fd["learner_item"] = (V.FitdrawsWriter(FITDRAWS_OUT, rid, ds, "learner_item", CL_B,
                                                       PB.sha256_array(cl["WL"]), tl), "item")
                fd["learner_item"][0].extra = {"item_draw_sha256": PB.sha256_array(cl["WI"]), "n_items": int(len(cl["items"]))}
            if "WSL" in cl:
                fd["school"] = (V.FitdrawsWriter(FITDRAWS_OUT, rid, ds, "school", CL_B, PB.sha256_array(cl["WSL"]), tl), "school")
                fd["school"][0].extra = {"school_info": cl["school_info"]}
            for w_, _ in fd.values():
                w_.extra.update({"T": T, "q": q, "arms": {a: ARMS[a] for a in ARMS}, "seeds": list(SEEDS),
                                 "script": "gt_analyze3.py"})
            fd["occ"] = {}
            fd["sch"] = None
            if CLASS_MAP:                                  # section 6.7 classes: one class draw shared by every version
                cm = pd.read_csv(_src(CLASS_MAP), dtype=str, keep_default_na=False); cm = cm[cm["dataset"] == ds]
                if len(cm):
                    modal = {}
                    for u_, mc_ in zip(cm["uid"], cm["modal_class"]):
                        if mc_:
                            modal[u_] = mc_
                    lmod = [modal.get(str(u), f"none:{u}") for u in ul]
                    ev_cls = {int(r_) * 1000 + int(p_): c_ for r_, p_, c_ in zip(cm["row"], cm["pos"], cm["class"]) if c_}
                    classes = sorted(set(lmod) | set(ev_cls.values())); cix = {c_: i for i, c_ in enumerate(classes)}
                    WC = PB.class_weights(ds, "class_modal", len(classes), CL_B); lm_idx = np.array([cix[c_] for c_ in lmod], np.int64)
                    fd["cls"] = {"WM": WC[:, lm_idx], "WC": WC, "WL": PB.learner_weights(ul, CL_B, "cl_learner"), "cix": cix,
                                 "ev": ev_cls, "lmod": np.array(lmod, dtype=object), "lm_idx": lm_idx, "classes": classes}
                    for fam_ in ("class_modal", "class_actual", "class_actual_modal"):
                        fd[fam_] = (V.FitdrawsWriter(FITDRAWS_OUT, rid, ds, fam_, CL_B, PB.sha256_array(fd["cls"]["WL"] if fam_ == "class_actual" else fd["cls"]["WM"]), tl), fam_)
                        fd[fam_][0].extra = {"T": T, "q": q, "arms": {a: ARMS[a] for a in ARMS}, "seeds": list(SEEDS), "script": "gt_analyze3.py",
                                             "class_draw_sha256": PB.sha256_array(WC), "n_classes": len(classes), "class_map_sha256": V.file_sha256(CLASS_MAP)}
            if "WSL" in cl:
                smap = pd.read_csv(_src(SCHOOL_MAP), dtype=str); smap = smap[smap["dataset"] == ds]
                sch = dict(zip(smap["uid"], smap["school"])); fd["sch"] = np.array([sch.get(str(u), "") for u in ul], dtype=object)
        masks = [k for k in os.environ.get("FITDRAWS_MASKS", "post,h4_10,occ_0,occ_10_99,occ_100p").split(",") if k]
        blk_arms = [k for k in os.environ.get("FITDRAWS_BLOCKS", "std,gt").split(",") if k]
        canon = {"std": "S", "gt": "G", "pgu": "PG", "pg": "PG_ROW", "r": "R", "p": "P", "lp": "LP", "v": "V"}
        for a in ARMS:
            for f in range(5):
                for p_ in avail[a][f]:
                    x = load(p_, f, m); suf, st = FMETA[p_]; suf = suf.format(f=f)
                    seed = {"": 0, "_s1": 1, "_s2": 2}[st]; rdraw = suf[1:] if a == "r" else None
                    if f not in fd["occ"]:
                        c_ = counts("gt", f); o_ = np.zeros(max(c_) + 1 if c_ else 1, np.int64)
                        for k_, v_ in c_.items():
                            o_[k_] = v_
                        fd["occ"][f] = o_
                    ctx = {"T": T, "occ": fd["occ"][f]}; sha = V.file_sha256(p_)
                    xm = {"t": np.full(len(x["y"]), float(T)), "q": x["q"], "y": x["y"]}   # every loaded event is post-T
                    if "ro" in x:
                        xm["t"] = np.array([Tt[r_][p_] for r_, p_ in zip(x["ro"], x["po"])])
                    if "cls" in fd:
                        C_ = fd["cls"]; k_ev = x["ro"] * 1000 + x["po"]
                        ecls = np.array([C_["cix"][C_["ev"].get(int(k_), C_["lmod"][l_])] for k_, l_ in zip(k_ev, x["li"])], np.int64)
                    for fam, (wr, kind) in ((k_, v_) for k_, v_ in fd.items() if k_ not in ("occ", "sch", "cls")):
                        fam_masks = [k for k in masks if k in ("post", "h4_10")] + (["seg_pre", "seg_post"] if fam.startswith("class") else [])
                        for mk in (masks if fam == "v21" else fam_masks):
                            s_ = np.ones(len(x["y"]), bool) if mk == "post" else V.mask(mk, xm, ctx)
                            p2, y2, l2 = x["p"][s_], x["y"][s_], x["li"][s_]
                            o = np.argsort(p2, kind="mergesort")
                            if fam == "v21" and mk == "post":
                                pt, bv = x["pt"], x["bv"]
                            else:
                                pt = SG.wauc(o, p2, y2, np.ones(len(y2)))
                                if kind is None:
                                    bv = auc_b(o, p2, y2, l2, W)
                                elif kind == "item":
                                    bv = auc_b2(o, p2, y2, l2, cl["WL"], np.searchsorted(cl["items"], x["q"][s_].astype(np.int64)), cl["WI"])
                                elif kind == "school":
                                    bv = auc_b(o, p2, y2, l2, cl["WSL"])
                                elif kind == "class_modal":
                                    bv = auc_b(o, p2, y2, l2, fd["cls"]["WM"])
                                elif kind == "class_actual":
                                    bv = auc_b2(o, p2, y2, l2, fd["cls"]["WL"], ecls[s_], fd["cls"]["WC"])
                                else:                       # class_actual_modal (sensitivity): modal-class times answer-class multiplicity
                                    bv = auc_b2(o, p2, y2, l2, fd["cls"]["WM"], ecls[s_], fd["cls"]["WC"])
                            cnt = {"n_events": int(s_.sum()), "n_pos": int((y2 > 0.5).sum()), "n_neg": int((y2 <= 0.5).sum()),
                                   "n_learners": int(len(np.unique(l2)))}
                            if kind == "school":                # section 6.7: identified contributing schools in this mask
                                lab = fd["sch"][np.unique(l2)]
                                cnt.update({"n_clusters": int(len({v_ for v_ in lab if v_})), "n_learners_without_school": int(sum(1 for v_ in lab if not v_)),
                                            "n_events_without_school": int(sum(1 for v_ in fd["sch"][l2] if not v_))})
                                if cnt["n_clusters"] < 30:          # leave one identified school out: point AUC per school
                                    le = fd["sch"][l2]; loo = {}
                                    for sc_ in sorted({v_ for v_ in lab if v_}):
                                        k2 = le != sc_; o3 = np.argsort(p2[k2], kind="mergesort")
                                        v3 = SG.wauc(o3, p2[k2], y2[k2], np.ones(int(k2.sum())))
                                        loo[str(sc_)] = None if not np.isfinite(v3) else float(v3)
                                    cnt["loo_points"] = loo
                            if kind is not None and kind.startswith("class"):   # section 6.7: contributing classes in this mask
                                lab = fd["cls"]["lm_idx"][l2] if kind == "class_modal" else ecls[s_]
                                cnt.update({"n_clusters": int(len(np.unique(lab))), "n_learners_without_school": 0, "n_events_without_school": 0})
                                if cnt["n_clusters"] < 30:
                                    loo = {}
                                    for c_ in np.unique(lab):
                                        k2 = lab != c_; o3 = np.argsort(p2[k2], kind="mergesort")
                                        v3 = SG.wauc(o3, p2[k2], y2[k2], np.ones(int(k2.sum())))
                                        loo[fd["cls"]["classes"][int(c_)]] = None if not np.isfinite(v3) else float(v3)
                                    cnt["loo_points"] = loo
                            blk = None
                            if fam == "v21" and mk == "post" and a in blk_arms:
                                cls = V.exposure_class(fd["occ"][f], x["q"])
                                blk = blocks_b(o, p2, y2, cls, l2, W, 3)
                            wr.add(m, canon.get(a, a), q, f, seed, rdraw, mk, np.concatenate([[pt], bv]), cnt, "", sha, blocks=blk)

    def v24_close():
        for k_, v_ in fd.items():
            if k_ not in ("occ", "sch", "cls"):
                v_[0].close()

    res = {"T": T, "models": {}}
    print(f"\n=== {ds} (q={q}%, T={T:.0f}); post-T test events; AUC x100; 95% two-level bootstrap (learners x replicates, B={B})")
    for m in list(CROSS) + SEQ + V22_MODELS:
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
            if V24_REG_OUT and f"{a1}-{a2}" in ("std-pgu", "std-gt"):   # addendum v2.4: keep the draws for the mirror record
                REG.append((ds, m, "contrast", f"{a1}-{a2}", 100 * d))
            rm["contrasts"][f"{a1}-{a2}"] = {"folds": folds, "value": 100 * float(p1 - p2),
                                             "ci": [100 * float(np.percentile(d, 2.5)), 100 * float(np.percentile(d, 97.5))]}
        if H4:                                             # addendum v2.2 (b)
            rm["h4_seen"] = h4_gap(m, avail)
        if DECOMP:                                         # addendum v2.2 (f)
            rm["decomposition"] = {M: decomp(m, avail, M) for M in DECOMP}
        if H4_UNSEEN:                                      # addendum v2.2, secondary 3: S-G on unseen items
            rm["h4_unseen"] = h4_gap(m, avail, unseen, "h4_unseen")
        if H4_DECOMP:                                      # addendum v2.2, secondary 8: decomposition on the H4 mask
            rm["h4_decomposition"] = decomp_seen(m, avail)
        if WITHIN_ITEM:                                    # addendum v2.2, secondary 2
            rm["within_item"] = within_item(m, avail)
        if CLUSTER:                                        # addendum v2.1 item 2, v2.2 secondary 1
            rm["clustered"] = clustered(m, avail)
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
        if FITDRAWS_OUT:                                   # addendum v2.4 (S3): no effect on the outputs above
            v24_fitdraws(m, avail)
        rm["event_overlap_with_first_model"] = float(np.mean([v for (mm, ff), v in overlap.items() if mm == m])) if any(mm == m for mm, _ in overlap) else None
        if rm["arms"]:
            res["models"][m] = rm
            line = f"  {m:9s} " + "  ".join(f"{a} {v['auc']:.2f}({v['replicates']})" for a, v in rm["arms"].items())
            print(line)
            for c, v in rm["contrasts"].items():
                print(f"      {c:7s} {v['value']:+.2f} [{v['ci'][0]:+.2f}, {v['ci'][1]:+.2f}] folds {v['folds']}")
            if strat:
                print("      cold start (std/gt/delta, share): " + "; ".join(f"{k} {v['std']:.1f}/{v['gt']:.1f}/{v['delta']:+.2f} ({100 * v['share_of_events']:.0f}%)" for k, v in strat.items()))
            if rm.get("h4_seen"):                          # addendum v2.2 (b)
                h = rm["h4_seen"]
                print(f"      seen>={H4_MIN} (H4): std {h['std']:.2f} gt {h['gt']:.2f} gap {h['value']:+.2f} {fmt_ci(h['ci'])} "
                      f"share {100 * h['share_of_events']:.0f}% folds {h['folds']}")
            for M, d in (rm.get("decomposition") or {}).items():       # addendum v2.2 (f)
                if d:
                    print(f"      decomposition with {M}: later {d['later_time']:+.2f} {fmt_ci(d['later_time_ci'])}, less {d['less_data']:+.2f} "
                          f"{fmt_ci(d['less_data_ci'])}, D {d['D']:+.2f} {fmt_ci(d['D_ci'])} folds {d['folds']}")
            if rm.get("h4_unseen"):                        # addendum v2.2, secondary 3
                h = rm["h4_unseen"]
                print(f"      unseen items: std {h['std']:.2f} gt {h['gt']:.2f} gap {h['value']:+.2f} {fmt_ci(h['ci'])} share {100 * h['share_of_events']:.0f}%")
            if rm.get("h4_decomposition"):                 # addendum v2.2, secondary 8
                d = rm["h4_decomposition"]
                print(f"      decomposition on seen items: later {d['later_time']:+.2f} {fmt_ci(d['later_time_ci'])}, less {d['less_data']:+.2f}, "
                      f"D {d['D']:+.2f} {fmt_ci(d['D_ci'])}")
            if rm.get("within_item"):                      # addendum v2.2, secondary 2
                h = rm["within_item"]
                print(f"      within-item AUC: std {h['std']:.2f} gt {h['gt']:.2f} gap {h['value']:+.2f} {fmt_ci(h['ci'])}")
            for kind, d in ((k_, v_) for k_, v_ in (rm.get("clustered") or {}).items() if k_ in ("item", "school") and v_):
                print(f"      {kind}-clustered intervals (B={CL_B}): " + "; ".join(f"{c} {fmt_ci(v['ci'])}" for c, v in d.items()))
    if FITDRAWS_OUT and fd:                                # addendum v2.4
        v24_close()
    out_all[ds] = res
if V24_REG_OUT:                                            # addendum v2.4: S4 mirror records (A-R2), no other output changes
    import v24_schema as SC_
    import paired_boot as PB_
    recs = []
    sid = {("contrast", "std-pgu"): ("v24.reg.h1", ["S", "PG"], "S-PG", "post", "registered", "10.1", "auc_diff"),
           ("contrast", "std-gt"): ("v24.reg.h2", ["S", "G"], "S-G", "post", "registered", "4.3", "auc_diff"),
           ("decomp", "r"): ("v24.reg.h3", ["S", "R", "G"], "D=2R-S-G", "post", "registered", "4.3", "diff_of_diffs"),
           ("h4", "h4"): ("v24.reg.h4v2", ["S", "G"], "S-G", "h4_10", "v2", "6.2", "auc_diff")}
    for ds_, m_, kind_, name_, dr in REG:
        rm_ = out_all[ds_]["models"].get(m_)
        if rm_ is None:
            continue
        if kind_ == "contrast":
            src = rm_["contrasts"][name_]; pt, ci = src["value"], src["ci"]; folds_ = src["folds"]
        elif kind_ == "decomp":
            src = rm_["decomposition"]["r"]; pt, ci = src["D"], src["D_ci"]; folds_ = src["folds"]
        else:
            src = rm_["h4_seen"]; pt, ci = src["value"], src["ci"]; folds_ = src["folds"]
        st_, arms_, con_, mk_, ver_, sec_, kd_ = sid[(kind_, name_)]
        smy = PB_.summarize(dr, kd_, direction=None if st_ == "v24.reg.h3" else 1, point=pt)   # H1, H2, H4: "above zero"
        r_ = {"schema": "S4/1", "stat_id": st_, "section": sec_, "run_id": os.environ.get("V24_RUN_ID") or f"gt3_q{q}{OUT_SUFFIX}",
              "benchmark": ds_, "q": q, "models": [m_], "arms": arms_, "contrast": con_, "mask": mk_, "version": ver_,
              "seed_set": "s0" if SEEDS == ("",) else "all", "point": pt, "ci_level": 0.95, "folds": list(folds_), "seeds": None,
              "counts": {}, "inputs": [], "rng": {"learner_family": "v21", "stream_root": "default_rng(2026) and the v2.2 streams"},
              "units": "points", "passes_rule": None, "evaluable": pt is not None and ci is not None and ci[0] is not None
              and all(np.isfinite([pt, ci[0], ci[1]])),
              "reason": None, "reason_detail": None, "extra": {"source": f"gt_paired3_q{q}{OUT_SUFFIX}.json", "ci_from_json": True}}
        r_.update({k_: smy[k_] for k_ in ("B", "n_valid", "n_nan", "nan_flag", "nan_bound_ci", "tail_share", "tail_direction", "mc_se", "mc_flag")})
        r_["ci"] = list(ci) if r_["evaluable"] else None
        if not r_["evaluable"]:
            r_.update({"reason": "undefined_point", "reason_detail": "point or interval of the JSON is missing or not finite", "point": None, "B": 0, "n_valid": 0, "n_nan": 0, "nan_flag": False,
                       "nan_bound_ci": None, "tail_share": None, "mc_se": None, "mc_flag": None})
        r_["record_key"] = SC_.record_key(r_)
        recs.append(r_)
    SC_.dump_json(SC_.records_file(recs[0]["run_id"] if recs else "gt3", recs, {"script": "gt_analyze3.py"}), V24_REG_OUT)
if GUARD is not None:                                      # addendum v2.4: files read = the run's expected entries, before the JSON
    GUARD.finish()
(R / "gt").mkdir(exist_ok=True)
json.dump(out_all, open(R / "gt" / f"gt_paired3_q{q}{OUT_SUFFIX}.json", "w"), indent=1)
print("\nGT_ANALYZE3_DONE")
