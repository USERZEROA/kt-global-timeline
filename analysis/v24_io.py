"""Shared loading, keys, masks and per-fit draw cache of Addendum v2.4 (item B02; interfaces S3 and S8 hooks of
analysis/v24_interfaces.md). Owner: package B; packages C and D ask B for hooks and never edit this file.

Naming conventions (keys, file paths, canonical arms, replicate IDs, fitdraws keys) are the interface (day 0);
loaders, masks, the fitdraws writer and reader, the fold-correspondence check and the Table 6.3 reader are
implemented by package B (v2.4b). Nothing here reads a prediction score unless load_pred(read_scores=True) is
called inside a registered run.

Prediction files (all models): numpy float array of shape [4, n]; row 0 = test-file row, row 1 = position in the
row, row 2 = predicted probability, row 3 = label (0/1). Before the manifest hash only rows 0, 1 and 3, the header
and the existence/size may be touched, and only in the ways section 1.3 allows; row 2 is read only inside a
registered run after the second receipt is verified.

Switches (all off by default; off = no change to any v2.1/v2.2 output byte):
  FITDRAWS_OUT=<dir>   write the per-fit draw cache (S3) of the run into <dir>
  V24_MANIFEST, V24_BINDING, V24_RUN_ID   manifest guard (analysis/manifest_guard.py, package D)
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

KEY_MULT = 1000            # event key = row * 1000 + position (rows have at most 200 positions), as both scripts
CUTOFFS = ("50", "60", "70", "80", "90")


def key_of(row, pos):
    """Integer event key of a test position (works on numpy int64 arrays)."""
    return row * KEY_MULT + pos


def split_key(key):
    return key // KEY_MULT, key % KEY_MULT


# ----------------------------------------------------------------------------------------------- arms and files
def arm_suffix(arm, q, fold=None, rdraw=None):
    """File-name suffix of a canonical arm (S8): S '', G '_gt{q}', PG '_pg{q}u', PG_ROW '_pg{q}', R '_r{q}' /
    '_r{q}b' / '_r{q}c' (rdraw 'r{q}', 'r{q}b', 'r{q}c'), P '_p{q}', LP '_lp{q}', V '_v{q}f{fold}'."""
    if arm == "S":
        return ""
    if arm == "G":
        return f"_gt{q}"
    if arm == "PG":
        return f"_pg{q}u"
    if arm == "PG_ROW":
        return f"_pg{q}"
    if arm == "R":
        if rdraw not in (f"r{q}", f"r{q}b", f"r{q}c"):
            raise ValueError(f"R arm needs rdraw r{q}, r{q}b or r{q}c, not {rdraw!r}")
        return "_" + rdraw
    if arm == "P":
        return f"_p{q}"
    if arm == "LP":
        return f"_lp{q}"
    if arm == "V":
        if fold is None:
            raise ValueError("V arm needs the fold")
        return f"_v{q}f{fold}"
    raise ValueError(arm)


def canonical_from_tag(tag):
    """(canonical arm, q, R draw, fold) of a raw dataset tag as the ledger's fit.arm and the split directories write
    it: 'std' -> ('S', None, None, None); 'gt70' -> ('G', '70', None, None); 'pg70u' -> ('PG', '70', None, None);
    'pg70' -> ('PG_ROW', ...); 'r70b' -> ('R', '70', 'r70b', None); 'p70' -> P; 'lp70' -> LP; 'v70f3' ->
    ('V', '70', None, 3). Other tags (re-splits, shadow kits, p1x arms) raise ValueError; package D maps them in
    the manifest with an explicit table."""
    import re
    if tag in ("", "std"):
        return ("S", None, None, None)
    for pat, arm in ((r"gt(\d\d)", "G"), (r"pg(\d\d)u", "PG"), (r"pg(\d\d)", "PG_ROW"), (r"(r(\d\d)[bc]?)", "R"),
                     (r"lp(\d\d)", "LP"), (r"p(\d\d)", "P"), (r"v(\d\d)f(\d)", "V")):
        m = re.fullmatch(pat, tag)
        if m:
            if arm == "R":
                return ("R", m.group(2), m.group(1), None)
            if arm == "V":
                return ("V", m.group(1), None, int(m.group(2)))
            return (arm, m.group(1), None, None)
    raise ValueError(f"no canonical arm for tag {tag!r}")


def seed_tag(seed):
    """'' for seed 0, '_s1', '_s2' (file names); seed 0 is the wrappers' --seed 42 (Addendum v2.3 G6)."""
    return "" if int(seed) == 0 else f"_s{int(seed)}"


def rep_id(seed, rdraw=None):
    """Replicate ID inside a fold: 's0', 's1', 's2'; for R arms 'r70:s0', 'r70b:s1', ..."""
    return f"s{int(seed)}" if rdraw is None else f"{rdraw}:s{int(seed)}"


def pred_path(kit, ds, model, arm, q, fold, seed=0, rdraw=None, retuned_tag=None, retuned_dir=None):
    """Path of a test-prediction file, as files() of gt_analyze3.py / p1_rank_horizon.py builds it.
    probe ('ours') and its ablations: S under ours_results/strict (s_full) or ours_results/gt, other arms under
    ours_results/gt as {ds}{suf}_question_{tag}_test_fold{f}.npy, seed 0 only; Best-LR+: ours_results/gt_bestlr/
    {ds}{suf}_question_bestlrplus_test_fold{f}.npy, seed 0 only; retuned runs: <retuned_dir>/plugin_pred/
    {ds}{suf}_{base}_none{tag}{st}_test_fold{f}.npy; every other model: ours_results/gt/plugin_pred/
    {ds}{suf}_{model}_none{st}_test_fold{f}.npy."""
    kit = Path(kit); R = kit / "ours_results"; suf = arm_suffix(arm, q, fold, rdraw); st = seed_tag(seed)
    cross = {"ours": "s_full", "pop_only": "pop_only", "marginal": "marginal"}
    if model in cross:
        if st:
            raise ValueError("the probe has seed 0 only")
        tag = cross[model]
        if arm == "S":
            return (R / ("strict" if tag == "s_full" else "gt") / f"{ds}_question_{tag}_test_fold{fold}.npy")
        return R / "gt" / f"{ds}{suf}_question_{tag}_test_fold{fold}.npy"
    if model == "bestlrplus":
        if st:
            raise ValueError("Best-LR+ is deterministic (seed 0 only)")
        return R / "gt_bestlr" / f"{ds}{suf}_question_bestlrplus_test_fold{fold}.npy"
    if model.endswith("_rt"):
        if retuned_tag is None or retuned_dir is None:
            raise ValueError("retuned models need the selected tag and the selection directory")
        return Path(retuned_dir) / "plugin_pred" / f"{ds}{suf}_{model[:-3]}_none{retuned_tag}{st}_test_fold{fold}.npy"
    return R / "gt" / "plugin_pred" / f"{ds}{suf}_{model}_none{st}_test_fold{fold}.npy"


# ----------------------------------------------------------------------------------------------- outputs (S3, S4)
def v24_root(kit):
    return Path(kit) / "ours_results" / "v24"


def records_path(kit, run_id):
    """S4 records file of one run."""
    return v24_root(kit) / "records" / f"{run_id}.json"


def fitdraws_paths(out_dir, run_id, benchmark, family):
    """S3 files of one run, benchmark and learner-weight family: (npz, json sidecar)."""
    base = Path(out_dir) / f"fitdraws__{run_id}__{benchmark}__{family}"
    return base.with_suffix(".npz"), base.with_suffix(".json")


FAMILIES = ("v21", "v22", "learner_item", "school", "class_modal", "class_actual", "class_actual_modal")


def fitdraws_key(ds, model, arm, q, fold, rep, mask):
    """npz key of one fit x mask: '{ds}|{model}|{arm}|q{q}|f{fold}|{rep}|{mask}' -> float64[1 + B] AUC fractions
    (index 0 = point with unit weights, 1..B = draws). '|' is not allowed inside any part."""
    parts = (ds, model, arm, f"q{q}", f"f{int(fold)}", rep, mask)
    if any("|" in str(p) for p in parts):
        raise ValueError(parts)
    return "|".join(str(p) for p in parts)


def blocks_key(key, K):
    """npz key of the pair-block counts of a fit x mask: key + '|blocks{K}' -> float64[1 + B, K, K, 2]: for
    positive class i and negative class j, [..., 0] = weighted correctly ordered pairs (ties 1/2), [..., 1] =
    weighted pairs. Classes: exposure 0 / 1-9 / >=10 (K = 3), or same-item / different-item (K = 2, key suffix
    '|pairs2')."""
    return f"{key}|blocks{K}"


def parse_fitdraws_key(key):
    ds, model, arm, q, f, rep, mask = key.split("|")[:7]
    return {"benchmark": ds, "model": model, "arm": arm, "q": q[1:], "fold": int(f[1:]), "rep": rep, "mask": mask}


# Mask names used in fitdraws keys and S4 records (definitions in the spec, S3). Every mask is applied to the
# scored keys of the side named first; 'post' = scored events with time >= T of the analysis cut-off.
MASKS = {
    "post": "scored post-T events (time >= T)",
    "pre": "scored pre-T events (0 <= time < T)",
    "all": "every scored event (section 6.4 published rankings, item 29)",
    "h4_10": "post-T events whose item occurs >= 10 times in the fold's G training rows (section 6.2)",
    "h4_100": "the same with >= 100 (item 20)",
    "occ_0": "post-T events whose item has 0 occurrences in the fold's G training rows (U, H4_UNSEEN)",
    "occ_1_9": "1-9 occurrences", "occ_10_99": "10-99 occurrences", "occ_100p": ">= 100 occurrences",
    "week1": "post-T events with T <= time < T + 7 days (section 6.3)",
    "seg_pre": "post-T events before 2020-03-20 00:00 UTC", "seg_post": "post-T events from 2020-03-20 00:00 UTC",
    "t0_7": "post-T days [0, 7)", "t7_30": "days [7, 30)", "t30p": "days >= 30",
    "t30_closure": "pre-closure post-T days >= 30 (rule 5, registered)", "t30_48": "days [30, 48) (rule 5, sensitivity)",
    "rh_1_9": "1-9 earlier positions in the row", "rh_10_49": "10-49", "rh_50p": ">= 50",
    "row_first": "learner's first row", "row_later": "later rows",
    "tier_seen": "item seen (item 13)", "tier_cseen": "item unseen, first concept seen", "tier_unseen": "both unseen",
    "fam_input": "familiar input history (item 21)", "fam_input_c": "its complement",
}


# ----------------------------------------------------------------------------------------------- loaders
def _ints(s):
    return np.array([int(v) for v in str(s).split(",")], np.int64)


def _floats(s):
    return np.array([float(v) for v in str(s).split(",")])


def test_dir(kit, ds):
    return Path(kit) / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)


def _src(path, guard):
    """the path (no guard) or the bytes of the file read through the manifest guard (V24_MANIFEST)"""
    if guard is None:
        return path
    import io
    return io.BytesIO(guard.read_bytes(path, None)[1])


def load_test(kit, ds, guard=None):
    """Read ours_data/<ds>/test_sequences_quelevel.csv (assist2009: ours_data/assist2009_asof/) once: returns a
    dict {"uid_row": array, "Q": [array], "Y": [array], "T": [array], "C": [array], "S": [array]
    (selectmasks), "time_column": 'timestamps' | 'asof_time', "ul": sorted unique uids, "uix": {uid: index},
    "row_offset": array} exactly as gt_analyze3.py builds Tt, Qt, Yt, ul, uix and off. No prediction is read."""
    import pandas as pd
    te = pd.read_csv(_src(test_dir(kit, ds) / "test_sequences_quelevel.csv", guard))
    col = "asof_time" if "asof_time" in te.columns else "timestamps"
    uid_row = te["uid"].to_numpy()
    off = np.zeros(len(te), np.int64); seen_u = {}
    for i, u in enumerate(uid_row):
        off[i] = seen_u.get(u, 0); seen_u[u] = off[i] + 200
    ul = np.unique(uid_row)
    return {"uid_row": uid_row, "Q": [_ints(s) for s in te["questions"].astype(str)],
            "Y": [_ints(s) for s in te["responses"].astype(str)],
            "T": [_floats(s) for s in te[col].astype(str)],
            "C": [_ints(s) for s in te["concepts"].astype(str)] if "concepts" in te.columns else None,
            "S": [_ints(s) for s in te["selectmasks"].astype(str)] if "selectmasks" in te.columns else None,
            "time_column": col, "ul": ul, "uix": {u: i for i, u in enumerate(ul)}, "row_offset": off}


def load_cutoff(kit, ds, q):
    """T of pykt-toolkit/data/<ds>_gt<q>/gt_info.json (float; ms or order id)."""
    return float(json.load(open(Path(kit) / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json"))["T"])


def arm_dir(kit, ds, arm, q, fold=None, rdraw=None):
    """Split directory of an arm: S -> ours_data/<ds> (assist2009: the same folder as the training script uses,
    ours_data/assist2009), other arms -> pykt-toolkit/data/<ds><suffix>."""
    if arm == "S":
        return Path(kit) / "ours_data" / ds
    return Path(kit) / "pykt-toolkit" / "data" / (ds + arm_suffix(arm, q, fold, rdraw))


def item_occurrences(kit, ds, arm, q, fold, rdraw=None, guard=None):
    """Item counts over the training rows (folds != fold) of an arm's train_valid_sequences_quelevel.csv, every
    non-padding position including the input-only first position (section 6.2); padding is -1. Returns int64
    array indexed by item ID (0 beyond the max). Same counts as counts() of gt_analyze3.py."""
    import pandas as pd
    tv = pd.read_csv(_src(arm_dir(kit, ds, arm, q, fold, rdraw) / "train_valid_sequences_quelevel.csv", guard),
                     usecols=["fold", "questions"])
    c = {}
    for fo, s in zip(tv["fold"], tv["questions"].astype(str)):
        if fo == fold:
            continue
        for v in s.split(","):
            if v != "-1":
                c[int(v)] = c.get(int(v), 0) + 1
    a = np.zeros(max(c) + 1 if c else 1, np.int64)
    for k, v in c.items():
        a[k] = v
    return a


def fold_partition(kit, ds, arm, q, rdraw=None, guard=None):
    """{uid: fold} of the development rows of an arm's train_valid file (split metadata only)."""
    import pandas as pd
    tv = pd.read_csv(_src(arm_dir(kit, ds, arm, q, None, rdraw) / "train_valid_sequences_quelevel.csv", guard), usecols=["fold", "uid"])
    out = {}
    for u, f in zip(tv["uid"].astype(str), tv["fold"]):
        if out.setdefault(u, int(f)) != int(f):
            out[u] = -99                                     # a learner in two folds: never corresponds
    return out


def check_fold_correspondence(kit, ds, arm_a, arm_b, q, rdraw_a=None, rdraw_b=None, test_uids=(), guard=None):
    """Sections 6.6 and 6.5: the five folds of two arms correspond when every original development learner present
    in both arms' train_valid files has the same fold in both (validation partitions of the original development
    learners). Test learners (PG prefixes) are excluded. Returns {"ok", "n_common", "n_mismatch", "n_only_a",
    "n_only_b"}; ok needs n_common > 0 and no mismatch."""
    A = fold_partition(kit, ds, arm_a, q, rdraw_a, guard); Bp = fold_partition(kit, ds, arm_b, q, rdraw_b, guard)
    excl = {str(u) for u in test_uids}
    ca = {u for u in A if u not in excl}; cb = {u for u in Bp if u not in excl}
    common = ca & cb
    mism = sum(1 for u in common if A[u] != Bp[u] or A[u] < 0)
    return {"ok": bool(common) and mism == 0, "n_common": len(common), "n_mismatch": int(mism),
            "n_only_a": len(ca - cb), "n_only_b": len(cb - ca)}


def load_pred(path, test, T, side="post", guard=None, read_scores=True, role=None):
    """Load one prediction file for a registered computation: keys sorted, labels checked against the test file
    (stop LABELS), side 'post' | 'pre' | 'all'. guard: a manifest_guard.ManifestGuard; when given, the file's
    SHA-256 and role are checked before any byte is used (stop HASH). read_scores=False uses
    np.load(mmap_mode='r') and touches rows 0, 1 and 3 only (blind check path). Returns {"k", "y", "p" (absent
    if not read), "q", "t", "li", "row", "pos", "entry_id"}."""
    entry = guard.check(path, role) if guard is not None else None
    A = np.load(path, mmap_mode=None if read_scores else "r")
    ro = np.asarray(A[0]).astype(np.int64); po = np.asarray(A[1]).astype(np.int64); y = np.asarray(A[3]).astype(np.float64)
    t = np.array([test["T"][r][p_] for r, p_ in zip(ro, po)])
    mk = {"post": t >= T, "pre": (t >= 0) & (t < T), "all": np.ones(len(t), bool)}[side]
    ro, po, y, t = ro[mk], po[mk], y[mk], t[mk]
    k = key_of(ro, po); o = np.argsort(k, kind="mergesort")
    ro, po, y, t, k = ro[o], po[o], y[o], t[o], k[o]
    qq = np.array([test["Q"][r][p_] for r, p_ in zip(ro, po)], np.int64)
    yy = np.array([test["Y"][r][p_] for r, p_ in zip(ro, po)])
    if not (yy == y).all():
        from v24_schema import stop
        stop("LABELS", f"{Path(path).name}: labels differ from the test file")
    out = {"k": k, "y": y, "q": qq, "t": t, "row": ro, "pos": po, "entry_id": entry,
           "li": np.array([test["uix"][test["uid_row"][r]] for r in ro], np.int64)}
    if read_scores:
        out["p"] = np.asarray(A[2])[mk][o].astype(np.float64)
    return out


DAY_MS = 86_400_000.0
CLOSURE_MS = 1584662400000.0           # 2020-03-20 00:00 UTC, boundary in the later segment (l.628)


def mask(name, x, ctx):
    """Boolean mask of the events of a loaded file for a mask name of MASKS; ctx carries "T", "occ" (item
    occurrences of the fold's G training rows, int64 array from item_occurrences), "closure_ms" and "day" (length
    of a day in the clock's units; None on order clocks, where the day masks raise). Undefined names raise
    KeyError; names whose definition needs inputs this function does not have (row history, tiers, familiar
    input) raise NotImplementedError and are computed by their owners."""
    if name not in MASKS:
        raise KeyError(name)
    T = ctx.get("T"); t = x["t"]; n = len(x["y"])
    post = t >= T if T is not None else np.ones(n, bool)
    if name == "post":
        return post
    if name == "pre":
        return (t >= 0) & (t < T)
    if name == "all":
        return np.ones(n, bool)
    if name in ("h4_10", "h4_100", "occ_0", "occ_1_9", "occ_10_99", "occ_100p"):
        a = ctx["occ"]; qq = x["q"].astype(np.int64); ok = (qq >= 0) & (qq < len(a))
        c = np.where(ok, a[np.where(ok, qq, 0)], 0)
        lo, hi = {"h4_10": (10, None), "h4_100": (100, None), "occ_0": (0, 0), "occ_1_9": (1, 9),
                  "occ_10_99": (10, 99), "occ_100p": (100, None)}[name]
        return post & (c >= lo) & (True if hi is None else (c <= hi))
    day = ctx.get("day", DAY_MS)
    if day is None:
        raise ValueError(f"mask {name} needs a clock with day units")
    d = (t - T) / day
    if name == "week1":
        return post & (d < 7)
    cl = ctx.get("closure_ms", CLOSURE_MS)
    if name == "seg_pre":
        return post & (t < cl)
    if name == "seg_post":
        return post & (t >= cl)
    if name == "t0_7":
        return post & (d < 7)
    if name == "t7_30":
        return post & (d >= 7) & (d < 30)
    if name == "t30p":
        return post & (d >= 30)
    if name == "t30_closure":
        return post & (d >= 30) & (t < cl)
    if name == "t30_48":
        return post & (d >= 30) & (d < 48)
    raise NotImplementedError(f"mask {name}: computed by the module that owns it")


def exposure_class(occ, items):
    """Exposure class of target items for the 3 x 3 blocks of rule 3: 0 (no occurrence), 1 (1-9), 2 (>= 10)."""
    qq = np.asarray(items, np.int64); ok = (qq >= 0) & (qq < len(occ))
    c = np.where(ok, occ[np.where(ok, qq, 0)], 0)
    return np.where(c == 0, 0, np.where(c <= 9, 1, 2)).astype(np.int64)


def blocks_point(s, y, cls, w, K=3):
    """Pure-numpy reference of the pair blocks: [K, K, 2], [i, j, 0] = weighted correctly ordered (positive class
    i, negative class j) pairs, ties 1/2; [i, j, 1] = weighted pairs. Used by the tests and for points; the
    scripts use a compiled kernel with the same definition."""
    out = np.zeros((K, K, 2))
    pos = y > 0.5
    for i in range(K):
        for j in range(K):
            sp, wp = s[pos & (cls == i)], w[pos & (cls == i)]
            sn, wn = s[~pos & (cls == j)], w[~pos & (cls == j)]
            if len(sp) == 0 or len(sn) == 0:
                continue
            o = np.argsort(sn, kind="mergesort"); sn, wn = sn[o], wn[o]; cw = np.concatenate([[0.0], np.cumsum(wn)])
            lo = np.searchsorted(sn, sp, "left"); hi = np.searchsorted(sn, sp, "right")
            out[i, j, 0] = float(np.sum(wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))))
            out[i, j, 1] = float(wp.sum() * wn.sum())
    return out


# ----------------------------------------------------------------------------------------------- fitdraws (S3)
def file_sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


class FitdrawsWriter:
    """Collects S3 entries of one run and benchmark and writes the npz and its JSON sidecar.
    add(model, arm, q, fold, seed, rdraw, mask, point_and_draws: float64[1 + B], counts: dict, entry_id,
        file_sha256, blocks=None)
    close() -> (npz_path, json_path). Refuses a second value for the same key. Keys and the sidecar's entries are
    written in sorted order; npz is written uncompressed with numpy.savez (deterministic member order)."""

    def __init__(self, out_dir, run_id, benchmark, family, B, learner_resample_sha256, test_learners_sha256):
        if family not in FAMILIES:
            raise ValueError(family)
        self.out_dir = Path(out_dir); self.run_id = run_id; self.benchmark = benchmark; self.family = family
        self.B = int(B); self.lr_sha = learner_resample_sha256; self.tl_sha = test_learners_sha256
        self.arrays = {}; self.entries = {}; self.extra = {}

    def add(self, model, arm, q, fold, seed, rdraw, mask, point_and_draws, counts, entry_id, file_sha256,
            blocks=None, blocks_K=3):
        key = fitdraws_key(self.benchmark, model, arm, q, fold, rep_id(seed, rdraw), mask)
        if key in self.arrays:
            raise ValueError(f"second value for {key}")
        v = np.asarray(point_and_draws, dtype=np.float64)
        if v.shape != (self.B + 1,):
            raise ValueError(f"{key}: shape {v.shape}, expected ({self.B + 1},)")
        self.arrays[key] = v
        if blocks is not None:
            b = np.asarray(blocks, dtype=np.float64)
            if b.shape != (self.B + 1, blocks_K, blocks_K, 2):
                raise ValueError(f"{key}: blocks shape {b.shape}")
            self.arrays[blocks_key(key, blocks_K)] = b
        ent = {"model": model, "arm": arm, "q": str(q), "fold": int(fold), "rep": rep_id(seed, rdraw), "seed": int(seed),
               "rdraw": rdraw, "mask": mask, "entry_id": entry_id, "file_sha256": file_sha256}
        for k_ in ("n_events", "n_pos", "n_neg", "n_learners"):
            ent[k_] = int(counts[k_])
        for k_, v_ in counts.items():
            if k_ not in ent:
                ent[k_] = v_
        self.entries[key] = ent
        return key

    def close(self):
        self.out_dir.mkdir(parents=True, exist_ok=True)
        npz, js = fitdraws_paths(self.out_dir, self.run_id, self.benchmark, self.family)
        with open(npz, "wb") as fh:
            np.savez(fh, **{k: self.arrays[k] for k in sorted(self.arrays)})
        side = {"schema": "S3/1", "run_id": self.run_id, "benchmark": self.benchmark, "family": self.family,
                "B": self.B, "learner_resample_sha256": self.lr_sha, "test_learners_sha256": self.tl_sha,
                "npz_sha256": file_sha256(npz), "entries": {k: self.entries[k] for k in sorted(self.entries)}}
        side.update(self.extra)
        Path(js).write_text(json.dumps(side, sort_keys=True, indent=1, allow_nan=False) + "\n", encoding="utf-8")
        return npz, js


def read_fitdraws(npz_path, json_path=None, guard=None):
    """(arrays: {key: float64[1 + B]}, sidecar: dict). Checks that the sidecar's B, family, npz hash and keys match
    the arrays. The consumer checks the files' SHA-256 against the producing run's log (derived entries, S8). guard: a
    manifest_guard.ManifestGuard (V24_MANIFEST); both files are then read through guard.read_bytes, so the bytes used
    are the bytes whose SHA-256 the guard checked (role None: derived entries carry no fit role)."""
    import io
    npz_path = Path(npz_path)
    json_path = Path(json_path) if json_path else npz_path.with_suffix(".json")
    if guard is None:
        side_raw, npz_raw = Path(json_path).read_bytes(), Path(npz_path).read_bytes()
    else:
        side_raw, npz_raw = guard.read_bytes(json_path, None)[1], guard.read_bytes(npz_path, None)[1]
    side = json.loads(side_raw.decode("utf-8"))
    if side.get("schema") != "S3/1":
        raise ValueError(f"{json_path}: not an S3 sidecar")
    if side.get("npz_sha256") and side["npz_sha256"] != hashlib.sha256(npz_raw).hexdigest():
        raise ValueError(f"{npz_path}: SHA-256 differs from its sidecar")
    with np.load(io.BytesIO(npz_raw)) as z:
        arrays = {k: z[k] for k in z.files}
    for k, v in arrays.items():
        if "|blocks" in k or "|pairs" in k:
            continue
        if k not in side["entries"]:
            raise ValueError(f"{k} has no sidecar entry")
        if v.shape != (side["B"] + 1,):
            raise ValueError(f"{k}: B differs from the sidecar")
    missing = set(side["entries"]) - set(arrays)
    if missing:
        raise ValueError(f"sidecar entries without arrays: {sorted(missing)[:3]}")
    return arrays, side


def fitdraws_from_env(run_id, benchmark, family, B, learner_resample_sha256, test_learners_sha256):
    """FitdrawsWriter when FITDRAWS_OUT is set, else None (the off path changes nothing)."""
    if not os.environ.get("FITDRAWS_OUT"):
        return None
    return FitdrawsWriter(os.environ["FITDRAWS_OUT"], run_id, benchmark, family, B, learner_resample_sha256,
                          test_learners_sha256)


def load_table_6_3(path):
    """Rows of registration/table_6_3.tsv keyed by (benchmark, q as '50'..'90'): T (float), window_start_utc,
    window_end_utc, events (int), learners (int), eligible (bool), closure, calendar_mark, clock, post_T_scored,
    models_with_G_by_design (list, 'probe' mapped to 'ours'), note."""
    import csv
    out = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            qk = f"{int(round(float(r['q']) * 100)):02d}"
            ms = [m.strip() for m in (r.get("models_with_G_by_design") or "").split(",") if m.strip()]
            out[(r["benchmark"], qk)] = {
                "T": float(r["T"]) if r["T"] not in ("", None) else None,
                "window_start_utc": r["window_start_utc"], "window_end_utc": r["window_end_utc"],
                "events": int(r["events"]) if r["events"] else None, "learners": int(r["learners"]) if r["learners"] else None,
                "eligible": r["eligible"].strip().lower() == "yes", "closure": r.get("closure", ""),
                "calendar_mark": r.get("calendar_mark", ""), "clock": r.get("clock", ""),
                "post_T_scored": int(r["post_T_scored"]) if r.get("post_T_scored") else None,
                "models_with_G_by_design": ["ours" if m == "probe" else m for m in ms], "note": r.get("note", "")}
    return out
