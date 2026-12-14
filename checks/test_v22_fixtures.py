"""Synthetic-fixture tests of the addendum v2.2 analysis code (gt_analyze3.py, p1_rank_horizon.py, h5_pool.py,
pykt_fidelity.py, make_school_map.py).

Builds a small fake kit (100 test learners, 2 folds, cut-offs q = 50, ..., 90) and runs the real scripts on it. The
prediction files are designed so that each v2.2 statistic has a value known in advance (perfect or constant predictions)
or one that an independent implementation recomputes (weighted AUC by sorting or by brute force over pairs, learner,
item and school weights regenerated from the scripts' seeds). No real data or result is read.

Checks
  (a) EXTRA_DS adds a benchmark; without it the list is unchanged.
  (b) H4: S-G on items seen >= 10 times in the fold's G training rows (one mask per fold) is exactly 50 points with the
      interval [50, 50] for a model that is perfect on those items under S and constant under G; per-fold event counts;
      the point value for a random model; the interval for Best-LR+ recomputed. H4_UNSEEN: the same on unseen items.
  (c) H5: the first-7-day window (events, learners, the 2,000/50 rule, S-G and its interval); one learner resample shared
      by all cut-offs; the event-weighted pooled gap and its interval; decomposition pooled over q = 0.6-0.8 only;
      H5_SHARED_S draws the S replicates once for every cut-off, and h5_pool.py refuses to mix the two kinds of run.
  (d) H6: paired differences and intervals recomputed independently; a designed flip; the flip rule. RANK_PAIR_MASK,
      RANK_PAIR_STRATA and RANK_PAIR_FOLDBOOT recomputed; SEGMENTS (closure date, first week, 0-7 / 7-30 / 30+ days):
      counts, S-G, S-PG and PG-G gaps, pairs, tau.
  (e) ASSERT_KEYS stops both scripts when one model scores one event fewer, and p1_rank_horizon.py when a model's label
      differs from the test file (without ASSERT_KEYS that model is dropped and the run completes).
  (f) D = (M-G) - (S-M) uses one draw of M in both parts: with S perfect and G constant, D = 2 (M-G) - 50 holds draw by
      draw, so its interval is exactly 2 x the later-time interval - 50.
  (g) BESTLR reads Best-LR+ as a model after every v2.1 model; RETUNED reads only the selected configuration of each
      arm; H4_DECOMP keeps one draw of R in both parts; WITHIN_ITEM recomputed by brute force over pairs; CLUSTER_CI
      (learner x item, school) recomputed.
  (h) pykt_fidelity.py: five-fold mean AUC on all events, the 1.5-point mark; make_school_map.py: the two raw formats.
  Off: with no switch set, the new scripts print and write byte-identical output to the version 2.1 scripts, and the
      switches leave the v2.1 statistics unchanged.

python test_v22_fixtures.py <workdir> --gt NEW --rk NEW --gt-old OLD --rk-old OLD --pool h5_pool.py --sg <wauc module>
       [--fid pykt_fidelity.py] [--sm make_school_map.py] [--py python] [--isolated] [--B 200] [--B22 200] [--CLB 100]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("workdir"); ap.add_argument("--gt", required=True); ap.add_argument("--rk", required=True)
ap.add_argument("--gt-old", required=True); ap.add_argument("--rk-old", required=True); ap.add_argument("--pool", required=True)
ap.add_argument("--sg", required=True); ap.add_argument("--py", default=sys.executable); ap.add_argument("--isolated", action="store_true")
ap.add_argument("--fid", default=""); ap.add_argument("--sm", default="")
ap.add_argument("--B", type=int, default=200); ap.add_argument("--B22", type=int, default=200); ap.add_argument("--CLB", type=int, default=100)
a = ap.parse_args()

WD = Path(a.workdir).resolve()
if WD.exists():
    shutil.rmtree(WD)
KIT, SC = WD / "kit", WD / "scripts"
for d in (SC, KIT / "ours"):
    d.mkdir(parents=True)
SCR = {}
for key, src, name in (("gt", a.gt, "gt_analyze3.py"), ("rk", a.rk, "p1_rank_horizon.py"), ("pool", a.pool, "h5_pool.py")):
    (SC / "new").mkdir(exist_ok=True); shutil.copy(src, SC / "new" / name); SCR[key] = SC / "new" / name
for key, src, name in (("gt_old", a.gt_old, "gt_analyze3.py"), ("rk_old", a.rk_old, "p1_rank_horizon.py")):
    (SC / "old").mkdir(exist_ok=True); shutil.copy(src, SC / "old" / name); SCR[key] = SC / "old" / name
for key, src, name in (("fid", a.fid, "pykt_fidelity.py"), ("sm", a.sm, "make_school_map.py")):
    if src:
        shutil.copy(src, SC / "new" / name); SCR[key] = SC / "new" / name
for d in (SC / "new", SC / "old", KIT / "ours"):
    shutil.copy(a.sg, d / Path(a.sg).name)
if a.fid and not (SC / "new" / "kt_eval_common.py").exists():
    shutil.copy(a.sg, SC / "new" / "kt_eval_common.py")          # pykt_fidelity.py imports the released module name
print("scripts under test (SHA-256):")
for k, p in SCR.items():
    print(f"  {k:7s} {hashlib.sha256(p.read_bytes()).hexdigest()}")

# ------------------------------------------------------------------ fixture data
DAYMS = 86400000; BASE = 1_500_000_000_000; N = 100; LROW = 200; NITEM = 45          # items 40-44 never occur in training rows
TQ = {"50": 50, "60": 60, "70": 70, "80": 80, "90": 97}           # cut-off day per q (q = 90 leaves a 3-day window)
CLOSURE = BASE + 85 * DAYMS                                        # stands in for 2020-03-20 (CLOSURE_MS)
rng = np.random.default_rng(12345)
rows = []                                                          # (uid, t, q, y) per row of at most 200 positions
for i in range(N):
    n_i = 380 if 90 <= i <= 96 else 400
    if i >= 97:                                                    # three learners with no event before day 71
        t = BASE + 71 * DAYMS + ((np.arange(n_i) + 0.5) * 29 * DAYMS / 400).astype(np.int64) + i * 1000
    else:
        t = BASE + ((np.arange(n_i) + 0.5) * DAYMS / 4).astype(np.int64) + i * 1000
    qi = np.empty(n_i, np.int64); qi[0] = rng.integers(0, NITEM)
    for j in range(1, n_i):
        qi[j] = qi[j - 1] if rng.random() < 0.45 else rng.integers(0, NITEM)
    if i in (0, 97, 98):                                           # immediate repeat across the row boundary
        qi[200] = qi[199]
    if i == 99:
        qi[200] = (qi[199] + 1) % NITEM
    yi = (rng.random(n_i) < 0.6).astype(np.int64)
    for s in range(0, n_i, LROW):
        rows.append((5000 + i, t[s:s + LROW], qi[s:s + LROW], yi[s:s + LROW]))
NR = len(rows)
TT = np.full((NR, LROW), -1, np.int64); QQ = np.full((NR, LROW), -1, np.int64); YY = np.full((NR, LROW), -1, np.int64)
UID = np.array([r[0] for r in rows])
for r, (u, t, qi, yi) in enumerate(rows):
    TT[r, :len(t)] = t; QQ[r, :len(qi)] = qi; YY[r, :len(yi)] = yi
ul = np.unique(UID); uix = {u: i for i, u in enumerate(ul)}


def seq(v):
    return ",".join(str(int(x)) for x in v)


def train_rows():
    out = []
    for f in range(5):
        it = list(range(20)) * 3                                   # items 0-19: 12 occurrences outside any fold -> seen
        if f == 0:
            it += list(range(20, 30)) + list(range(30, 35)) * 10    # 30-34: seen only when fold 0 is in training (fold 1)
        if f == 2:
            it += list(range(35, 40)) * 3
        out.append({"fold": f, "questions": seq(it)})
    return pd.DataFrame(out)


SEEN = {0: set(range(20)), 1: set(range(20)) | set(range(30, 35))}
OCC = {0: {**{k: 12 for k in range(20)}, **{k: 3 for k in range(35, 40)}},
       1: {**{k: 12 for k in range(20)}, **{k: 1 for k in range(20, 30)}, **{k: 10 for k in range(30, 35)}, **{k: 3 for k in range(35, 40)}}}
ri, pi_ = np.nonzero(QQ >= 0)                                      # every valid position is scored
ORD = np.argsort(ri * 1000 + pi_, kind="mergesort"); ri, pi_ = ri[ORD], pi_[ORD]

MODELS = {   # model -> {file suffix: kind}; seeds per model below
    "ours": {"": "r1.5", "_gt70": "r0.8", "_gt50": "r0.7", "_gt60": "r0.75", "_gt80": "r0.85", "_gt90": "r0.9", "_r60": "r1.0",
             "_r70": "r1.1", "_r70b": "r1.2", "_r70c": "r1.0", "_r80": "r1.05", "_pg70u": "r0.9", "_p70": "r1.3"},
    "akt": {"": "perfect_seen", "_gt70": "const", "_gt50": "r0.7", "_gt60": "r0.7", "_gt80": "r0.7", "_gt90": "r0.7",
            "_r70": "r1.0", "_r70b": "r1.0", "_r70c": "r1.0", "_pg70u": "r0.9"},
    "qdkt": {"": "perfect", "_gt70": "const", "_gt50": "r0.6", "_gt60": "r0.6", "_gt80": "r0.6", "_gt90": "r0.6", "_r70": "r1.2",
             "_r70b": "r0.6", "_r70c": "r0.9", "_lp70": "r1.0", "_p70": "r0.8", "_pg70u": "const"},
    "simplekt": {"": "r1.2", "_gt70": "r0.9", "_r70": "r1.0", "_r70b": "r1.0", "_r70c": "r1.0", "_pg70u": "r0.95"},
    "sparsekt": {"": "r1.15", "_gt70": "r0.85", "_r70": "r1.0", "_r70b": "r1.0", "_r70c": "r1.0", "_pg70u": "r1.0"},
    "bestlrplus": {"": "r1.0", "_gt70": "r0.8", "_r70": "r0.9", "_pg70u": "perfect"},
    "qdktb": {"": "r1.1", "_gt70": "r0.8", "_r70": "r0.9", "_r70b": "r0.9", "_r70c": "r0.9"},
    "sakt": {"": "r1.2", "_gt70": "r0.9", "_r70": "r1.0", "_r70b": "r1.0", "_r70c": "r1.0", "_pg70u": "r0.95"},
    "dkt": {"": "r1.1", "_gt70": "r0.9", "_r70": "r1.0", "_r70b": "r1.0", "_r70c": "r1.0", "_pg70u": "r0.9"},
}
SEEDS = {"akt": ["", "_s1"]}
post70 = TT[ri, pi_] >= BASE + TQ["70"] * DAYMS
DROP = int(np.nonzero(post70 & (ri == 11))[0][5])                 # the event that model "sakt" does not score
FLIP = int(np.nonzero(post70 & (ri == 13))[0][3])                 # the event whose label model "dkt" gets wrong


def kind_p(kind, y, it, f, g):
    if kind == "const":
        return np.full(len(y), 0.5)
    if kind == "perfect":
        return 0.25 + 0.5 * y + 0.01 * g.random(len(y))
    if kind == "perfect_seen":
        z = 1.0 * (2 * y - 1) + g.normal(size=len(y)); p = 1 / (1 + np.exp(-z))
        sm = np.isin(it, list(SEEN[f])); p[sm] = 0.25 + 0.5 * y[sm] + 0.01 * g.random(int(sm.sum()))
        return p
    z = float(kind[1:]) * (2 * y - 1) + g.normal(size=len(y))
    p = 1 / (1 + np.exp(-z))
    return np.round(p, 2) if kind.endswith("5") else p                # some models with tied scores


def pred_array(m, suf, st, f):
    g = np.random.default_rng(zlib.crc32(f"{m}|{suf}|{st}|{f}".encode()))
    y = YY[ri, pi_].astype(np.float64); it = QQ[ri, pi_]
    A = np.stack([ri.astype(np.float64), pi_.astype(np.float64), kind_p(MODELS.get(m, {}).get(suf, "r1.0") if m in MODELS else "r1.0", y, it, f, g), y])
    return A


def write_ds(ds):
    data = KIT / "pykt-toolkit" / "data"
    for q, d in TQ.items():
        dd = data / f"{ds}_gt{q}"; dd.mkdir(parents=True, exist_ok=True)
        json.dump({"T": float(BASE + d * DAYMS)}, open(dd / "gt_info.json", "w"))
        train_rows().to_csv(dd / "train_valid_sequences_quelevel.csv", index=False)
    src = KIT / "ours_data" / ds; src.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"fold": -1, "uid": UID, "questions": [seq(v) for v in QQ], "concepts": [seq(v) for v in QQ],
                  "responses": [seq(v) for v in YY], "timestamps": [seq(v) for v in TT]}).to_csv(src / "test_sequences_quelevel.csv", index=False)
    R = KIT / "ours_results"
    for m, arms in MODELS.items():
        for suf, kind in arms.items():
            for st in SEEDS.get(m, [""]):
                for f in (0, 1):
                    if m == "ours":
                        p_ = (R / "strict" / f"{ds}_question_s_full_test_fold{f}.npy") if suf == "" else (R / "gt" / f"{ds}{suf}_question_s_full_test_fold{f}.npy")
                    elif m == "bestlrplus":
                        p_ = R / "gt_bestlr" / f"{ds}{suf}_question_bestlrplus_test_fold{f}.npy"
                    else:
                        p_ = R / "gt" / "plugin_pred" / f"{ds}{suf}_{m}_none{st}_test_fold{f}.npy"
                    p_.parent.mkdir(parents=True, exist_ok=True)
                    A = pred_array(m, suf, st, f)
                    if m == "sakt":
                        A = np.delete(A, DROP, axis=1)
                    if m == "dkt":
                        A[3, FLIP] = 1 - A[3, FLIP]
                    np.save(p_, A)


for ds in ("ednet", "fx"):
    write_ds(ds)
# runs retuned after v1 (RETUNED): the selected configuration per benchmark and arm, plus a decoy that must not be read
TUNE = KIT / "ours_results" / "p1n" / "tune"; (TUNE / "plugin_pred").mkdir(parents=True)
json.dump({"fx|akt": {"tag": "_tune_a"}, "fx_gt70|akt": {"tag": "_tune_b"}, "fx|simplekt": {"tag": "_tune_c"}}, open(TUNE / "selection.json", "w"))
RT_FILES = {("akt", "", "_tune_a"): "r1.4", ("akt", "_gt70", "_tune_b"): "r0.7", ("simplekt", "", "_tune_c"): "r1.0"}
for (m, suf, tag), kind in RT_FILES.items():
    for st in (["", "_s1"] if m == "akt" else [""]):
        for f in (0, 1):
            g = np.random.default_rng(zlib.crc32(f"rt|{m}|{suf}|{st}|{f}".encode())); y = YY[ri, pi_].astype(np.float64)
            np.save(TUNE / "plugin_pred" / f"fx{suf}_{m}_none{tag}{st}_test_fold{f}.npy",
                    np.stack([ri.astype(np.float64), pi_.astype(np.float64), kind_p(kind, y, QQ[ri, pi_], f, g), y]))
for f in (0, 1):                                                   # decoy: an r70 file with the std tag is not a selected arm
    np.save(TUNE / "plugin_pred" / f"fx_r70_akt_none_tune_a_test_fold{f}.npy", pred_array("akt", "_r70", "", f))
# school map: learners 5000-5096 in ten schools, 5097-5099 without a school
SMAP = WD / "school_map.csv"
pd.DataFrame([("fx", str(u), f"s{(u - 5000) % 10}") for u in ul if u < 5097], columns=["dataset", "uid", "school"]).to_csv(SMAP, index=False)
print(f"fixture: {N} learners, {NR} rows, {len(ri)} scored positions, cut-off days {TQ}")


# ------------------------------------------------------------------ independent reference computations
def wauc_ref(s, y, w):
    o = np.argsort(s, kind="mergesort"); s, y, w = s[o], y[o], w[o]
    u, idx = np.unique(s, return_inverse=True)
    wp = np.bincount(idx, weights=w * (y > 0.5), minlength=len(u)); wn = np.bincount(idx, weights=w * (y <= 0.5), minlength=len(u))
    P, Q = wp.sum(), wn.sum()
    return float(np.sum(wp * (np.cumsum(wn) - wn + 0.5 * wn)) / (P * Q)) if P > 0 and Q > 0 else np.nan


def wi_ref(s, it, y, w):
    """within-item AUC by brute force over every correct / incorrect pair of the same item"""
    num = den = 0.0
    for v in np.unique(it):
        m_ = it == v; sp, wp = s[m_ & (y > 0.5)], w[m_ & (y > 0.5)]; sn, wn = s[m_ & (y <= 0.5)], w[m_ & (y <= 0.5)]
        if len(sp) and len(sn):
            ww = np.outer(wp, wn)
            num += float((ww * ((sp[:, None] > sn[None, :]) + 0.5 * (sp[:, None] == sn[None, :]))).sum()); den += float(ww.sum())
    return num / den if den > 0 else np.nan


def W_of(seed, B):
    return np.random.default_rng(seed).multinomial(len(ul), np.full(len(ul), 1.0 / len(ul)), size=B).astype(np.int32)


def rng_for(*parts):                                               # the scripts' per-statistic, per-model streams
    return np.random.default_rng([2026, 22] + [zlib.crc32(str(p).encode()) for p in parts])


def ref_load(path, q):
    A = np.load(path); ro, po = A[0].astype(np.int64), A[1].astype(np.int64)
    mk = TT[ro, po] >= BASE + TQ[q] * DAYMS; ro, po, p, y = ro[mk], po[mk], A[2][mk], A[3][mk]
    o = np.argsort(ro * 1000 + po); ro, po, p, y = ro[o], po[o], p[o], y[o]
    return {"ro": ro, "po": po, "p": p, "y": y, "li": np.array([uix[UID[r]] for r in ro]), "it": QQ[ro, po], "t": TT[ro, po] - (BASE + TQ[q] * DAYMS)}


def fpath(ds, m, suf, f, st=""):
    R = KIT / "ours_results"
    if m == "ours":
        return (R / "strict" / f"{ds}_question_s_full_test_fold{f}.npy") if suf == "" else (R / "gt" / f"{ds}{suf}_question_s_full_test_fold{f}.npy")
    if m == "bestlrplus":
        return R / "gt_bestlr" / f"{ds}{suf}_question_bestlrplus_test_fold{f}.npy"
    return R / "gt" / "plugin_pred" / f"{ds}{suf}_{m}_none{st}_test_fold{f}.npy"


def occ(f, it):
    return np.array([OCC[f].get(int(v), 0) for v in it])


def pct(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]


SWITCHES = ("EXTRA_DS", "ONLY_DS", "ASSERT_KEYS", "H4", "H4_MIN", "H4_UNSEEN", "DECOMP_CI", "EXTRA_ARMS", "OUT_SUFFIX", "BESTLR", "RETUNED",
            "WITHIN_ITEM", "CLUSTER_CI", "CL_B", "SCHOOL_MAP", "RANK_PAIR_CI", "RANK_PAIR_MODELS", "RANK_PAIR_MASK", "RANK_PAIR_STRATA",
            "RANK_PAIR_FOLDBOOT", "SEGMENTS", "CLOSURE_MS", "H5", "H5_ONLY", "H5_SHARED_S", "FIRST_ATTEMPT", "HORIZON_ALL", "NAN_SAFE_CI",
            "CELL_RULE", "V22_B", "EXTRA_MODELS", "GT_SEEDS", "RANK_REQUIRE", "RANK_REQUIRE_ARMS", "FREEZE_BEFORE", "KIT")


def run(script, q, B, env_extra, expect_ok=True, args=None):
    env = {k: v for k, v in os.environ.items() if k not in SWITCHES}
    env.update(env_extra)
    cmd = [a.py] + (["-I"] if a.isolated else []) + [str(SCR[script])] + (args if args is not None else [str(KIT), q, str(B)])
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if expect_ok and r.returncode != 0:
        print(r.stdout[-3000:], r.stderr[-3000:])
        raise SystemExit(f"run failed: {script} {env_extra}")
    return r


RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


def close(x, y, tol=1e-7):
    if isinstance(x, (list, tuple)):
        return len(x) == len(y) and all(close(u, v, tol) for u, v in zip(x, y))
    return x is not None and y is not None and abs(float(x) - float(y)) <= tol


GOUT = KIT / "ours_results" / "gt"; POUT = KIT / "ours_results" / "p1n"

# ------------------------------------------------------------------ switches off: byte identity with version 2.1
print("\n[off] version 2.1 vs version 2.2 with no switch set (q=70)")
r_old = run("gt_old", "70", a.B, {}); shutil.move(GOUT / "gt_paired3_q70.json", GOUT / "off_old.json")
r_new = run("gt", "70", a.B, {}); shutil.move(GOUT / "gt_paired3_q70.json", GOUT / "off_new.json")
check("gt_analyze3: stdout identical", r_old.stdout == r_new.stdout, f"{len(r_new.stdout)} bytes")
check("gt_analyze3: JSON byte-identical", (GOUT / "off_old.json").read_bytes() == (GOUT / "off_new.json").read_bytes())
check("gt_analyze3: no fx without EXTRA_DS", list(json.load(open(GOUT / "off_new.json"))) == ["ednet"])
r_old = run("rk_old", "70", a.B, {}); shutil.move(POUT / "p1_rank_horizon_q70.json", POUT / "off_old.json")
r_new = run("rk", "70", a.B, {}); shutil.move(POUT / "p1_rank_horizon_q70.json", POUT / "off_new.json")
check("p1_rank_horizon: stdout identical", r_old.stdout == r_new.stdout, f"{len(r_new.stdout)} bytes")
check("p1_rank_horizon: JSON byte-identical", (POUT / "off_old.json").read_bytes() == (POUT / "off_new.json").read_bytes())
check("p1_rank_horizon: no H5 files without H5", not list(POUT.glob("h5_*")))
OFF_GT = json.load(open(GOUT / "off_new.json")); OFF_RK = json.load(open(POUT / "off_new.json"))

# ------------------------------------------------------------------ gt_analyze3 with the switches on
GSW = {"EXTRA_DS": "fx", "H4": "1", "DECOMP_CI": "r,lp,p", "EXTRA_ARMS": "lp:_lp{q}", "ASSERT_KEYS": "1", "OUT_SUFFIX": "_A", "BESTLR": "1",
       "RETUNED": str(TUNE / "selection.json"), "H4_UNSEEN": "1", "H4_DECOMP": "1", "WITHIN_ITEM": "1", "CLUSTER_CI": "item,school", "CL_B": str(a.CLB),
       "SCHOOL_MAP": str(SMAP)}
print("\n[gt] " + " ".join(f"{k}={v}" for k, v in GSW.items() if k not in ("RETUNED", "SCHOOL_MAP")))
r = run("gt", "70", a.B, GSW)
JA = json.load(open(GOUT / "gt_paired3_q70_A.json"))
check("(a) EXTRA_DS: fx analysed next to the listed benchmark", list(JA) == ["ednet", "fx"])
check("v2.1 contrasts unchanged by the switches", all(JA["ednet"]["models"][m]["contrasts"] == OFF_GT["ednet"]["models"][m]["contrasts"]
                                                       for m in OFF_GT["ednet"]["models"]))
check("fx and ednet (same data) give the same contrasts", all(JA["fx"]["models"][m]["contrasts"] == JA["ednet"]["models"][m]["contrasts"]
                                                               for m in JA["ednet"]["models"]))
h = JA["fx"]["models"]["akt"]["h4_seen"]
check("(b) H4 exact: perfect-on-seen S vs constant G = +50.00 [50, 50]", close(h["value"], 50) and close(h["ci"], [50, 50]) and h["boot_nan"] == 0,
      f"{h['value']:.6f} {h['ci']}")
nref = [int(np.isin(ref_load(fpath("fx", "akt", "_gt70", f), "70")["it"], list(SEEN[f])).sum()) for f in (0, 1)]
sref = [nref[f] / len(ref_load(fpath("fx", "akt", "_gt70", f), "70")["it"]) for f in (0, 1)]
check("(b) H4 mask per fold: event counts", h["n_events"] == nref and nref[0] != nref[1], f"{h['n_events']} vs {nref}")
check("(b) H4 share of events", close(h["share_of_events"], np.mean(sref)), f"{h['share_of_events']:.6f}")
vals = {}
for arm, suf in (("std", ""), ("gt", "_gt70")):
    v = []
    for f in (0, 1):
        x = ref_load(fpath("fx", "simplekt", suf, f), "70"); s = np.isin(x["it"], list(SEEN[f]))
        v.append(wauc_ref(x["p"][s], x["y"][s], np.ones(int(s.sum()))))
    vals[arm] = np.mean(v)
hs = JA["fx"]["models"]["simplekt"]["h4_seen"]
check("(b) H4 point for a random model recomputed", close(hs["value"], 100 * (vals["std"] - vals["gt"])), f"{hs['value']:.6f}")
for M, sufs in (("r", ["_r70", "_r70b", "_r70c"]), ("lp", ["_lp70"]), ("p", ["_p70"])):
    d = JA["fx"]["models"]["qdkt"]["decomposition"][M]
    mref = np.mean([wauc_ref(x["p"], x["y"], np.ones(len(x["y"]))) for f in (0, 1) for s_ in sufs for x in [ref_load(fpath("fx", "qdkt", s_, f), "70")]])
    ok = (close(d["later_time"], 100 * (mref - 0.5)) and close(d["less_data"], 100 * (1 - mref)) and close(d["D"], 2 * d["later_time"] - 50)
          and close(d["D_ci"], [2 * d["later_time_ci"][0] - 50, 2 * d["later_time_ci"][1] - 50], 1e-6)
          and close(d["less_data_ci"], [50 - d["later_time_ci"][1], 50 - d["later_time_ci"][0]], 1e-6))
    check(f"(f) decomposition with {M}: one draw of {M} in both parts (D = 2 later - 50 draw by draw)", ok,
          f"later {d['later_time']:.4f} {d['later_time_ci']}, D {d['D']:.4f} {d['D_ci']}")
d = JA["fx"]["models"]["qdkt"]["decomposition"]["r"]
check("(f) the R draws differ, so the identity is informative", d["later_time_ci"][1] - d["later_time_ci"][0] > 0.5, f"{d['later_time_ci']}")
check("(f) no decomposition for an arm a model lacks", JA["fx"]["models"]["simplekt"]["decomposition"]["lp"] is None)
WG = W_of(2026, a.B)                                               # gt_analyze3's learner weights


def two_level_ref(ds, q, arms, sel, W, rng_):
    """the scripts' two-level bootstrap for one model: arms = [(arm, [file paths in the scripts' order])], replicate draws
    taken from the model's own stream in the scripts' order; sel(path, x) chooses the events"""
    out = {}
    for arm, paths in arms:
        pts, bvs = [], []
        for path in paths:
            x = ref_load(path, q); s_ = sel(path, x)
            pts.append(wauc_ref(x["p"][s_], x["y"][s_], np.ones(int(s_.sum()))))
            bvs.append([wauc_ref(x["p"][s_], x["y"][s_], W[b][x["li"][s_]].astype(float)) for b in range(len(W))])
        bv = np.array(bvs); pick = rng_.integers(0, len(paths), size=(len(W), len(paths)))
        out[arm] = (float(np.mean(pts)), bv[pick, np.arange(len(W))[:, None]].mean(1))
    return out


# (g) Best-LR+ (BESTLR) after every v2.1 model, in every statistic
fold_of = lambda path: int(str(path)[-5])                          # noqa: E731
mods_fx = list(JA["fx"]["models"])
check("(g) BESTLR: Best-LR+ read after every v2.1 model", "bestlrplus" in mods_fx and mods_fx.index("bestlrplus") > mods_fx.index("qdkt")
      and "bestlrplus" not in OFF_GT["ednet"]["models"], f"order {mods_fx}")
hb = JA["fx"]["models"]["bestlrplus"]["h4_seen"]
ref = two_level_ref("fx", "70", [("std", [fpath("fx", "bestlrplus", "", f) for f in (0, 1)]), ("gt", [fpath("fx", "bestlrplus", "_gt70", f) for f in (0, 1)])],
                    lambda pth, x: np.isin(x["it"], list(SEEN[fold_of(pth)])), WG, rng_for("fx", "h4", 10, "bestlrplus"))
check("(g) BESTLR: H4 point and interval of Best-LR+ recomputed", close(hb["value"], 100 * (ref["std"][0] - ref["gt"][0]))
      and close(hb["ci"], pct(100 * (ref["std"][1] - ref["gt"][1])), 1e-6), f"{hb['value']:.4f} {hb['ci']}")
check("(g) BESTLR: Best-LR+ in the H3 contrasts and the decomposition", {"std-gt", "std-r", "r-gt"} <= set(JA["fx"]["models"]["bestlrplus"]["contrasts"])
      and JA["fx"]["models"]["bestlrplus"]["decomposition"]["r"] is not None)
# RETUNED
rt = JA["fx"]["models"].get("akt_rt", {})
rv = {}
for arm, suf, tag in (("std", "", "_tune_a"), ("gt", "_gt70", "_tune_b")):
    rv[arm] = np.mean([wauc_ref(x["p"], x["y"], np.ones(len(x["y"]))) for f in (0, 1) for st in ("", "_s1")
                       for x in [ref_load(TUNE / "plugin_pred" / f"fx{suf}_akt_none{tag}{st}_test_fold{f}.npy", "70")]])
check("(g) RETUNED: akt_rt reads only the selected std and gt runs (seeds included), not the decoy", set(rt.get("arms", {})) == {"std", "gt"}
      and rt["arms"]["std"]["replicates"] == 4 and set(rt.get("contrasts", {})) == {"std-gt"}
      and close(rt["contrasts"]["std-gt"]["value"], 100 * (rv["std"] - rv["gt"])), f"{rt.get('contrasts')}")
check("(g) RETUNED: simplekt_rt has S only, so no gap", set(JA["fx"]["models"].get("simplekt_rt", {}).get("arms", {})) == {"std"}
      and not JA["fx"]["models"]["simplekt_rt"]["contrasts"] and "akt_rt" not in JA["ednet"]["models"])
# H4_UNSEEN
hu = JA["fx"]["models"]["simplekt"]["h4_unseen"]
nu = [int((occ(f, ref_load(fpath("fx", "simplekt", "_gt70", f), "70")["it"]) == 0).sum()) for f in (0, 1)]
vu = {}
for arm, suf in (("std", ""), ("gt", "_gt70")):
    vu[arm] = np.mean([wauc_ref(x["p"][occ(f, x["it"]) == 0], x["y"][occ(f, x["it"]) == 0], np.ones(int((occ(f, x["it"]) == 0).sum())))
                       for f in (0, 1) for x in [ref_load(fpath("fx", "simplekt", suf, f), "70")]])
check("(b) H4_UNSEEN: event counts per fold and S-G on unseen items recomputed", hu["n_events"] == nu and min(nu) > 0 and hu["statistic"] == "h4_unseen"
      and close(hu["value"], 100 * (vu["std"] - vu["gt"])), f"{hu['n_events']} vs {nu}, {hu['value']:.4f}")
# H4_DECOMP: with S perfect and G constant on the seen items, D = 2 (R-G) - 50 draw by draw
dh = JA["fx"]["models"]["qdkt"]["h4_decomposition"]
rseen = np.mean([wauc_ref(x["p"][np.isin(x["it"], list(SEEN[f]))], x["y"][np.isin(x["it"], list(SEEN[f]))], np.ones(int(np.isin(x["it"], list(SEEN[f])).sum())))
                 for f in (0, 1) for s_ in ("_r70", "_r70b", "_r70c") for x in [ref_load(fpath("fx", "qdkt", s_, f), "70")]])
check("(g) H4_DECOMP: later-time part on the seen items recomputed, one draw of R in both parts", close(dh["later_time"], 100 * (rseen - 0.5))
      and close(dh["D_ci"], [2 * dh["later_time_ci"][0] - 50, 2 * dh["later_time_ci"][1] - 50], 1e-6), f"later {dh['later_time']:.4f}, D {dh['D_ci']}")
# WITHIN_ITEM
wi = JA["fx"]["models"]["simplekt"]["within_item"]
wv, wb = {}, {}
for arm, suf in (("std", ""), ("gt", "_gt70")):
    pts, bvs = [], []
    for f in (0, 1):
        x = ref_load(fpath("fx", "simplekt", suf, f), "70")
        pts.append(wi_ref(x["p"], x["it"], x["y"], np.ones(len(x["y"]))))
        bvs.append([wi_ref(x["p"], x["it"], x["y"], WG[b][x["li"]].astype(float)) for b in range(a.B)])
    wv[arm] = (np.mean(pts), np.array(bvs))
rng_ = rng_for("fx", "within_item", "simplekt"); vecs = {}
for arm in ("std", "gt"):
    pick = rng_.integers(0, 2, size=(a.B, 2)); vecs[arm] = wv[arm][1][pick, np.arange(a.B)[:, None]].mean(1)
check("(g) WITHIN_ITEM: point (brute force over pairs) and interval recomputed", close(wi["value"], 100 * (wv["std"][0] - wv["gt"][0]), 1e-6)
      and close(wi["ci"], pct(100 * (vecs["std"] - vecs["gt"])), 1e-6), f"{wi['value']:.4f} {wi['ci']}")
qk = JA["fx"]["models"]["qdkt"]["within_item"]
check("(g) WITHIN_ITEM: a perfect S scores 100 within items", close(qk["std"], 100.0), f"{qk['std']:.4f}")
# CLUSTER_CI
items70 = np.unique(QQ[(QQ >= 0) & (TT >= BASE + TQ["70"] * DAYMS)])
WL = W_of([2026, 23], a.CLB); WI = np.random.default_rng([2026, 24]).multinomial(len(items70), np.full(len(items70), 1.0 / len(items70)), size=a.CLB)
lab = [f"s{(u - 5000) % 10}" if u < 5097 else f"none:{u}" for u in ul]; sl, sidx = np.unique(lab, return_inverse=True)
WSL = np.random.default_rng([2026, 25]).multinomial(len(sl), np.full(len(sl), 1.0 / len(sl)), size=a.CLB)[:, sidx]
cj = JA["fx"]["models"]["simplekt"]["clustered"]
for kind in ("item", "school"):
    bv = {}
    for arm, suf in (("std", ""), ("gt", "_gt70")):
        rows_ = []
        for f in (0, 1):
            x = ref_load(fpath("fx", "simplekt", suf, f), "70"); ii = np.searchsorted(items70, x["it"])
            w_ = (lambda b: WL[b][x["li"]] * WI[b][ii]) if kind == "item" else (lambda b: WSL[b][x["li"]])
            rows_.append([wauc_ref(x["p"], x["y"], w_(b).astype(float)) for b in range(a.CLB)])
        bv[arm] = np.array(rows_)
    rng_ = rng_for("fx", "cluster", kind, "std-gt", "simplekt"); vecs = {}
    for arm in ("std", "gt"):
        pick = rng_.integers(0, 2, size=(a.CLB, 2)); vecs[arm] = bv[arm][pick, np.arange(a.CLB)[:, None]].mean(1)
    check(f"(g) CLUSTER_CI={kind}: S-G interval recomputed", close(cj[kind]["std-gt"]["ci"], pct(100 * (vecs["std"] - vecs["gt"])), 1e-6),
          f"{cj[kind]['std-gt']['ci']}")
check("(g) CLUSTER_CI: every registered contrast and the H4 statistic, school counts", set(cj["item"]) >= {"std-gt", "std-pgu", "std-r", "r-gt", "D_r", "h4_seen"}
      and cj["school_info"] == {"schools": 10, "learners_without_school": 3, "test_learners": 100} and JA["ednet"]["models"]["simplekt"]["clustered"]["school"] is None,
      f"{cj.get('school_info')}")
r = run("gt", "70", a.B, {"EXTRA_DS": "fx", "ONLY_DS": "fx", "OUT_SUFFIX": "_O"})
check("ONLY_DS: only the named benchmark", list(json.load(open(GOUT / "gt_paired3_q70_O.json"))) == ["fx"])

print("\n[gt] ASSERT_KEYS with a model that scores one event fewer")
r = run("gt", "70", a.B, {"EXTRA_DS": "fx", "EXTRA_MODELS": "sakt", "ASSERT_KEYS": "1", "OUT_SUFFIX": "_D"}, expect_ok=False)
check("(e) gt_analyze3 stops", r.returncode != 0 and "scores other events" in (r.stdout + r.stderr), ((r.stdout + r.stderr).strip().splitlines() or [""])[-1][:160])
r = run("gt", "70", a.B, {"EXTRA_DS": "fx", "EXTRA_MODELS": "sakt", "OUT_SUFFIX": "_D2"}, expect_ok=False)
check("(e) gt_analyze3 without ASSERT_KEYS completes", r.returncode == 0 and "sakt" in json.load(open(GOUT / "gt_paired3_q70_D2.json"))["fx"]["models"])

# ------------------------------------------------------------------ p1_rank_horizon with the switches on
RSW = {"EXTRA_DS": "fx", "RANK_PAIR_CI": "pg", "H5": "1", "FIRST_ATTEMPT": "1", "HORIZON_ALL": "1", "EXTRA_MODELS": "qdktb", "NAN_SAFE_CI": "1",
       "CELL_RULE": "1", "ASSERT_KEYS": "1", "V22_B": str(a.B22), "OUT_SUFFIX": "_E", "RANK_PAIR_MASK": "seen10", "RANK_PAIR_STRATA": "1",
       "RANK_PAIR_FOLDBOOT": "1", "SEGMENTS": "closure,week1,horizon", "CLOSURE_MS": str(CLOSURE)}
print("\n[rk] " + " ".join(f"{k}={v}" for k, v in RSW.items()))
r = run("rk", "70", a.B, RSW)
JE = json.load(open(POUT / "p1_rank_horizon_q70_E.json")); H5E = json.load(open(POUT / "h5_q70_E.json"))
check("(a) EXTRA_DS: fx analysed", list(JE) == ["ednet", "fx"])
check("v2.1 statistics unchanged by the switches (pg ranking, horizon gaps of the probe)", JE["ednet"]["ranking"]["pg"] == OFF_RK["ednet"]["ranking"]["pg"]
      and all(JE["ednet"]["horizon"]["ours"][k]["gap"] == v["gap"] for k, v in OFF_RK["ednet"]["horizon"]["ours"].items()))
W22 = W_of([2026, 22], a.B22)
pc = JE["fx"]["pair_ci"]["pg"]
e = pc["pairs"]["bestlrplus|qdkt"]
check("(d) designed flip bestlrplus|qdkt: S below with interval < 0, PG +50 [50, 50], flipped",
      e["d_std"] < 0 and e["d_std_ci"][1] < 0 and close(e["d_X"], 50) and close(e["d_X_ci"], [50, 50]) and e["flipped"],
      f"d_std {e['d_std']:.3f} {e['d_std_ci']}, d_X {e['d_X']:.3f} {e['d_X_ci']}")


def fold_ref(ds, m, suf, f, W, sel=None, q="70"):
    pts, bvs = [], []
    for st in SEEDS.get(m, [""]):                                  # the fixture writes every arm of a model with its seeds
        x = ref_load(fpath(ds, m, suf, f, st), q); s_ = np.ones(len(x["y"]), bool) if sel is None else sel(f, x)
        pts.append(wauc_ref(x["p"][s_], x["y"][s_], np.ones(int(s_.sum()))))
        bvs.append([wauc_ref(x["p"][s_], x["y"][s_], W[b][x["li"][s_]].astype(float)) for b in range(len(W))])
    return np.mean(pts), np.mean(bvs, axis=0)


def pair_ref(i, j, sel=None, X="_pg70u", fold_draws=None):
    rec, cache_ = {}, {}
    for arm, suf in (("std", ""), ("X", X)):
        fr = {m: [fold_ref("fx", m, suf, f, W22, sel) for f in (0, 1)] for m in (i, j)}
        d_pt = 100 * (np.mean([u[0] for u in fr[i]]) - np.mean([u[0] for u in fr[j]]))
        dd = np.stack([u[1] for u in fr[i]]) - np.stack([u[1] for u in fr[j]])
        vb = dd[fold_draws, np.arange(len(W22))[:, None]].mean(1) if fold_draws is not None else dd.mean(0)
        rec[arm] = (d_pt, pct(100 * vb))
    excl = all(c[0] > 0 or c[1] < 0 for c in (rec["std"][1], rec["X"][1]))
    return rec, bool(np.sign(rec["std"][0]) * np.sign(rec["X"][0]) < 0 and excl)


bad = []
for key, e in pc["pairs"].items():
    i, j = key.split("|"); rec, flip = pair_ref(i, j)
    if not (close(e["d_std"], rec["std"][0]) and close(e["d_X"], rec["X"][0]) and close(e["d_std_ci"], rec["std"][1], 1e-6)
            and close(e["d_X_ci"], rec["X"][1], 1e-6) and e["flipped"] == flip and e["folds"] == [0, 1]):
        bad.append(key)
check(f"(d) all {len(pc['pairs'])} pairs: differences, intervals (B={a.B22}) and the flip rule recomputed independently", not bad, f"mismatch {bad}")
check("(d) flip count", pc["pairs_flipped"] == sum(e["flipped"] for e in pc["pairs"].values()), f"{pc['pairs_flipped']} flipped")
bad = []
ps = JE["fx"]["pair_ci_seen10"]["pg"]["pairs"]
for key in ("bestlrplus|qdkt", "akt|simplekt", "ours|sparsekt"):
    i, j = key.split("|"); rec, flip = pair_ref(i, j, lambda f, x: occ(f, x["it"]) >= 10); e = ps[key]
    if not (close(e["d_std"], rec["std"][0]) and close(e["d_X"], rec["X"][0]) and close(e["d_std_ci"], rec["std"][1], 1e-6)
            and close(e["d_X_ci"], rec["X"][1], 1e-6) and e["flipped"] == flip):
        bad.append(key)
check("(d) RANK_PAIR_MASK=seen10: three pairs recomputed on the events of the H4 mask", not bad, f"mismatch {bad}")
st_ = JE["fx"]["pair_ci_strata"]["pg"]
bad = []
for nm, lo, hi in (("0", 0, 0), ("1-9", 1, 9), ("10+", 10, 10 ** 9)):
    rec, flip = pair_ref("bestlrplus", "qdkt", lambda f, x, lo=lo, hi=hi: (occ(f, x["it"]) >= lo) & (occ(f, x["it"]) <= hi))
    e = st_[nm].get("bestlrplus|qdkt") or st_[nm].get("qdkt|bestlrplus")
    if not (e and close(e["d_std"], rec["std"][0]) and close(e["d_X_ci"], rec["X"][1], 1e-6) and e["flipped"] == flip):
        bad.append(nm)
check("(d) RANK_PAIR_STRATA: Best-LR+ pairs only, each stratum recomputed", not bad and all("bestlrplus" in k_ for v in st_.values() for k_ in v), f"mismatch {bad}")
# RANK_PAIR_FOLDBOOT as changed by Addendum v2.2 section 8.6 (code of Addendum v2.4, section 6.4 and secondary 6): one draw
# of the five original fold indices per benchmark and arm X, default_rng([2026, 22, crc32(ds), crc32("v24.h6.foldboot"),
# crc32(X)]).integers(0, 5, (V22_B, 5)), shared by both arms and every model; a pair without all five original folds is not
# evaluable in this version. This kit has two folds, so every pair is not evaluable here; the five-fold recomputation of
# the intervals is in checks/test_v24_h5_h6.py (item E2).
fbx = JE["fx"]["pair_ci_foldboot"]["pg"]; fb = fbx["pairs"]
fd_ref = rng_for("fx", "v24.h6.foldboot", "pg").integers(0, 5, size=(a.B22, 5))
bad = [k_ for k_, e in fb.items() if not (e.get("foldboot_evaluable") is False and e.get("reason") == "missing_fold"
                                          and e["d_std_ci"] == [None, None] and e["d_X_ci"] == [None, None]
                                          and e["d_std_boot_nan"] == a.B22 and e["d_X_boot_nan"] == a.B22 and e["flipped"] is False)]
check("(d) RANK_PAIR_FOLDBOOT (v2.4): on two folds every pair is not evaluable (missing_fold), no flip",
      len(fb) > 0 and not bad and fbx["pairs_flipped"] == 0, f"mismatch {bad}")
check("(d) RANK_PAIR_FOLDBOOT (v2.4): one fold draw per benchmark and arm from the stream v24.h6.foldboot, hash recorded",
      fbx.get("fold_stream") == "v24.h6.foldboot|pg"
      and fbx.get("fold_draw_sha256") == hashlib.sha256(np.ascontiguousarray(fd_ref).tobytes()).hexdigest())
# SEGMENTS
sg = JE["fx"]["segments"]
x0 = ref_load(fpath("fx", "ours", "_gt70", 0), "70")
bad = []
for nm, sel in (("before 2020-03-20", lambda x: x["t"] + BASE + TQ["70"] * DAYMS < CLOSURE), ("from 2020-03-20", lambda x: x["t"] + BASE + TQ["70"] * DAYMS >= CLOSURE),
                ("first 7 days", lambda x: (x["t"] >= 0) & (x["t"] < 7 * DAYMS))):
    s0 = sel(x0)
    if not (sg[nm]["n_events"] == int(s0.sum()) and sg[nm]["n_learners"] == len(np.unique(x0["li"][s0]))):
        bad.append(nm + " counts")
    ref = two_level_ref("fx", "70", [("std", [fpath("fx", "ours", "", f) for f in (0, 1)]), ("gt", [fpath("fx", "ours", "_gt70", f) for f in (0, 1)])],
                        lambda pth, x, sel=sel: sel(x), W22, rng_for("fx", "segment", nm, "std-gt", "ours"))
    g = sg[nm]["gaps"]["ours"]["std-gt"]
    if not (close(g["gap"], 100 * (ref["std"][0] - ref["gt"][0])) and close(g["gap_ci"], pct(100 * (ref["std"][1] - ref["gt"][1])), 1e-6)):
        bad.append(nm + " gap")
    rec, flip = pair_ref("bestlrplus", "qdkt", lambda f, x, sel=sel: sel(x), "_gt70"); e = sg[nm]["pairs"]["gt"]["pairs"]["bestlrplus|qdkt"]
    if not (close(e["d_std"], rec["std"][0]) and close(e["d_X_ci"], rec["X"][1], 1e-6) and e["flipped"] == flip):
        bad.append(nm + " pair")
    tg = sg[nm]["tau"]["gt"]; inc = tg["models"]
    pts = {arm: [np.mean([fold_ref("fx", m, suf, f, W22[:1], lambda f, x, sel=sel: sel(x))[0] for f in (0, 1)]) for m in inc] for arm, suf in (("std", ""), ("gt", "_gt70"))}
    from scipy.stats import kendalltau
    if not close(tg["tau"], kendalltau(pts["std"], pts["gt"])[0]):
        bad.append(nm + " tau")
check("(d) SEGMENTS: counts, S-G gap and interval, a Best-LR+ pair and tau recomputed for every segment", not bad, f"mismatch {bad}")
check("(d) SEGMENTS: S-PG gap in the segments where PG exists", "std-pg" in sg["before 2020-03-20"]["gaps"]["qdkt"]
      and "std-pg" not in sg["before 2020-03-20"]["gaps"]["qdktb"])
hz = sg["7-30 days"]; selh = lambda x: (x["t"] >= 7 * DAYMS) & (x["t"] < 30 * DAYMS)      # noqa: E731
s0 = selh(x0)
ref = two_level_ref("fx", "70", [("pg", [fpath("fx", "ours", "_pg70u", f) for f in (0, 1)]), ("gt", [fpath("fx", "ours", "_gt70", f) for f in (0, 1)])],
                    lambda pth, x: selh(x), W22, rng_for("fx", "segment", "7-30 days", "pg-gt", "ours"))
g = hz["gaps"]["ours"]["pg-gt"]
check("(d) SEGMENTS=horizon: 7-30 days counts and the PG-G gap with its interval recomputed", hz["n_events"] == int(s0.sum())
      and set(sg) >= {"0-7 days", "7-30 days", "30 days or more"} and close(g["gap"], 100 * (ref["pg"][0] - ref["gt"][0]))
      and close(g["gap_ci"], pct(100 * (ref["pg"][1] - ref["gt"][1])), 1e-6) and g["gap_ci"][1] - g["gap_ci"][0] > 0.1, f"{g['gap']:.4f} {g['gap_ci']}")
# H5, first attempts (per-model streams)


def win(x):
    return (x["t"] >= 0) & (x["t"] < 7 * DAYMS)


x0 = ref_load(fpath("fx", "ours", "_gt70", 0), "70"); s0 = win(x0)
h5o = H5E["fx"]["models"]["ours"]
check("(c) H5 window q=70: events, learners, rule", h5o["n_events"] == int(s0.sum()) and h5o["n_learners"] == len(np.unique(x0["li"][s0]))
      and h5o["passes_rule"] is True, f"{h5o['n_events']} events, {h5o['n_learners']} learners")
ref = two_level_ref("fx", "70", [("std", [fpath("fx", "ours", "", f) for f in (0, 1)]), ("gt", [fpath("fx", "ours", "_gt70", f) for f in (0, 1)])],
                    lambda pth, x: win(x), W22, rng_for("fx", "h5", "70", "ours"))
check("(c) H5 window q=70: S-G and its two-level interval recomputed", close(h5o["gap"], 100 * (ref["std"][0] - ref["gt"][0]))
      and close(h5o["gap_ci"], pct(100 * (ref["std"][1] - ref["gt"][1])), 1e-6), f"{h5o['gap']:.4f} {h5o['gap_ci']}")
fa = JE["fx"]["first_attempt_v22"]["ours"]


def flags():
    REPX = np.zeros_like(QQ, bool); SEENB = np.zeros_like(QQ, bool); st = {}
    for r_ in range(NR):
        prev, seen = st.setdefault(UID[r_], [None, set()])
        for p_ in range(LROW):
            v = QQ[r_, p_]
            if v < 0:
                continue
            REPX[r_, p_] = v == prev; SEENB[r_, p_] = v in seen; prev = v; seen.add(v)
        st[UID[r_]][0] = prev
    return REPX, SEENB


REPX, SEENB = flags()
x0 = ref_load(fpath("fx", "ours", "_gt70", 0), "70")
n_first = int((~SEENB[x0["ro"], x0["po"]]).sum()); n_rep = int(REPX[x0["ro"], x0["po"]].sum())
n_rowrep = int(np.array([p_ > 0 and QQ[r_, p_] == QQ[r_, p_ - 1] for r_, p_ in zip(x0["ro"], x0["po"])]).sum())
check("first attempts (learner level): event counts", fa["first event of the learner on the item"]["n_events"] == n_first
      and fa["immediate repeat (learner level)"]["n_events"] == n_rep, f"first {n_first}, repeats {n_rep}")
v21 = JE["fx"]["repeat_split"]["ours"]
check("first attempts: the v2.1 split misses the repeats across row boundaries (learners 97, 98)",
      v21["immediate repeat of the same item"]["n_events"] == n_rowrep and n_rep - n_rowrep == 2, f"v2.1 {n_rowrep}, learner level {n_rep}")
ref = two_level_ref("fx", "70", [("std", [fpath("fx", "ours", "", f) for f in (0, 1)]), ("gt", [fpath("fx", "ours", "_gt70", f) for f in (0, 1)])],
                    lambda pth, x: ~SEENB[x["ro"], x["po"]], W22, rng_for("fx", "first_attempt", "ours", "first event of the learner on the item"))
f1 = fa["first event of the learner on the item"]
check("first attempts: S-G and its interval recomputed", close(f1["gap"], 100 * (ref["std"][0] - ref["gt"][0]))
      and close(f1["gap_ci"], pct(100 * (ref["std"][1] - ref["gt"][1])), 1e-6), f"{f1['gap']:.4f} {f1['gap_ci']}")
check("HORIZON_ALL: qdktb in horizon and first attempts", "qdktb" in JE["fx"]["horizon"] and "qdktb" in JE["fx"]["first_attempt_v22"]
      and "qdktb" not in OFF_RK["ednet"]["horizon"])
co = JE["fx"]["cohort"]["ours"]["new learner (no pre-T event)"]
co_off = OFF_RK["ednet"]["cohort"]["ours"]["new learner (no pre-T event)"]
check("CELL_RULE: three new learners, below the rule", co["n_learners"] == 3 and co["passes_rule"] is False, f"{co['n_events']} events")
check("NAN_SAFE_CI: finite interval where the v2.1 interval may be NaN", all(np.isfinite(co["gap_ci"])),
      f"v2.2 {co['gap_ci']}, v2.1 {co_off['gap_ci']}")

print("\n[rk] ASSERT_KEYS with a model that scores one event fewer, and with a model whose label differs from the test file")
r = run("rk", "70", a.B, {"EXTRA_DS": "fx", "EXTRA_MODELS": "sakt", "ASSERT_KEYS": "1", "OUT_SUFFIX": "_I"}, expect_ok=False)
check("(e) p1_rank_horizon stops (not dropped as a failing model)", r.returncode != 0 and "scores other events" in (r.stdout + r.stderr),
      ((r.stdout + r.stderr).strip().splitlines() or [""])[-1][:160])
r = run("rk", "70", a.B, {"EXTRA_DS": "fx", "EXTRA_MODELS": "sakt", "OUT_SUFFIX": "_I2"}, expect_ok=False)
check("(e) without ASSERT_KEYS the run completes and keeps sakt", r.returncode == 0 and "skip sakt" not in r.stdout
      and "sakt" in json.load(open(POUT / "p1_rank_horizon_q70_I2.json"))["fx"]["ranking"]["gt"]["models"])
r = run("rk", "70", a.B, {"EXTRA_DS": "fx", "EXTRA_MODELS": "dkt", "ASSERT_KEYS": "1", "OUT_SUFFIX": "_L"}, expect_ok=False)
check("(e) a label that differs from the test file stops the run under ASSERT_KEYS", r.returncode != 0 and "fails a file check" in (r.stdout + r.stderr)
      and "labels differ" in (r.stdout + r.stderr), ((r.stdout + r.stderr).strip().splitlines() or [""])[-1][:160])
r = run("rk", "70", a.B, {"EXTRA_DS": "fx", "EXTRA_MODELS": "dkt", "OUT_SUFFIX": "_L2"}, expect_ok=False)
check("(e) without ASSERT_KEYS that model is dropped (v2.1 behaviour) and the run completes", r.returncode == 0 and "skip dkt" in r.stdout)

# ------------------------------------------------------------------ H5 over the five cut-offs and the pooling script
print("\n[rk] H5_ONLY=1 for q = 50, 60, 70, 80, 90, then h5_pool.py; the same with H5_SHARED_S=1")
for q in TQ:
    run("rk", q, a.B, {"EXTRA_DS": "fx", "H5_ONLY": "1", "V22_B": str(a.B22), "OUT_SUFFIX": "_H"})
    run("rk", q, a.B, {"EXTRA_DS": "fx", "H5_ONLY": "1", "V22_B": str(a.B22), "OUT_SUFFIX": "_HS", "H5_SHARED_S": "1"})
check("H5_ONLY writes no ranking file", not list(POUT.glob("p1_rank_horizon_q*_H.json")))
r = subprocess.run([a.py] + (["-I"] if a.isolated else []) + [str(SCR["pool"]), str(KIT), "_H"], capture_output=True, text=True)
if r.returncode != 0:
    print(r.stdout[-2000:], r.stderr[-2000:])
check("h5_pool.py runs", r.returncode == 0)
HQ = {q: json.load(open(POUT / f"h5_q{q}_H.json")) for q in TQ}
check("(c) one learner resample for every cut-off", len({HQ[q]["fx"]["learner_resample_sha256"] for q in TQ}) == 1
      and len({HQ[q]["fx"]["test_learners_sha256"] for q in TQ}) == 1)
check("(c) H5_ONLY and H5 give the same window at q=70", HQ["70"]["fx"]["models"]["ours"] == H5E["fx"]["models"]["ours"])
check("(c) q=90 window (3 days) is below the rule", HQ["90"]["fx"]["models"]["ours"]["passes_rule"] is False,
      f"{HQ['90']['fx']['models']['ours']['n_events']} events")
PL = json.load(open(POUT / "h5_pooled_H.json"))["benchmarks"]["fx"]
po_ = PL["ours"]
used = [q for q in TQ if HQ[q]["fx"]["models"]["ours"]["passes_rule"]]
w = np.array([HQ[q]["fx"]["models"]["ours"]["n_events"] for q in used], float)
gref = float(w @ np.array([HQ[q]["fx"]["models"]["ours"]["gap"] for q in used]) / w.sum())
check("(c) pooled over the windows that pass, event-weighted", po_["cut_offs_used"] == used == ["50", "60", "70", "80"] and close(po_["gap"], gref),
      f"{po_['gap']:.6f} over {used}")
NPZ = {q: np.load(POUT / f"h5_q{q}_H_boot.npz") for q in used}
vb = np.stack([100 * (NPZ[q]["fx__ours__std"] - NPZ[q]["fx__ours__gt"]) for q in used])
check("(c) pooled interval = percentiles of the event-weighted mean of the per-cut-off draws", close(po_["gap_ci"], pct(w @ vb / w.sum()), 1e-9),
      f"{po_['gap_ci']}")
vref, vref_s = [], []
for q in used:                                                     # independent: same learner weights W22 at every cut-off
    paths = [("std", [fpath("fx", "ours", "", f) for f in (0, 1)]), ("gt", [fpath("fx", "ours", f"_gt{q}", f) for f in (0, 1)])]
    rf = two_level_ref("fx", q, paths, lambda pth, x: win(x), W22, rng_for("fx", "h5", q, "ours"))
    vref.append(100 * (rf["std"][1] - rf["gt"][1]))
    rs = two_level_ref("fx", q, paths[:1], lambda pth, x: win(x), W22, rng_for("fx", "h5_std", "ours"))     # shared S draws
    rg = two_level_ref("fx", q, paths[1:], lambda pth, x: win(x), W22, rng_for("fx", "h5", q, "ours"))
    vref_s.append(100 * (rs["std"][1] - rg["gt"][1]))
check("(c) pooled interval recomputed with one learner resample shared by the cut-offs", close(po_["gap_ci"], pct(w @ np.stack(vref) / w.sum()), 1e-6))
check("(c) decomposition pooled over q = 0.6-0.8 only", po_["decomposition_cut_offs_used"] == ["60", "70", "80"]
      and PL["akt"]["decomposition_cut_offs_used"] == ["70"] and "later_time" not in HQ["50"]["fx"]["models"]["ours"])
check("(c) models without some cut-offs are listed as incomplete", PL["simplekt"]["complete"] is False
      and PL["simplekt"]["cut_offs_missing"] == ["50", "60", "80", "90"] and PL["ours"]["complete"] is True)
r = subprocess.run([a.py] + (["-I"] if a.isolated else []) + [str(SCR["pool"]), str(KIT), "_HS"], capture_output=True, text=True)
PS = json.load(open(POUT / "h5_pooled_HS.json")) if r.returncode == 0 else {}
check("(c) H5_SHARED_S: same point, pooled interval recomputed with the S replicates drawn once", r.returncode == 0 and PS["shared_s"] == [True]
      and close(PS["benchmarks"]["fx"]["ours"]["gap"], po_["gap"]) and close(PS["benchmarks"]["fx"]["ours"]["gap_ci"], pct(w @ np.stack(vref_s) / w.sum()), 1e-6)
      and not close(PS["benchmarks"]["fx"]["ours"]["gap_ci"], po_["gap_ci"]), f"{PS.get('benchmarks', {}).get('fx', {}).get('ours', {}).get('gap_ci')}")
for q in TQ:                                                       # a mixed set: q = 90 from the run without the switch
    for ext in (".json", "_boot.npz"):
        shutil.copy(POUT / f"h5_q{q}_{'H' if q == '90' else 'HS'}{ext}", POUT / f"h5_q{q}_HM{ext}")
r = subprocess.run([a.py] + (["-I"] if a.isolated else []) + [str(SCR["pool"]), str(KIT), "_HM"], capture_output=True, text=True)
check("(c) h5_pool.py stops when the cut-offs mix runs with and without H5_SHARED_S", r.returncode != 0 and "shared_s" in (r.stdout + r.stderr))

# ------------------------------------------------------------------ pykt_fidelity.py and make_school_map.py
if "fid" in SCR:
    print("\n[fid] pykt_fidelity.py on five folds of a separate kit")
    FK = WD / "kitf"; (FK / "ours_data" / "nips_task34").mkdir(parents=True); (FK / "ours_results" / "gt" / "plugin_pred").mkdir(parents=True)
    shutil.copy(KIT / "ours_data" / "fx" / "test_sequences_quelevel.csv", FK / "ours_data" / "nips_task34" / "test_sequences_quelevel.csv")
    exp = {}
    for m, kind in (("akt", "r0.6"), ("dkt", "r1.5"), ("qdkt", "r1.0")):
        v = []
        for f in range(5):
            g = np.random.default_rng(zlib.crc32(f"fid|{m}|{f}".encode())); y = YY[ri, pi_].astype(np.float64)
            A = np.stack([ri.astype(np.float64), pi_.astype(np.float64), kind_p(kind, y, QQ[ri, pi_], f, g), y])
            np.save(FK / "ours_results" / "gt" / "plugin_pred" / f"nips_task34_{m}_none_test_fold{f}.npy", A); v.append(100 * wauc_ref(A[2], A[3], np.ones(len(y))))
        exp[m] = float(np.mean(v))
    np.save(FK / "ours_results" / "gt" / "plugin_pred" / "nips_task34_sakt_none_test_fold0.npy", pred_array("sakt", "", "", 0))   # one fold only
    refc = WD / "ref.csv"
    pd.DataFrame([("akt", "nips_task34", round(exp["akt"] / 100 + 0.016, 4), "t"), ("dkt", "nips_task34", round(exp["dkt"] / 100 + 0.014, 4), "t")],
                 columns=["model", "dataset", "auc", "source"]).to_csv(refc, index=False)
    r = run("fid", "", 0, {}, args=[str(FK), str(refc), str(WD / "fid.json")])
    FJ = json.load(open(WD / "fid.json"))["benchmarks"]["nips_task34"]
    check("(h) pykt_fidelity: five-fold mean AUC on all events recomputed", close(FJ["akt"]["auc"], exp["akt"], 1e-9) and close(FJ["dkt"]["auc"], exp["dkt"], 1e-9))
    check("(h) pykt_fidelity: 1.6 points below is marked, 1.4 points below is not, no reference is listed",
          FJ["akt"]["marked"] is True and FJ["dkt"]["marked"] is False and FJ["qdkt"]["reference"] is None and FJ["sakt"]["complete"] is False,
          f"akt {FJ['akt']['difference']:+.3f}, dkt {FJ['dkt']['difference']:+.3f}")
if "sm" in SCR:
    print("\n[sm] make_school_map.py on fake raw files in both formats")
    SK = WD / "kits"
    for ds in ("assist2009_asof", "assist2017"):
        (SK / "ours_data" / ds).mkdir(parents=True)
        json.dump({"uid": {f"u{k}": k for k in range(6)}}, open(SK / "ours_data" / ds / "keyid2idx.json", "w"))
        pd.DataFrame({"uid": [0, 1, 2, 3, 4], "questions": ["1"] * 5}).to_csv(SK / "ours_data" / ds / "test_sequences_quelevel.csv", index=False)
    (SK / "raw" / "assist2009").mkdir(parents=True); (SK / "raw" / "assist2017").mkdir(parents=True)
    pd.DataFrame({"user_id": ["u0", "u0", "u0", "u1", "u2", "u5"], "school_id": ["A", "B", "A", "C", "C", "D"]}).to_csv(
        SK / "raw" / "assist2009" / "skill_builder_data_corrected_collapsed.csv", index=False)
    pd.DataFrame({"studentId": ["u0", "u1", "u3", "u5"], "MiddleSchoolId": ["7", "7", "9", "11"]}).to_csv(SK / "raw" / "assist2017" / "as17_student_school.csv", index=False)
    r = run("sm", "", 0, {"KIT": str(SK)}, args=[str(WD / "smap.csv")])
    sm = pd.read_csv(WD / "smap.csv", dtype=str)
    got = {(d_, u_): s_ for d_, u_, s_ in sm.itertuples(index=False)}
    check("(h) make_school_map: most frequent AS2009 school, AS2017 file with its header, test learners only, no school left out",
          got == {("assist2009", "0"): "A", ("assist2009", "1"): "C", ("assist2009", "2"): "C", ("assist2017", "0"): "7", ("assist2017", "1"): "7",
                  ("assist2017", "3"): "9"}, f"{got}")

print(f"\n{sum(ok for _, ok in RESULTS)}/{len(RESULTS)} checks passed")
print("V22_FIXTURE_TESTS_" + ("PASS" if all(ok for _, ok in RESULTS) else "FAIL"))
sys.exit(0 if all(ok for _, ok in RESULTS) else 1)
