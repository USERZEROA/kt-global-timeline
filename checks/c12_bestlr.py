"""Check 12.10 of Addendum v2.2 (Best-LR+ features) and the decision whether the fits of section 13.4 become named
cells. Code of Addendum v2.4a.

Inputs, exactly (no prediction, summary, log or result file of any real fit is opened, so no test metric can be read):
  1. --src DIR: the Best-LR+ source that wrote the fits, kt25_bestlrplus.py with the modules it imports (kt8_rich.py,
     kt1_gbdt.py, kt7_semantic.py). Their bytes are hashed and copied into the work folder; the copies are what run.
     The registered cluster copy of kt25_bestlrplus.py has SHA-256 027f079e... (Addendum v2.3, "Reused unchanged").
  2. --clock-evidence registration/clock_evidence.tsv: the row of NeurIPS 2020 tasks 3-4 (field and event recorded).
  3. --as09-header CSV (repeatable): the first line (column names) of each split file that Best-LR+ read on
     ASSISTments 2009 (ours_data/assist2009 and its arms, scripts/05_train_bestlrplus.sh). Only that line is read.
  Everything else is synthetic, written to --work and removed at the end unless --keep is given.

The four parts of 12.10, each on synthetic data through the real feature construction and the real fit and scoring
(kt25_bestlrplus.py run as a program, with TS_SHIFT=3 as for every registered fit, scripts/05_train_bestlrplus.sh):
  A. NeurIPS 2020 tasks 3-4, presentation time. For S and for PG rows, with the fit, the visible prefix, the target
     and the scoring key fixed, only the recorded answer time of the target is moved across the one-hour window
     boundary within the post-T segment. The target's features must be identical and its probability within 1e-6.
     Positive control: the same move with TS_SHIFT=0 (the raw timestamps, i.e. the completion time as "now") must
     change the features and the probability.
  B. Smoothing prior (both G and PG folds). With every permitted fitting and validation record, the target learner's
     prefix and the target fixed, only another learner's post-T answers are changed. The prior (r_bar of the fitting
     rows, strength 5, kt25_bestlrplus.py l.218 and the 'avg' feature) and the target's features must be unchanged
     and its probability within 1e-6. Positive control: the prior estimated from the whole history (fitting and test
     rows, after T included) changes the target's 'avg' feature.
  C. Learner-ID coefficient (NeurIPS 2020 tasks 3-4, q = 0.7, seed 0, S and PG, folds 0-4). The column layout has no
     learner block, so no learner-ID coefficient exists; with history, target and other features fixed, swapping two
     learner IDs, or giving a test row the ID of a learner seen in fitting, seen only in validation, or never seen,
     must leave the logit unchanged (difference 0 within 1e-6, the rule when no ID coefficient and no ID intercept
     exist). The scoring rule is therefore the same for the three kinds of learner.
  D. ASSISTments 2009 (an ordinal path). From the column names of the real split files: if they carry no
     'timestamps' column, kt25_bestlrplus.py reads no time (read(), l.181-185): every event counts only in the
     all-time window and PPE is 0. Two synthetic histories with the same order and different order_id spacing must
     give identical features and predictions; if the spacing enters, the ranking row is "adapted version".

Decision on section 13.4. Section 13.4 runs only if 12.10 "does not pass for NeurIPS 2020 tasks 3-4 before V2_FREEZE".
Parts A, B and C apply to that benchmark; part D does not. 12.10 passes for it only if A, B and C all pass on a source
whose kt25_bestlrplus.py has the registered SHA-256. Otherwise the fits of section 13.4 (Best-LR+ without the affected
features, q = 0.7, S and PG, five folds, seed 0) are named cells of the freeze (section 5.1), and the H6 rows are
labelled "presentation-time ranking not verified". The binding of each historical fit to the tested source is a
provenance question of section 12(c) and is reported in Appendix A with the inventory; it is not part of this decision.

Outputs (--out): c12_bestlr_results.tsv (check, fit_or_path, status, reason, evidence_sha256; interface S11),
c12_bestlr_features.tsv (the time source of every Best-LR+ feature, for the H6 table note and protocol card),
c12_bestlr_decision.json.

python -I c12_bestlr.py --src DIR --clock-evidence registration/clock_evidence.tsv [--as09-header CSV ...]
                        --work DIR --out DIR [--expect-sha SHA] [--keep]
"""
import argparse
import csv
import datetime as dt
import hashlib
import importlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
REGISTERED_KT25 = "027f079e6afdad954f3105282489c3981a747089c64bf2f16458cdcbba029dc5"
SRC_FILES = ("kt25_bestlrplus.py", "kt8_rich.py", "kt1_gbdt.py", "kt7_semantic.py")
TOL = 1e-6
HOUR = 3600 * 1000
DAY = 24 * HOUR
L = 40                                                     # padded row length of the synthetic files
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def sha(b):
    return hashlib.sha256(b).hexdigest()


# ------------------------------------------------------------------ synthetic pyKT question-level files
def write_split(path, rows, time_col="timestamps"):
    """rows: [(fold, uid, [(q, kcs, r, t), ...])]; padded to L with -1"""
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = ["fold", "uid", "questions", "concepts", "responses"] + ([time_col] if time_col else []) + ["selectmasks"]
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh, lineterminator="\n"); w.writerow(cols)
        for fold, uid, ev in rows:
            pad = L - len(ev)
            q = [str(e[0]) for e in ev] + ["-1"] * pad
            c = ["_".join(map(str, e[1])) for e in ev] + ["-1"] * pad
            r = [str(e[2]) for e in ev] + ["-1"] * pad
            t = [str(int(e[3])) for e in ev] + ["-1"] * pad
            s = ["1"] * len(ev) + ["-1"] * pad
            rec = [str(fold), str(uid), ",".join(q), ",".join(c), ",".join(r)] + ([",".join(t)] if time_col else []) + [",".join(s)]
            w.writerow(rec)


def learner(rng, uid, t0, n, items=12, kcs=4, gap=(20, 400)):
    """one synthetic history: answer times in ms (some answers share a minute), items with one or two concepts"""
    ev, t = [], t0
    ability = rng.normal()
    for _ in range(n):
        q = int(rng.integers(items)); kc = [q % kcs] if q % 3 else [q % kcs, (q + 1) % kcs]
        p = 1 / (1 + np.exp(-(ability + 0.3 * (q % 5) - 0.6)))
        ev.append([q, kc, int(rng.random() < p), t])
        t += int(rng.integers(gap[0], gap[1])) * 60 * 1000
    return ev


def nips_like(seed=0):
    """training learners (folds 0-4) and test learners on one clock; T in the middle of the test period"""
    rng = np.random.default_rng(seed)
    t_start = 1_580_000_000_000
    train = [(i % 5, f"tr{i}", learner(rng, f"tr{i}", t_start + int(rng.integers(0, 30)) * DAY, 30)) for i in range(60)]
    test = [(-1, f"te{i}", learner(rng, f"te{i}", t_start + int(rng.integers(0, 10)) * DAY, 30)) for i in range(8)]
    T = t_start + 25 * DAY
    # target: test row 0, position 20, post-T; earlier answers at fixed times so the 1-hour window is crossed by the move
    ev = test[0][2]
    base = T + 5 * DAY
    for k, pos in enumerate(range(15, 20)):
        ev[pos][3] = base + k * 30 * 60 * 1000                   # positions 15..19 every 30 minutes
    ev[20][3] = ev[19][3] + 40 * 60 * 1000                       # target answered 40 min after position 19
    for pos in range(21, 30):
        ev[pos][3] = ev[20][3] + (pos - 20) * 2 * HOUR + 3 * HOUR
    for k, e in enumerate(test[3][2][15:]):                     # learner 3 answers after T as well (part B)
        e[3] = T + DAY + k * 3 * HOUR
    return train, test, T, (0, 20)


def arm_rows(train, test, T, arm):
    """S: full training histories; G: training histories before T; PG: G plus the test learners' pre-T prefixes"""
    if arm == "S":
        return [(f, u, ev) for f, u, ev in train]
    cut = [(f, u, [e for e in ev if e[3] < T]) for f, u, ev in train]
    cut = [(f, u, ev) for f, u, ev in cut if len(ev) >= 3]
    if arm == "G":
        return cut
    pre = [(i % 5, u, [e for e in ev if e[3] < T]) for i, (_f, u, ev) in enumerate(test)]
    return cut + [(f, u, ev) for f, u, ev in pre if len(ev) >= 3]


# ------------------------------------------------------------------ running the real program on synthetic files
class Runner:
    def __init__(self, src, work):
        self.work = Path(work); self.src = self.work / "src"; self.src.mkdir(parents=True, exist_ok=True)
        self.hashes = {}
        for f in SRC_FILES:
            b = (Path(src) / f).read_bytes()
            self.hashes[f] = sha(b)
            (self.src / f).write_bytes(b)
            if sha((self.src / f).read_bytes()) != self.hashes[f]:
                raise SystemExit(f"copy of {f} differs from its source")
        self.n = 0

    def run(self, data_dir, ds, ts_shift, folds=(0, 1, 2, 3, 4)):
        """runs kt25_bestlrplus.py on synthetic files; returns {(fold, row, pos): p} of the test predictions"""
        self.n += 1
        out = self.work / f"out{self.n}"; out.mkdir()
        env = dict(os.environ, TS_SHIFT=str(ts_shift), NUMBA_CACHE_DIR=str(self.work / "numba"), OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        cmd = [sys.executable, "-I", "-X", "utf8", str(self.src / "kt25_bestlrplus.py"), str(data_dir), ds, "--folds",
               *map(str, folds), "--kinds", "test", "--out", str(out)]
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            raise SystemExit(f"kt25_bestlrplus.py failed on synthetic data:\n{r.stderr[-3000:]}")
        tag = f"{ds}_question_bestlrplus{'' if str(ts_shift) == '3' else '_ts' + str(ts_shift)}"
        res, digest = {}, hashlib.sha256()
        for f in folds:
            raw = (out / f"{tag}_test_fold{f}.npy").read_bytes(); digest.update(raw)
            A = np.load(out / f"{tag}_test_fold{f}.npy")
            for ro, po, p in zip(A[0].astype(int), A[1].astype(int), A[2]):
                res[(f, ro, po)] = float(p)
        return res, digest.hexdigest()

    def module(self, ts_shift):
        os.environ["TS_SHIFT"] = str(ts_shift)
        os.environ["NUMBA_CACHE_DIR"] = str(self.work / "numba")
        if str(self.src) not in sys.path:
            sys.path.insert(0, str(self.src))
        return importlib.import_module("kt25_bestlrplus")

    def features(self, data_dir, ds, fold, key, ts_shift, rbar=None):
        """design-matrix row of one test key (row, pos) with the fitting rows' prior of this fold (or a given prior)"""
        K = self.module(ts_shift)
        d = Path(data_dir) / ds
        tv, tvt = K.read(d, "train_valid_sequences_quelevel.csv")
        te, tet = K.read(d, "test_sequences_quelevel.csv")
        allr = tv + te
        nc = int(max((r[2][r[2] >= 0].max() if (r[2] >= 0).any() else 0) for r in allr)) + 1
        nq = max(int(max(r[1].max() for r in allr)) + 1, 1)
        tr = [r for r in tv if r[6] != fold]
        rb = float(np.mean(np.concatenate([r[4][r[4] >= 0] for r in tr]))) if rbar is None else rbar
        X, _y, ro, po = K.design(te, tet, nq, nc, rb, K.SETTINGS["elemmath"])
        i = int(np.flatnonzero((ro == key[0]) & (po == key[1]))[0])
        return X[i].toarray().ravel(), rb, K.layout(nq, nc)


def same_pred(a, b, keys):
    return max(abs(a[k] - b[k]) for k in keys)


# ------------------------------------------------------------------ parts A-D
def part_a(R, work):
    train, test, T, key = nips_like(1)
    out = []
    for arm in ("S", "PG"):
        moved = [(f, u, [list(e) for e in ev]) for f, u, ev in test]
        moved[0][2][key[1]][3] += HOUR                          # 40 -> 100 minutes after position 19: crosses 1 hour
        res = {}
        for lab, tst in (("base", test), ("moved", moved)):
            d = work / f"A_{arm}_{lab}"
            write_split(d / "nips_syn" / "train_valid_sequences_quelevel.csv", arm_rows(train, test, T, arm))
            write_split(d / "nips_syn" / "test_sequences_quelevel.csv", tst)
            for ts in (3, 0):
                p, dg = R.run(d, "nips_syn", ts)
                x, _rb, _lay = R.features(d, "nips_syn", 0, key, ts)
                res[(lab, ts)] = (p, dg, x)
        keys = [(f, key[0], key[1]) for f in range(5)]
        d3 = same_pred(res[("base", 3)][0], res[("moved", 3)][0], keys)
        f3 = bool(np.array_equal(res[("base", 3)][2], res[("moved", 3)][2]))
        d0 = same_pred(res[("base", 0)][0], res[("moved", 0)][0], keys)
        f0 = bool(np.array_equal(res[("base", 0)][2], res[("moved", 0)][2]))
        ok = f3 and d3 <= TOL and (not f0) and d0 > TOL
        ev = sha("|".join(res[k][1] for k in sorted(res)).encode())
        out.append(("12.10 presentation time (NeurIPS 2020 tasks 3-4)", f"synthetic {arm} rows, folds 0-4",
                    "pass" if ok else "mismatch",
                    f"TS_SHIFT=3: features identical {f3}, max |dp| {d3:.3e}; positive control TS_SHIFT=0: features "
                    f"identical {f0}, max |dp| {d0:.3e}", ev, ok))
    return out


def part_b(R, work):
    train, test, T, key = nips_like(2)
    out = []
    for arm in ("G", "PG"):
        other = [(f, u, [list(e) for e in ev]) for f, u, ev in test]
        for e in other[3][2]:                                   # another test learner: flip every post-T answer
            if e[3] >= T:
                e[2] = 1 - e[2]
        res = {}
        for lab, tst in (("base", test), ("other", other)):
            d = work / f"B_{arm}_{lab}"
            write_split(d / "syn" / "train_valid_sequences_quelevel.csv", arm_rows(train, test, T, arm))
            write_split(d / "syn" / "test_sequences_quelevel.csv", tst)
            p, dg = R.run(d, "syn", 3)
            x, rb, lay = R.features(d, "syn", 0, key, 3)
            # positive control: a prior estimated from the whole history (fitting and test rows, after T included)
            allev = [e[2] for _f, _u, ev in arm_rows(train, test, T, arm) + tst for e in ev]
            xw, _rbw, _ = R.features(d, "syn", 0, key, 3, rbar=float(np.mean(allev)))
            res[lab] = (p, dg, x, rb, xw, lay)
        keys = [(f, key[0], key[1]) for f in range(5)]
        dp = same_pred(res["base"][0], res["other"][0], keys)
        same_x = bool(np.array_equal(res["base"][2], res["other"][2]))
        same_prior = res["base"][3] == res["other"][3]
        avg = res["base"][5]["avg"]
        pc = res["base"][4][avg] != res["other"][4][avg]
        ok = same_x and same_prior and dp <= TOL and pc
        ev = sha((res["base"][1] + res["other"][1]).encode())
        out.append(("12.10 smoothing prior", f"synthetic {arm} folds 0-4", "pass" if ok else "mismatch",
                    f"prior from the fitting rows of the fold, strength 5: prior unchanged {same_prior}, features identical "
                    f"{same_x}, max |dp| {dp:.3e}; positive control (prior from the whole history) changes 'avg': {pc}", ev, ok))
    return out


def part_c(R, work):
    train, test, T, key = nips_like(3)
    out = []
    lay = None
    for arm in ("S", "PG"):
        tv = arm_rows(train, test, T, arm)
        fit_uid = next(u for f, u, _ev in tv if f != 0)          # seen in fitting for fold 0
        val_uid = next(u for f, u, _ev in tv if f == 0)          # seen only in validation for fold 0
        hist = test[1][2]
        variants = {
            "base": test,
            "swapped": [(f, test[1][1] if i == 2 else (test[2][1] if i == 1 else u), ev) for i, (f, u, ev) in enumerate(test)],
            "ids": test + [(-1, fit_uid, hist), (-1, val_uid, hist), (-1, "never_seen", hist)],
        }
        res = {}
        for lab, tst in variants.items():
            d = work / f"C_{arm}_{lab}"
            write_split(d / "syn" / "train_valid_sequences_quelevel.csv", tv)
            write_split(d / "syn" / "test_sequences_quelevel.csv", tst)
            res[lab] = R.run(d, "syn", 3)
        _x, _rb, lay = R.features(work / f"C_{arm}_base", "syn", 0, key, 3)
        keys = [k for k in res["base"][0]]
        d_swap = same_pred(res["base"][0], res["swapped"][0], keys)
        n = len(test)
        d_ids = 0.0
        for f in range(5):
            for pos in range(1, len(hist)):
                ref = res["ids"][0].get((f, 1, pos))
                if ref is None:
                    continue
                for extra in (n, n + 1, n + 2):
                    d_ids = max(d_ids, abs(res["ids"][0][(f, extra, pos)] - ref))
        no_block = not any(k in lay for k in ("u", "user", "uid", "learner"))
        ok = no_block and d_swap <= TOL and d_ids <= TOL
        ev = sha("|".join(res[k][1] for k in sorted(res)).encode())
        for f in range(5):
            out.append(("12.10 learner-ID coefficient (NeurIPS 2020 tasks 3-4, q = 0.7, seed 0)",
                        f"{'S' if arm == 'S' else 'PG'} fold {f} (code path; synthetic data)", "pass" if ok else "mismatch",
                        f"column blocks {sorted(k for k in lay if k != 'n')}: no learner-ID block; swapping two IDs: max |dp| "
                        f"{d_swap:.3e}; IDs seen in fitting / only in validation / never: max |dp| {d_ids:.3e} (rule: 0 without an "
                        f"ID coefficient or intercept)", ev, ok))
    return out


def part_d(R, work, headers):
    out = []
    has_ts = [h for h in headers if "timestamps" in h[1]]
    rng = np.random.default_rng(4)
    train = [(i % 5, f"tr{i}", learner(rng, f"tr{i}", 0, 25, gap=(1, 3))) for i in range(50)]
    test = [(-1, f"te{i}", learner(rng, f"te{i}", 0, 25, gap=(1, 3))) for i in range(6)]

    def spaced(rows, mult):
        """same order, order ids with the gaps of mult (cycled)"""
        return [(f, u, [[q, c, r, int(np.cumsum([mult[j % len(mult)] for j in range(k + 1)])[-1])]
                        for k, (q, c, r, _t) in enumerate(ev)]) for f, u, ev in rows]
    col = "timestamps" if has_ts else "asof_time"
    res = {}
    for lab, mult in (("dense", [1]), ("sparse", [1, 1000, 7, 50000])):
        d = work / f"D_{lab}"
        write_split(d / "as09" / "train_valid_sequences_quelevel.csv", spaced(train, mult), time_col=col)
        write_split(d / "as09" / "test_sequences_quelevel.csv", spaced(test, mult), time_col=col)
        res[lab] = R.run(d, "as09", 3)
        xs = []
        for pos in range(1, 25):
            x, _rb, _lay = R.features(d, "as09", 0, (0, pos), 3)
            xs.append(x)
        res[lab] = res[lab] + (np.vstack(xs),)
    dp = same_pred(res["dense"][0], res["sparse"][0], list(res["dense"][0]))
    same_x = bool(np.array_equal(res["dense"][2], res["sparse"][2]))
    ok = same_x and dp <= TOL
    hdr = "; ".join(f"{Path(p).parent.name}/{Path(p).name}: {','.join(c)}" for p, c in headers) or "no header given"
    reason = (f"real split files: {hdr}. " + ("A 'timestamps' column is present: order_id spacing is read as time. "
                                               if has_ts else "No 'timestamps' column: no time is read; every event counts only in "
                                               "the all-time window and PPE is 0. ") +
              f"Same order, different order_id spacing: features identical {same_x}, max |dp| {dp:.3e}.")
    status = "pass" if (ok and headers) else ("not_verifiable" if not headers else "mismatch")
    out.append(("12.10 ASSISTments 2009 ordinal path", "Best-LR+ on ASSISTments 2009, all arms",
                status, reason + ("" if ok else " Label: adapted version."), sha((res["dense"][1] + res["sparse"][1]).encode()), ok))
    return out


FEATURES = [
    ("i (question one-hot), s (KC one-hot)", "none", "-", "-"),
    ("time-window counts *_TW (question, each KC of the target, total; all time, < 30 d, < 7 d, < 1 d, < 1 h)",
     "'now' of the target and the times of earlier answers", "TS_SHIFT=3: 'now' of position t is the TS_SHIFT=2 value of "
     "position t-1, i.e. the time of the last answer batch that ended before the batch of t-1; earlier positions are "
     "transformed the same way (kt8_rich.parse_ts)", "read only ts[0..t-1]; never the time of the batch containing t-1 "
     "or of t (part A)"),
    ("avg (smoothed mean correctness of the row so far)", "none (order only)", "-", "prior r_bar from the fitting rows of the fold (part B)"),
    ("n-gram of the last 10 responses", "none (order only)", "-", "-"),
    ("R-PFA F and R per KC", "none (order only, recency by position)", "-", "-"),
    ("PPE per KC", "'now' and the times of earlier attempts on the KC", "as the time windows", "as the time windows; 0 without a time"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--clock-evidence", required=True)
    ap.add_argument("--as09-header", action="append", default=[]); ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--expect-sha", default=REGISTERED_KT25)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--parts", default="ABCD", help="fixtures only; the decision needs all four parts")
    a = ap.parse_args(argv)
    t0 = dt.datetime.now(tz=ET)
    work = Path(a.work)
    if work.exists() and any(work.iterdir()):
        raise SystemExit(f"--work {work} must be empty")
    work.mkdir(parents=True, exist_ok=True)
    clock = {}
    with open(a.clock_evidence, newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            vals = list(r.values())
            if any("nips" in str(v).lower() or "neurips" in str(v).lower() for v in vals):
                clock = r
    headers = []
    for p in a.as09_header:
        with open(p) as fh:
            headers.append((p, fh.readline().strip().split(",")))
    R = Runner(a.src, work)
    rows = []
    for k, fn in (("A", part_a), ("B", part_b), ("C", part_c)):
        if k in a.parts:
            rows += fn(R, work)
    if "D" in a.parts:
        rows += part_d(R, work, headers)
    src_ok = R.hashes["kt25_bestlrplus.py"] == a.expect_sha
    nips_parts = [r for r in rows if "ASSISTments 2009" not in r[0]]
    complete = all(k in a.parts for k in "ABCD")
    passes = src_ok and complete and all(r[5] for r in nips_parts)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "c12_bestlr_results.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["check", "fit_or_path", "status", "reason", "evidence_sha256"])
        for r in rows:
            w.writerow(r[:5])
    with open(out / "c12_bestlr_features.tsv", "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["feature", "time input", "where 'now' comes from", "availability / check"])
        w.writerows(FEATURES)
    dec = {"time": t0.isoformat(timespec="seconds"), "script_sha256": SCRIPT_SHA,
           "inputs": {"source_sha256": R.hashes, "registered_kt25_sha256": a.expect_sha, "source_is_registered": src_ok,
                      "clock_evidence_sha256": sha(Path(a.clock_evidence).read_bytes()),
                      "clock_evidence_nips34": clock, "as09_headers": [{"file": p, "columns": c} for p, c in headers]},
           "parts": [{"check": r[0], "fit_or_path": r[1], "status": r[2], "reason": r[3]} for r in rows],
           "parts_run": a.parts, "passes_for_nips34": passes,
           "section_13_4_named_cells": not passes,
           "label_if_not_passed": "presentation-time ranking not verified",
           "runs_of_kt25_on_synthetic_data": R.n}
    (out / "c12_bestlr_decision.json").write_text(json.dumps(dec, indent=1, sort_keys=True) + "\n")
    for r in rows:
        print(f"{r[2].upper():15s} {r[0]} | {r[1]} | {r[3]}")
    print(f"source kt25_bestlrplus.py SHA-256 {R.hashes['kt25_bestlrplus.py']} registered: {src_ok}")
    print(f"12.10 passes for NeurIPS 2020 tasks 3-4: {passes}; section 13.4 fits are named cells: {not passes}")
    if not a.keep:
        shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
