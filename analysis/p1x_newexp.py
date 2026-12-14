"""Addendum v2.3 analyses of the new experiments X2-X5 (N10), on the paired original-fold bootstrap of p1x_foldboot.py.

  python -I p1x_newexp.py {pgext|min2|esel|mkc} --spec SPEC.json --manifest M [--manifest M ...] --out OUT.json [--B N]
  python -I p1x_newexp.py make_spec {pgext|min2|esel|mkc} --kit ROOT [--out SPEC.json]

Every input (prediction, test file, gt_info.json, sel_keys.csv, record) is read through the manifest(s): its bytes are
hashed when read and compared with the listed SHA-256; an unlisted file or a different hash stops the run. Files are
named by full path (directory + manifest), never by base name: X5's fused runs reuse the first-KC file names under
ours_results/p1x/mkc/gt, and a path that resolves to the file of another fit stops the run. A
prediction file is a (row, position, p, y) array of the test file named in the spec; its labels must equal the test
file's, a key may occur once, p must be finite. Within a benchmark every fit must score the same post-T keys (the
registered ASSERT_KEYS rule); mkc instead keeps the keys common to every fit and reports each pipeline's count.

Statistics (addendum v2.3, G10): per benchmark one draw of test-learner multiplicities and one of original-fold
multiplicities, shared by every arm and model (p1x_foldboot.Draws); per fold the AUC difference of two fits; draws
average the folds with their multiplicities; point estimate = the folds with equal weight. AUC points (x 100), full
precision; 95% percentile intervals of the non-NaN draws, NaN draws counted. Support rule of every reading: each fold
has both classes, and the (deduplicated) scored events number at least 2,000 from at least 50 learners; otherwise the
cell is "not evaluable" and says why.

  pgext (X2, section 4.4) Junyi 2015 and Slepemapy; DKT, AKT; S-PG, S-G, PG-G on the post-T70 keys (B = 1,000). Cell
        rule: paired lower bound of S-PG > 0. The sentence "both models replicate the S-PG direction on both external
        sources" needs all four cells and the key / fold / prefix checks (spec "prechecks": {"n24": "PASS"}). Junyi:
        the same three on learner-level first attempts (the v2.2 FIRST_ATTEMPT definition, across rows, pre-T history
        included), descriptive only.
  min2  (X3, section 5.4) AS2017, NIPS34; DKT, SAKT; S-G2, S-PG2, G2-G, PG2-PG next to S-G, S-PG (B = 2,000).
        Revised gap: lower bound > 0 -> "positive gap remains". Change: whole interval inside (-1, +1) points ->
        "robust to the minimum-length rule within one point". A benchmark without restorable prefixes names G2 = G /
        PG2 = PG in the spec ("alias"); its changes are then 0 by definition. The identity S-G2 + G2-G = S-G is checked
        draw by draw and reported.
  esel  (X4, section 6) selection: per protocol (selrl70 = random-learner protocol, selpg50 = PG@T0) and candidate
        (DKT, AKT), fold AUCs on the shared selection events (sel_keys.csv), five folds with equal weight; higher wins,
        a full-precision tie goes to DKT. The choice is written and hashed before the evaluation reads anything.
        Evaluation: PG@T1 fits of both candidates on the original held-out learners' keys at T1 or later; statistic
        AUC(PG@T0 choice) - AUC(random-protocol choice) (B = 2,000). Same choice: "both protocols select the same
        architecture", every draw 0, no direction. Direction sentence only with support and lower bound > 0; selection
        below the support rule or clock basis not verified -> "retrospective comparison on the release clock".
  mkc   (X5, section 7.5) Algebra05 S and G; DKT, SAKT; (S-G) of the fused pipeline and of the first-KC pipeline on
        their common post-T keys and the pipeline difference (B = 2,000). Fused lower bound > 0 -> "positive gap
        reproduced with the fused pipeline"; difference inside (-1, +1) points -> "pipelines within one point". A fold
        whose common support fails the rule is not evaluable (reason given), and so is the cell.

Output: OUT.json (estimates, intervals, NaN draws, coverage, labels, draw SHA-256s, files read with their SHA-256) and
OUT_draws.npz (every contrast's draws, AUC units). make_spec writes the spec of the real layout (paths only).
"""
import argparse
import hashlib
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import p1x_foldboot as FB  # noqa: E402
import p1x_shadow_kit as SK  # noqa: E402

MIN_EVENTS, MIN_LEARNERS = 2000, 50
DEFAULT_B = {"pgext": 1000, "min2": 2000, "esel": 2000, "mkc": 2000}


# ------------------------------------------------------------------ verified reading
class Reader:
    """reads a file only if it is listed in the manifests with the SHA-256 of the bytes read"""

    def __init__(self, manifests):
        self.idx, self.mshas = SK.load_manifests(manifests)
        self.read = []

    def bytes(self, path):
        real = os.path.realpath(path)
        m = self.idx.get(real)
        if m is None:
            raise SystemExit(f"STOP: not in any manifest: {path}")
        b = open(real, "rb").read(); h = hashlib.sha256(b).hexdigest()
        if h != m["sha256"]:
            raise SystemExit(f"STOP: SHA-256 differs from the manifest: {path}")
        self.read.append({"path": str(path), "realpath": real, "sha256": h, "bytes": len(b)})
        return b

    def npy(self, path):
        return np.load(io.BytesIO(self.bytes(path)), allow_pickle=False)

    def csv(self, path, **kw):
        return pd.read_csv(io.BytesIO(self.bytes(path)), **kw)

    def json(self, path):
        return json.loads(self.bytes(path).decode("utf-8"))


class TestFile:
    """a question-level sequences file: per (row, position) time, item, label; learner index per row"""

    def __init__(self, R, path):
        te = R.csv(path)
        self.col = "asof_time" if "asof_time" in te.columns else "timestamps"
        self.is_ms = self.col == "timestamps"
        self.uid = te["uid"].to_numpy()
        rows_q = [np.array(s.split(","), np.int64) for s in te["questions"].astype(str)]
        rows_y = [np.array(s.split(","), np.int64) for s in te["responses"].astype(str)]
        rows_t = [np.array(s.split(","), np.float64) for s in te[self.col].astype(str)]
        n, L = len(te), max(len(x) for x in rows_q)
        self.Q = np.full((n, L), -1, np.int64); self.Y = np.full((n, L), -1, np.int64); self.T = np.full((n, L), -1.0)
        for r, (q_, y_, t_) in enumerate(zip(rows_q, rows_y, rows_t)):
            self.Q[r, :len(q_)] = q_; self.Y[r, :len(y_)] = y_; self.T[r, :len(t_)] = t_
        self.ul = np.unique(self.uid); uix = {u: i for i, u in enumerate(self.ul)}
        self.lrow = np.array([uix[u] for u in self.uid], np.int64)
        self.path = str(path)

    def first_attempt_flags(self):
        """v2.2 FIRST_ATTEMPT (p1_rank_horizon.py): per learner, over all of the learner's rows in file order (pre-T
        positions included): SEEN = the item occurred before; REPX = same item as the previous valid position"""
        SEENB = np.zeros(self.Q.shape, bool); REPX = np.zeros(self.Q.shape, bool); st_u = {}
        for r_, u in enumerate(self.uid):
            prev_q, seen_q = st_u.setdefault(u, [None, set()])
            for p_, v in enumerate(self.Q[r_].tolist()):
                if v < 0:
                    continue
                REPX[r_, p_] = v == prev_q; SEENB[r_, p_] = v in seen_q; prev_q = v; seen_q.add(v)
            st_u[u][0] = prev_q
        return SEENB, REPX


def load_fit(R, tf, path, T=None, keys=None):
    """scored events of one fit: post-T (T given), or exactly the given keys (keys given), or all; sorted by key"""
    A = R.npy(path)
    if A.ndim != 2 or A.shape[0] != 4:
        raise SystemExit(f"STOP: {path}: not a (row, position, p, y) array")
    ro, po = A[0].astype(np.int64), A[1].astype(np.int64)
    if len(ro) and (ro.min() < 0 or ro.max() >= tf.Q.shape[0] or po.min() < 0 or po.max() >= tf.Q.shape[1]):
        raise SystemExit(f"STOP: {path}: a key lies outside the test file")
    k = ro * 1000 + po
    if T is not None:
        mk = tf.T[ro, po] >= T
    elif keys is not None:
        mk = np.isin(k, keys)
    else:
        mk = np.ones(len(k), bool)
    ro, po, p, y, k = ro[mk], po[mk], A[2][mk].astype(np.float64), A[3][mk].astype(np.float64), k[mk]
    o = np.argsort(k, kind="mergesort"); ro, po, p, y, k = ro[o], po[o], p[o], y[o], k[o]
    if len(k) > 1 and (np.diff(k) == 0).any():
        raise SystemExit(f"STOP: {path}: a scored key occurs twice")
    if not (tf.Y[ro, po] == y).all():
        raise SystemExit(f"STOP: {path}: labels differ from the test file")
    if not np.isfinite(p).all():
        raise SystemExit(f"STOP: {path}: non-finite predictions")
    if keys is not None and len(k) != len(keys):
        raise SystemExit(f"STOP: {path}: scores {len(k)} of the {len(keys)} required keys")
    return {"k": k, "p": p, "y": y, "li": tf.lrow[ro], "ro": ro, "po": po, "path": str(path)}


def distinct_files(roles):
    """{role: path}: every role must name its own file. Files are told apart by directory and manifest, never by base
    name (X5's fused runs reuse the first-KC file names under ours_results/p1x/mkc/gt), so two roles that resolve to the
    same file stop the run instead of comparing a fit with itself"""
    seen = {}
    for role, pth in roles.items():
        real = os.path.realpath(pth)
        if real in seen:
            raise SystemExit(f"STOP: {pth} is named for two fits ({seen[real]} and {role}); files are selected by directory, not by base name")
        seen[real] = role


def restrict(fit, keep):
    return {**{n: fit[n][keep] for n in ("k", "p", "y", "li", "ro", "po")}, "path": fit["path"]}


def align(fits, mode="strict"):
    """strict: every fit scores the same keys with the same labels (else stop); common: keep the keys of all fits"""
    ref = next(iter(fits.values()))
    if mode == "strict":
        for name, x in fits.items():
            if len(x["k"]) != len(ref["k"]) or not (x["k"] == ref["k"]).all() or not (x["y"] == ref["y"]).all():
                raise SystemExit(f"STOP: {x['path']} ({name}) scores other events or labels than {ref['path']}")
        return fits, len(ref["k"])
    common = ref["k"]
    for x in fits.values():
        common = np.intersect1d(common, x["k"], assume_unique=True)
    out = {n: restrict(x, np.isin(x["k"], common)) for n, x in fits.items()}
    return out, len(common)


def coverage(fits_used, mask=None):
    """support of a cell: every fit's events under the mask; both classes per fit, events, learners"""
    x0 = next(iter(fits_used.values())); sel = np.ones(len(x0["k"]), bool) if mask is None else mask
    per_fold, both = {}, True
    for (arm, f), x in fits_used.items():
        ok = len(np.unique(x["y"][sel])) == 2
        per_fold.setdefault(str(f), True); per_fold[str(f)] &= ok; both &= ok
    n_ev, n_l = int(sel.sum()), int(len(np.unique(x0["li"][sel])))
    reasons = []
    if not both:
        reasons.append("a fold lacks one class: " + ", ".join(f for f, v in per_fold.items() if not v))
    if n_ev < MIN_EVENTS:
        reasons.append(f"{n_ev} events < {MIN_EVENTS}")
    if n_l < MIN_LEARNERS:
        reasons.append(f"{n_l} learners < {MIN_LEARNERS}")
    return {"n_events": n_ev, "n_learners": n_l, "both_classes_per_fold": per_fold, "passes_support": not reasons, "support_reasons": reasons}


class Bench:
    """one benchmark: test file, T, fits, the shared draws"""

    def __init__(self, R, name, spec, B, root):
        self.R, self.name, self.spec, self.root = R, name, spec, Path(root)
        self.folds = list(spec.get("folds", [0, 1, 2, 3, 4]))
        self.tf = TestFile(R, self.p(spec["test_file"]))
        self.T = float(R.json(self.p(spec["T_from"]))["T"]) if spec.get("T_from") else None
        self.D = FB.Draws(name, len(self.tf.ul), B, n_folds=len(self.folds))
        self.tables, self.npz = {}, {}

    def p(self, rel):
        q = Path(rel)
        return q if q.is_absolute() else self.root / q

    def fits(self, arm_files, mode="strict"):
        """{(arm, model, fold): fit} for {(arm, model): [path per fold]}"""
        raw = {}
        for (arm, m), paths in arm_files.items():
            if len(paths) != len(self.folds):
                raise SystemExit(f"STOP: {self.name} {arm} {m}: {len(paths)} files for {len(self.folds)} folds")
        distinct_files({(arm, m, f): self.p(pth) for (arm, m), paths in arm_files.items() for f, pth in zip(self.folds, paths)})
        for (arm, m), paths in arm_files.items():
            for f, pth in zip(self.folds, paths):
                raw[(arm, m, f)] = load_fit(self.R, self.tf, self.p(pth), T=self.T)
        return align(raw, mode)

    def table(self, fits, arm, m, mask=None, tag=""):
        key = (arm, m, tag)
        if key not in self.tables:
            t = {}
            for f in self.folds:
                x = fits[(arm, m, f)]; s = np.ones(len(x["k"]), bool) if mask is None else mask
                t[f] = {"0": FB.fit_auc(x["p"][s], x["y"][s], x["li"][s], self.D)}
            self.tables[key] = t
        return self.tables[key]

    def contrast(self, name, A, B_, cov):
        c = FB.paired_contrast(A, B_, self.D.M, self.folds)
        s = FB.summary(c); s.update(cov)
        if c.get("evaluable"):
            self.npz[f"{self.name}|{name}"] = c["draws"]
        if not cov["passes_support"]:
            s["support_note"] = "not evaluable under the support rule: " + "; ".join(cov["support_reasons"])
        return c, s


def gated(s, rule, yes, no):
    """reading label: support first, then the rule"""
    if not s.get("evaluable"):
        return f"not evaluable ({s.get('reason', '')})"
    if not s.get("passes_support"):
        return "not evaluable (" + "; ".join(s["support_reasons"]) + ")"
    return yes if rule(s) else no


# ------------------------------------------------------------------ items
def run_pgext(spec, R, B, out):
    res, verdict_cells = {}, []
    for ds, bs in spec["benchmarks"].items():
        bn = Bench(R, ds, bs, B, spec.get("root", "."))
        models = list(bs["fits"])
        files = {(arm, m): bs["fits"][m][arm] for m in models for arm in ("S", "G", "PG")}
        fits, nk = bn.fits(files)
        r = {"T": bn.T, "time_column": bn.tf.col, "n_scored_keys": nk, "draws": bn.D.info(), "models": {}}
        subsets = [("all", None)]
        if bs.get("first_attempt"):
            SEENB, _ = bn.tf.first_attempt_flags(); x0 = next(iter(fits.values()))
            subsets.append(("first_attempt", ~SEENB[x0["ro"], x0["po"]]))
        for m in models:
            r["models"][m] = {}
            for sname, mask in subsets:
                tabs = {a: bn.table(fits, a, m, mask, sname) for a in ("S", "G", "PG")}
                cells = {}
                for a, b_ in (("S", "PG"), ("S", "G"), ("PG", "G")):
                    cov = coverage({(a, f): fits[(a, m, f)] for f in bn.folds} | {(b_, f): fits[(b_, m, f)] for f in bn.folds}, mask)
                    _, s = bn.contrast(f"{m}|{sname}|{a}-{b_}", tabs[a], tabs[b_], cov)
                    cells[f"{a}-{b_}"] = s
                if sname == "all":
                    cells["S-PG"]["label"] = gated(cells["S-PG"], FB.lower_bound_positive, "S-PG paired lower bound > 0",
                                                   "S-PG paired lower bound not > 0")
                    verdict_cells.append((ds, m, cells["S-PG"]["label"] == "S-PG paired lower bound > 0"))
                else:
                    for s in cells.values():
                        s["label"] = "descriptive (learner-level first attempts; no reading rule)"
                r["models"][m][sname] = cells
        res[ds] = r
        out["npz"].update(bn.npz)
    pre = spec.get("prechecks", {})
    all_ok = len(verdict_cells) == 4 and all(v for _, _, v in verdict_cells)
    out["verdict"] = {"cells": {f"{d}|{m}": v for d, m, v in verdict_cells}, "prechecks": pre,
                      "sentence_allowed": bool(all_ok and pre.get("n24") == "PASS"),
                      "sentence": "both models replicate the S-PG direction on both external sources" if all_ok and pre.get("n24") == "PASS"
                      else "cell by cell (the replication sentence is not written)"}
    return res


def run_min2(spec, R, B, out):
    res = {}
    for ds, bs in spec["benchmarks"].items():
        bn = Bench(R, ds, bs, B, spec.get("root", "."))
        alias = bs.get("alias", {})                                      # e.g. {"G2": "G", "PG2": "PG"}: no restorable prefix
        r = {"T": bn.T, "n_scored_keys": None, "draws": bn.D.info(), "alias": alias, "models": {}}
        files = {}
        for m, arms in bs["fits"].items():
            for arm in ("S", "G", "PG", "G2", "PG2"):
                if arm in alias:
                    continue
                files[(arm, m)] = arms[arm]
        fits, r["n_scored_keys"] = bn.fits(files)
        for m in bs["fits"]:
            tab = {a: bn.table(fits, alias.get(a, a), m) for a in ("S", "G", "PG", "G2", "PG2")}
            cells, draws = {}, {}
            for a, b_ in (("S", "G2"), ("S", "PG2"), ("G2", "G"), ("PG2", "PG"), ("S", "G"), ("S", "PG")):
                cov = coverage({(x, f): fits[(alias.get(x, x), m, f)] for x in (a, b_) for f in bn.folds})
                c, s = bn.contrast(f"{m}|{a}-{b_}", tab[a], tab[b_], cov)
                cells[f"{a}-{b_}"] = s; draws[f"{a}-{b_}"] = c
                if a == "S" and b_ in ("G2", "PG2"):
                    s["label"] = gated(s, FB.lower_bound_positive, "positive gap remains (paired lower bound > 0)", "positive gap not shown")
                elif b_ in ("G", "PG") and a in ("G2", "PG2"):
                    if a in alias:
                        s["label"] = "no restorable prefix: the change is 0 by definition"
                    else:
                        s["label"] = gated(s, lambda z: FB.inside(z, -1.0, 1.0), "robust to the minimum-length rule within one point",
                                           "not shown to be within one point")
            idn = {}
            for a2, base in (("G2", "G"), ("PG2", "PG")):
                c1, c2, c3 = draws[f"S-{a2}"], draws[f"{a2}-{base}"], draws[f"S-{base}"]
                if all(c.get("evaluable") for c in (c1, c2, c3)):
                    d = np.abs(c1["draws"] + c2["draws"] - c3["draws"]); d = d[~np.isnan(d)]
                    idn[f"S-{a2} + {a2}-{base} - (S-{base})"] = {"max_abs_auc": float(d.max()) if len(d) else 0.0,
                                                                  "point_abs_auc": abs(c1["point"] + c2["point"] - c3["point"])}
            cells["identity"] = idn
            r["models"][m] = cells
        res[ds] = r
        out["npz"].update(bn.npz)
    return res


def run_esel(spec, R, B, out, out_path):
    res, choices = {}, {}
    for ds, bs in spec["benchmarks"].items():
        sel = bs["selection"]; root = Path(spec.get("root", "."))
        P = lambda x: Path(x) if Path(x).is_absolute() else root / x  # noqa: E731
        stf = TestFile(R, P(sel["test_file"]))
        sk = R.csv(P(sel["sel_keys"]))
        keys = np.unique(sk["row"].to_numpy(np.int64) * 1000 + sk["pos"].to_numpy(np.int64))
        folds = list(bs.get("folds", [0, 1, 2, 3, 4]))
        rec = {"n_selection_events": int(len(keys)), "n_selection_learners": int(len(np.unique(stf.uid[keys // 1000]))), "protocols": {}}
        distinct_files({(prot, m, f): P(pth) for prot in ("selrl70", "selpg50") for m in ("dkt", "akt") for f, pth in zip(folds, sel["fits"][prot][m])})
        both = True
        for prot in ("selrl70", "selpg50"):
            rec["protocols"][prot] = {}
            for m in ("dkt", "akt"):
                aucs = []
                for f, pth in zip(folds, sel["fits"][prot][m]):
                    x = load_fit(R, stf, P(pth), keys=keys)
                    both &= len(np.unique(x["y"])) == 2
                    aucs.append(FB.point_auc(x["p"], x["y"]))
                rec["protocols"][prot][m] = {"fold_auc_points": [100 * a for a in aucs], "auc_points": 100 * float(np.mean(aucs)), "_auc": float(np.mean(aucs))}
            a_d, a_a = rec["protocols"][prot]["dkt"].pop("_auc"), rec["protocols"][prot]["akt"].pop("_auc")
            rec["protocols"][prot]["choice"] = "akt" if a_a > a_d else "dkt"        # full precision; a tie goes to DKT
        reasons = ([] if both else ["a fold lacks one class"]) + ([f"{rec['n_selection_events']} events < {MIN_EVENTS}"] if rec["n_selection_events"] < MIN_EVENTS else []) \
            + ([f"{rec['n_selection_learners']} learners < {MIN_LEARNERS}"] if rec["n_selection_learners"] < MIN_LEARNERS else [])
        rec["selection_support"] = {"passes": not reasons, "reasons": reasons}
        rec["clock_basis"] = bs.get("clock_basis", "unverified")
        if sel.get("sel_info"):                                       # N4's record: the clock the split was built with
            si = R.json(P(sel["sel_info"])); rec["clock"] = si.get("clock"); rec["sel_info_support"] = si.get("support")
        rec["release_clock_caveat"] = bool(reasons or rec["clock_basis"] != "verified" or rec.get("clock") == "release")
        choices[ds] = rec
    lock = Path(str(out_path).replace(".json", "") + "_selection.json")            # the choices are fixed before evaluation
    lock.write_text(json.dumps(choices, indent=1) + "\n")
    lock_sha = hashlib.sha256(lock.read_bytes()).hexdigest()
    out["selection_lock"] = {"path": str(lock), "sha256": lock_sha}
    for ds, bs in spec["benchmarks"].items():
        rec = choices[ds]
        ch_pg, ch_rl = rec["protocols"]["selpg50"]["choice"], rec["protocols"]["selrl70"]["choice"]
        bn = Bench(R, ds, bs["evaluation"], B, spec.get("root", "."))
        files = {("PGT1", m): bs["evaluation"]["fits"][m] for m in ("dkt", "akt")}
        fits, nk = bn.fits(files)
        tabs = {m: bn.table(fits, "PGT1", m) for m in ("dkt", "akt")}
        cov = coverage({(m, f): fits[("PGT1", m, f)] for m in ("dkt", "akt") for f in bn.folds})
        late = {m: FB.summary(FB.fold_level(tabs[m], bn.D.M, bn.folds)) for m in ("dkt", "akt")}
        _, s = bn.contrast("PG@T0 choice - random-protocol choice", tabs[ch_pg], tabs[ch_rl], cov)
        if ch_pg == ch_rl:
            s["label"] = "both protocols select the same architecture (no direction)"
        else:
            s["label"] = gated(s, FB.lower_bound_positive, "direction sentence allowed (paired lower bound > 0)", "no direction sentence")
        if rec["release_clock_caveat"]:
            s["qualifier"] = "retrospective comparison on the release clock"
        res[ds] = {"selection": rec, "evaluation": {"T1": bn.T, "n_scored_keys": nk, "draws": bn.D.info(), "late_auc": late,
                                                    "choice_pg_t0": ch_pg, "choice_random": ch_rl, "difference": s}}
        out["npz"].update(bn.npz)
    return res


def run_mkc(spec, R, B, out):
    res = {}
    for ds, bs in spec["benchmarks"].items():
        bn = Bench(R, ds, bs, B, spec.get("root", "."))
        files = {}
        for pipe in ("fused", "first"):
            for m, arms in bs["fits"][pipe].items():
                for arm in ("S", "G"):
                    files[(f"{pipe}:{arm}", m)] = arms[arm]
        raw = {}
        distinct_files({(arm, m, f): bn.p(pth) for (arm, m), paths in files.items() for f, pth in zip(bn.folds, paths)})
        for (arm, m), paths in files.items():
            for f, pth in zip(bn.folds, paths):
                raw[(arm, m, f)] = load_fit(R, bn.tf, bn.p(pth), T=bn.T)
        counts = {pipe: {f"{arm}|{m}|f{f}": int(len(x["k"])) for (arm, m, f), x in raw.items() if arm.startswith(pipe)} for pipe in ("fused", "first")}
        fits, ncommon = align(raw, "common")
        r = {"T": bn.T, "draws": bn.D.info(), "eligible_keys_per_fit": counts, "n_common_keys": ncommon, "models": {}}
        for m in bs["fits"]["fused"]:
            fold_rule, why = {}, []
            for f in bn.folds:
                cov_f = coverage({(a, f): fits[(a, m, f)] for a in ("fused:S", "fused:G", "first:S", "first:G")})
                fold_rule[str(f)] = {k: cov_f[k] for k in ("n_events", "n_learners", "passes_support", "support_reasons")}
                if not cov_f["passes_support"]:
                    why.append(f"fold {f}: " + "; ".join(cov_f["support_reasons"]))
            cov = coverage({(a, f): fits[(a, m, f)] for a in ("fused:S", "fused:G", "first:S", "first:G") for f in bn.folds})
            if why:
                cov["passes_support"] = False; cov["support_reasons"] = why
            t = {a: bn.table(fits, a, m) for a in ("fused:S", "fused:G", "first:S", "first:G")}
            c_fu, s_fu = bn.contrast(f"{m}|fused S-G", t["fused:S"], t["fused:G"], cov)
            c_fi, s_fi = bn.contrast(f"{m}|first-KC S-G", t["first:S"], t["first:G"], cov)
            d = FB.difference(c_fu, c_fi); s_d = FB.summary(d); s_d.update(cov)
            if d.get("evaluable"):
                bn.npz[f"{ds}|{m}|pipeline difference"] = d["draws"]
            s_fu["label"] = gated(s_fu, FB.lower_bound_positive, "positive gap reproduced with the fused pipeline", "positive gap not shown with the fused pipeline")
            s_fi["label"] = "reference (first-KC pipeline, registered fits)"
            s_d["label"] = gated(s_d, lambda z: FB.inside(z, -1.0, 1.0), "pipelines within one point", "pipelines not shown to be within one point")
            r["models"][m] = {"fused S-G": s_fu, "first-KC S-G": s_fi, "pipeline difference": s_d, "folds": fold_rule}
        recs = []
        for rp in bs.get("selection_records", []):                   # validation-only records; keys naming a test quantity are never read
            d = R.json(bn.p(rp))
            recs.append({"file": str(rp), **{k: v for k, v in d.items() if "test" not in k.lower()}})
        r["selection_records"] = recs
        res[ds] = r
        out["npz"].update(bn.npz)
    return res


# ------------------------------------------------------------------ specs of the real layout
def make_spec(item, kit):
    K = Path(kit); F = range(5)
    gp = lambda ds, m, tag="": [f"ours_results/gt/plugin_pred/{ds}_{m}_none{tag}_test_fold{f}.npy" for f in F]  # noqa: E731
    xp = lambda sub, ds, m: [f"ours_results/p1x/{sub}/gt/plugin_pred/{ds}_{m}_none_test_fold{f}.npy" for f in F]  # noqa: E731
    base = lambda ds: {"test_file": f"ours_data/{ds}/test_sequences_quelevel.csv", "T_from": f"pykt-toolkit/data/{ds}_gt70/gt_info.json", "folds": list(F)}  # noqa: E731
    if item == "pgext":
        b = {}
        for ds in ("junyi2015", "slepemapy"):
            b[ds] = {**base(ds), "first_attempt": ds == "junyi2015",
                     "fits": {m: {"S": gp(ds, m), "G": gp(f"{ds}_gt70", m), "PG": xp("pgext", f"{ds}_pg70u", m)} for m in ("dkt", "akt")}}
        return {"item": item, "root": str(K), "B": 1000, "benchmarks": b, "prechecks": {"n24": "set to PASS after n24 v2.2 passes on both libraries"}}
    if item == "min2":
        b = {}
        for ds in ("assist2017", "nips_task34"):
            b[ds] = {**base(ds), "alias": {}, "fits": {m: {"S": gp(ds, m), "G": gp(f"{ds}_gt70", m), "PG": gp(f"{ds}_pg70u", m),
                                                            "G2": xp("min2", f"{ds}_gt70m2", m), "PG2": xp("min2", f"{ds}_pg70um2", m)}
                                                        for m in ("dkt", "sakt")}}
        return {"item": item, "root": str(K), "B": 2000, "benchmarks": b}
    if item == "esel":
        b = {}
        for ds in ("assist2017", "slepemapy"):                       # PG@T1: AS2017 registered fits, Slepemapy the X2 fits
            evf = {m: (gp(f"{ds}_pg70u", m) if ds == "assist2017" else xp("pgext", f"{ds}_pg70u", m)) for m in ("dkt", "akt")}
            b[ds] = {"selection": {"test_file": f"pykt-toolkit/data/{ds}_selcommon/test_sequences_quelevel.csv",   # N4's shared folder
                                   "sel_keys": f"pykt-toolkit/data/{ds}_selcommon/sel_keys.csv",
                                   "sel_info": f"pykt-toolkit/data/{ds}_selcommon/sel_info.json",
                                   "fits": {prot: {m: xp("esel", f"{ds}_{prot}", m) for m in ("dkt", "akt")} for prot in ("selrl70", "selpg50")}},
                     "folds": list(F), "clock_basis": "unverified (set to verified only after the P1R7-MC2 clock table confirms it)",
                     "evaluation": {**base(ds), "fits": evf}}
        return {"item": item, "root": str(K), "B": 2000, "benchmarks": b}
    if item == "mkc":
        ds = "algebra2005"
        return {"item": item, "root": str(K), "B": 2000, "benchmarks": {ds: {**base(ds), "fits": {
            "first": {m: {"S": gp(ds, m), "G": gp(f"{ds}_gt70", m)} for m in ("dkt", "sakt")},
            "fused": {m: {"S": xp("mkc", ds, m), "G": xp("mkc", f"{ds}_gt70", m)} for m in ("dkt", "sakt")}}, "selection_records": []}}}
    raise SystemExit(f"unknown item {item}")


def main(argv):
    if argv and argv[0] == "make_spec":
        ap = argparse.ArgumentParser(prog="p1x_newexp.py make_spec")
        ap.add_argument("item", choices=["pgext", "min2", "esel", "mkc"]); ap.add_argument("--kit", required=True); ap.add_argument("--out", default="")
        a = ap.parse_args(argv[1:])
        txt = json.dumps(make_spec(a.item, a.kit), indent=1)
        (Path(a.out).write_text(txt + "\n") if a.out else print(txt))
        return 0
    ap = argparse.ArgumentParser(prog="p1x_newexp.py")
    ap.add_argument("item", choices=["pgext", "min2", "esel", "mkc"]); ap.add_argument("--spec", required=True)
    ap.add_argument("--manifest", action="append", required=True); ap.add_argument("--out", required=True); ap.add_argument("--B", type=int, default=0)
    a = ap.parse_args(argv)
    spec_raw = Path(a.spec).read_bytes(); spec = json.loads(spec_raw.decode("utf-8"))
    if spec.get("item") != a.item:
        raise SystemExit(f"STOP: the spec is for {spec.get('item')}, not {a.item}")
    B = a.B or int(spec.get("B") or DEFAULT_B[a.item])
    R = Reader(a.manifest)
    out = {"item": a.item, "created": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "B": B,
           "tool": {"path": str(Path(__file__).resolve()), "sha256": SK.sha256_file(Path(__file__).resolve())},
           "foldboot": {"path": str(Path(FB.__file__).resolve()), "sha256": SK.sha256_file(Path(FB.__file__).resolve())},
           "spec": {"path": str(Path(a.spec).resolve()), "sha256": hashlib.sha256(spec_raw).hexdigest()},
           "manifests": R.mshas, "rule": {"min_events": MIN_EVENTS, "min_learners": MIN_LEARNERS}, "npz": {}}
    if a.item == "pgext":
        out["benchmarks"] = run_pgext(spec, R, B, out)
    elif a.item == "min2":
        out["benchmarks"] = run_min2(spec, R, B, out)
    elif a.item == "esel":
        out["benchmarks"] = run_esel(spec, R, B, out, a.out)
    else:
        out["benchmarks"] = run_mkc(spec, R, B, out)
    npz = out.pop("npz")
    npz_path = Path(str(a.out).replace(".json", "") + "_draws.npz")
    np.savez_compressed(npz_path, **{k.replace("/", "_"): v for k, v in npz.items()})
    out["draws_file"] = {"path": str(npz_path), "sha256": SK.sha256_file(npz_path), "keys": sorted(npz)}
    out["files_read"] = R.read
    Path(a.out).write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"{a.item}: {len(out['benchmarks'])} benchmark(s), {len(R.read)} files read and hash-checked, B={B}; wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
