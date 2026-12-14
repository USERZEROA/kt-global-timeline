"""Synthetic kit for the fixtures of Addendum v2.4 (interface S13 of analysis/v24_interfaces.md; item B07).
Owner: package B (packages A, C and D import it and ask B for extensions). Every value is drawn from a fixed
random generator: no real data, no prediction, log or result file is read.

The kit has the layout the analysis scripts expect:
  <root>/ours_data/<ds>/test_sequences_quelevel.csv          fold, uid, questions, concepts, responses, timestamps,
                                                             selectmasks (rows of at most 200 positions, -1 padding)
  <root>/ours_data/<ds>/train_valid_sequences_quelevel.csv   S arm: development learners, folds 0-4 by learner
  <root>/pykt-toolkit/data/<ds>_gt<q>/gt_info.json           {"T": float ms}
  <root>/pykt-toolkit/data/<ds>_gt<q>/train_valid_sequences_quelevel.csv     G: rows cut at T
  <root>/pykt-toolkit/data/<ds>_pg<q>u/train_valid_sequences_quelevel.csv    PG: G rows + test learners' pre-T
                                                                             prefixes, one fold per learner
  <root>/pykt-toolkit/data/<ds>_r<q>{,b,c}/train_valid_sequences_quelevel.csv R: full-period rows sampled
  <root>/ours_results/...                                    prediction files [4, n] float64 on every scored key
  <root>/school_map.csv, <root>/kit_files.json               school per test learner; every file with SHA-256

Scored keys follow the scoring domain of checks/eligibility_table.py: position t >= 1 with responses[t-1] != -1,
responses[t] != -1 and selectmasks[t] != -1.

    from fixtures_v24 import make_kit
    info = make_kit(tmpdir, models=("akt", "bestlrplus"), arms=("S", "G", "PG"), kinds={("akt", "S"): "perfect"})

Prediction kinds: "const" (0.5), "perfect" (0.25 + 0.5 y + tiny noise), "r<x>" (logistic of x (2y - 1) + N(0, 1)),
"inv" (perfectly wrong). kinds keys: (model, arm), (model, arm, fold) or (model, arm, fold, seed); the most
specific wins. Default by arm: S r1.2, G r0.9, PG r1.0, R r1.0, P r1.0, LP r1.0.
"""
import hashlib
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

DAYMS = 86_400_000
BASE = 1_500_000_000_000
LROW = 200
DEFAULT_KIND = {"S": "r1.2", "G": "r0.9", "PG": "r1.0", "R": "r1.0", "P": "r1.0", "LP": "r1.0"}
CROSS = {"ours": "s_full", "pop_only": "pop_only", "marginal": "marginal"}


def _seq(v):
    return ",".join(str(int(x)) for x in v)


def _learners(rng, uids, n_items, n_concepts, days, t0=0):
    """per learner: (uid, t[ms], item, concept, y); about 150 events over `days` days, every 7th learner 260
    (two rows); items drift slowly so some items are new after each cut-off"""
    out = []
    for k, u in enumerate(uids):
        n = 260 if k % 7 == 0 else 150
        t = BASE + t0 + np.sort(rng.integers(0, days * DAYMS, size=n)) + k
        lo = (np.arange(n) * n_items // (2 * n)).astype(np.int64)            # later events reach higher item IDs
        it = np.minimum(lo + rng.integers(0, n_items // 2 + 1, size=n), n_items - 1)
        c = it % n_concepts
        y = (rng.random(n) < 0.6).astype(np.int64)
        out.append((u, t.astype(np.int64), it, c, y))
    return out


def _rows(learners, fold_of=None, cut=None, min_len=3):
    """split learners into rows of <= 200 positions; cut: keep events with t < cut (rows shorter than min_len
    dropped, as the minimum-row rule of the G arm)"""
    rows = []
    for u, t, it, c, y in learners:
        keep = np.ones(len(t), bool) if cut is None else (t < cut)
        t2, it2, c2, y2 = t[keep], it[keep], c[keep], y[keep]
        for s in range(0, len(t2), LROW):
            if len(t2[s:s + LROW]) < min_len:
                continue
            rows.append({"fold": -1 if fold_of is None else fold_of(u), "uid": u, "questions": _seq(it2[s:s + LROW]),
                         "concepts": _seq(c2[s:s + LROW]), "responses": _seq(y2[s:s + LROW]),
                         "timestamps": _seq(t2[s:s + LROW]), "selectmasks": _seq(np.ones(len(t2[s:s + LROW])))})
    return pd.DataFrame(rows, columns=["fold", "uid", "questions", "concepts", "responses", "timestamps", "selectmasks"])


def _pad(df):
    """test file: pad every row to 200 positions with -1 (as pyKT's question-level files)"""
    def p(s):
        v = s.split(","); return ",".join(v + ["-1"] * (LROW - len(v)))
    df = df.copy()
    for col in ("questions", "concepts", "responses", "timestamps", "selectmasks"):
        df[col] = df[col].map(p)
    return df


def scored_keys(test_df):
    """(row, pos, label, item, time) of every scored position of a test file, sorted by key"""
    R, P, Y, I, T = [], [], [], [], []
    for i, (qs, rs, ts, sm) in enumerate(zip(test_df["questions"], test_df["responses"], test_df["timestamps"],
                                             test_df["selectmasks"])):
        q = np.array(qs.split(","), np.int64); r = np.array(rs.split(","), np.int64)
        t = np.array(ts.split(","), np.int64); s = np.array(sm.split(","), np.int64)
        p = np.arange(1, len(q))[(r[:-1] != -1) & (r[1:] != -1) & (s[1:] != -1)]
        R.append(np.full(len(p), i)); P.append(p); Y.append(r[p]); I.append(q[p]); T.append(t[p])
    return tuple(np.concatenate(a) for a in (R, P, Y, I, T))


def _kind_p(kind, y, g):
    if kind == "const":
        return np.full(len(y), 0.5)
    if kind == "perfect":
        return 0.25 + 0.5 * y + 0.01 * g.random(len(y))
    if kind == "inv":
        return 0.75 - 0.5 * y + 0.01 * g.random(len(y))
    if kind.startswith("r"):
        z = float(kind[1:]) * (2 * y - 1) + g.normal(size=len(y))
        return 1.0 / (1.0 + np.exp(-z))
    raise ValueError(f"unknown prediction kind {kind!r}")


def _suffix(arm, q, rdraw=None):
    return {"S": "", "G": f"_gt{q}", "PG": f"_pg{q}u", "P": f"_p{q}", "LP": f"_lp{q}"}.get(arm) if arm != "R" else "_" + rdraw


def _pred_path(root, ds, model, suf, st, f):
    R = root / "ours_results"
    if model in CROSS:
        tag = CROSS[model]
        return (R / ("strict" if tag == "s_full" else "gt") / f"{ds}_question_{tag}_test_fold{f}.npy") if suf == "" \
            else R / "gt" / f"{ds}{suf}_question_{tag}_test_fold{f}.npy"
    if model == "bestlrplus":
        return R / "gt_bestlr" / f"{ds}{suf}_question_bestlrplus_test_fold{f}.npy"
    return R / "gt" / "plugin_pred" / f"{ds}{suf}_{model}_none{st}_test_fold{f}.npy"


def make_kit(root, *, benchmarks=("fx",), n_folds=5, n_learners=40, n_dev_learners=60, n_items=30, n_concepts=8,
             cutoffs=("50", "60", "70", "80", "90"), q_main="70", models=("ours", "akt", "qdkt", "bestlrplus"),
             arms=("S", "G", "PG", "R"), seeds=(0,), r_draws=None, kinds=None, n_schools=6, days=100, seed=20261213):
    """Write a synthetic kit under `root` (created; must not exist or be empty) and return a dict:
    {"root", "benchmarks", "T": {q: T_ms}, "n_test_learners", "n_test_rows", "n_scored", "test_learners",
     "files": {relative path: sha256}}.
    G is written at every cut-off in `cutoffs`; PG, R, P and LP only at q_main. Deterministic models (the probe and
    Best-LR+) get seed 0 only. r_draws default: ('r<q_main>',)."""
    root = Path(root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty")
    r_draws = tuple(r_draws) if r_draws else (f"r{q_main}",)
    kinds = dict(kinds or {})
    rng = np.random.default_rng(seed)
    T = {q: float(BASE + int(q) * DAYMS) for q in cutoffs}
    info = {"root": str(root), "benchmarks": list(benchmarks), "T": T}
    for ds in benchmarks:
        test_uids = np.arange(9000, 9000 + n_learners); dev_uids = np.arange(1000, 1000 + n_dev_learners)
        L_test = _learners(rng, test_uids, n_items, n_concepts, days)
        L_dev = _learners(rng, dev_uids, n_items, n_concepts, days)
        fold_of = lambda u: int(u) % n_folds                               # noqa: E731
        src = root / "ours_data" / ds; src.mkdir(parents=True, exist_ok=True)
        test_df = _pad(_rows(L_test, min_len=1))
        test_df.to_csv(src / "test_sequences_quelevel.csv", index=False)
        _rows(L_dev, fold_of).to_csv(src / "train_valid_sequences_quelevel.csv", index=False)
        data = root / "pykt-toolkit" / "data"
        for q in cutoffs:
            d = data / f"{ds}_gt{q}"; d.mkdir(parents=True, exist_ok=True)
            (d / "gt_info.json").write_text(json.dumps({"T": T[q]}), encoding="utf-8")
            _rows(L_dev, fold_of, cut=T[q]).to_csv(d / "train_valid_sequences_quelevel.csv", index=False)
        if "PG" in arms:                                                    # G rows + test learners' pre-T prefixes
            d = data / f"{ds}_pg{q_main}u"; d.mkdir(parents=True, exist_ok=True)
            pg_fold = lambda u: int(zlib.crc32(str(u).encode())) % n_folds  # noqa: E731
            pd.concat([_rows(L_dev, fold_of, cut=T[q_main]), _rows(L_test, pg_fold, cut=T[q_main])]).to_csv(
                d / "train_valid_sequences_quelevel.csv", index=False)
        if "R" in arms:                                                     # full-period rows, sampled per draw
            for rd in r_draws:
                d = data / f"{ds}_{rd}"; d.mkdir(parents=True, exist_ok=True)
                full = _rows(L_dev, fold_of)
                g = np.random.default_rng(zlib.crc32(f"{ds}|{rd}".encode()))
                full.iloc[np.sort(g.choice(len(full), size=max(1, int(0.7 * len(full))), replace=False))].to_csv(
                    d / "train_valid_sequences_quelevel.csv", index=False)
        ro, po, y, it, tt = scored_keys(test_df)
        for m in models:
            m_seeds = (0,) if (m in CROSS or m == "bestlrplus") else tuple(seeds)
            cells = []
            for a in arms:
                if a == "G":
                    cells += [(a, q, None) for q in cutoffs]
                elif a == "R":
                    cells += [(a, q_main, rd) for rd in r_draws]
                else:
                    cells.append((a, q_main, None))
            for a, q, rd in cells:
                suf = _suffix(a, q, rd)
                for s in m_seeds:
                    st = "" if s == 0 else f"_s{s}"
                    for f in range(n_folds):
                        kind = kinds.get((m, a, f, s), kinds.get((m, a, f), kinds.get((m, a), DEFAULT_KIND.get(a, "r1.0"))))
                        g = np.random.default_rng(zlib.crc32(f"{ds}|{m}|{suf}|{st}|{f}".encode()))
                        A = np.stack([ro.astype(np.float64), po.astype(np.float64), _kind_p(kind, y.astype(np.float64), g),
                                      y.astype(np.float64)])
                        p = _pred_path(root, ds, m, suf, st, f); p.parent.mkdir(parents=True, exist_ok=True)
                        np.save(p, A)
        uniq = np.unique(test_df["uid"].to_numpy())
        pd.DataFrame([(ds, str(u), f"s{int(u) % n_schools}") for u in uniq[:-2]], columns=["dataset", "uid", "school"]).to_csv(
            root / "school_map.csv", mode="a", header=not (root / "school_map.csv").exists(), index=False)
        info.update({"n_test_learners": int(len(uniq)), "n_test_rows": int(len(test_df)), "n_scored": int(len(ro)),
                     "test_learners": [int(u) for u in uniq]})
    files = {}
    for p in sorted(root.rglob("*")):
        if p.is_file():
            files[p.relative_to(root).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    (root / "kit_files.json").write_text(json.dumps(files, indent=1, sort_keys=True), encoding="utf-8")
    info["files"] = files
    return info


def fixed_fold_aucs(n_pos, n_neg, auc):
    """Scores (pos, neg) whose AUC is exactly `auc` (a multiple of 1 / (n_pos * n_neg)), for fixed-learner fixtures
    such as S = (70, 70, 70, 80, 80) points. Package B extends this helper as the section 6 fixtures need."""
    target = round(auc * n_pos * n_neg)
    if abs(target - auc * n_pos * n_neg) > 1e-9:
        raise ValueError("auc must be a multiple of 1 / (n_pos * n_neg)")
    neg = np.arange(n_neg, dtype=np.float64)                              # negatives at 0..n_neg-1
    pos = np.full(n_pos, -0.5)
    left = target
    for i in range(n_pos):                                                # each positive beats k negatives
        k = min(n_neg, left); pos[i] = k - 0.5; left -= k
    scale = lambda x: 0.01 + 0.98 * (x + 1.0) / (n_neg + 1)               # noqa: E731  same monotone map for both
    return scale(pos), scale(neg)
