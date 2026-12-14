"""Checks 12.2 (fit inputs), 12.3 (test histories), 12.6 (P, LP and V inputs) and X3 (full path of the restored
two-interaction prefixes, section 13.9 / r31 redteam-PC3) of Addendum v2.2 section 12; items E02, E03, E06 and E17 of the
v2.4 work plan (package C). Split metadata and the loader caches only; no prediction, log or result file is opened.

The pyKT wrappers read each arm's split through KTQueDataset, which caches the parsed rows of a fold set in
`<file>_<folds>_qlevel.pkl` and reuses that cache whenever it exists. The inputs below are derived independently from the CSV
(questions, concepts, responses, times, selectmasks; masks = response at t-1 and t present; smasks = selectmask != -1 from
position 1), and compared with every cache on disk:
- 12.2 / 12.6, per arm and fold f: the fitting cache (folds other than f) and the validation cache (fold f) equal the
  file; the development learners keep their fold in every arm (S is the reference); PG test-learner prefixes sit in one
  fold each; for V (v70f<f>): the fitting rows equal those of S and the validation rows equal those of G, as multisets.
  No run kept a record of the fitted object or of the cache it read, so a consistent fold is "not_verifiable" with that
  reason (section 12(c)); an inconsistency is a "mismatch".
- 12.3, per arm: the test file equals the analysis test file (ours_data/<ds>) row by row, and its cache equals the file.
- X3, arms gt70m2 / pg70um2: every row with exactly two positions has its second response in the loss and validation mask
  (masks & smasks), the mask every pyKT wrapper uses (forward: m = masks & smasks); counts by fold role.

python -I checks/c12_fit_inputs.py <kit> <out dir> <benchmark>    -> <out dir>/12.2_<ds>.tsv, 12.3_<ds>.tsv, 12.6_<ds>.tsv,
                                                                    X3.fullpath_<ds>.tsv, c12_fit_inputs_<ds>.json
python -I checks/c12_fit_inputs.py --fixtures
"""
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ARM = {"": "S", "gt": "G", "pg": "PG", "r": "R", "p": "P", "lp": "LP", "v": "V"}


def derive(df, maxc):
    """the arrays KTQueDataset.__load_data__ builds, derived here from the CSV rows (independently of pyKT)"""
    n = len(df)
    q = np.array([[int(x) for x in s.split(",")] for s in df["questions"].astype(str)], np.int64)
    r = np.array([[int(x) for x in s.split(",")] for s in df["responses"].astype(str)], np.float32)
    sm = np.array([[int(x) for x in s.split(",")] for s in df["selectmasks"].astype(str)], np.int64)
    c = np.full(q.shape + (maxc,), -1, np.int64)
    for i, s in enumerate(df["concepts"].astype(str)):
        for t, cc in enumerate(s.split(",")):
            if cc != "-1":
                v = [int(x) for x in cc.split("_")]; c[i, t, :len(v)] = v
    out = {"qseqs": q, "cseqs": c, "rseqs": r, "smasks": sm[:, 1:] != -1, "masks": (r[:, :-1] != -1) & (r[:, 1:] != -1)}
    for col, key in (("timestamps", "tseqs"), ("usetimes", "utseqs")):
        if col in df.columns:
            out[key] = np.array([[int(float(x)) for x in s.split(",")] for s in df[col].astype(str)], np.int64)
    assert all(len(v) == n for v in out.values())
    return out


def same(cache, ref):
    """compare a cache dict (torch tensors or arrays) with the derived arrays; returns list of differing keys"""
    bad = []
    for k, v in ref.items():
        if k not in cache:
            bad.append(f"{k} missing"); continue
        a = cache[k].numpy() if hasattr(cache[k], "numpy") else np.asarray(cache[k])
        if len(a) == 0 and len(v) == 0:
            continue
        if a.shape != v.shape or not np.array_equal(a.astype(np.float64), v.astype(np.float64)):
            bad.append(k)
    return bad


def rowset(df, cols=("uid", "questions", "concepts", "responses", "selectmasks")):
    return Counter(tuple(str(x) for x in t) for t in df[list(cols)].itertuples(index=False))


def fixtures():
    import pandas as pd
    ok = []

    def chk(name, c):
        ok.append(bool(c)); print(f"  {'PASS' if c else 'FAIL'}  {name}")
    pad = lambda v: ",".join(str(x) for x in v + [-1] * (6 - len(v)))  # noqa: E731
    df = pd.DataFrame({"fold": [0, 1, 0], "uid": [1, 2, 3], "questions": [pad([1, 2, 3]), pad([4, 5]), pad([1, 1, 2, 2])],
                       "concepts": [pad([1, 1, 2]), pad([3, 3]), pad([1, 1, 2, 2])], "responses": [pad([1, 0, 1]), pad([0, 1]), pad([1, 1, 0, 1])],
                       "selectmasks": [pad([1, 1, 1]), pad([1, 1]), pad([1, 1, 1, 1])]})
    ref = derive(df, 1)
    chk("an equivalent cache rebuilt from the same rows passes", same({k: v.copy() for k, v in ref.items()}, ref) == [])
    bad = {k: v.copy() for k, v in ref.items()}; bad["rseqs"][0, 1] = 1.0
    chk("a cache with one changed response is detected", same(bad, ref) == ["rseqs"])
    f0, f1 = df[df["fold"] == 0], df[df["fold"] == 1]
    chk("swapping a fitting and a validation fold of equal size is detected (row multisets differ)", rowset(f0) != rowset(f1))
    chk("two-position rows: the second response is a supervised target", bool(ref["masks"][1, 0] and ref["smasks"][1, 0]))
    print(f"{sum(ok)} of {len(ok)} fixtures pass"); print("C12_FIT_INPUTS_FIXTURES_" + ("PASS" if all(ok) else "FAIL"))
    return all(ok)


def arm_of(ds, d):
    tag = d[len(ds):].lstrip("_")
    if not tag:
        return "S", "70", None
    for pre in ("gt", "pg", "lp", "p", "r", "v"):
        if tag.startswith(pre):
            rest = tag[len(pre):]
            q, extra = rest[:2], rest[2:] or None
            if not q.isdigit() or extra not in (None, "b", "c", "u", "m2", "um2", "f0", "f1", "f2", "f3", "f4"):
                return None, None, None          # refold, school, selection, re-split and other study arms are not fits of section 12.2
            if pre == "pg" and extra is None:
                return None, None, None          # gt_analyze3's legacy row-fold PG, never a registered fit
            if pre in ("r", "p", "lp", "v") and q != "70":
                return None, None, None
            return ARM[pre] + ("2" if rest.endswith("m2") else ""), q, extra
    return None, None, None


def main(kit, outdir, ds):
    import pandas as pd
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import v24_schema as S
    kit, outdir = Path(kit), Path(outdir); outdir.mkdir(parents=True, exist_ok=True)
    D = kit / "pykt-toolkit" / "data"; me = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    cfg = json.load(open(kit / "pykt-toolkit" / "configs" / "data_config.json"))
    dirs = [d.name for d in sorted(D.iterdir()) if (d.name == ds or d.name.startswith(ds + "_")) and arm_of(ds, d.name)[0]
            and (d / "train_valid_sequences_quelevel.csv").exists()]
    rows = {"12.2": [], "12.3": [], "12.6": [], "X3.fullpath": []}; ev = {}

    def row(chk, gran, arm, q, fold, path, st, why):
        rows[chk].append({"check": chk, "granularity": gran, "benchmark": ds, "model": "", "arm": arm, "q": q or "", "fold": "" if fold is None else str(fold),
                          "seed": "", "R_draw": "", "path": path, "status": st, "reason": why, "evidence_sha256": "", "check_script_sha256": me})
    TV = {}
    for d in dirs:
        TV[d] = pd.read_csv(D / d / "train_valid_sequences_quelevel.csv")
    s_fold = dict(zip(TV[ds]["uid"].astype(str), TV[ds]["fold"])) if ds in TV else {}
    test_ref_p = kit / "ours_data" / ds / "test_sequences_quelevel.csv"
    test_ref = pd.read_csv(test_ref_p) if test_ref_p.exists() else None
    for d in dirs:
        arm, q, extra = arm_of(ds, d); maxc = cfg.get(d, cfg.get(ds, {})).get("max_concepts", 1); tv = TV[d]
        e = ev[d] = {"arm": arm, "q": q, "rows": int(len(tv))}
        der = derive(tv, maxc); folds_all = sorted(set(int(x) for x in tv["fold"]))
        # fold correspondence of the development learners
        fm = dict(zip(tv["uid"].astype(str), tv["fold"]))
        moved = [u for u, f in fm.items() if u in s_fold and s_fold[u] != f]
        multi = [u for u, g in tv.groupby(tv["uid"].astype(str))["fold"] if g.nunique() > 1]
        e["dev_learners_moved"] = len(moved); e["learners_in_several_folds"] = len(multi)
        chk = "12.6" if arm in ("P", "LP", "V") else "12.2"
        for f in range(5):
            probs = []
            for fs in (sorted(set(folds_all) - {f}), [f]):
                pk = D / d / f"train_valid_sequences_quelevel.csv_{'_'.join(map(str, fs))}_qlevel.pkl"
                sel = tv["fold"].isin(fs).to_numpy()
                if not pk.exists():
                    probs.append(f"no cache for folds {fs}"); continue
                cache = pd.read_pickle(pk); b = same(cache, {k: v[sel] for k, v in der.items()})
                if b:
                    probs.append(f"MISMATCH cache {pk.name}: {b}")
            if moved:
                probs.append(f"MISMATCH {len(moved)} development learners in another fold than under S")
            if multi:
                probs.append(f"MISMATCH {len(multi)} learners in several folds")
            if arm == "V" and extra and extra.startswith("f") and int(extra[1:]) == f and ds in TV and f"{ds}_gt{q}" in TV:
                g_ = TV[f"{ds}_gt{q}"]
                if rowset(tv[tv["fold"] != f]) != rowset(TV[ds][TV[ds]["fold"] != f]):
                    probs.append("MISMATCH V fitting rows differ from S fitting rows")
                if rowset(tv[tv["fold"] == f]) != rowset(g_[g_["fold"] == f]):
                    probs.append("MISMATCH V validation rows differ from G validation rows")
            mism = [p for p in probs if p.startswith("MISMATCH")]
            st = "mismatch" if mism else "not_verifiable"
            why = "; ".join(mism) if mism else ("inputs consistent (cache = file where cached, folds agree"
                                               + ("; " + "; ".join(probs) if probs else "") + "); no run-time record links the fit to its cache or fitted object")
            row(chk, "fold", arm, q, f, d, st, why)
        # 12.3: test file of the arm against the analysis test file
        tp = D / d / "test_sequences_quelevel.csv"
        if tp.exists() and test_ref is not None:
            tt = pd.read_csv(tp); cols = [c for c in ("uid", "questions", "concepts", "responses", "selectmasks", "timestamps") if c in tt.columns and c in test_ref.columns]
            eq = len(tt) == len(test_ref) and all((tt[c].astype(str).to_numpy() == test_ref[c].astype(str).to_numpy()).all() for c in cols)
            pk = D / d / "test_sequences_quelevel.csv_-1_qlevel.pkl"
            cb = same(pd.read_pickle(pk), derive(tt, maxc)) if pk.exists() else None
            st = "pass" if eq and cb == [] else ("mismatch" if (not eq or cb) else "not_verifiable")
            row("12.3", "path", arm, q, None, f"{d}/test_sequences_quelevel.csv", st,
                "" if st == "pass" else ("test file differs from ours_data" if not eq else f"cache differs: {cb}" if cb else "no test cache"))
            e["test_equal"] = bool(eq); e["test_cache"] = cb
        elif ds == "assist2009":
            row("12.3", "path", arm, q, None, d, "not_verifiable", "the analysis reads assist2009_asof; row order and ids not compared")
        # X3: restored two-interaction prefixes
        if arm in ("G2", "PG2"):
            nvalid = (der["rseqs"] != -1).sum(1); two = nvalid == 2
            tgt = der["masks"][:, 0] & der["smasks"][:, 0]
            byrole = {str(f): {"fitting": int((two & (tv["fold"].to_numpy() != f)).sum()), "validation": int((two & (tv["fold"].to_numpy() == f)).sum())} for f in range(5)}
            okx = bool(tgt[two].all()); e["x3_two_position_rows"] = int(two.sum()); e["x3_by_fold_role"] = byrole
            row("X3.fullpath", "path", arm, q, None, d, "pass" if okx and two.any() else ("mismatch" if not okx else "not_verifiable"),
                "" if okx and two.any() else ("a restored second response is outside the loss mask" if not okx else "no two-position row"))
    txt = json.dumps(ev, indent=1, sort_keys=True, default=str); esha = hashlib.sha256(txt.encode()).hexdigest()
    (outdir / f"c12_fit_inputs_{ds}.json").write_text(txt, encoding="utf-8")
    for chk, rr in rows.items():
        for r in rr:
            r["evidence_sha256"] = esha
        if rr:
            S.write_c12_rows(rr, outdir / f"{chk}_{ds}.tsv")
    print("C12_FIT_INPUTS_DONE", ds, {k: Counter(r["status"] for r in v) for k, v in rows.items()})


if __name__ == "__main__":
    if sys.argv[1] == "--fixtures":
        sys.exit(0 if fixtures() else 1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
