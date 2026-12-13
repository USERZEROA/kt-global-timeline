"""Expected scored keys of a prediction file, generated independently from the test file, the fold and the declared
scoring domain (Addendum v2.2, sections 1.3(b) and 4.2(d); interface S6 of the v2.4 work plan). Code of Addendum v2.4a.

The scored targets are those of pyKT's KTQueDataset (que_data_loader.py l.124, l.158-161), which every wrapper of this
study uses, and of checks/eligibility_table.py (Table 6.3): position t >= 1 of a row with responses[t-1] != -1,
responses[t] != -1 and selectmasks[t] != -1. A key is (row, position): the row index counts the rows of the split file
that the writer selects, in file order (test and test_window files: the rows of fold -1; validation predictions: the
rows of the validation fold), and the position is t. Labels are responses[t]. Best-LR+ (kt25_bestlrplus.py, _row)
scores t >= 1 with selectmasks[t] == 1 and stops at the first negative response; 'domaincheck' shows on a file that
the two definitions select the same keys (selectmasks only 1 or -1, responses -1 only as trailing padding).

Domains: all (every scored target of the file, the number a prediction file must hold); post_T (time >= T); pre_T
(time < T); week1 (T <= time < T + 7 days, millisecond clocks only). T is the "T" of the arm's gt_info.json, compared
with the file's time column (timestamps, or asof_time on ASSISTments 2009), as gt_analyze3.py does (l.183-187, l.223).

This module reads split files only (keys, labels, times). It never opens a prediction file. Its functions are used by
write_attest.py and freeze_time.py; compare_keys() is the comparison that blind_keys.py (v2.4b) applies to rows 0, 1, 3.

python -I expected_keys.py count --csv F --kind test|test_window|valid [--fold f] [--domain all|post_T|pre_T|week1 --gt-info J]
python -I expected_keys.py unscored --csv F --gt-info J --out TSV      (post-T interactions that are not scored, key by key)
python -I expected_keys.py domaincheck --csv F [--kind ...] [--fold f]  (counts only)
"""
import argparse
import csv
import json
import sys

import numpy as np
import pandas as pd

DAY_MS = 86400000.0
DOMAINS = ("all", "post_T", "pre_T", "week1")
KINDS = ("test", "test_window", "valid")


def _ints(s):
    return np.array([int(v) for v in str(s).split(",")], dtype=np.int64)


def _floats(s):
    return np.array([float(v) for v in str(s).split(",")], dtype=np.float64)


def select_rows(df, kind, fold=None):
    """rows the writer iterates over, in file order: fold -1 for test files, the validation fold for 'valid'"""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    if "fold" not in df.columns:
        raise ValueError("split file without a fold column")
    if kind == "valid":
        if fold is None:
            raise ValueError("kind 'valid' needs the fold")
        return df[df["fold"] == int(fold)]
    bad = int((df["fold"] != -1).sum())
    if bad:   # KTQueDataset keeps fold -1 only, Best-LR+ keeps every row: the row indexes would differ between writers
        raise ValueError(f"test file has {bad} rows outside fold -1; row indexes are not defined uniquely")
    return df


def time_column(df):
    if "timestamps" in df.columns:
        return "timestamps"
    if "asof_time" in df.columns:
        return "asof_time"
    return None


def scored_mask(r, s):
    """positions t >= 1 with r[t-1] != -1, r[t] != -1 and s[t] != -1 (KTQueDataset masks & smasks)"""
    m = np.zeros(len(r), dtype=bool)
    if len(r) > 1:
        m[1:] = (r[:-1] != -1) & (r[1:] != -1) & (s[1:] != -1)
    return m


def expected_keys(csv_path, kind="test", fold=None, domain="all", T=None, df=None):
    """dict of arrays row, pos, label (and time, uid) of the expected scored keys, sorted by (row, pos)"""
    if domain not in DOMAINS:
        raise ValueError(f"unknown domain {domain!r}")
    if domain != "all" and T is None:
        raise ValueError(f"domain {domain} needs T")
    if df is None:
        df = pd.read_csv(csv_path)
    sel = select_rows(df, kind, fold)
    tcol = time_column(sel)
    if domain == "week1" and tcol != "timestamps":
        raise ValueError("week1 needs a millisecond clock")
    RO, PO, LA, TI, UI = [], [], [], [], []
    for i, (rs, sm, u, ts) in enumerate(zip(sel["responses"], sel["selectmasks"], sel["uid"],
                                            sel[tcol] if tcol else [None] * len(sel))):
        r = _ints(rs); s = _ints(sm)
        m = scored_mask(r, s)
        p = np.flatnonzero(m)
        if tcol:
            t = _floats(ts)
            if len(t) != len(r):
                raise ValueError(f"row {i}: time and response lengths differ")
            tp = t[p]
        else:
            tp = np.full(len(p), np.nan)
        if domain == "post_T":
            k = tp >= float(T)
        elif domain == "pre_T":
            k = tp < float(T)
        elif domain == "week1":
            k = (tp >= float(T)) & (tp < float(T) + 7 * DAY_MS)
        else:
            k = np.ones(len(p), dtype=bool)
        p = p[k]
        RO.append(np.full(len(p), i, dtype=np.int64)); PO.append(p.astype(np.int64)); LA.append(r[p])
        TI.append(tp[k]); UI.append(np.full(len(p), str(u), dtype=object))
    cat = (lambda xs, dt: np.concatenate(xs) if xs else np.zeros(0, dtype=dt))
    out = {"row": cat(RO, np.int64), "pos": cat(PO, np.int64), "label": cat(LA, np.int64), "time": cat(TI, np.float64),
           "uid": cat(UI, object)}
    keys = out["row"] * 100000 + out["pos"]
    if len(np.unique(keys)) != len(keys):          # cannot happen for one file; guards the key encoding
        raise AssertionError("duplicate expected keys")
    return out


def expected_count(csv_path, kind="test", fold=None, domain="all", T=None, df=None):
    return int(len(expected_keys(csv_path, kind, fold, domain, T, df)["row"]))


def gt_T(gt_info_path):
    return float(json.load(open(gt_info_path))["T"])


def compare_keys(row, pos, label, exp):
    """counts only: expected keys missing, keys not expected, keys present more than once, label mismatches.
    passes only if every expected key occurs exactly once with its label and no other key occurs."""
    row = np.asarray(row, dtype=np.int64); pos = np.asarray(pos, dtype=np.int64); label = np.asarray(label)
    k_obs = row * 100000 + pos
    k_exp = exp["row"].astype(np.int64) * 100000 + exp["pos"].astype(np.int64)
    uk, cnt = np.unique(k_obs, return_counts=True)
    dup = int((cnt > 1).sum())
    missing = int((~np.isin(k_exp, uk)).sum())
    extra = int((~np.isin(uk, k_exp)).sum())
    lab_exp = dict(zip(k_exp.tolist(), exp["label"].tolist()))
    mism = int(sum(1 for k, y in zip(k_obs.tolist(), label.tolist()) if k in lab_exp and int(round(float(y))) != lab_exp[k]))
    res = {"n_expected": int(len(k_exp)), "n_observed": int(len(k_obs)), "missing": missing, "extra": extra,
           "duplicated_keys": dup, "label_mismatch": mism}
    res["pass"] = missing == 0 and extra == 0 and dup == 0 and mism == 0 and len(k_obs) == len(k_exp)
    return res


def unscored_post_T(csv_path, T, df=None):
    """post-T interactions (item >= 0, time >= T, as in eligibility_table.py) that are not scored, with the reason"""
    if df is None:
        df = pd.read_csv(csv_path)
    sel = select_rows(df, "test")
    tcol = time_column(sel)
    out = []
    n_inter = n_scored = 0
    for i, (qs, rs, sm, u, ts) in enumerate(zip(sel["questions"], sel["responses"], sel["selectmasks"], sel["uid"], sel[tcol])):
        q = _ints(qs); r = _ints(rs); s = _ints(sm); t = _floats(ts)
        m = scored_mask(r, s)
        for p in np.flatnonzero((q >= 0) & (t >= float(T))):
            n_inter += 1
            if m[p]:
                n_scored += 1
                continue
            if p == 0:
                why = "row start (t = 0): input-only first position"
            elif r[p] == -1:
                why = "response -1"
            elif r[p - 1] == -1:
                why = "previous response -1"
            elif s[p] == -1:
                why = "selectmask -1"
            else:
                why = "other"
            out.append({"row": i, "pos": int(p), "uid": str(u), "reason": why})
    return n_inter, n_scored, out


def domaincheck(csv_path, kind="test", fold=None, df=None):
    """counts showing whether the Best-LR+ rule (selectmask == 1, stop at the first negative response) selects the same
    keys as the declared domain"""
    if df is None:
        df = pd.read_csv(csv_path)
    sel = select_rows(df, kind, fold)
    n_decl = n_blr = n_diff = n_bad_sm = n_inner_pad = 0
    for rs, sm in zip(sel["responses"], sel["selectmasks"]):
        r = _ints(rs); s = _ints(sm)
        m = scored_mask(r, s)
        b = np.zeros(len(r), dtype=bool)
        for t in range(len(r)):
            if r[t] < 0:
                break
            if t >= 1 and s[t] == 1:
                b[t] = True
        n_decl += int(m.sum()); n_blr += int(b.sum()); n_diff += int((m != b).sum())
        n_bad_sm += int((~np.isin(s, (1, -1))).sum())
        neg = np.flatnonzero(r < 0)
        if len(neg) and (r[neg[0]:] >= 0).any():
            n_inner_pad += 1
    return {"rows": int(len(sel)), "declared": n_decl, "bestlr_rule": n_blr, "positions_that_differ": n_diff,
            "selectmask_values_other_than_1_or_-1": n_bad_sm, "rows_with_inner_-1_response": n_inner_pad}


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("count"); p.add_argument("--csv", required=True); p.add_argument("--kind", default="test")
    p.add_argument("--fold", type=int); p.add_argument("--domain", default="all"); p.add_argument("--gt-info")
    p = sub.add_parser("unscored"); p.add_argument("--csv", required=True); p.add_argument("--gt-info", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("domaincheck"); p.add_argument("--csv", required=True); p.add_argument("--kind", default="test")
    p.add_argument("--fold", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "count":
        T = gt_T(a.gt_info) if a.gt_info else None
        print(expected_count(a.csv, a.kind, a.fold, a.domain, T))
    elif a.cmd == "unscored":
        n_inter, n_scored, rows = unscored_post_T(a.csv, gt_T(a.gt_info))
        with open(a.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, ["row", "pos", "uid", "reason"], delimiter="\t", lineterminator="\n")
            w.writeheader(); w.writerows(rows)
        reasons = {}
        for r in rows:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        all_starts = bool(rows) and all(r["pos"] == 0 for r in rows)
        print(f"post-T interactions {n_inter}; scored {n_scored}; not scored {len(rows)}; reasons {reasons}; "
              f"all not-scored keys are row starts: {'yes' if all_starts else 'no'}")
    else:
        print(json.dumps(domaincheck(a.csv, a.kind, a.fold)))


if __name__ == "__main__":
    sys.exit(main())
