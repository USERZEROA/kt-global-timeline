"""Invariants and leak assertions for every protocol arm's data, checked from the files.

Written independently of the builders (make_gt.py, make_sub.py, make_variants.py, make_school.py,
make_extra_arms.py): every expected quantity is recomputed here from the source files and compared with what the arm
directory holds.

Arms (pykt-toolkit/data/<ds>_<arm>): gt<q>, r<q>[b|c], p70, pg70u, v70f<k>, sch*_grp / sch*_rnd, lp70 (length
permutation) and gt70rf (gt70 with folds re-drawn per learner); plus the standard arm (pykt-toolkit/data/<ds>).

Checks (each arm gets PASS / FAIL / NA per check, with the numbers behind it):
  test_identical   test_sequences file byte-identical (md5) to the source's; for an as-of source (AS2009, extra column
                   asof_time) the source test file equals the standard test file on every standard column; the window test
                   file byte-identical to the standard one.
  T_recomputed     T = q-quantile of the source's training/validation event times (valid q, r and time >= 0) equals the
                   arm's recorded T (gt, p, pg, v; r via its matched gt dir).
  uid_disjoint     no training/validation uid occurs in the test file (pg: test uids allowed, see pg_test_pre_T).
  fold_per_uid     every training uid has one fold (pg: every test learner's pre-T rows also share one fold).
  gt_times         gt / v(cut fold) / pg: every kept valid position has 0 <= time < T.
  gt_max_prefix    gt / v(cut fold) / pg(train part): each row is the maximal pre-T prefix of a source row of the same uid
                   (all sequence columns equal on the prefix, -1 padding after it), and the rows/positions equal the
                   independently recomputed expectation (rows with < 3 positions dropped).
  r_subset         r / sch_rnd: every row is a whole, unchanged source row (all columns incl. fold).
  r_amount         r: positions >= target (the matched gt arm's positions) and the overshoot < one row; sch_rnd: same
                   against sch_grp.
  r_draws_differ   r<q>, r<q>b, r<q>c: different row sets.
  p_prefix         p: each learner keeps exactly the first floor(q * own length) positions, row by row, minus row pieces
                   shorter than 3 (recomputed independently), each kept row a prefix of the source row.
  v_other_folds    v: rows of the other folds identical to the source rows of those folds.
  pg_test_pre_T    pg: rows of test uids are pre-T prefixes of their test-file rows; their training uids part equals gt.
  school_disjoint  sch_grp: no training learner's school is a held-out school; evaluated test learners are all from
                   held-out schools.
  lp_prefix        lp: every learner's rows are the leading part of their own source rows, in order and with the source
                   fold: whole rows, then at most one row cut to a prefix of >= 3 positions, nothing after it (the kept
                   length itself is random, so it is not recomputed); positions are reported next to the gt70 arm's.
  refold_rows_equal_gt70  gt70rf: the rows equal the gt70 arm's rows on every column except fold (as a multiset);
                   fold_per_uid then checks that the new folds are per learner.
  keys_aligned     the scored key set (test positions with time >= T70) is identical across all arms of a dataset (follows
                   from test_identical); its size is reported.

KIT=<work dir> python -I n24_invariants.py <out json> [datasets...]
"""
import hashlib
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("KIT", "."))   # work directory (see README: Layout)
DATA = ROOT / "pykt-toolkit" / "data"
TV, TE, TW = "train_valid_sequences_quelevel.csv", "test_sequences_quelevel.csv", "test_window_sequences_quelevel.csv"
t0 = time.time()


def log(*a):
    print(f"[{time.time() - t0:6.0f}s]", *a, flush=True)


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def read(p):
    return pd.read_csv(p, dtype=str, keep_default_na=False)


def seqcols(df):
    return [c for c in df.columns if c not in ("fold", "uid")]


def toks(row, cols):
    return {c: str(row[c]).split(",") for c in cols}


def nvalid_q(qtok):
    return sum(1 for v in qtok if v != "-1")


def tcol(df):
    return "asof_time" if "asof_time" in df.columns else "timestamps"


def res(ok, **kw):
    return {"result": "PASS" if ok else "FAIL", **kw}


def na(why=""):
    return {"result": "NA", "why": why}


class Source:
    """A source dataset directory: training/validation rows grouped by uid, test rows, time column."""

    def __init__(self, d):
        self.dir = d
        self.tv = read(d / TV)
        self.cols = seqcols(self.tv)
        self.tc = tcol(self.tv)
        self.by_uid = defaultdict(list)
        for i, row in self.tv.iterrows():
            self.by_uid[row["uid"]].append(i)
        self.tok = [None] * len(self.tv)
        self._te = None

    def t(self, i):
        if self.tok[i] is None:
            self.tok[i] = toks(self.tv.iloc[i], self.cols)
        return self.tok[i]

    def events_times(self):
        out = []
        for i in range(len(self.tv)):
            tk = self.t(i)
            q = np.array(tk["questions"], dtype=float); r = np.array(tk["responses"], dtype=float)
            tt = np.array(tk[self.tc], dtype=float)
            out.append(tt[(q >= 0) & (r >= 0) & (tt >= 0)])
        return np.concatenate(out)

    @property
    def te(self):
        if self._te is None:
            self._te = read(self.dir / TE)
        return self._te


def cut_len(tk, tc, T):
    q = np.array(tk["questions"], dtype=float); tt = np.array(tk[tc], dtype=float)
    valid = q >= 0
    bad = np.flatnonzero(valid & ((tt >= T) | (tt < 0)))
    return int(bad[0]) if len(bad) else int(valid.sum())


def is_prefix(a, s, L, cols):
    """Row tokens a equal source tokens s on the first L positions in every column, and -1 after (for a)."""
    for c in cols:
        x, y = a[c], s[c]
        if len(x) != len(y) or x[:L] != y[:L] or any(v != "-1" for v in x[L:]):
            return False
    return True


def check_prefix_rows(arm_df, src, T, maximal, fold=None):
    """Each arm row (optionally only fold==fold) is a (maximal pre-T) prefix of a source row of the same uid."""
    cols = src.cols
    bad, n = 0, 0
    for _, row in arm_df.iterrows():
        if fold is not None and int(row["fold"]) != fold:
            continue
        n += 1
        a = toks(row, cols); L = nvalid_q(a["questions"])
        ok = False
        for i in src.by_uid.get(row["uid"], []):
            s = src.t(i)
            if str(src.tv.at[i, "fold"]) != str(row["fold"]):
                continue
            if is_prefix(a, s, L, cols):
                if not maximal or cut_len(s, src.tc, T) == L:
                    ok = True; break
        bad += (not ok)
    return n, bad


def expected_gt(src, T, fold=None):
    rows = pos = 0
    for i in range(len(src.tv)):
        if fold is not None and int(src.tv.at[i, "fold"]) != fold:
            continue
        L = cut_len(src.t(i), src.tc, T)
        if L >= 3:
            rows += 1; pos += L
    return rows, pos


def times_ok(df, tc, T, fold=None):
    worst = 0; n = 0
    for _, row in df.iterrows():
        if fold is not None and int(row["fold"]) != fold:
            continue
        q = np.array(str(row["questions"]).split(","), dtype=float); tt = np.array(str(row[tc]).split(","), dtype=float)
        v = q >= 0; n += int(v.sum())
        if v.any():
            worst += int(((tt[v] >= T) | (tt[v] < 0)).sum())
    return n, worst


def row_keys(df):
    return Counter(tuple(r) for r in df.astype(str).itertuples(index=False, name=None))


def npos(df):
    return int(sum(nvalid_q(str(s).split(",")) for s in df["questions"]))


def max_row_pos(df):
    return int(max(nvalid_q(str(s).split(",")) for s in df["questions"]))


def check_dataset(b):
    out = {"dataset": b, "arms": {}}
    std = DATA / b
    arm_name = re.compile(r"^(gt\d\d|gt70rf|lp70|r\d\d[bc]?|p70|pg70u|v70f\d|sch\w+_(grp|rnd))$")   # every arm the analyses read
    arms = sorted(p.name for p in DATA.iterdir() if p.is_dir() and p.name.startswith(b + "_") and
                  arm_name.match(p.name[len(b) + 1:]))
    if not arms:
        return None
    gt70 = DATA / f"{b}_gt70"
    srcname = json.load(open(gt70 / "gt_info.json"))["source"] if (gt70 / "gt_info.json").exists() else f"ours_data/{b}"
    src = Source(ROOT / srcname)
    log(b, "source", srcname, "rows", len(src.tv), "arms", len(arms))
    std_te = read(std / TE)
    std_tv = read(std / TV)
    te_md5_src = md5(src.dir / TE)
    # source sanity: an as-of source must equal the standard files on the standard columns
    if srcname.endswith("_asof"):
        sc = [c for c in std_tv.columns]
        out["asof_source_equals_standard"] = res(src.tv[sc].equals(std_tv[sc]) and src.te[sc].equals(std_te[sc]))
    # standard arm
    te_uids = set(std_te["uid"])
    fol = std_tv.groupby("uid")["fold"].nunique()
    out["arms"]["std"] = {"uid_disjoint": res(not (set(std_tv["uid"]) & te_uids), n_train_uids=int(std_tv["uid"].nunique()),
                                              n_test_uids=len(te_uids)),
                          "fold_per_uid": res(int((fol > 1).sum()) == 0, uids_multi_fold=int((fol > 1).sum()))}
    # T per quantile, recomputed
    ev = src.events_times()
    Tq = {}
    for q in (0.5, 0.6, 0.7, 0.8, 0.9):
        Tq[q] = float(np.quantile(ev, q))
    # scored keys at T70 on the test file
    tcte = tcol(src.te)
    nkey = 0
    for s, qs, rs in zip(src.te[tcte], src.te["questions"], src.te["responses"]):
        tt = np.array(s.split(","), dtype=float); q = np.array(qs.split(","), dtype=float); r = np.array(rs.split(","), dtype=float)
        nkey += int(((q >= 0) & (r >= 0) & (tt >= Tq[0.7])).sum())
    out["scored_keys_T70"] = nkey
    rsets = defaultdict(dict)
    for a in arms:
        d = DATA / a; kind = a[len(b) + 1:]
        r = {}
        info = {}
        for f in ("gt_info.json", "sub_info.json", "variant_info.json", "school_info.json"):
            if (d / f).exists():
                info = json.load(open(d / f)); break
        try:
            df = read(d / TV)
        except Exception as e:                       # noqa
            out["arms"][kind] = {"read": res(False, error=str(e))}; continue
        # test identity
        m = md5(d / TE)
        w_ok = (not (std / TW).exists()) or ((d / TW).exists() and md5(d / TW) == md5(std / TW))
        r["test_identical"] = res(m == te_md5_src and w_ok, md5=m[:10], source_md5=te_md5_src[:10], window_ok=w_ok)
        tvu = set(df["uid"])
        if kind.startswith("pg"):
            r["uid_disjoint"] = na("pure-global arm includes test learners' pre-T events by design")
        else:
            r["uid_disjoint"] = res(not (tvu & te_uids), overlap=len(tvu & te_uids))
        fol = df.groupby("uid")["fold"].nunique()
        multi = int((fol > 1).sum())
        if kind.startswith("pg"):
            multi_test = int(sum(1 for u, k in fol.items() if k > 1 and u in te_uids))
            r["fold_per_uid"] = res(multi == 0, train_uids_multi_fold=multi - multi_test, test_uids_multi_fold=multi_test)
        else:
            r["fold_per_uid"] = res(multi == 0, uids_multi_fold=multi)
        if kind == "gt70rf":                         # the gt70 rows, folds re-drawn per learner
            g = read(DATA / f"{b}_gt70" / TV)
            nf = [c for c in df.columns if c != "fold"]
            r["refold_rows_equal_gt70"] = res(row_keys(df[nf]) == row_keys(g[nf]), rows=len(df), gt70_rows=len(g),
                                              rows_changed_fold=int((df["fold"].astype(int).to_numpy() != g["fold"].astype(int).to_numpy()).sum())
                                              if len(df) == len(g) and (df["uid"].to_numpy() == g["uid"].to_numpy()).all() else None)
        elif kind == "lp70":                         # each learner keeps a leading part of their own sequence (all calendar time)
            arm_rows = defaultdict(list)
            for _, row in df.iterrows():
                arm_rows[row["uid"]].append((str(row["fold"]), toks(row, src.cols)))
            bad = 0
            for u, got in arm_rows.items():
                idx = src.by_uid.get(u, [])
                kept = sum(nvalid_q(a_["questions"]) for _, a_ in got)
                ok = False
                for extra in (0, 1, 2):              # a last row piece shorter than 3 positions is dropped by the builder
                    done, expect = 0, []
                    for i in idx:
                        n = nvalid_q(src.t(i)["questions"]); L = max(0, min(n, kept + extra - done)); done += n
                        if L >= 3:
                            expect.append((i, L))
                    if len(expect) == len(got) and all(fo == str(src.tv.at[i, "fold"]) and is_prefix(a_, src.t(i), L, src.cols)
                                                       for (fo, a_), (i, L) in zip(got, expect)):
                        ok = True
                        break
                bad += (not ok)
            gp = json.load(open(DATA / f"{b}_gt70" / "gt_info.json"))["positions_after"]
            r["lp_prefix"] = res(bad == 0, learners=len(arm_rows), learners_mismatch=bad, rows=len(df), positions=npos(df),
                                 gt70_positions=gp, ratio_to_gt70=round(npos(df) / gp, 4))
        elif kind.startswith("gt"):
            q = int(kind[2:]) / 100; T = info["T"]
            r["T_recomputed"] = res(T == Tq[q], recorded=T, recomputed=Tq[q])
            n, worst = times_ok(df, src.tc, T)
            r["gt_times"] = res(worst == 0, positions=n, at_or_after_T=worst)
            nr, nb = check_prefix_rows(df, src, T, maximal=True)
            er, ep = expected_gt(src, T)
            r["gt_max_prefix"] = res(nb == 0 and er == len(df) and ep == npos(df), rows=nr, not_max_prefix=nb,
                                     expected_rows=er, rows_found=len(df), expected_positions=ep, positions=npos(df))
        elif kind[0] == "r" and kind[1].isdigit():
            q = int(kind[1:3]) / 100
            srckeys = row_keys(src.tv)
            ak = row_keys(df)
            r["r_subset"] = res(all(srckeys[k] >= c for k, c in ak.items()), rows=len(df))
            tgt = json.load(open(DATA / f"{b}_gt{kind[1:3]}" / "gt_info.json"))["positions_after"]
            p = npos(df); mr = max_row_pos(src.tv)
            r["r_amount"] = res(tgt == info.get("positions_target") and tgt <= p < tgt + mr, positions=p, target=tgt,
                                overshoot=p - tgt, max_row=mr)
            rsets[kind[1:3]][kind] = set(ak)
        elif kind == "p70":
            q = 0.7
            exp_rows, exp_pos, bad = 0, 0, 0
            by_uid_arm = defaultdict(list)
            for _, row in df.iterrows():
                by_uid_arm[row["uid"]].append(toks(row, src.cols))
            for u, idx in src.by_uid.items():
                lens = sum(nvalid_q(src.t(i)["questions"]) for i in idx)
                keep_u = int(math.floor(q * lens)); done = 0; expect = []
                for i in idx:
                    n = nvalid_q(src.t(i)["questions"]); L = max(0, min(n, keep_u - done)); done += n
                    if L >= 3:
                        expect.append((i, L))
                got = by_uid_arm.get(u, [])
                exp_rows += len(expect); exp_pos += sum(L for _, L in expect)
                if len(got) != len(expect) or not all(is_prefix(g, src.t(i), L, src.cols) for g, (i, L) in zip(got, expect)):
                    bad += 1
            r["p_prefix"] = res(bad == 0 and exp_rows == len(df) and exp_pos == npos(df), learners_mismatch=bad,
                                expected_rows=exp_rows, rows=len(df), expected_positions=exp_pos, positions=npos(df))
        elif kind.startswith("v70f"):
            k = int(kind[4:]); T = info["T"]
            r["T_recomputed"] = res(T == Tq[0.7], recorded=T, recomputed=Tq[0.7])
            others = df[df["fold"].astype(int) != k]; src_others = src.tv[src.tv["fold"].astype(int) != k]
            r["v_other_folds"] = res(row_keys(others) == row_keys(src_others), rows=len(others))
            n, worst = times_ok(df, src.tc, T, fold=k)
            r["gt_times"] = res(worst == 0, positions_cut_fold=n, at_or_after_T=worst)
            nr, nb = check_prefix_rows(df, src, T, maximal=True, fold=k)
            er, ep = expected_gt(src, T, fold=k)
            cut = df[df["fold"].astype(int) == k]
            r["gt_max_prefix"] = res(nb == 0 and er == len(cut) and ep == npos(cut), rows=nr, not_max_prefix=nb,
                                     expected_rows=er, expected_positions=ep, positions=npos(cut))
        elif kind.startswith("pg70"):
            T = info["T"]
            r["T_recomputed"] = res(T == Tq[0.7], recorded=T, recomputed=Tq[0.7])
            n, worst = times_ok(df, src.tc, T)
            r["gt_times"] = res(worst == 0, positions=n, at_or_after_T=worst)
            trn = df[~df["uid"].isin(te_uids)]; tst = df[df["uid"].isin(te_uids)]
            g = read(DATA / f"{b}_gt70" / TV)
            r["pg_train_part_equals_gt"] = res(row_keys(trn) == row_keys(g[list(df.columns)]), rows=len(trn), gt_rows=len(g))
            te_by = defaultdict(list)
            tecols = [c for c in src.cols if c in src.te.columns]
            for _, row in src.te.iterrows():
                te_by[row["uid"]].append(toks(row, tecols))
            bad = 0
            for _, row in tst.iterrows():
                a = {c: str(row[c]).split(",") for c in tecols}; L = nvalid_q(a["questions"])
                if not any(is_prefix(a, s, L, tecols) and cut_len(s, tcte, T) == L for s in te_by[row["uid"]]):
                    bad += 1
            r["pg_test_pre_T"] = res(bad == 0, test_learner_rows=len(tst), test_learners=int(tst["uid"].nunique()),
                                     not_pre_T_prefix=bad)
        elif kind.startswith("sch"):
            r["school_info"] = {k: v for k, v in info.items() if k != "eval_test_uids"}
            arm = kind.split("_")[-1]
            if arm == "rnd":
                g = DATA / f"{b}_{kind.rsplit('_', 1)[0]}_grp"
                tgt = json.load(open(g / "school_info.json"))["positions"]
                p = npos(df); mr = max_row_pos(src.tv)
                srckeys = row_keys(src.tv); ak = row_keys(df)
                r["r_subset"] = res(all(srckeys[k_] >= c for k_, c in ak.items()), rows=len(df))
                r["r_amount"] = res(tgt <= p < tgt + mr, positions=p, target=tgt, overshoot=p - tgt)
            else:
                r["school_disjoint"] = school_check(b, df, info, te_uids)
        out["arms"][kind] = r
        log(b, kind, {k: v["result"] for k, v in r.items() if isinstance(v, dict) and "result" in v})
    for q, sets in rsets.items():
        names = sorted(sets)
        diff = all(sets[x] != sets[y] for i, x in enumerate(names) for y in names[i + 1:])
        out[f"r{q}_draws_differ"] = res(diff or len(names) < 2, draws=names)
    # T consistency across the q=0.7 arms and key alignment
    Ts = {}
    for a in out["arms"]:
        if a in ("gt70", "p70", "pg70u") or a.startswith("v70f"):
            for f in ("gt_info.json", "variant_info.json"):
                if (DATA / f"{b}_{a}" / f).exists():
                    Ts[a] = json.load(open(DATA / f"{b}_{a}" / f)).get("T")
    T_same = all(v == Tq[0.7] for v in Ts.values())
    ok_keys = all(v.get("test_identical", {}).get("result", "PASS") == "PASS" for v in out["arms"].values())
    out["keys_aligned"] = res(ok_keys and T_same, scored_keys_T70=nkey, T70=Tq[0.7], all_q70_arms_same_T=T_same,
                              n_q70_arms=len(Ts))
    return out


SCHOOL_MAP = {}


def school_check(b, df, info, te_uids):
    src = ROOT / ("ours_data/assist2009_asof" if b == "assist2009" else f"ours_data/{b}")
    k2i = json.load(open((src if (src / "keyid2idx.json").exists() else DATA / b) / "keyid2idx.json"))
    idx2orig = {str(v): k for k, v in k2i["uid"].items()}
    if b not in SCHOOL_MAP:
        if b == "assist2009":
            raws = sorted((ROOT / "raw" / "assist2009").glob("*.csv"))
            m = {}
            for p in raws:
                try:
                    raw = pd.read_csv(p, encoding="ISO-8859-1", dtype=str, usecols=["user_id", "school_id"]).dropna()
                except Exception:                        # noqa
                    continue
                m = raw.groupby("user_id")["school_id"].agg(lambda s: s.value_counts().index[0]).to_dict(); break
        else:
            raw = pd.read_csv(ROOT / "raw" / "assist2017" / "as17_student_school.csv", dtype=str,
                              header=None, names=["studentId", "MiddleSchoolId"])
            raw = raw[raw["studentId"] != "studentId"]
            m = dict(zip(raw["studentId"], raw["MiddleSchoolId"]))
        SCHOOL_MAP[b] = m
    m = SCHOOL_MAP[b]
    if not m:
        return na("school mapping file not found")
    H = set(info["held_out_schools"])
    sch_train = [m.get(idx2orig.get(str(u)), "NA") for u in df["uid"]]
    in_H = sum(1 for s in sch_train if s in H)
    na_train = sum(1 for s in sch_train if s == "NA")
    ev = [str(u) for u in info.get("eval_test_uids", [])]
    ev_not_H = sum(1 for u in ev if m.get(idx2orig.get(u), "NA") not in H)
    ev_not_test = sum(1 for u in ev if u not in te_uids)
    return res(in_H == 0 and ev_not_H == 0 and ev_not_test == 0 and na_train == 0, train_rows=len(df),
               train_rows_in_heldout_schools=in_H, train_rows_without_school=na_train, eval_learners=len(ev),
               eval_not_in_heldout=ev_not_H, eval_not_in_test_file=ev_not_test, held_out_schools=len(H))


if __name__ == "__main__":
    outp = Path(sys.argv[1])
    dss = sys.argv[2:] or ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012",
                           "bridge2algebra2006", "xes3g5m"]
    allr = json.load(open(outp)) if outp.exists() else {}
    for b in dss:
        try:
            r = check_dataset(b)
        except Exception as e:                           # noqa
            import traceback
            r = {"dataset": b, "error": traceback.format_exc()}
            log(b, "ERROR", e)
        if r is not None:
            allr[b] = r
            json.dump(allr, open(outp, "w"), indent=1, default=str)
    log("done")
