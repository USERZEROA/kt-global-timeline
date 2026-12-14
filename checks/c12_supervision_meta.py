"""Metadata tables of Addendum v2.2 section 10.2 (supervision, learner shares, retention from S to G) and of rule 17
(exposure to records later than each target), computed from split metadata and the test file's times only. No prediction,
log or result file is opened. Item E18 of the v2.4 work plan (package C).

Definitions (section 10.2, l.718; rule 17, l.463):
- Partitions of the fold-f fit: fitting = rows whose fold differs from f; selection (validation) = rows of fold f.
- Positions: non-padding positions (question != -1). Next-step targets (the loss and validation mask of the pyKT models):
  positions t >= 1 of a row with responses[t-1] != -1, responses[t] != -1 and selectmasks[t] != -1, the scoring rule of
  checks/eligibility_table.py. Best-LR+ labels every position with a response (mask "every_labelled"); the two masks are
  reported separately and pooled only where they agree.
- R/G (P/G, LP/G) ratios of rows, positions and targets per fold, R draw and partition; "approximately matched" only where
  every fold and draw has both partitions' ratios in [0.95, 1.05]; an empty partition is marked.
- Learner shares: per learner, the share of the effective targets of a partition. zero_share = proportion of the arm's
  targets that come from learners with a zero share in G; tv = half the sum of the absolute differences of the learner
  shares between the arm and G. Empty partitions are missing.
- Retention from S to G at q = 0.7: S positions classed as (a) at or after T, (b) before T but not kept in G (row cutting
  or the short-prefix rule), (c) kept in G (matched by learner, time, item and response as a multiset); the classes add
  up to S fold by fold; with the effective targets of S and G under their masks.
- Rule 17: for every scored test event after T, the positions that S adds to G in each partition (S positions not kept
  in G) are classed by their time: before T, in [T, target), at the target's time, after it; the shares are averaged
  over the scored events, per benchmark, fold and partition.

python -I checks/c12_supervision_meta.py --fixtures
python -I checks/c12_supervision_meta.py <kit> <out_dir> [benchmark ...]
   -> <out_dir>/e18_supervision.tsv, e18_learner_shares.tsv, e18_retention.tsv, e18_rule17_exposure.tsv, E18.tsv (S11 rows)
"""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

TEN = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006", "xes3g5m",
       "junyi2015", "slepemapy"]
LO, HI = 0.95, 1.05                      # section 8.7 balance.ratio_lo / ratio_hi
MIN_LEN = 3                              # short-prefix rule of the G arm (rows with fewer than three kept positions dropped)


def parse(s, dt=np.int64):
    return np.array(str(s).split(","), dtype=np.float64).astype(dt)


def next_step_mask(r, sm):
    m = np.zeros(len(r), bool)
    if len(r) > 1:
        m[1:] = (r[:-1] != -1) & (r[1:] != -1) & (sm[1:] != -1)
    return m


UID = {}


def flat_from_rows(rows):
    """rows: (fold, uid, q, r, sm, t or None) -> flat arrays over the non-padding positions"""
    cols = {k: [] for k in ("fold", "uid", "row", "q", "r", "t", "tg")}
    for i, (fo, u, q, r, sm, t) in enumerate(rows):
        keep = q != -1; n = int(keep.sum()); tg = next_step_mask(r, sm)
        cols["fold"].append(np.full(n, fo, np.int64)); cols["uid"].append(np.full(n, UID.setdefault(str(u), len(UID)), np.int64))
        cols["row"].append(np.full(n, i, np.int64)); cols["q"].append(q[keep].astype(np.int64)); cols["r"].append(r[keep].astype(np.int64))
        cols["t"].append(t[keep].astype(np.float64) if t is not None else np.full(n, np.nan)); cols["tg"].append(tg[keep])
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in cols.items()}
    out["has_t"] = bool(rows) and rows[0][5] is not None
    return out


def load_flat(path):
    import pandas as pd
    df = pd.read_csv(path)
    has_t = "timestamps" in df.columns; has_sm = "selectmasks" in df.columns
    rows = []
    for i in range(len(df)):
        q = parse(df["questions"].iat[i]); r = parse(df["responses"].iat[i])
        sm = parse(df["selectmasks"].iat[i]) if has_sm else np.ones(len(q), np.int64)
        rows.append((int(df["fold"].iat[i]), str(df["uid"].iat[i]), q, r, sm, parse(df["timestamps"].iat[i], np.float64) if has_t else None))
    return flat_from_rows(rows)


def supervision(X, f):
    """counts per partition of the fold-f fit: rows (non-empty), positions, next-step targets, every-labelled positions,
    and next-step targets per learner (dict uid code -> count)"""
    res = {}
    for part, m in (("fitting", X["fold"] != f), ("selection", X["fold"] == f)):
        tg = X["tg"][m]; uid = X["uid"][m]
        per = np.bincount(uid[tg], minlength=0) if tg.any() else np.zeros(0, np.int64)
        res[part] = {"rows": int(len(np.unique(X["row"][m]))), "positions": int(m.sum()), "targets": int(tg.sum()),
                     "every_labelled": int((X["r"][m] != -1).sum()), "per_learner": {int(k): int(v) for k, v in enumerate(per) if v}}
    return res


def learner_share_stats(arm, g):
    """(zero_share, tv) of an arm's per-learner targets against G's; None when either partition is empty"""
    ta, tg = sum(arm.values()), sum(g.values())
    if ta == 0 or tg == 0:
        return None, None
    zero = sum(v for u, v in arm.items() if g.get(u, 0) == 0) / ta
    us = set(arm) | set(g)
    tv = 0.5 * sum(abs(arm.get(u, 0) / ta - g.get(u, 0) / tg) for u in us)
    return zero, tv


def kept_mask(SK, GK):
    """multiset match: for each S position (key rows of SK), whether it is one of the copies kept in G (keys GK)"""
    if not len(SK):
        return np.zeros(0, bool)
    allk = np.ascontiguousarray(np.concatenate([SK, GK]).astype(np.int64))
    v = allk.view(np.dtype((np.void, allk.dtype.itemsize * allk.shape[1]))).ravel()
    _, inv = np.unique(v, return_inverse=True); inv = inv.ravel()
    iS, iG = inv[:len(SK)], inv[len(SK):]
    cG = np.bincount(iG, minlength=int(inv.max()) + 1)
    o = np.argsort(iS, kind="stable"); ss = iS[o]
    rank = np.arange(len(ss)) - np.searchsorted(ss, ss, "left")
    kept = np.empty(len(ss), bool); kept[o] = rank < cG[ss]
    return kept


def keys(X, m):
    return np.stack([X["uid"][m], X["t"][m].astype(np.int64), X["q"][m], X["r"][m]], axis=1)


def retention(S, G, T, f=None):
    """S positions (of fold f, or all) classed as at/after T, before T not kept in G, kept in G"""
    ms = np.ones(len(S["fold"]), bool) if f is None else S["fold"] == f
    mg = np.ones(len(G["fold"]), bool) if f is None else G["fold"] == f
    after = int((ms & (S["t"] >= T)).sum()); mb = ms & (S["t"] < T)
    kept = int(kept_mask(keys(S, mb), keys(G, mg)).sum())
    return after, int(mb.sum()) - kept, kept


def added_times(S, G, ms, mg):
    """times of the S positions (mask ms) not kept in G (mask mg), as a sorted array"""
    k = kept_mask(keys(S, ms), keys(G, mg))
    return np.sort(S["t"][ms][~k])


def exposure(added, targets, T):
    """rule 17: mean over the scored targets of the shares of the added positions before T, in [T, target), at the target's
    time, after it. Returns dict of shares, or None if nothing is added"""
    if not len(added) or not len(targets):
        return None
    added = np.sort(np.asarray(added, np.float64)); n = len(added); b_T = np.searchsorted(added, T, "left")
    lo = np.searchsorted(added, targets, "left"); hi = np.searchsorted(added, targets, "right")
    before = np.full(len(targets), b_T) / n
    between = np.maximum(lo - b_T, 0) / n
    at = (hi - lo) / n
    after = (n - hi) / n
    return {"before_T": float(before.mean()), "T_to_target": float(between.mean()), "at_target": float(at.mean()),
            "after_target": float(after.mean()), "n_added": int(n), "n_targets": int(len(targets))}


# ------------------------------------------------------------------------------------------- fixtures
def fixtures():
    ok = []

    def chk(name, c):
        ok.append(bool(c)); print(f"  {'PASS' if c else 'FAIL'}  {name}")
    a = [(1, "u1", np.arange(6), np.ones(6, np.int64), np.ones(6, np.int64), None) for _ in range(2)]
    b = [(1, "u1", np.arange(3), np.ones(3, np.int64), np.ones(3, np.int64), None) for _ in range(4)]
    sa, sb = supervision(flat_from_rows(a), 0)["fitting"], supervision(flat_from_rows(b), 0)["fitting"]
    chk("supervision: two rows of six and four rows of three both have 12 positions, 10 and 8 next-step targets",
        sa["positions"] == sb["positions"] == 12 and sa["targets"] == 10 and sb["targets"] == 8)
    chk("learner shares: disjoint contributors with equal totals give 1 and 1", learner_share_stats({"x": 5, "y": 5}, {"z": 5, "w": 5}) == (1.0, 1.0))
    chk("learner shares: identical shares give 0 and 0", learner_share_stats({"x": 2, "y": 6}, {"x": 1, "y": 3}) == (0.0, 0.0))
    S = [(0, "u1", np.array([1, 2, 3, 4, 5]), np.ones(5, np.int64), np.ones(5, np.int64), np.array([1, 2, 3, 4, 4.])),
         (0, "u2", np.array([1, 2, 3, 4]), np.ones(4, np.int64), np.ones(4, np.int64), np.array([1, 2, 4, 5.]))]
    G = []
    for fo, u, q, r, sm, t in S:                       # G: cut at T = 4, rows with fewer than three kept positions dropped
        k = t < 4
        if k.sum() >= MIN_LEN:
            G.append((fo, u, q[k], r[k], sm[k], t[k]))
    chk("retention: T = 4, rows (1, 2, 3, 4, 4) and (1, 2, 4, 5) give 4, 2 and 3", retention(flat_from_rows(S), flat_from_rows(G), 4.0) == (4, 2, 3))
    added = np.array([15.0, 15.0, 15.0]); ex = exposure(added, np.array([20.0, 20.0]), 10.0)
    chk("rule 17: T on day 10, added records on day 15, targets on day 20: no added record after the targets",
        ex["after_target"] == 0.0 and ex["T_to_target"] == 1.0 and ex["at_target"] == 0.0)
    ex2 = exposure(np.array([5.0, 20.0, 25.0, 12.0]), np.array([20.0]), 10.0)
    chk("rule 17: one record each before T, between, at and after the target -> 1/4 each",
        all(abs(ex2[k] - 0.25) < 1e-12 for k in ("before_T", "T_to_target", "at_target", "after_target")))
    print(f"{sum(ok)} of {len(ok)} fixtures pass"); print("C12_SUPERVISION_META_FIXTURES_" + ("PASS" if all(ok) else "FAIL"))
    return all(ok)


# ------------------------------------------------------------------------------------------- real split metadata
def main(kit, out_dir, only):
    kit, out = Path(kit), Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    D = kit / "pykt-toolkit" / "data"
    sup, shares, ret, exp, c12 = [], [], [], [], []
    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for ds in (only or TEN):
        gdir = D / f"{ds}_gt70"
        if not (gdir / "gt_info.json").exists():
            continue
        info = json.load(open(gdir / "gt_info.json")); T = float(info["T"])
        G = load_flat(gdir / "train_valid_sequences_quelevel.csv")
        arms = {"G": G}
        for tag in ("r70", "r70b", "r70c", "p70", "lp70"):
            p = D / f"{ds}_{tag}" / "train_valid_sequences_quelevel.csv"
            if p.exists():
                arms[tag] = load_flat(p)
        S_ = load_flat(D / ds / "train_valid_sequences_quelevel.csv") if (D / ds / "train_valid_sequences_quelevel.csv").exists() else None
        tt = scored_post_T_times(kit, ds, T)
        conv = {k: v for k, v in info.items() if k != "T"}
        for f in range(5):
            gs = supervision(G, f)
            for tag, rows in arms.items():
                s = supervision(rows, f)
                for part in ("fitting", "selection"):
                    a_, g_ = s[part], gs[part]
                    rat = {k: (a_[k] / g_[k] if g_[k] else None) for k in ("rows", "positions", "targets", "every_labelled")}
                    sup.append([ds, tag, f, part, a_["rows"], a_["positions"], a_["targets"], a_["every_labelled"],
                                *(("" if rat[k] is None else repr(rat[k])) for k in ("rows", "positions", "targets", "every_labelled")),
                                "empty" if a_["rows"] == 0 or g_["rows"] == 0 else ""])
                    if tag != "G":
                        z, tv = learner_share_stats(a_["per_learner"], g_["per_learner"])
                        shares.append([ds, tag, f, part, "" if z is None else repr(z), "" if tv is None else repr(tv),
                                       "missing (empty partition)" if z is None else ""])
            if S_ is not None and S_["has_t"]:
                a3, d3, k3 = retention(S_, G, T, f)
                ss, gg = supervision(S_, f)["selection"], gs["selection"]
                ret.append([ds, f, a3, d3, k3, a3 + d3 + k3, ss["positions"], ss["targets"], gg["targets"], json.dumps(conv, sort_keys=True)])
                for part, ms, mg in (("fitting", S_["fold"] != f, G["fold"] != f), ("selection", S_["fold"] == f, G["fold"] == f)):
                    ex = exposure(added_times(S_, G, ms, mg), tt, T)
                    exp.append([ds, f, part] + ([repr(ex[k]) for k in ("before_T", "T_to_target", "at_target", "after_target")] +
                                                [ex["n_added"], ex["n_targets"]] if ex else ["", "", "", "", 0, len(tt)]))
            status = "pass" if (S_ is not None and S_["has_t"]) else "not_verifiable"
            why = "" if status == "pass" else ("S split file not found" if S_ is None else "no time column in the S split (order ids only)")
            c12.append({"check": "E18", "granularity": "fold", "benchmark": ds, "model": "", "arm": "S,G,R,P,LP", "q": "70", "fold": str(f),
                        "seed": "", "R_draw": ",".join(t for t in arms if t.startswith("r")), "path": "split metadata", "status": status,
                        "reason": why, "evidence_sha256": "", "check_script_sha256": script_sha})
    W = lambda name, hdr, rows: _write(out / name, hdr, rows)  # noqa: E731
    W("e18_supervision.tsv", ["benchmark", "arm", "fold", "partition", "rows", "positions", "targets", "every_labelled",
                              "ratio_rows", "ratio_positions", "ratio_targets", "ratio_every_labelled", "mark"], sup)
    W("e18_learner_shares.tsv", ["benchmark", "arm", "fold", "partition", "zero_share_in_G", "half_abs_share_difference", "mark"], shares)
    W("e18_retention.tsv", ["benchmark", "fold", "at_or_after_T", "before_T_not_kept", "kept_in_G", "sum", "S_positions_check",
                            "S_targets", "G_targets", "cutoff_convention"], ret)
    W("e18_rule17_exposure.tsv", ["benchmark", "fold", "partition", "share_before_T", "share_T_to_target", "share_at_target",
                                  "share_after_target", "n_added", "n_targets"], exp)
    matched = {}
    for r in sup:
        if r[1].startswith("r"):
            ok = r[10] != "" and LO <= float(r[10]) <= HI
            matched.setdefault(r[0], []).append(ok)
    (out / "e18_summary.json").write_text(json.dumps({"approximately_matched_R_targets": {k: all(v) for k, v in matched.items()},
                                                      "retention_adds_up": all(r[5] == r[6] for r in ret)}, indent=1, sort_keys=True))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "analysis"))
    import v24_schema as S4
    S4.write_c12_rows(c12, out / "E18.tsv")
    print("E18_DONE")


def scored_post_T_times(kit, ds, T):
    """times of the scored test positions after T (scoring rule of checks/eligibility_table.py)"""
    p = kit / "ours_data" / ds / "test_sequences_quelevel.csv"
    if not p.exists():
        return np.zeros(0)
    X = load_flat(p)
    if not X["has_t"]:
        return np.zeros(0)
    return np.sort(X["t"][X["tg"] & (X["t"] >= T)])


def _write(path, hdr, rows):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(hdr); w.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1] == "--fixtures":
        sys.exit(0 if fixtures() else 1)
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
