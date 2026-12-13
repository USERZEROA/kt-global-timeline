"""Table 6.3 of Addendum v2.2 (U4): first-week windows [T, T + 7 days) for every benchmark and cut-off q, computed from
the test files and the split metadata alone (no prediction, log or result file is opened).

Scored test events are the keys the prediction files of every model carry (kt17_plugin.py l.5, l.97; pyKT KTQueDataset):
row position t >= 1 of test_sequences_quelevel.csv with responses[t-1] != -1, responses[t] != -1 and selectmasks[t] != -1.
T is the "T" of pykt-toolkit/data/<ds>_gt<q>/gt_info.json, as p1_rank_horizon.py reads it (l.138-141); the window holds
the scored events with T <= time < T + 7 days and counts its distinct test learners, as gap2() does (l.297-299). A window
passes the rule with at least 2,000 events and 50 learners. Models with G fits at each cut-off by design come from
design_cells.tsv (queue task names and batch submit lines; states are not used here).

python -I elig.py <kit> <design_cells.tsv>   -> table63.tsv, table63_dates.tsv, table63_checks.txt
"""
import csv
import datetime as dt
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

kit, design = Path(sys.argv[1]), sys.argv[2]
DS = ["assist2017", "nips_task34", "ednet", "algebra2005", "bridge2algebra2006", "assist2012", "xes3g5m", "junyi2015",
      "slepemapy", "assist2009"]
QS = ["50", "60", "70", "80", "90"]
DAY = 86400000.0
CLOSURE = 1584662400000.0          # 2020-03-20 00:00 UTC (p1_rank_horizon.py l.74)
H5_MODELS = ["probe", "akt", "simplekt", "sparsekt", "qdkt", "dkt", "sakt", "dtransformer", "qdktb", "cokt", "bestlrplus"]

fits = defaultdict(set)            # (model, base, arm) -> folds with a seed-0 G record of the registered output kind
for r in csv.DictReader(open(design), delimiter="\t"):
    if r["seed"] != "0":
        continue
    ok = (r["model"] == "bestlrplus" and r["outkind"] == "gt_bestlr") or (r["model"] != "bestlrplus" and r["outkind"] == "gt")
    if ok and r["model"] in H5_MODELS:
        fits[(r["model"], r["base"], r["arm"])].add(int(r["fold"]))


def utc(ms):
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M")


def cal_mark(t0, t1):
    """descriptive mark: the window overlaps 20 Dec - 5 Jan or July-August (UTC dates of the released clock)"""
    marks = []
    d0 = dt.datetime.fromtimestamp(t0 / 1000.0, tz=dt.timezone.utc).date()
    d1 = dt.datetime.fromtimestamp((t1 - 1) / 1000.0, tz=dt.timezone.utc).date()
    d = d0
    while d <= d1:
        if (d.month == 12 and d.day >= 20) or (d.month == 1 and d.day <= 5):
            marks.append("year-end holidays")
        if d.month in (7, 8):
            marks.append("July-August")
        d += dt.timedelta(days=1)
    return ";".join(sorted(set(marks)))


rows, dates_rows, checks = [], [], []
for ds in DS:
    src = kit / "ours_data" / ("assist2009_asof" if ds == "assist2009" else ds)
    te = pd.read_csv(src / "test_sequences_quelevel.csv")
    col = "asof_time" if "asof_time" in te.columns else "timestamps"
    is_ms = col == "timestamps"
    U, TT, RO, PO, ALLT = [], [], [], [], []
    for i, (u, qs, rs, ts, sm) in enumerate(zip(te["uid"], te["questions"].astype(str), te["responses"].astype(str),
                                                te[col].astype(str), te["selectmasks"].astype(str))):
        q = np.array(qs.split(","), dtype=np.int64); r = np.array(rs.split(","), dtype=np.int64)
        t = np.array(ts.split(","), dtype=np.float64); s = np.array(sm.split(","), dtype=np.int64)
        valid = q >= 0
        ALLT.append(t[valid])
        p = np.arange(1, len(q))
        keep = (r[:-1] != -1) & (r[1:] != -1) & (s[1:] != -1)
        p = p[keep]
        U.append(np.full(len(p), str(u), dtype=object)); TT.append(t[p]); RO.append(np.full(len(p), i)); PO.append(p)
    U = np.concatenate(U); TT = np.concatenate(TT); RO = np.concatenate(RO); PO = np.concatenate(PO); ALLT = np.concatenate(ALLT)
    win_sets = {}
    for q in QS:
        info_p = kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json"
        base = {"benchmark": ds, "q": f"0.{q[0]}", "clock": col}
        if not info_p.exists():
            rows.append({**base, "note": "no G arm at this cut-off by design (no split directory)"}); continue
        info = json.load(open(info_p)); T = float(info["T"])
        post_scored = int((TT >= T).sum()); post_inter = int((ALLT >= T).sum())
        if ds == "assist2017" and q == "70":
            checks.append(f"assist2017 q=0.7: post-T interactions {post_inter}, scored post-T events {post_scored} "
                          f"(expected 51,903 and 51,668 from the draft; difference {post_inter - post_scored})")
        fitted = []
        for m in H5_MODELS:
            nf = len(fits.get((m, ds, f"gt{q}"), set()))
            if nf:
                fitted.append(m if nf == 5 else f"{m}({nf}/5 folds)")
        if not is_ms:
            rows.append({**base, "T": T, "post_T_scored": post_scored, "note": "order ids only; no window (missing)",
                         "models_with_G_by_design": ",".join(fitted)}); continue
        lo, hi = T, T + 7 * DAY
        w = (TT >= lo) & (TT < hi)
        n_ev = int(w.sum()); n_l = int(len(np.unique(U[w])))
        elig = n_ev >= 2000 and n_l >= 50
        rel = ""
        if ds == "nips_task34":
            rel = "before 2020-03-20" if hi <= CLOSURE else ("from 2020-03-20" if lo >= CLOSURE else "spans 2020-03-20")
        rows.append({**base, "T": T, "window_start_utc": utc(lo), "window_end_utc": utc(hi), "events": n_ev,
                     "learners": n_l, "eligible": "yes" if elig else "no", "closure": rel, "calendar_mark": cal_mark(lo, hi),
                     "post_T_scored": post_scored, "models_with_G_by_design": ",".join(fitted), "note": ""})
        if elig:
            win_sets[q] = (lo, hi, set(zip(RO[w].tolist(), PO[w].tolist())))
    if is_ms and any((kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json").exists() for q in QS):
        Ts = [float(json.load(open(kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json"))["T"]) for q in QS
              if (kit / "pykt-toolkit" / "data" / f"{ds}_gt{q}" / "gt_info.json").exists()]
        union = set().union(*[v[2] for v in win_sets.values()]) if win_sets else set()
        span = (TT >= min(Ts)) & (TT < max(Ts) + 7 * DAY)
        in_elig = np.zeros(len(TT), bool)
        for lo, hi, _ in win_sets.values():
            in_elig |= (TT >= lo) & (TT < hi)
        dates_rows.append({"benchmark": ds, "cutoffs": len(Ts), "distinct_cutoff_times": len(set(Ts)),
                           "distinct_cutoff_dates_utc": len({utc(t)[:10] for t in Ts}),
                           "eligible_windows": len(win_sets),
                           "event_cutoff_pairs": sum(len(v[2]) for v in win_sets.values()),
                           "distinct_scored_events_in_eligible_windows": len(union),
                           "share_of_scoreable_events_earliest_T_to_latest_T_plus_7d_in_an_eligible_window":
                               round(float(in_elig[span].mean()), 4) if span.any() else ""})
cols = ["benchmark", "q", "clock", "T", "window_start_utc", "window_end_utc", "events", "learners", "eligible", "closure",
        "calendar_mark", "post_T_scored", "models_with_G_by_design", "note"]
with open("table63.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols, delimiter="\t", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
with open("table63_dates.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(dates_rows[0].keys()), delimiter="\t"); w.writeheader(); w.writerows(dates_rows)
with open("table63_checks.txt", "w") as fh:
    fh.write("\n".join(checks) + "\n")
print(open("table63_checks.txt").read())
for r in rows:
    print("\t".join(str(r.get(c, "")) for c in cols))
for r in dates_rows:
    print(r)
