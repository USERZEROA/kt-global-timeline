"""Section 12.13 of Addendum v2.2 (l.821): cut-off times, materials, configuration, serving and eligibility. Owner:
package A (item E13). The rule functions below implement the classifications of 12.13 and its fixtures; the command
line writes, per benchmark, arm and cut-off, the label-availability status that the clock evidence of Table 15.2
supports (registration/clock_evidence.tsv): released times that record the answer (or its completion or insertion)
make every label of a pre-T training record provably available before T (pass); times that record the start of the
item or the moment it was given leave the feedback time unbounded (not verifiable); order-only clocks are checked on
order bounds only (not verifiable for day units).

python -I checks/c12_timing.py --selftest
python -I checks/c12_timing.py --clock registration/clock_evidence.tsv --table63 registration/table_6_3.tsv \
    --out registration/c12/12.13.tsv
"""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import v24_schema as SC   # noqa: E402

DAY = 86_400_000


def label_status(available_at, T, provable=True):
    """a label consumed by a G or PG fit: violation if provably available only at or after T; pass if provably
    strictly before T; unknown without time evidence"""
    if available_at is None or not provable:
        return "unknown"
    return "pass" if available_at < T else "violation"


def window_moves(events, T, days=7):
    """events: [(presentation, answer)] in ms; membership of [T, T + days) under the presentation clock and under the
    answer (released) clock; returns counts moved in, moved out and undetermined"""
    hi = T + days * DAY
    out = {"moved_in": 0, "moved_out": 0, "undetermined": 0, "same": 0}
    for pres, ans in events:
        if pres is None or ans is None:
            out["undetermined"] += 1
            continue
        a, p = T <= ans < hi, T <= pres < hi
        out["same" if a == p else ("moved_in" if a and not p else "moved_out")] += 1
    return out


def index_status(prefix_items, suffix_items, built_from):
    """an item index built from the prefix (pre-T) is reproducible at T; one built from the full period depends on
    later records whenever the suffix adds an item, even if old-item probabilities agree"""
    at_T = sorted(set(prefix_items))
    used = sorted(set(built_from))
    if used == at_T:
        return "built from pre-T data"
    return "dependent on later records" if set(used) - set(at_T) <= set(suffix_items) else "unknown timing"


def entry_eligibility(item_times, target_time, threshold=50, proven_min=None):
    """population entry rule of 'threshold' distinct items: eligible before the prediction, eligible only later, or
    undetermined (when the release proves only proven_min distinct items)"""
    if proven_min is not None and proven_min < threshold:
        return "undetermined"
    firsts = sorted(min(t for i2, t in item_times if i2 == i) for i in {i for i, _ in item_times})
    if len(firsts) < threshold:
        return "undetermined"
    return "eligible before the prediction" if firsts[threshold - 1] < target_time else "eligible only later"


# entry rules of the population (choice A-40): pyKT read_data drops learners with fewer than 3 interactions over the
# full period (split_datasets.py l.13, l.31); NeurIPS 2020 tasks 3-4: the publisher removed students who answered fewer
# than 50 of the task questions and kept the latest answer per (student, question) (arXiv 2007.12061v3, section 2.1);
# XES3G5M: the release keeps sequences with more than 200 interactions over the full period (ADDENDUM_v2_2 l.880).
ENTRY_RULES = {"*": [("interactions", 3)], "nips_task34": [("interactions", 3), ("questions_latest", 50)],
               "xes3g5m": [("interactions", 3), ("interactions_gt_unverified", 200)]}


def entry_class(rule, n_strict, n_order, n_items_strict):
    """one entry rule for one target: n_strict = interactions of the learner with a time strictly before the target,
    n_order = interactions before it in file order (ties at the same time included), n_items_strict = distinct items
    with a released record strictly before it"""
    kind, k = rule
    if kind == "interactions":
        return "before" if n_strict >= k else ("undetermined" if n_order >= k else "only_later")
    if kind == "questions_latest":       # earlier attempts may have been dropped by keep-latest: never 'only later'
        return "before" if n_items_strict >= k else "undetermined"
    if kind == "interactions_gt_unverified":
        return "before" if n_strict > k else "undetermined"
    raise ValueError(kind)


def combine(classes):
    return "only_later" if "only_later" in classes else ("undetermined" if "undetermined" in classes else "before")


def classify_targets(seqs, lo, hi, rules):
    """seqs: {uid: [(time, item, is_target_scored)] in file order}; targets with lo <= time < hi; returns counts.
    Each learner's events are ordered by time, file order kept among equal times (stable sort)."""
    import bisect
    out = {"before": 0, "only_later": 0, "undetermined": 0}
    for ev0 in seqs.values():
        ev = sorted(ev0, key=lambda e: e[0])
        times = [t for t, _, _ in ev]
        seen, distinct = set(), [0]
        for _, it, _ in ev:
            seen.add(it)
            distinct.append(len(seen))
        for i, (t, item, sc) in enumerate(ev):
            if not sc or not (lo <= t < hi):
                continue
            n_strict = bisect.bisect_left(times, t)
            out[combine([entry_class(r, n_strict, i, distinct[n_strict]) for r in rules])] += 1
    return out


def serving_coverage(cut_ms, serve_ms, needed_ms):
    """a target needing a prediction before the model can be served counts in the registered window, not in the
    serving coverage"""
    return 1 if serve_ms <= needed_ms else 0


def selftest():
    ok, fails = 0, []

    def chk(c, n):
        nonlocal ok
        ok += 1 if c else 0
        if not c:
            fails.append(n)
    T, mn = 1_000 * DAY, 60_000
    m1 = window_moves([(T - 2 * mn, T + 2 * mn)], T)
    m2 = window_moves([(T + 7 * DAY - 2 * mn, T + 7 * DAY + 2 * mn)], T)
    chk(m1["moved_in"] == 1 and m2["moved_out"] == 1, "12.13 both bounds detected, with opposite misclassification")
    chk(label_status(T, T) == "violation", "12.13 feedback exactly at T: violation")
    chk(label_status(None, T) == "unknown", "12.13 no time evidence: unknown")
    chk(label_status(T - 1, T) == "pass", "12.13 strictly before T: pass")
    chk(index_status([1, 2, 3], [9], [1, 2, 3]) == "built from pre-T data", "12.13 prefix index reproducible at T")
    chk(index_status([1, 2, 3], [9], [1, 2, 3, 9]) == "dependent on later records", "12.13 full-period table detected")
    items = [(i, i * mn) for i in range(49)] + [(49, 100 * mn)]
    chk(entry_eligibility(items, 60 * mn) == "eligible only later", "12.13 50th distinct item after the target")
    chk(entry_eligibility(items, 200 * mn) == "eligible before the prediction", "12.13 50th item before the target")
    chk(entry_eligibility(items, 200 * mn, proven_min=49) == "undetermined", "12.13 release proves only 49")
    chk(serving_coverage(0, 4 * 3_600_000, 1 * 3_600_000) == 0, "12.13 cut at midnight, serving 04:00, needed 01:00: 0")
    seq = {"u": [(1, 1, False), (2, 2, True), (3, 3, True), (3, 4, True), (4, 5, True)]}
    c = classify_targets(seq, 0, 10, ENTRY_RULES["*"])
    chk(c == {"before": 1, "only_later": 2, "undetermined": 1}, "12.13 pyKT 3-interaction rule: before / only later / tie")
    seq = {"u": [(i, i, True) for i in range(49)] + [(100, 99, True)]}
    c = classify_targets(seq, 0, 1000, ENTRY_RULES["nips_task34"])
    chk(c["only_later"] == 3 and c["undetermined"] == 47 and c["before"] == 0,
        "12.13 keep-latest release proves at most 49 items before: undetermined, never only later")
    return ok, fails


ANSWER_EVENTS = ("answer", "completion", "insertion")


def real(a):
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    clocks = {}
    names = {"ASSISTments 2017": "assist2017", "NeurIPS 2020 tasks 3–4": "nips_task34", "EdNet (KT1)": "ednet",
             "Algebra 2005": "algebra2005", "Bridge to Algebra 2006": "bridge2algebra2006", "ASSISTments 2012": "assist2012",
             "XES3G5M": "xes3g5m", "Junyi 2015": "junyi2015", "Slepemapy": "slepemapy", "ASSISTments 2009": "assist2009"}
    with open(a.clock, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            b = names.get(r.get("benchmark"), r.get("benchmark"))
            clocks[b] = r
    qs = {}
    with open(a.table63, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["eligible"] == "yes":                          # H5 cut-offs = eligible windows (section 4.4)
                qs.setdefault(r["benchmark"], set()).add(str(int(round(float(r["q"]) * 100))))
    rows = []
    for b in sorted(set(clocks) | set(qs)):
        ev = " ".join(str(v) for v in (clocks.get(b) or {}).values()).lower()
        targets = sorted({"70"} | (qs.get(b, set()) if b == "assist2017" else set()))
        for q in targets:
            for arm in ("G", "PG"):
                base = {"check": "12.13", "granularity": "path", "benchmark": b, "model": "", "arm": arm, "q": q, "fold": "",
                        "seed": "", "R_draw": "", "evidence_sha256": "", "check_script_sha256": sha,
                        "path": "labels consumed in fitting and early stopping"}
                if "order only" in ev or b == "assist2009":
                    rows.append({**base, "status": "not_verifiable", "reason": "order-only clock; checked on order bounds only"})
                elif any(w in ev for w in ANSWER_EVENTS):
                    rows.append({**base, "status": "pass", "reason": ""})
                else:
                    rows.append({**base, "status": "not_verifiable",
                                 "reason": "released time records the start or the moment given; feedback time unbounded"})
    if a.kit:
        rows += eligibility_rows(a, sha)
    SC.write_c12_rows(rows, a.out)
    print(f"{len(rows)} rows written")


def load_seqs(path, time_col):
    seqs = {}
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            q = [int(x) for x in r["questions"].split(",")]
            y = [int(x) for x in r["responses"].split(",")]
            t = [float(x) for x in r[time_col].split(",")]
            ev = seqs.setdefault(r["uid"], [])
            for k in range(len(q)):
                if y[k] < 0 or q[k] < 0:
                    continue
                ev.append((t[k], q[k], k >= 1 and y[k - 1] >= 0))        # scored: row position >= 1 with t - 1 answered
    return seqs


def eligibility_rows(a, sha):
    """population eligibility of every scored target at q = 0.7 (post-T) and in every eligible first-week window"""
    kit = Path(a.kit)
    wins = {}
    with open(a.table63, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh, delimiter="\t"):
            if r["eligible"] == "yes":
                wins.setdefault(r["benchmark"], []).append((str(int(round(float(r["q"]) * 100))), float(r["T"])))
    rows = []
    for b in ("assist2017", "nips_task34", "assist2009", "ednet", "algebra2005", "bridge2algebra2006", "assist2012",
              "xes3g5m", "junyi2015", "slepemapy"):
        gi_p = kit / "pykt-toolkit" / "data" / f"{b}_gt70" / "gt_info.json"
        if not gi_p.exists():
            continue
        gi = json.loads(gi_p.read_text())
        seqs = load_seqs(kit / gi["source"] / "test_sequences_quelevel.csv", gi["time_column"])
        rules = ENTRY_RULES.get(b, ENTRY_RULES["*"])
        doms = [("70", "post-T", float(gi["T"]), float("inf"))] + [(q, "first week", T, T + 7 * DAY) for q, T in wins.get(b, [])]
        for q, nm, lo, hi in doms:
            c = classify_targets(seqs, lo, hi, rules)
            st = "mismatch" if c["only_later"] else ("not_verifiable" if c["undetermined"] else "pass")
            rows.append({"check": "12.13", "granularity": "path", "benchmark": b, "model": "", "arm": "", "q": q, "fold": "",
                         "seed": "", "R_draw": "", "evidence_sha256": "", "check_script_sha256": sha,
                         "path": f"population eligibility, {nm} scored targets; rules {rules}",
                         "status": st, "reason": "" if st == "pass" else
                         f"eligible before the prediction {c['before']}, only later {c['only_later']}, "
                         f"undetermined {c['undetermined']} (sum {sum(c.values())})"})
            print(f"{b} q={q} {nm}: {c}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--clock")
    ap.add_argument("--table63")
    ap.add_argument("--out")
    ap.add_argument("--kit", default="")
    a = ap.parse_args()
    if a.selftest:
        o, f = selftest()
        print(f"c12_timing: {o} passed, {len(f)} failed {f}")
        sys.exit(1 if f else 0)
    real(a)
