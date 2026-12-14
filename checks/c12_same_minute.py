"""Section 12.11 of Addendum v2.2 (l.817): same-minute feedback and test prefixes. Owner: package A (item E11).

A presentation-time ranking claim on NeurIPS 2020 tasks 3-4 needs, for the test inputs each named model consumed, every
predecessor's feedback to be available when the target was presented (pass / violation / unknown), using the platform
order or provable time bounds. The released file has answer times to the minute and no presentation time, so without
further evidence every target with a predecessor in the same or a later recorded minute is unknown.

python -I checks/c12_same_minute.py --selftest
python -I checks/c12_same_minute.py --test-csv <test_sequences_quelevel.csv> --T <ms> --q 70 --out registration/c12/12.11.tsv
  (reads keys and timestamps of the test file only; no prediction)
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import v24_schema as SC   # noqa: E402

MIN = 60_000


def feedback_status(pred_feedback, target_presented, start_only=False):
    """pass if the predecessor's feedback is provably before the target's presentation, violation if provably after,
    unknown if only the predecessor's start time is known or a time is missing"""
    if start_only or pred_feedback is None or target_presented is None:
        return "unknown"
    return "pass" if pred_feedback < target_presented else "violation"


def visible_inputs(history, target_time, rule):
    """inputs a scoring path consumes for a target at target_time: 'strict' keeps predecessors whose recorded time is
    in an earlier minute; 'inclusive' also keeps those of the same minute"""
    tm = target_time // MIN
    keep = [(i, t, y) for i, t, y in history if (t // MIN < tm if rule == "strict" else t // MIN <= tm)]
    return tuple(keep)


def invariance(history, target_time, rule, changed_index):
    """same-minute check: change only the answer of one possibly-late item; inputs must be identical"""
    alt = [(i, t, 1 - y) if k == changed_index else (i, t, y) for k, (i, t, y) in enumerate(history)]
    return visible_inputs(history, target_time, rule) == visible_inputs(alt, target_time, rule)


def selftest():
    ok, fails = 0, []

    def chk(c, n):
        nonlocal ok
        ok += 1 if c else 0
        if not c:
            fails.append(n)
    m = lambda h, mi: (h * 60 + mi) * MIN                                   # noqa: E731
    chk(feedback_status(m(9, 4), m(9, 5)) == "pass", "12.11 A feedback 09:04, B at 09:05: pass")
    chk(feedback_status(m(9, 6), m(9, 5)) == "violation", "12.11 A feedback 09:06: violation")
    chk(feedback_status(None, m(9, 5), start_only=True) == "unknown", "12.11 only A's start known: unknown")
    hist = [(1, m(9, 0), 1), (2, m(9, 3) + 5_000, 0)]           # item 2 answered in the target's minute
    tgt = m(9, 3) + 40_000
    chk(invariance(hist, tgt, "strict", 1), "12.11 strict path: same-minute answer changed, inputs identical")
    chk(not invariance(hist, tgt, "inclusive", 1), "12.11 positive control copying the same-minute answer fails")
    return ok, fails


def read_rows(path):
    with open(path, encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            ts = [int(float(x)) for x in r["timestamps"].split(",")]
            q = r["questions"].split(",")
            yield r.get("fold", ""), r["uid"], [(qq, t) for qq, t in zip(q, ts) if qq != "-1"]


def real(a):
    T = float(a.T)
    week = T + 7 * 86_400_000
    counts = {"post_T": [0, 0], "week1": [0, 0]}          # [targets, targets with a same-minute predecessor]
    for _, _, ev in read_rows(a.test_csv):
        for k in range(1, len(ev)):
            t = ev[k][1]
            if t < T:
                continue
            same = any(ev[j][1] // MIN >= t // MIN for j in range(k))
            for dom in ("post_T", "week1") if t < week else ("post_T",):
                counts[dom][0] += 1
                counts[dom][1] += same
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    rows = []
    for model in ("bestlrplus", "qdkt", "qdktb"):
        for arm in ("S", "PG"):
            for dom, (n, s) in counts.items():
                rows.append({"check": "12.11", "granularity": "path", "benchmark": "nips_task34", "model": model, "arm": arm,
                             "q": a.q, "fold": "", "seed": "0", "R_draw": "", "path": f"{dom} scoring inputs",
                             "status": "not_verifiable", "evidence_sha256": "", "check_script_sha256": sha,
                             "reason": f"no presentation time in the release; {n} targets, {s} with a predecessor in the "
                                       f"same or a later recorded minute; pass 0, violation 0, unknown {n}"})
    SC.write_c12_rows(rows, a.out)
    print(f"{len(rows)} rows written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--test-csv")
    ap.add_argument("--T")
    ap.add_argument("--q", default="70")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        o, f = selftest()
        print(f"c12_same_minute: {o} passed, {len(f)} failed {f}")
        sys.exit(1 if f else 0)
    real(a)
