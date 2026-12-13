"""Title rule of Addendum v2.2, section 7 ("Title"), written on 2026-12-13 before any v2 output was read.

Two titles:
  T1 = "Random Splits Overstate Knowledge Tracing"
  T2 = "Random Learner Splits versus Cut-off Training: A Paired Audit of Knowledge Tracing Evaluation"

Input: the headline full-period S-G of section 6.6 of the addendum, already computed by the registered code. For each of
the ten benchmarks, at q = 0.7: the median over the six headline models (AKT, simpleKT, sparseKT, DTransformer, DKT,
SAKT) of the per-model S-G, as its fold-paired point estimate ("point") and the lower end of its 95% percentile interval
from the B = 1,000 fold-paired draws ("lower"), at full precision. Units do not matter (only the sign is used).

A benchmark passes if it is evaluable and both point > 0 and lower > 0; an end exactly at zero does not pass. A benchmark
that is missing from the input, marked not evaluable, or has a point or lower end that is missing or not finite is not
evaluable and does not pass. T1 is chosen only if (a) ASSISTments 2017 passes (evaluable, point > 0 and lower > 0) and
(b) at least 6 of the 10 benchmarks pass. Otherwise T2.

This module is pure: choose_title() reads nothing and writes nothing. verdicts.py (Addendum v2.4) imports choose_title()
and writes its result with the verdicts of H1-H6; the command line below does the same for a JSON file of the statistics.

python -I title_rule.py <headline_sg.json> <title_verdict.json>
  headline_sg.json: {"<benchmark>": {"point": float, "lower": float, "evaluable": true}, ...}
"""
import json
import math
import sys

T1 = "Random Splits Overstate Knowledge Tracing"
T2 = "Random Learner Splits versus Cut-off Training: A Paired Audit of Knowledge Tracing Evaluation"
NAMED = "assist2017"
BENCHMARKS = ("assist2017", "nips_task34", "assist2009", "ednet", "algebra2005", "bridge2algebra2006", "assist2012",
              "xes3g5m", "junyi2015", "slepemapy")
MIN_PASS = 6
RULE = "Addendum v2.2, section 7 (Title), 2026-12-13"


def _finite(x):
    if isinstance(x, bool) or x is None:
        return False
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _status(entry):
    """(evaluable, point, lower) of one benchmark entry."""
    if not isinstance(entry, dict) or entry.get("evaluable", True) is not True:
        return False, None, None
    p, lo = entry.get("point"), entry.get("lower")
    if not (_finite(p) and _finite(lo)):
        return False, None, None
    return True, float(p), float(lo)


def choose_title(headline):
    """headline: mapping benchmark -> {"point", "lower"[, "evaluable"]} (see the module docstring).
    Returns a dict with the chosen title, its label (T1 or T2), the two conditions and the reasons."""
    unknown = sorted(set(headline) - set(BENCHMARKS))
    if unknown:
        raise ValueError(f"unknown benchmarks in the input: {', '.join(unknown)}")
    per, passing, not_eval = {}, [], []
    for b in BENCHMARKS:
        ev, p, lo = _status(headline.get(b))
        ok = ev and p > 0 and lo > 0
        per[b] = {"evaluable": ev, "point": p, "lower": lo, "passes": ok}
        if not ev:
            not_eval.append(b)
        elif ok:
            passing.append(b)
    a_ev, a_p, a_lo = per[NAMED]["evaluable"], per[NAMED]["point"], per[NAMED]["lower"]
    cond_a = bool(per[NAMED]["passes"])
    cond_b = len(passing) >= MIN_PASS
    reasons = []
    if not a_ev:
        reasons.append(f"(a) fails: {NAMED} is not evaluable")
    elif not cond_a:
        reasons.append(f"(a) fails: on {NAMED} the point is {a_p!r} and the lower end {a_lo!r}; both must be above zero")
    else:
        reasons.append(f"(a) holds: on {NAMED} the point is {a_p!r} and the lower end {a_lo!r}")
    reasons.append(f"(b) {'holds' if cond_b else 'fails'}: {len(passing)} of {len(BENCHMARKS)} benchmarks pass "
                   f"(at least {MIN_PASS} needed); not evaluable: {', '.join(not_eval) or 'none'}")
    label = "T1" if (cond_a and cond_b) else "T2"
    return {"rule": RULE, "title": T1 if label == "T1" else T2, "label": label, "condition_a": cond_a,
            "condition_b": cond_b, "n_pass": len(passing), "n_benchmarks": len(BENCHMARKS), "passing": passing,
            "not_evaluable": not_eval, "per_benchmark": per, "reasons": reasons}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    with open(sys.argv[1], encoding="utf-8") as fh:
        res = choose_title(json.load(fh))
    with open(sys.argv[2], "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(f"title: {res['label']} = {res['title']}")
    for r in res["reasons"]:
        print("  " + r)
