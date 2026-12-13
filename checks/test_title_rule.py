"""Synthetic-fixture tests of the title rule of Addendum v2.2, section 7 (analysis/title_rule.py).

Only synthetic inputs are built here; no data, prediction or result file is read. The module is loaded from its path, so
the test runs with python -I.

python -I checks/test_title_rule.py [path/to/title_rule.py]

Fixtures
  (1) all ten benchmarks pass: T1.
  (2) condition (a) fails (lower end on ASSISTments 2017 below zero) while the other nine pass: T2; ASSISTments 2017
      with a lower end above zero and a point at or below zero does not pass, so T2 as well.
  (3) 5 of 10 pass, ASSISTments 2017 among them: T2; 6 of 10: T1 (boundary of the count).
  (4) a benchmark that is not evaluable (missing, flagged, None, NaN or infinite) does not pass: 6 usable values of which
      one is not evaluable give 5 of 10 and T2; ASSISTments 2017 not evaluable gives T2 even with nine others passing.
  (5) a lower end exactly at zero does not pass: on ASSISTments 2017 it gives T2; on the sixth passing benchmark it gives
      5 of 10 and T2. A point exactly at zero with a positive lower end does not pass either.
  (6) an unknown benchmark name stops the rule; the result does not depend on the order of the input; the command line
      writes the same result as the function.
"""
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

here = Path(__file__).resolve().parent
mod_path = Path(sys.argv[1]) if len(sys.argv) > 1 else here.parent / "analysis" / "title_rule.py"
spec = importlib.util.spec_from_file_location("title_rule", mod_path)
TR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(TR)

RESULTS = []


def check(name, ok, detail=""):
    RESULTS.append((name, bool(ok)))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""))


B = list(TR.BENCHMARKS)
OTHERS = [b for b in B if b != TR.NAMED]
GOOD = {"point": 2.0, "lower": 0.5, "evaluable": True}
BAD = {"point": 0.4, "lower": -0.2, "evaluable": True}


def make(n_pass_others, named=GOOD, extra=None):
    d = {TR.NAMED: dict(named) if isinstance(named, dict) else named}
    for i, b in enumerate(OTHERS):
        d[b] = dict(GOOD) if i < n_pass_others else dict(BAD)
    for b, v in (extra or {}).items():
        d[b] = v
    return {k: v for k, v in d.items() if v is not None or k in (extra or {})}


print("title rule fixtures:", mod_path)
check("constants: ten benchmarks, ASSISTments 2017 named, at least 6 needed, titles as registered",
      len(B) == 10 and len(set(B)) == 10 and TR.NAMED == "assist2017" and TR.MIN_PASS == 6
      and TR.T1 == "Random Splits Overstate Knowledge Tracing"
      and TR.T2 == "Random Learner Splits versus Cut-off Training: A Paired Audit of Knowledge Tracing Evaluation")

r = TR.choose_title(make(9))
check("(1) all ten pass: T1", r["label"] == "T1" and r["title"] == TR.T1 and r["n_pass"] == 10 and r["condition_a"] and r["condition_b"])

r = TR.choose_title(make(9, named={"point": 1.0, "lower": -0.01}))
check("(2) (a) fails with nine others passing: T2", r["label"] == "T2" and not r["condition_a"] and r["condition_b"] and r["n_pass"] == 9,
      "; ".join(r["reasons"]))

for pt in (0.0, -0.05):
    r = TR.choose_title(make(9, named={"point": pt, "lower": 0.1}))
    check(f"(2) ASSISTments 2017 lower end > 0 with point {pt} does not pass: T2",
          r["label"] == "T2" and not r["condition_a"] and r["n_pass"] == 9 and TR.NAMED not in r["passing"])

r = TR.choose_title(make(4))
check("(3) 5 of 10 pass, ASSISTments 2017 among them: T2", r["label"] == "T2" and r["condition_a"] and r["n_pass"] == 5 and not r["condition_b"])
r = TR.choose_title(make(5))
check("(3) 6 of 10 pass, ASSISTments 2017 among them: T1", r["label"] == "T1" and r["n_pass"] == 6)

for tag, bad in (("flagged not evaluable", {"point": 2.0, "lower": 0.5, "evaluable": False}),
                 ("point None", {"point": None, "lower": 0.5}), ("lower NaN", {"point": 2.0, "lower": float("nan")}),
                 ("lower infinite", {"point": 2.0, "lower": math.inf}), ("entry None", None)):
    d = make(4, extra={OTHERS[4]: bad})        # five passing others would make 6; the fifth is replaced by a non-evaluable entry
    r = TR.choose_title(d)
    check(f"(4) non-evaluable benchmark ({tag}) does not pass: 5 of 10, T2",
          r["label"] == "T2" and r["n_pass"] == 5 and OTHERS[4] in r["not_evaluable"])
d = make(5); del d[OTHERS[0]]
r = TR.choose_title(d)
check("(4) benchmark missing from the input is not evaluable: 5 of 10, T2", r["label"] == "T2" and r["n_pass"] == 5 and OTHERS[0] in r["not_evaluable"])
r = TR.choose_title(make(9, named={"point": 2.0, "lower": 0.5, "evaluable": False}))
check("(4) ASSISTments 2017 not evaluable, nine others pass: T2", r["label"] == "T2" and not r["condition_a"] and r["n_pass"] == 9)

r = TR.choose_title(make(9, named={"point": 2.0, "lower": 0.0}))
check("(5) lower end exactly 0 on ASSISTments 2017: T2", r["label"] == "T2" and not r["condition_a"] and r["n_pass"] == 9)
r = TR.choose_title(make(4, extra={OTHERS[4]: {"point": 2.0, "lower": 0.0}}))
check("(5) lower end exactly 0 on the sixth benchmark: 5 of 10, T2", r["label"] == "T2" and r["n_pass"] == 5)
r = TR.choose_title(make(4, extra={OTHERS[4]: {"point": 0.0, "lower": 0.1}}))
check("(5) point exactly 0 with a positive lower end does not pass: 5 of 10, T2", r["label"] == "T2" and r["n_pass"] == 5)
r = TR.choose_title(make(5, extra={OTHERS[4]: {"point": 1e-12, "lower": 1e-12}}))
check("(5) smallest positive values pass (full precision): 6 of 10, T1", r["label"] == "T1" and r["n_pass"] == 6)

try:
    TR.choose_title(dict(make(9), assist2015={"point": 1.0, "lower": 0.5}))
    check("(6) unknown benchmark stops the rule", False)
except ValueError as e:
    check("(6) unknown benchmark stops the rule", "assist2015" in str(e))
d = make(5)
r1 = TR.choose_title(d)
r2 = TR.choose_title(dict(reversed(list(d.items()))))
check("(6) result does not depend on input order", r1 == r2)
with tempfile.TemporaryDirectory() as td:
    inp, out = Path(td) / "h.json", Path(td) / "t.json"
    inp.write_text(json.dumps(d), encoding="utf-8")
    p = subprocess.run([sys.executable, "-I", str(mod_path), str(inp), str(out)], capture_output=True, text=True)
    check("(6) command line writes the same result as the function",
          p.returncode == 0 and json.loads(out.read_text(encoding="utf-8")) == json.loads(json.dumps(r1)), p.stderr.strip()[-200:])

print(f"\n{sum(ok for _, ok in RESULTS)}/{len(RESULTS)} checks passed")
print("TITLE_RULE_TESTS_" + ("PASS" if all(ok for _, ok in RESULTS) else "FAIL"))
sys.exit(0 if all(ok for _, ok in RESULTS) else 1)
