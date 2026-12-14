"""Fixtures of analysis/params.py and analysis/registered_params.yaml (Addendum v2.2, sections 8.6-8.7; work item A01).
Synthetic only; no data is read.

python -I checks/test_params.py
  (1) every row of the section 8.7 table has its key, and the values are those of the table;
  (2) assert_agree is silent on agreement (stdout and stderr empty) and stops with 'V24-STOP PARAMS' on a changed
      constant (MIN_EVENTS 1999), a changed type (True for 1) or a missing key;
  (3) the subset parser refuses YAML-only syntax and duplicate keys; with PyYAML installed both parsers agree;
  (4) tol_points('identity') is 1e-6 points; runs D/E keep B = 500 as a per-run value, not a section 8.7 value.
"""
import contextlib
import io
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import params as P   # noqa: E402

ok, fail = 0, []


def check(c, name):
    global ok
    if c:
        ok += 1
    else:
        fail.append(name)
        print("FAIL", name)


PR = P.load_params()
WANT = {"interval_level": 0.95, "B.two_level_h1_h4": 1000, "B.fold_paired": 1000, "B.learner_item": 2000,
        "B.h5_lead_h6": 2000, "B.run_c_v21": 2000, "B.mc_sensitivity": 20000, "window.days": 7, "window.min_events": 2000,
        "window.min_learners": 50, "stratified_cell.min_events": 2000, "stratified_cell.min_learners": 50, "h4.min": 10,
        "h4.secondary_min": 100, "lead.min_points": 1.0, "lead.lower_above_points": 0.0, "m_points": 0.37,
        "m_auc": 0.0037, "m_sensitivity_points": 1.0, "fidelity_margin_points": 1.5, "cluster.min": 10,
        "cluster.sensitivity": 30, "class_link_min": 0.99, "nan.flag_share": 0.01, "mc.flag_se": 2.0,
        "mc.tail_target": 0.025, "balance.ratio_lo": 0.95, "balance.ratio_hi": 1.05, "balance.ks_max": 0.05,
        "tol.identity": 1e-8, "tol.invariance": 1e-6, "closure_utc": "2020-03-20T00:00:00Z", "closure_ms": 1584662400000,
        "strata.time_days": [[0, 7], [7, 30], [30, None]], "strata.row_history": [[1, 9], [10, 49], [50, None]],
        "strata.exposure": [[0, 0], [1, 9], [10, None]], "aa_flag": 0.10,
        "freeze_cap": "2027-01-31 23:59 America/New_York"}
for k, v in WANT.items():
    check(P.get(k) == v, f"(1) {k} = {v!r}")
check(isinstance(P.get("seeds_rule"), str) and "seed 0" in P.get("seeds_rule"), "(1) seeds rule")
for k, v in WANT.items():
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        P.assert_agree(k, v)
    check(out.getvalue() == "" and err.getvalue() == "", f"(2) silent agreement {k}")
for key, bad in (("window.min_events", 1999), ("h4.min", True), ("m_points", 0.370001), ("no.such.key", 1)):
    try:
        P.assert_agree(key, bad)
        check(False, f"(2) {key} = {bad!r} stops")
    except SystemExit as e:
        check(str(e).startswith("V24-STOP PARAMS"), f"(2) {key} = {bad!r} stops")
P.assert_agree("m_points", 0.370001, tol=1e-5)
check(True, "(2) tolerance accepted when given")
with tempfile.TemporaryDirectory() as td:
    for body, name in (("a: &x 1\n", "anchor"), ("a: yes\n", "unquoted string"), ("a: 1\na: 2\n", "duplicate key"),
                       ("a:\n - 1\n", "block list")):
        p = Path(td) / f"{name.replace(' ', '_')}.yaml"
        p.write_text(body, encoding="utf-8")
        try:
            P._CACHE.clear()
            P.load_params(p)
            check(False, f"(3) {name} refused")
        except SystemExit:
            check(True, f"(3) {name} refused")
try:
    import yaml
    check(yaml.safe_load((ROOT / "analysis" / "registered_params.yaml").read_text(encoding="utf-8")) == P._parse(
        (ROOT / "analysis" / "registered_params.yaml").read_text(encoding="utf-8")), "(3) PyYAML agrees")
except ImportError:
    print("note: PyYAML not installed; cross-check skipped")
check(abs(P.tol_points("identity") - 1e-6) < 1e-18, "(4) identity tolerance 1e-6 points")
check(P.get("runs.D")["argv_B"] == 500 and P.get("runs.E")["argv_B"] == 500 and P.get("runs.C")["argv_B"] == 2000,
      "(4) per-run B of section 9.4")
print(f"test_params: {ok} checks passed, {len(fail)} failed")
sys.exit(1 if fail else 0)
