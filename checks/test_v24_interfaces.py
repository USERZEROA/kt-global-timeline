"""Day-0 interface test of Addendum v2.4 (analysis/v24_interfaces.md). Owner: coordinator.
Synthetic data only. Checks that every shared module imports, that registered_params.yaml carries the values of
section 8.7, that the random streams equal the formulas of the v2.2 scripts, that the synthetic kit has the layout
and scoring domain the scripts expect, that S4 records validate, and that the stubs are still stubs where the spec
says so (the last group is expected to shrink as packages fill them in; update it then).

python -I checks/test_v24_interfaces.py
"""
import json
import sys
import tempfile
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis")); sys.path.insert(0, str(HERE))
import params  # noqa: E402
import paired_boot as PB  # noqa: E402
import v24_io as IO  # noqa: E402
import v24_schema as SC  # noqa: E402
import manifest_guard  # noqa: E402
import verdicts  # noqa: E402,F401
from fixtures_v24 import make_kit, scored_keys, fixed_fold_aucs  # noqa: E402

N = {"pass": 0, "fail": 0}


def check(name, ok, detail=""):
    N["pass" if ok else "fail"] += 1
    print(f"{'PASS' if ok else 'FAIL'}  {name}{'' if ok else '  ' + str(detail)}")


# ---- S1 parameters (section 8.7)
P = params.load_params()
for key, val in [("interval_level", 0.95), ("B.two_level_h1_h4", 1000), ("B.fold_paired", 1000), ("B.learner_item", 2000),
                 ("B.h5_lead_h6", 2000), ("B.run_c_v21", 2000), ("B.mc_sensitivity", 20000), ("window.days", 7),
                 ("window.min_events", 2000), ("window.min_learners", 50), ("stratified_cell.min_events", 2000),
                 ("h4.min", 10), ("h4.secondary_min", 100), ("lead.min_points", 1.0), ("m_points", 0.37),
                 ("m_auc", 0.0037), ("m_sensitivity_points", 1.0), ("fidelity_margin_points", 1.5), ("cluster.min", 10),
                 ("cluster.sensitivity", 30), ("class_link_min", 0.99), ("nan.flag_share", 0.01), ("mc.flag_se", 2.0),
                 ("balance.ratio_lo", 0.95), ("balance.ratio_hi", 1.05), ("balance.ks_max", 0.05), ("tol.identity", 1e-8),
                 ("tol.invariance", 1e-6), ("closure_ms", 1584662400000), ("aa_flag", 0.10),
                 ("strata.time_days", [[0, 7], [7, 30], [30, None]]), ("runs.D.argv_B", 500), ("runs.E.argv_B", 500),
                 ("lists.title_min_pass", 6)]:
    check(f"S1 {key}", params.get(key) == val, params.get(key))
check("S1 tol_points identity = 1e-6", abs(params.tol_points("identity") - 1e-6) < 1e-18)
try:
    params.assert_agree("window.min_events", 1999); check("S1 assert_agree stops on a changed constant", False)
except SystemExit as e:
    check("S1 assert_agree stops on a changed constant", str(e).startswith("V24-STOP PARAMS"))
params.assert_agree("h4.min", 10); check("S1 assert_agree silent when equal", True)
import title_rule  # noqa: E402
check("S1 title_min_pass agrees with title_rule.MIN_PASS", params.get("lists.title_min_pass") == title_rule.MIN_PASS)
check("S1 benchmarks agree with title_rule.BENCHMARKS", sorted(params.get("lists.benchmarks")) == sorted(title_rule.BENCHMARKS))
check("S1 benchmarks agree with v24_schema", sorted(params.get("lists.benchmarks")) == sorted(SC.BENCHMARKS))


# ---- S2 streams equal the scripts' formulas
def rng_for(*parts):                                  # gt_analyze3.py l.73 / p1_rank_horizon.py l.78
    return np.random.default_rng([2026, 22] + [zlib.crc32(str(p).encode()) for p in parts])


check("S2 rng_stat = rng_for(ds, stat, model)", np.array_equal(PB.rng_stat("fx", "v24.h4", "akt").random(5), rng_for("fx", "v24.h4", "akt").random(5)))
check("S2 rng_shared = rng_for(ds, stat)", np.array_equal(PB.rng_shared("fx", "v24.h4").integers(0, 5, 9), rng_for("fx", "v24.h4").integers(0, 5, 9)))
v23 = np.random.default_rng([2026, 23, zlib.crc32(b"fx"), zlib.crc32(b"v24.h4")]).integers(0, 5, size=(4, 5))
check("S2 v2.3c stream", np.array_equal(PB.fold_draws("fx", "v24.h4", 4, stream="v23"), v23))
ul = np.arange(30)
check("S2 learner family v21 = default_rng(2026)", np.array_equal(PB.learner_weights(ul, 7, "v21"),
      np.random.default_rng(2026).multinomial(30, np.full(30, 1 / 30), size=7).astype(np.int32)))
check("S2 learner family v22 = default_rng([2026, 22])", np.array_equal(PB.learner_weights(ul, 7, "v22"),
      np.random.default_rng([2026, 22]).multinomial(30, np.full(30, 1 / 30), size=7).astype(np.int32)))
F = PB.fold_draws("fx", "v24.h4", 50)
check("S2 fold_draws shape and range", F.shape == (50, 5) and F.min() >= 0 and F.max() <= 4)
check("S2 fold_multiplicity sums to 5", (PB.fold_multiplicity(F).sum(1) == 5).all())
check("S2 ci_v22 drops NaN", PB.ci_v22([np.nan, 1.0, 2.0, 3.0])[1] == 1)

# ---- S3 / naming
k = IO.fitdraws_key("fx", "akt", "G", "70", 3, IO.rep_id(0), "h4_10")
check("S3 fitdraws key round trip", IO.parse_fitdraws_key(k) == {"benchmark": "fx", "model": "akt", "arm": "G", "q": "70",
                                                                 "fold": 3, "rep": "s0", "mask": "h4_10"})
check("S8 R suffix", IO.arm_suffix("R", "70", rdraw="r70b") == "_r70b" and IO.rep_id(1, "r70b") == "r70b:s1")
check("S8 entry_id", SC.entry_id("ours_results/gt/x.npy") == "m:ours_results/gt/x.npy")
check("S8 canonical_from_tag", [IO.canonical_from_tag(t) for t in ("std", "gt50", "pg70u", "pg70", "r70c", "p70", "lp70", "v70f3")] ==
      [("S", None, None, None), ("G", "50", None, None), ("PG", "70", None, None), ("PG_ROW", "70", None, None),
       ("R", "70", "r70c", None), ("P", "70", None, None), ("LP", "70", None, None), ("V", "70", None, 3)])

# ---- S6 / S7 / S10: the committed v2.4a modules expose what the spec relies on (read only, never edited here)
try:
    import expected_keys as EK
    check("S6 expected_keys signature", list(EK.expected_keys.__code__.co_varnames[:6]) == ["csv_path", "kind", "fold", "domain", "T", "df"])
    check("S6 domains", tuple(EK.DOMAINS) == ("all", "post_T", "pre_T", "week1"))
except ImportError:
    check("S6 expected_keys.py present (v2.4a)", False, "missing")

# ---- S13 synthetic kit
with tempfile.TemporaryDirectory() as td:
    info = make_kit(Path(td) / "kit", models=("ours", "akt", "bestlrplus"), seeds=(0, 1), r_draws=("r70", "r70b"),
                    kinds={("akt", "S"): "perfect", ("akt", "G"): "const"})
    root = Path(info["root"])
    import pandas as pd
    te = pd.read_csv(root / "ours_data" / "fx" / "test_sequences_quelevel.csv")
    check("S13 test file columns", list(te.columns) == ["fold", "uid", "questions", "concepts", "responses", "timestamps", "selectmasks"])
    check("S13 rows padded to 200", all(len(s.split(",")) == 200 for s in te["questions"]))
    ro, po, y, it, tt = scored_keys(te)
    for m, a, st in (("akt", "S", ""), ("akt", "S", "_s1"), ("akt", "_gt50", ""), ("bestlrplus", "_pg70u", ""), ("akt", "_r70b", "")):
        pth = IO.pred_path(root, "fx", m, {"S": "S", "_gt50": "G", "_pg70u": "PG", "_r70b": "R"}[a],
                           "50" if a == "_gt50" else "70", 2, seed=1 if st else 0, rdraw="r70b" if a == "_r70b" else None)
        ok = pth.exists()
        if ok:
            A = np.load(pth, mmap_mode="r")
            ok = A.shape == (4, len(ro)) and np.array_equal(A[0], ro) and np.array_equal(A[1], po) and np.array_equal(A[3], y)
        check(f"S13 prediction file {m}{a}{st} fold 2 at pred_path, scored domain, rows 0/1/3", ok, pth)
    A = np.load(IO.pred_path(root, "fx", "akt", "S", "70", 0))
    o = np.argsort(A[2]); yy = A[3][o]
    check("S13 kind perfect gives AUC 1", (np.cumsum(1 - yy) * yy).sum() == (yy.sum() * (1 - yy).sum()))
    check("S13 probe written under strict/", (root / "ours_results" / "strict" / "fx_question_s_full_test_fold0.npy").exists())
    check("S13 deterministic models have seed 0 only", not (root / "ours_results" / "gt_bestlr" / "fx_question_bestlrplus_test_fold0_s1.npy").exists())
    gi = json.loads((root / "pykt-toolkit" / "data" / "fx_gt70" / "gt_info.json").read_text())
    check("S13 gt_info T", gi["T"] == info["T"]["70"])
    tv = pd.read_csv(root / "pykt-toolkit" / "data" / "fx_gt70" / "train_valid_sequences_quelevel.csv")
    check("S13 G rows cut at T", max(max(int(v) for v in s.split(",")) for s in tv["timestamps"]) < gi["T"])
    check("S13 kit_files.json lists every file", (root / "kit_files.json").exists() and len(info["files"]) > 50)
    info2 = make_kit(Path(td) / "kit2", models=("ours", "akt", "bestlrplus"), seeds=(0, 1), r_draws=("r70", "r70b"),
                     kinds={("akt", "S"): "perfect", ("akt", "G"): "const"})
    check("S13 deterministic: same files, same bytes", info2["files"] == info["files"])
    try:
        import expected_keys as EK
        ek = EK.expected_keys(root / "ours_data" / "fx" / "test_sequences_quelevel.csv", "test", None, "all")
        check("S13 kit scored keys = expected_keys.py (v2.4a)", np.array_equal(ek["row"], ro) and np.array_equal(ek["pos"], po)
              and np.array_equal(ek["label"], y))
    except ImportError:
        pass
pos, neg = fixed_fold_aucs(4, 5, 0.7)
check("S13 fixed_fold_aucs gives the AUC asked", abs(np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]) - 0.7) < 1e-12)

# ---- S4 records
rec = {"schema": "S4/1", "stat_id": "v24.h4", "section": "6.2", "run_id": "V24_H4_mixed_assist2017", "benchmark": "assist2017",
       "q": "70", "models": ["akt"], "arms": ["S", "G"], "contrast": "S-G", "mask": "h4_10", "version": "registered",
       "seed_set": "mixed", "point": 0.004, "ci": [-0.5, 0.9], "ci_level": 0.95, "B": 1000, "n_valid": 995, "n_nan": 5,
       "nan_flag": False, "tail_share": 0.4, "mc_se": 0.0155, "mc_flag": False, "evaluable": True, "reason": None,
       "folds": [0, 1, 2, 3, 4], "counts": {"n_events": {"0": 10}}, "passes_rule": None, "inputs": ["m:a"],
       "rng": {"learner_family": "v21"}, "units": "points"}
rec["record_key"] = SC.record_key(rec)
check("S4 valid record", SC.validate_stat_record(rec) == [], SC.validate_stat_record(rec))
bad = dict(rec, point=float("nan"))
check("S4 NaN point refused", any("not finite" in e for e in SC.validate_stat_record(bad)))
bad = dict(rec, n_nan=20, n_valid=980)
check("S4 nan_flag rule enforced", any("nan_flag" in e for e in SC.validate_stat_record(bad)))
try:
    SC.dumps({"x": float("nan")}); check("S4 dumps refuses NaN", False)
except ValueError:
    check("S4 dumps refuses NaN", True)
check("S4 dumps round-trips full precision", json.loads(SC.dumps({"x": 0.1 + 0.2}))["x"] == 0.1 + 0.2)
check("S11 aggregate_c12", [SC.aggregate_c12(s) for s in (["pass"] * 5, ["pass", "not_verifiable"], ["mismatch", "pass"], [])]
      == ["pass", "not_verifiable", "mismatch", "not_verifiable"])
check("S5 macro names letters only", bool(SC.MACRO_RE.match(r"\vHFourVerdict")) and not SC.MACRO_RE.match(r"\vH4Verdict"))

# ---- former stubs, implemented by package B (v2.4b): checked on their outputs
check("paired_boot.tail_share implemented (zeros count on the far side)", PB.tail_share(np.zeros(3), 1) == (1.0, 3))
with tempfile.TemporaryDirectory() as td_:
    info_ = make_kit(Path(td_) / "kit", models=("akt",), arms=("S", "G"))
    t_ = IO.load_test(Path(td_) / "kit", "fx")
    check("v24_io.load_test implemented (sorted unique test learners of the kit)",
          [int(u) for u in t_["ul"]] == info_["test_learners"] and len(t_["Q"]) == info_["n_test_rows"])
check("manifest_guard off path returns None", manifest_guard.from_env() is None)
check("fitdraws off path returns None", IO.fitdraws_from_env("r", "fx", "v21", 10, "", "") is None)

print(f"\n{N['pass']} passed, {N['fail']} failed")
sys.exit(1 if N["fail"] else 0)
