"""Synthetic-fixture tests of analysis/verdicts.py and analysis/text_rules.py (Addendum v2.4, package A; items A02-A05a,
A09). Only synthetic statistics are built here (S4 records and v2.2-format JSON written by hand); no data, prediction or
result file is read. The registration tables h3_register.tsv and table_6_3.tsv are read (design metadata).

python -I checks/test_verdicts.py

Fixtures (Addendum v2.2 line in brackets)
  F1  everything holds; full precision; macros and S5 JSON valid (l.595)
  F2  failing: an H1 model at 3/5; an H2 cell with a lower end of -0.004 (l.156-157)
  F3  lower ends +0.004, exactly 0 and -0.004 (l.163, l.385, l.595)
  F4  missing cells: H1 counts a missing cell as not passing; H2 and H4 fail; H3 leaves it out of n and reports
      bounds; H5 fails on a missing eligible window; H6 fails when the run D output is missing (l.152-161)
  F5  NaN draws: a run A interval that is NaN is not evaluable; H5 flagged above 1% and uncertain between fills (l.371)
  F6  H4 single-class fold: the cell is not evaluable and H4 cannot hold (l.165)
  F7  H6 directional rule fixture of l.183, a reversed pair key, and the Addendum v2 wording reported apart
  F8  H3: k = 6, n = 10, u = 3 -> 6/10, [6/13, 9/13], undetermined; D = +2 for S/G/R = .80/.74/.78; three draws
      specified with only r70 present -> missing (l.189)
  F9  H5 requirement matrix: removing an ineligible cut-off changes nothing; one fold of an eligible window -> incomplete
      (l.173); Table 6.3 disagreement stops
  F10 title end to end: T1; the named benchmark at a lower end of exactly 0 -> T2 (l.391)
  F11 evidence labels and timeline (l.83-96), audit hits (l.59), classify_disclosure fixture (l.96)
  F12 unread subsets (l.917-926): H3 counted on unread pairs; H6 no unread conjunction; everything read -> not evaluable
  F13 verified version (l.789-793): S passes only in folds 1-3 and PG only in 4-5 -> 0/5 jointly; a mismatch removes a cell
  F14 section 6.9-6.10: Monte Carlo flag; 16 of 32 sign patterns are descriptive majorities; Holm .03 -> .06
  F15 rules of section 7 (text_rules): rule 1 (b) and (c); rule 3 blocks +2.03525 / +0.015 and the three directions;
      rule 4 leader; rule 7 conflict and exact zero; rule 8 marks; rule 10 marks; rule 14 quantiles; rule 17 +50;
      equivalence +-m vs +-1; versions that disagree
  F16 adapters: NaN in v2.1 JSON becomes null; the v2.2 file shapes are read
"""
import copy
import itertools
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "analysis"))
import params as P          # noqa: E402
import text_rules as T      # noqa: E402
import v24_schema as SC     # noqa: E402
import verdicts as V        # noqa: E402

N_OK = 0
FAIL = []


def check(cond, name):
    global N_OK
    if cond:
        N_OK += 1
    else:
        FAIL.append(name)
        print("FAIL", name)


PR = P.load_params()
L = PR["lists"]
H3REG = V.read_tsv(ROOT / "registration" / "h3_register.tsv")
T63 = V.read_tsv(ROOT / "registration" / "table_6_3.tsv")
FOLDS = [0, 1, 2, 3, 4]


def rec(stat_id, ds, models, version, point, ci, seed_set="mixed", evaluable=True, reason=None, B=1000, n_nan=0,
        extra=None, tail=None, q="70", nan_bound=None):
    r = {"schema": "S4/1", "stat_id": stat_id, "section": "test", "run_id": "FX", "benchmark": ds, "q": q,
         "windows": None if q is not None else ["50", "70", "80"],
         "models": list(models), "arms": ["S", "G"], "contrast": "S-G", "mask": "post", "version": version,
         "seed_set": seed_set, "point": point, "ci": ci, "ci_level": 0.95, "B": B, "n_valid": B - n_nan, "n_nan": n_nan,
         "nan_flag": n_nan / B > 0.01, "nan_bound_ci": nan_bound, "tail_share": tail, "mc_se": None, "mc_flag": None,
         "evaluable": evaluable, "reason": reason, "folds": FOLDS, "counts": {}, "passes_rule": None, "inputs": [],
         "rng": {}, "units": "points", "extra": extra or {}}
    r["record_key"] = SC.record_key(r)
    e = SC.validate_stat_record(r)
    assert not e, e
    return r


def contrast(v, ci, folds=FOLDS):
    return {"value": v, "ci": ci, "folds": list(folds)}


def good():
    ra = {"s0": {}, "all": {}}
    for m in L["h1_models"]:
        for ds in L["main_benchmarks"]:
            ra["s0"].setdefault(ds, {}).setdefault(m, {"contrasts": {}})["contrasts"]["std-pgu"] = contrast(2.0, [0.5, 3.5])
    for ds in L["h2_benchmarks"]:
        for m in L["h2_models"]:
            ra[V.seed_set(m)].setdefault(ds, {}).setdefault(m, {"contrasts": {}})["contrasts"]["std-gt"] = contrast(3.0, [1.0, 5.0])
    for r in H3REG:
        m, ds = V.alias(r["model"]), r["benchmark"]
        e = ra[V.seed_set(m)].setdefault(ds, {}).setdefault(m, {"contrasts": {}})
        e["contrasts"]["std-r"] = contrast(1.0, [0.2, 1.8])
        e["contrasts"]["r-gt"] = contrast(3.0, [1.0, 5.0])
        e["decomposition"] = {"r": {"D": 2.0, "D_ci": [0.1, 3.9], "folds": FOLDS}}
    for ds in L["h4_benchmarks"]:
        for m in L["h3_h4_h5_models"]:
            ra[V.seed_set(m)].setdefault(ds, {}).setdefault(m, {"contrasts": {}})["h4_seen"] = {"value": 1.0, "ci": [0.3, 1.7], "folds": FOLDS}
    recs = [rec("v24.h4", ds, [m], "fold_paired", 1.0, [0.2, 1.8]) for ds in L["h4_benchmarks"] for m in L["h3_h4_h5_models"]]
    recs += [rec("v24.h4", ds, [m], "fold_paired", 1.0, [0.2, 1.8], seed_set="s0") for ds in L["h4_benchmarks"] for m in L["h3_h4_h5_models"]]
    recs += [rec("v24.headline_sg:median", ds, L["headline_models"], "fold_paired", 2.0, [0.5, 3.0]) for ds in L["benchmarks"]]
    # rule 2, l.433 (D-65): the summary with Best-LR+ on the benchmarks that have it by design at q = 0.7
    recs += [rec("v24.headline_sg_blr:median", ds, list(L["headline_models"]) + ["bestlrplus"], "fold_paired", 2.0, [0.5, 3.0])
             for ds in blr_design(T63)]
    e5 = {m: {"gap": 1.5, "gap_ci": [0.2, 2.8], "gap_boot_nan": 0, "cut_offs_used": ["50", "70", "80"]} for m in L["h3_h4_h5_models"]}
    run_e = {ss: {"assist2017": {m: e for m, e in e5.items() if V.seed_set(m) == ss}} for ss in ("s0", "all")}
    pair = {"folds": FOLDS, "d_std": -1.0, "d_std_ci": [-2.0, -0.2], "d_X": 1.0, "d_X_ci": [0.2, 2.0]}
    run_d = {"pair_ci": {"bestlrplus|qdkt": dict(pair), "bestlrplus|qdktb": dict(pair)}, "pair_ci_foldboot": {}}
    # rule 1: the V24_LEAD records (three versions per voting benchmark) and h5_pool's summary (required since N3, D-52)
    recs += lead_recs()
    return {"params": PR, "run_a": ra, "run_e": run_e, "run_d": run_d, "records": recs, "h3_register": H3REG,
            "table_6_3": T63, "read_before": V.read_before_rows(PR), "audit_hits": [], "c12": [],
            "records_files": [H5_FILE], "table_6_3_sha256": T63_SHA,
            "lead_rule": lead_json({b: True for b in T.lead_benchmarks(T63)})}


def blr_design(t63):
    """benchmarks with Best-LR+ G fits by design at q = 0.7 (Table 6.3), computed here independently of text_rules"""
    return sorted({r["benchmark"] for r in t63 if r["q"] == "0.7" and "bestlrplus" in r["models_with_G_by_design"].split(",")})


def lead_recs(lower=None, nb=None):
    """v24.lead:median records of the eight voting benchmarks, three versions each; lower: {(benchmark, version): lower
    end}; nb: {(benchmark, version): nan_bound_ci}"""
    out = []
    for b in T.lead_benchmarks(T63):
        for v in ("registered", "shared_s", "fold_paired"):
            lo = (lower or {}).get((b, v), 0.5)
            bound = (nb or {}).get((b, v))
            out.append(rec("v24.lead:median", b, L["headline_models"], v, 2.0, [lo, 3.0], B=2000, q=None,
                           extra={"windows_scope": "pre_closure" if b == "nips_task34" else "all", "votes_in_rule_1": True},
                           n_nan=30 if bound else 0, nan_bound=bound))
    return out


def lead_json(votes, unc=(), status=None, sens=None):
    """lead_rule_v24.json as h5_pool.py --lead writes it (the keys text_rules reads)"""
    return {"benchmarks": {b: {"votes_registered": v, "votes_registered_uncertain": b in unc,
                               "votes_sensitivity_original_and_fold_paired": (sens or {}).get(b, v),
                               "status": (status or {}).get(b, "computed"), "missing": [], "windows": ["70"]}
                           for b, v in votes.items()},
            "suffixes": {"s0": "_v24_h5_s0", "all": "_v24_h5_all", "s0_shared_s": "_v24_h5s_s0", "all_shared_s": "_v24_h5s_all"}}


REQ_RUNS = ("V24_PAIRED", "h5_v24_v24_h5_s0", "h5_v24_v24_h5_all", "h5_v24_v24_h5s_s0", "h5_v24_v24_h5s_all", "lead_rule_v24", "E18")
ALL_MODELS = sorted(set(L["h3_h4_h5_models"]) | set(L["headline_models"]) | set(L["h1_models"]) | {"bestlrplus", "qdktb"})
ARMS_FULL = [("S", None, None)] + [("G", q, None) for q in ("50", "60", "70", "80", "90")] + [("PG", "70", None)] + \
            [("R", "70", r) for r in ("r70", "r70b", "r70c")]


def full_manifest(skip=()):
    """an S8 manifest in which every cell of every roster is complete at V2_FREEZE (seed 0, five folds); skip:
    (benchmark, model, arm, q, fold) entries to leave out"""
    ents = []
    for ds in L["benchmarks"]:
        for m in ALL_MODELS:
            for arm, q, rd in ARMS_FULL:
                for f in FOLDS:
                    if (ds, m, arm, q, f) in skip:
                        continue
                    ents.append({"entry_id": f"m:{ds}/{m}/{arm}{q}{rd}/{f}", "kind": "prediction", "role": {
                        "benchmark": ds, "model_variant": m, "canonical_arm": arm, "q": q, "fold": f, "seed": 0, "R_draw": rd}})
    return {"entries": ents}


RUNS = {r["run_id"]: r for r in SC.load_runs(ROOT / "registration" / "v24_runs.tsv")}
REC_RUN = {"V24_PAIRED": ("V24_PAIRED", 0), "h5_v24_v24_h5_s0": ("V24_H5_s0", 2), "h5_v24_v24_h5_all": ("V24_H5_all", 2),
           "h5_v24_v24_h5s_s0": ("V24_H5S_s0", 2), "h5_v24_v24_h5s_all": ("V24_H5S_all", 2), "lead_rule_v24": ("V24_LEAD", 1)}
E18_REL = "registration/e18/e18_exposure_records.json"


RUN_F = {"margin_points": 1.5, "benchmarks": {"nips_task34": {
    "sparsekt": {"complete": True, "auc": 78.20, "reference": 79.97, "reference_source": "sparseKT arXiv 2407.17097v1"},
    "akt": {"complete": True, "auc": 80.10, "reference": 80.33, "reference_source": "pyKT Table 8"},
    "qdkt": {"complete": True, "auc": 79.00, "reference": None}}}}       # synthetic run F output (pykt_fidelity.py shape)


def a_rel(ss, ds):
    return RUNS[f"A_{ss}_{ds}"]["outputs"][0]


def rec_rel(rid):
    return E18_REL if rid == "E18" else RUNS[REC_RUN[rid][0]]["outputs"][REC_RUN[rid][1]]


def put_output(td, rel, obj, run_id, man_sha):
    """an output at its registered path with the header sidecar that analysis/run_registered.py writes (step 7)"""
    q = Path(td) / rel
    q.parent.mkdir(parents=True, exist_ok=True)
    q.write_text(json.dumps(obj), encoding="utf-8")
    if run_id is not None:
        Path(str(q) + ".header.json").write_text(json.dumps({"run_id": run_id, "output_sha256": V.sha256_file(q),
                                                              "manifest_sha256": man_sha}), encoding="utf-8")
    return rel


def write_cfg(td, g, manifest=None):
    """write the inputs of good() as the files of a verdicts.py configuration, each run output at its registered path
    (registration/v24_runs.tsv) with the launcher's header sidecar: run A per benchmark and seed set, run E, run D, the
    seven required records files, lead_rule, manifest, registration tables; returns the config (also written to c.json)"""
    td = Path(td)
    (td / "manifest.json").write_text(json.dumps(manifest or full_manifest()), encoding="utf-8")
    ms = V.sha256_file(td / "manifest.json")
    cfg = {"run_a": {}, "run_e": {}, "records": []}
    for ss in ("s0", "all"):
        cfg["run_a"][ss] = [put_output(td, a_rel(ss, ds), {ds: {"T": 1, "models": g["run_a"][ss].get(ds, {})}}, f"A_{ss}_{ds}", ms)
                            for ds in L["benchmarks"]]
        cfg["run_e"][ss] = put_output(td, RUNS[f"E_{ss}_pool"]["outputs"][0], {"benchmarks": g["run_e"][ss]}, f"E_{ss}_pool", ms)
    for k, rid in (("run_d", "D_h6"), ("run_d_all", "D_h6_all")):
        cfg[k] = put_output(td, RUNS[rid]["outputs"][0], {"nips_task34": {"pair_ci": {"pg": {"pairs": g["run_d"]["pair_ci"]}},
                                                                           "pair_ci_foldboot": {"pg": {"pairs": {}}}}}, rid, ms)
    by = {rid: [] for rid in REQ_RUNS}
    # every V24_H5 records file carries v24.h5 statistics (decision C-1 reads their headers); one that verdicts does not use
    by["h5_v24_v24_h5_all"].append(rec("v24.h5", "nips_task34", ["akt"], "registered", 1.0, [0.1, 2.0], seed_set="all", q=None, B=2000))
    by["h5_v24_v24_h5_s0"].append(rec("v24.h5", "nips_task34", ["dkt"], "registered", 1.0, [0.1, 2.0], seed_set="s0", q=None, B=2000))
    by["h5_v24_v24_h5s_all"].append(rec("v24.h5", "nips_task34", ["akt"], "shared_s", 1.0, [0.1, 2.0], seed_set="all", q=None, B=2000))
    by["h5_v24_v24_h5s_s0"].append(rec("v24.h5", "nips_task34", ["dkt"], "shared_s", 1.0, [0.1, 2.0], seed_set="s0", q=None, B=2000))
    if not any(x["stat_id"] == "v24.e18:exposure" for x in g["records"]):
        by["E18"].append(rec("v24.e18:exposure", "assist2017", [], "registered", 0.0, None, seed_set="s0",
                             extra={"before": 0.7, "between": 0.28, "at": 0.02, "after": 0.0, "n_added": 100}))
    for x in g["records"]:
        by["lead_rule_v24" if x["stat_id"].startswith("v24.lead") else "h5_v24_v24_h5_all" if x["stat_id"].startswith("v24.h5")
           else "E18" if x["stat_id"].startswith("v24.e18") else "V24_PAIRED"].append(x)
    for rid, rs in by.items():
        hdr = H5_FILE["header"] if rid.startswith("h5_v24") else ({"script": "secondary_v24.py e18_exposure"} if rid == "E18" else {})
        cfg["records"].append(put_output(td, rec_rel(rid), SC.records_file(rid, rs, hdr), None if rid == "E18" else REC_RUN[rid][0], ms))
    cfg["lead_rule"] = put_output(td, RUNS["V24_LEAD"]["outputs"][0], g["lead_rule"], "V24_LEAD", ms)
    cfg["fidelity"] = put_output(td, RUNS["F"]["outputs"][0], g.get("run_f") or RUN_F, "F", ms)
    cfg.update(manifest="manifest.json",
               h3_register=str(ROOT / "registration" / "h3_register.tsv"), table_6_3=str(ROOT / "registration" / "table_6_3.tsv"),
               read_before=str(ROOT / "registration" / "read_before_registration.tsv"))
    (td / "c.json").write_text(json.dumps(cfg), encoding="utf-8")
    return cfg


class StubComp:
    """completeness at V2_FREEZE with chosen incomplete (model, benchmark, arm) cells"""
    def __init__(self, bad):
        self.bad = set(bad)

    def cell(self, model, ds, arm, q="70", seed=0, rdraw=None):
        return ((False, "missing_fold") if (model, ds, arm) in self.bad else (True, None))


T63_SHA = V.sha256_file(ROOT / "registration" / "table_6_3.tsv")
H5_FILE = {"path": "fx/h5_v24_v24_h5_all.json", "run_id": "h5_v24_v24_h5_all", "stat_ids": ["v24.h5", "v24.h5.unread"],
           "header": {"table63_assertion": {"status": "pass", "table63_sha256": T63_SHA},
                      "run_e_identity": {"status": "pass", "ref_suffix": "_v2_h5_all", "files": []}}}


def stops(fn, code):
    """True if fn() stops the run with V24-STOP <code>"""
    try:
        fn()
    except SystemExit as ex:
        return str(ex).startswith(f"V24-STOP {code}")
    return False


def run(inp, h):
    return V.decide(h, V.prepare(inp))


# ---------------------------------------------------------------------------------------------- F1
S5 = V.build_verdicts(good(), {"test": True})
for h in SC.HYPOTHESES:
    check(S5["hypotheses"][h]["verdict"] == "holds", f"F1 {h} holds")
check(S5["hypotheses"]["H3"]["counts"]["n"] == 106 and S5["hypotheses"]["H3"]["counts"]["k"] == 106, "F1 H3 106/106")
check(S5["title"]["label"] == "T1", "F1 title T1")
check(all(SC.MACRO_RE.match(k) for k in S5["macros"]), "F1 macro names")
check(S5["macros"]["\\vCriteriaMet"] == "6", "F1 six criteria met")
txt = SC.dumps(S5)
check("NaN" not in txt and json.loads(txt)["schema"] == "S5/1", "F1 S5 JSON without NaN")
check(S5["hypotheses"]["H3"]["evidence_label"] == "mixed" and S5["hypotheses"]["H2"]["evidence_label"] == "prospective",
      "F1 base labels (H3 mixed, H2 prospective)")
check(all(r["location"] or r["reason_not_run"] for r in S5["completeness"]), "F1 completeness: location or reason")
check(len(S5["completeness"]) == 6 + 4 + 44 + 17 + 1, "F1 completeness items 72")

# ---------------------------------------------------------------------------------------------- F2 failing
g = good()
for ds in L["main_benchmarks"][:2]:
    g["run_a"]["s0"][ds]["cokt"]["contrasts"]["std-pgu"]["ci"] = [-0.5, 2.0]
r = run(g, "H1")
check(r["verdict"] == "does_not_hold" and r["counts"]["per_model"]["cokt"]["passes"] == 3, "F2 H1 cokt 3/5 fails")
g = good()
for ds in L["main_benchmarks"][:1]:
    g["run_a"]["s0"][ds]["dkt"]["contrasts"]["std-pgu"]["ci"] = [-0.5, 2.0]
check(run(g, "H1")["verdict"] == "holds", "F2 H1 dkt 4/5 still holds")
g = good()
g["run_a"]["all"]["junyi2015"]["akt"]["contrasts"]["std-gt"]["ci"] = [-0.004, 2.0]
check(run(g, "H2")["verdict"] == "does_not_hold", "F2 H2 lower -0.004 fails")

# ---------------------------------------------------------------------------------------------- F3 near zero
for lo, want in ((0.004, "holds"), (0.0, "does_not_hold"), (-0.004, "does_not_hold"), (5e-324, "holds")):
    g = good()
    g["run_a"]["all"]["slepemapy"]["ours"]["contrasts"]["std-gt"]["ci"] = [lo, 2.0]
    check(run(g, "H2")["verdict"] == want, f"F3 H2 lower end {lo!r} -> {want}")
    g = good()
    g["records"] = [x for x in g["records"] if not (x["stat_id"] == "v24.h4" and x["models"] == ["cokt"]
                                                    and x["benchmark"] == "nips_task34" and x["seed_set"] == "mixed")]
    g["records"].append(rec("v24.h4", "nips_task34", ["cokt"], "fold_paired", 1.0, [lo, 1.8]))
    check(run(g, "H4")["verdict"] == want, f"F3 H4 lower end {lo!r} -> {want}")
    g = good()
    g["run_d"]["pair_ci"]["bestlrplus|qdktb"]["d_X_ci"] = [lo, 2.0]
    check(run(g, "H6")["verdict"] == want, f"F3 H6 PG lower end {lo!r} -> {want}")
g = good()
g["run_d"]["pair_ci"]["bestlrplus|qdkt"]["d_std_ci"] = [-2.0, 0.0]
check(run(g, "H6")["verdict"] == "does_not_hold", "F3 H6 S upper end exactly 0 fails")

# ---------------------------------------------------------------------------------------------- F4 missing cells
# (N3, D-52: a cell is missing only if the manifest has it incomplete at V2_FREEZE; the stub marks those cells)
g = good()
del g["run_a"]["s0"]["ednet"]["sakt"]["contrasts"]["std-pgu"]
g["comp"] = StubComp({("sakt", "ednet", "PG")})
r = run(g, "H1")
check(r["verdict"] == "holds" and r["counts"]["per_model"]["sakt"]["passes"] == 4 and len(r["missing_cells"]) == 1,
      "F4 H1 missing cell counts as not passing (4/5 still passes)")
g["run_a"]["s0"]["assist2017"]["sakt"]["contrasts"]["std-pgu"]["folds"] = [0, 1, 2, 3]
g["comp"] = StubComp({("sakt", "ednet", "PG"), ("sakt", "assist2017", "PG")})
check(run(g, "H1")["verdict"] == "does_not_hold", "F4 H1 four folds = missing -> 3/5 fails")
g = good()
del g["run_a"]["s0"]["junyi2015"]["dkt"]
g["comp"] = StubComp({("dkt", "junyi2015", "G")})
r = run(g, "H2")
check(r["verdict"] == "does_not_hold" and r["counts"]["pass"] == 17, "F4 H2 missing cell fails, 17 present reported")
g = good()
g["records"] = [x for x in g["records"] if not (x["stat_id"] == "v24.h4" and x["models"] == ["qdktb"] and x["seed_set"] == "mixed"
                                                and x["benchmark"] == "assist2017")]
check(stops(lambda: run(g, "H4"), "MISSING_REQUIRED"), "F4/B2 H4 registered cell without an S4 record: the run stops")
g["records"].append(rec("v24.h4", "assist2017", ["qdktb"], "fold_paired", None, None, evaluable=False, reason="missing_fold"))
r = run(g, "H4")
check(r["verdict"] == "does_not_hold" and r["missing_cells"][0]["status"] == "missing",
      "F4 H4 record that states a missing fold: the cell is missing and H4 fails")
g = good()
del g["run_a"]["s0"]["xes3g5m"]["dkt"]["contrasts"]["std-r"]
g["comp"] = StubComp({("dkt", "xes3g5m", "R")})
r = run(g, "H3")
check(r["counts"]["n"] == 105 and r["counts"]["u"] == 1 and r["verdict"] == "holds", "F4 H3 missing pair out of n, u = 1")
g = good()
g["run_e"]["s0"]["assist2017"]["cokt"]["cut_offs_used"] = ["70", "80"]
g["comp"] = StubComp({("cokt", "assist2017", "G")})
check(run(g, "H5")["verdict"] == "does_not_hold", "F4 H5 missing eligible window fails")
g = good()
g["run_d"] = None
g["comp"] = StubComp({("bestlrplus", "nips_task34", "PG")})
r = run(g, "H6")
check(r["verdict"] == "does_not_hold" and len(r["missing_cells"]) == 2, "F4 H6 Best-LR+ PG incomplete at V2_FREEZE: both pairs missing, H6 fails")
# N3 (D-52): the same outputs missing while the manifest has the cells complete stop the run
for nm, mut, hyp in (("H1 std-pgu", lambda g: g["run_a"]["s0"]["ednet"]["sakt"]["contrasts"].pop("std-pgu"), "H1"),
                     ("H1 four folds", lambda g: g["run_a"]["s0"]["assist2017"]["sakt"]["contrasts"]["std-pgu"].update(folds=[0, 1, 2, 3]), "H1"),
                     ("H2 cell", lambda g: g["run_a"]["s0"]["junyi2015"].pop("dkt"), "H2"),
                     ("H3 std-r", lambda g: g["run_a"]["s0"]["xes3g5m"]["dkt"]["contrasts"].pop("std-r"), "H3"),
                     ("H4 v2 h4_seen", lambda g: g["run_a"]["all"]["assist2017"]["akt"].pop("h4_seen"), "H4"),
                     ("H5 run E model", lambda g: g["run_e"]["s0"]["assist2017"].pop("cokt"), "H5"),
                     ("H5 run E window", lambda g: g["run_e"]["s0"]["assist2017"]["cokt"].update(cut_offs_used=["70", "80"]), "H5"),
                     ("H6 run D output", lambda g: g.update(run_d=None), "H6"),
                     ("H6 run D pair", lambda g: g["run_d"]["pair_ci"].pop("bestlrplus|qdktb"), "H6")):
    g = good()
    mut(g)
    check(stops(lambda: run(g, hyp), "MISSING_REQUIRED"), f"N3 {nm} absent while complete at V2_FREEZE: the run stops")

# ---------------------------------------------------------------------------------------------- F5 NaN
g = good()
g["run_a"]["s0"]["algebra2005"]["qdktb"]["contrasts"]["std-pgu"]["ci"] = [None, None]
r = run(g, "H1")
check(any(c["status"] == "not_evaluable" for c in r["cells"]), "F5 NaN interval -> cell not evaluable")
g = good()
g["run_e"]["s0"]["assist2017"]["dkt"]["gap_boot_nan"] = 21          # 21 / 2000 > 1%
g["records"] += [rec("v24.h5", "assist2017", ["dkt"], "extreme_low", 1.5, [-0.1, 2.8], B=2000, q=None, seed_set="s0"),
                 rec("v24.h5", "assist2017", ["dkt"], "extreme_high", 1.5, [0.3, 2.9], B=2000, q=None, seed_set="s0")]
r = run(g, "H5")
check(r["counts"]["nan_uncertain"] == ["dkt"], "F5 H5 flagged > 1% and uncertain between the fills")
g["run_e"]["s0"]["assist2017"]["dkt"]["gap_boot_nan"] = 20          # exactly 1%: not flagged
check(V.decide_h5(V.prepare(g))["counts"]["nan_uncertain"] == [], "F5 H5 exactly 1% not flagged")

# ---------------------------------------------------------------------------------------------- F6 single-class fold
g = good()
g["records"] = [x for x in g["records"] if not (x["stat_id"] == "v24.h4" and x["models"] == ["akt"] and x["seed_set"] == "mixed"
                                                and x["benchmark"] == "assist2017")]
g["records"].append(rec("v24.h4", "assist2017", ["akt"], "fold_paired", None, None, evaluable=False, reason="single_class_fold"))
r = run(g, "H4")
check(r["verdict"] == "does_not_hold" and r["versions"].get("undefined_as_not_evaluable") == "not_evaluable",
      "F6 H4 single-class fold: cannot hold; not_evaluable reported as the alternative label")
check(r["missing_cells"][0]["status"] == "not_evaluable", "F6 the cell keeps its place as not evaluable")

# ---------------------------------------------------------------------------------------------- F7 H6 rule
e = {"folds": FOLDS, "d_std": -0.10, "d_std_ci": [0.10, 0.40], "d_X": 0.20, "d_X_ci": [0.05, 0.50]}
check(not V.h6_pair(e)["directional"], "F7 dS -0.10 with [+0.10, +0.40] does not pass")
e["d_std_ci"] = [-0.40, -0.05]
check(V.h6_pair(e)["directional"], "F7 with S interval [-0.40, -0.05] passes")
rev = {"qdkt|bestlrplus": {"folds": FOLDS, "d_std": 1.0, "d_std_ci": [0.2, 2.0], "d_X": -1.0, "d_X_ci": [-2.0, -0.2]}}
pe = V.pair_entry(rev, "bestlrplus", "qdkt")
check(pe["d_std"] == -1.0 and pe["d_std_ci"] == [-2.0, -0.2] and pe["d_X_ci"] == [0.2, 2.0], "F7 reversed key negated")
g = good()
g["run_d"]["pair_ci"]["bestlrplus|qdkt"].update(d_std=1.0, d_std_ci=[0.2, 2.0], d_X=-1.0, d_X_ci=[-2.0, -0.2])
r = run(g, "H6")
check(r["verdict"] == "does_not_hold" and r["wording_v2"] == "holds", "F7 opposite direction: v2 wording holds, directional fails")
check(any(s["key"] == "versions_disagree" for s in T.select_all(V.prepare(g), {**V.build_verdicts(g)})
          if s["item"] == "H6"), "F7 disagreeing wordings generate the versions sentence")

# ---------------------------------------------------------------------------------------------- F8 H3
c = V.h3_counts(6, 10, 3)
check(c["share"] == 0.6 and c["bounds"] == [6 / 13, 9 / 13] and c["roster_majority"] == "undetermined", "F8 6/10 [6/13, 9/13]")
check(V.h3_counts(0, 0, 4)["verdict"] == "not_evaluable" and V.h3_counts(0, 0, 0)["bounds"] is None, "F8 n = 0 not evaluable")
ra = {"s0": {"fx": {"dkt": {"contrasts": {"std-r": contrast(100 * (.80 - .78), [0, 4]), "r-gt": contrast(100 * (.78 - .74), [1, 7])}}}}}
g = good()
g["run_a"] = ra
r = V.decide_h3(V.prepare(g), pairs_override=[("dkt", "fx", ["r70"])])
check(abs(r["cells"][0]["point"] - 2.0) < 1e-9 and r["counts"]["k"] == 1, "F8 D = +2 points with one specified draw")
man = {"entries": [{"entry_id": f"m:{a}{rd}{f}", "kind": "prediction", "role": {"benchmark": "fx", "model_variant": "dkt",
                    "canonical_arm": a, "q": None if a == "S" else "70", "fold": f, "seed": 0, "R_draw": rd}}
                   for a, rd in (("S", None), ("G", None), ("R", "r70")) for f in FOLDS]}
g["manifest"] = man
r = V.decide_h3(V.prepare(g), pairs_override=[("dkt", "fx", ["r70", "r70b", "r70c"])])
check(r["cells"][0]["status"] == "missing" and r["cells"][0]["reason"] == "missing_rdraw", "F8 three draws, only r70 -> missing")
r = V.decide_h3(V.prepare(g), pairs_override=[("dkt", "fx", ["r70"])])
check(r["cells"][0]["status"] == "ok", "F8 one draw complete in the manifest -> evaluable")
g["failed_entries"] = ["m:Rr703"]
check(V.decide_h3(V.prepare(g), pairs_override=[("dkt", "fx", ["r70"])])["cells"][0]["status"] == "missing",
      "F8 a fold that failed a check makes the pair missing")

# ---------------------------------------------------------------------------------------------- F9 H5 matrix
def man5(skip=()):
    ent = []
    for m in L["h3_h4_h5_models"]:
        for arm, q in [("S", None)] + [("G", q) for q in ("50", "60", "70", "80", "90")]:
            for f in FOLDS:
                if (m, arm, q, f) in skip or (m, arm, q) in skip:
                    continue
                ent.append({"entry_id": f"m:{m}{arm}{q}{f}", "kind": "prediction", "role": {
                    "benchmark": "assist2017", "model_variant": m, "canonical_arm": arm, "q": q, "fold": f, "seed": 0, "R_draw": None}})
    return {"entries": ent}


g = good()
g["manifest"] = man5()
base = run(g, "H5")
g["manifest"] = man5(skip={(m, "G", "60") for m in L["h3_h4_h5_models"]})
r = run(g, "H5")
check(r["verdict"] == base["verdict"] == "holds" and r["counts"]["pass"] == 11, "F9 ineligible cut-off removed: unchanged")
g["manifest"] = man5(skip={("sakt", "G", "80", 2)})
r = run(g, "H5")
check(r["verdict"] == "does_not_hold" and r["missing_cells"][0]["model"] == "sakt", "F9 one fold of an eligible window -> incomplete")
g = good()
g["run_e"]["s0"]["assist2017"]["dkt"]["cut_offs_used"] = ["50", "60", "70", "80"]
try:
    run(g, "H5")
    check(False, "F9 Table 6.3 disagreement stops")
except SystemExit as ex:
    check(str(ex).startswith("V24-STOP TABLE63"), "F9 Table 6.3 disagreement stops")

# ---------------------------------------------------------------------------------------------- F10 title
g = good()
g["records"] = [x for x in g["records"] if not (x["stat_id"] == "v24.headline_sg:median" and x["benchmark"] == "assist2017")]
g["records"].append(rec("v24.headline_sg:median", "assist2017", L["headline_models"], "fold_paired", 2.0, [0.0, 3.0]))
t = V.build_verdicts(g)["title"]
check(t["label"] == "T2" and not t["condition_a"] and t["condition_b"], "F10 named benchmark lower end 0 -> T2")
def not_eval_headline(g, dss, reason="missing_fold"):
    g["records"] = [x for x in g["records"] if not (x["stat_id"] == "v24.headline_sg:median" and x["benchmark"] in dss)]
    g["records"] += [rec("v24.headline_sg:median", ds, L["headline_models"], "fold_paired", None, None, evaluable=False,
                         reason=reason) for ds in dss]


g = good()
not_eval_headline(g, L["benchmarks"][5:])
t = V.build_verdicts(g)["title"]
check(t["label"] == "T2" and t["n_pass"] == 5 and len(t["not_evaluable"]) == 5, "F10 five benchmarks not evaluable -> 5/10, T2")
g = good()
not_eval_headline(g, L["benchmarks"][6:])
check(V.build_verdicts(g)["title"]["label"] == "T1", "F10 6/10 -> T1")

# ---------------------------------------------------------------------------------------------- F11 labels
def hit(fam, t, disc="disclosed", m="dkt", ds="assist2017", arm="S", q="70", hid="h1"):
    return {"hit_id": hid, "channel": "x", "file": "x", "time": t, "benchmark": ds, "model": m, "arm": arm, "q": q,
            "fold": "", "seed": "", "family": fam, "pattern_id": "p", "disclosure": disc}


g = good()
g["audit_hits"] = [hit("other", "2026-12-12T10:00:00Z")]
pg = V.prepare(g)
check([V.evidence_label(pg, h)[0] for h in SC.HYPOTHESES] ==
      ["prospective", "exploratory", "mixed", "exploratory", "exploratory", "exploratory"],
      "F11 a v2 output read before the push: H2, H4, H5, H6 exploratory")
g["audit_hits"] = [hit("H1", "2026-12-10T19:00:00Z")]
check(V.evidence_label(V.prepare(g), "H1")[0] == "mixed", "F11 H1 hit before its version was fixed -> mixed")
g["audit_hits"] = [hit("H1", "2026-12-11T10:00:00Z")]
check(V.evidence_label(V.prepare(g), "H1")[0] == "prospective", "F11 H1 rule fixed first, exposure later: keeps timeline")
g["audit_hits"] = [hit("H3", "2026-12-12T10:00:00Z", m="bestlrplus")]
check(V.evidence_label(V.prepare(g), "H3")[0] == "mixed", "F11 H3 read before Best-LR+ membership fixed: not prospective")
g["audit_hits"] = [hit("H1", None)]
check(V.evidence_label(V.prepare(g), "H1")[0] == "timing_unresolved", "F11 hit without a time -> timing unresolved")
g["audit_hits"] = [hit("other", "2026-12-12T10:00:00Z", disc="generated")]
check(V.evidence_label(V.prepare(g), "H2")[0] == "prospective", "F11 written only to the sealed destination: generated, not read")
g["audit_hits"] = [hit("other", "2026-12-12T10:00:00Z", disc="undetermined")]
r = run(g, "H2")
check(r["evidence_label"] == "exploratory" and r["versions"]["evidence_label_disclosed_only"] == "prospective",
      "F11 undetermined counts as read; disclosed-only label reported next to it")
check(V.classify_disclosure("2026-12-10T22:00:00Z") == ["submitted before", "order of public access unresolved"],
      "F11 disclosure between submission and first visibility")
check(V.classify_disclosure("2026-12-10T18:00:00Z") == ["before submission"], "F11 disclosure before submission")

# ---------------------------------------------------------------------------------------------- F12 unread subsets
g = good()
for ds in ("assist2017", "nips_task34"):
    g["run_a"]["s0"][ds]["dkt"]["contrasts"]["std-r"]["value"] = 5.0           # D < 0 on two unread pairs
r = run(g, "H3")
us = r["unread_subset"]
check(us["denominator"] == 61 and us["k"] == 59 and r["counts"]["k"] == 104, "F12 H3 unread pairs 59/61, full 104/106")
check(run(g, "H6")["unread_subset"]["verdict"] == "no_unread_conjunction", "F12 H6 no unread conjunction")
g = good()
g["read_before"] = [dict(x, read="yes") if x["hypothesis"] == "H4" else x for x in g["read_before"]]
check(run(g, "H4")["unread_subset"] == "not_evaluable", "F12 every H4 cell read -> unread subset not evaluable")
g = good()
r = run(g, "H4")
check(r["unread_subset"]["denominator"] == 12, "F12 H4 unread subset = new models and Best-LR+ (12 cells)")
g["audit_hits"] = [hit("H4", "2026-12-13T20:00:00Z", m="cokt", ds="nips_task34", arm="G")]
check(run(g, "H4")["unread_subset"]["denominator"] == 11, "F12 an audit hit removes its cell from the unread subset")
g = good()
g["records"].append(rec("v24.h5.unread", "assist2017", ["akt"], "registered", 1.0, [-0.2, 2.0], seed_set="all", B=2000, q=None))
r = run(g, "H5")
check(r["unread_subset"]["verdict"] == "does_not_hold" and r["verdict"] == "holds", "F12 H5 unread windows pooled apart")

# ---------------------------------------------------------------------------------------------- F13 verified version
def c12(chk, m, arm, f, st, ds="assist2017"):
    return {"check": chk, "granularity": "fold", "benchmark": ds, "model": m, "arm": arm, "q": "70", "fold": str(f),
            "seed": "0", "R_draw": "", "path": "", "status": st, "reason": "" if st == "pass" else "x",
            "evidence_sha256": "", "check_script_sha256": ""}


g = good()
rows = []
for chk in ("12.1", "12.2", "12.3", "12.4"):
    for f in FOLDS:
        rows.append(c12(chk, "dkt", "S", f, "pass" if f <= 2 else "not_verifiable"))
        rows.append(c12(chk, "dkt", "PG", f, "pass" if f >= 3 else "not_verifiable"))
g["c12"] = rows
r = run(g, "H1")
cell = [c for c in r["verified_version"]["cells"] if c["model"] == "dkt" and c["benchmark"] == "assist2017"][0]
check(cell["folds_passed_jointly"] == 0 and cell["folds_with_mismatch"] == 0 and cell["folds_other"] == 5,
      "F13 S passes in folds 1-3 only, PG in 4-5 only: 0/5 jointly")
check(r["verified_version"]["verdict"] == "holds", "F13 not verifiable keeps the cell")
g["c12"] = rows + [c12("12.2", "dkt", "PG", 4, "mismatch", "ednet"), c12("12.2", "dkt", "PG", 4, "mismatch", "nips_task34")]
r = run(g, "H1")
check(r["verified_version"]["verdict"] == "does_not_hold" and r["verdict"] == "holds"
      and len(r["verified_version"]["mismatch_cells"]) == 2, "F13 two mismatches -> verified version 3/5 fails, registered holds")

# ---------------------------------------------------------------------------------------------- F14 6.9 / 6.10
mc = V.mc_report({"tail_share": 0.03, "B": 1000}, PR)
check(mc["flag"] and abs(mc["se"] - math.sqrt(0.03 * 0.97 / 1000)) < 1e-15, "F14 p = .03, B = 1000 flagged")
check(not V.mc_report({"tail_share": 0.001, "B": 1000}, PR)["flag"], "F14 p = .001 not flagged")
pats = [p for p in itertools.product((1, -1), repeat=5) if sum(x > 0 for x in p) >= 3]
check(len(pats) == 16 and all(V.majority_label(sum(x > 0 for x in p), 5) == "descriptive majority" for p in pats),
      "F14 16 of 32 sign patterns, each a descriptive majority")
check(abs(V.holm_h1_model([0.001, 0.01, 0.02, 0.03, 0.5]) - 0.06) < 1e-12, "F14 Holm H1 fourth smallest .03 -> .06")
check(abs(V.holm_h3([0.01, 0.02, 0.03, 0.04, 0.05]) - min(1, 3 * 0.03)) < 1e-12, "F14 Holm H3 r = 3")

# ---------------------------------------------------------------------------------------------- F15 text rules
def lead3(o, f, s=None):
    """the three versions of the registered reading; shared S equal to the original unless given"""
    return {"original": o, "shared_s": o if s is None else s, "fold_paired": f}


s, par = T.rule1({"a": lead3((2, 0.5), (2, 0.5)), "b": lead3((2, 0.5), (2, 0.0)), "c": lead3((2, 0.5), (1.5, 0.1)),
                  "d": lead3((0.5, 0.1), (2, 1)), "e": lead3((-1, -2), (-1, -2))}, list("abcde"), PR)
check(par["k"] == 2 and par["N"] == 5 and s["key"] == "lead_full_period", "F15 rule 1 (b): 2/5, full-period lead")
s, par = T.rule1({"a": lead3((2, .5), (2, .5)), "b": lead3((2, .5), (2, .5)), "c": lead3((2, .5), (2, .5)),
                  "d": lead3((2, .5), (2, -.5))}, list("abcdefg"), PR)
check((par["k"], par["N"], par["kpu"]) == (3, 7, 6) and par["range"] == [3 / 7, 6 / 7] and s["key"] == "lead_full_period",
      "F15 rule 1 (c): 3/7, [3/7, 6/7]")
s, par = T.rule1({"a": lead3((1.0, 0.01), (1.0, 0.01))}, ["a"], PR)
check(par["k"] == 1 and s["key"] == "lead_first_week", "F15 rule 1: exactly +1.0 point votes (at least)")
check(len(T.lead_benchmarks(T63)) == 8 and "ednet" not in T.lead_benchmarks(T63)
      and len(T.lead_benchmarks(T63)["nips_task34"]) == 4, "F15 rule 1: N = 8, NeurIPS before 2020-03-20 four windows")
bd = T.block_decomposition([.05, .5, .45], [.05, .5, .45], [[6, 0, 0], [0, 8, 0], [0, 0, 0.10]])
check(abs(bd["total"] - 2.03525) < 1e-12 and abs(bd["unseen_blocks"] - 0.015) < 1e-12, "F15 rule 3 blocks +2.03525 / +0.015")
check(not T.rule3_contribution("akt", [1.9, 2.1], [bd["unseen_blocks"] - bd["other_blocks"]] * 2)["fired"],
      "F15 rule 3 contribution sentence not written")
check([T.rule3_direction("m", "d", {"point": 1, "ci": c})["key"] for c in ([-2, -1], [1, 2], [0, 2])] ==
      ["h4_d0_familiar", "h4_d0_unseen", "h4_d0_undetermined"], "F15 rule 3 three intervals, three sentences")
k, n, _ = T.rule3_count({"akt": {"D0": [0.1, 1], "U": [0.2, 1], "F": [-0.3, 0.3]},
                         "dkt": {"D0": [0.1, 1], "U": [0.2, 1], "F": [-0.5, 0.5]}}, PR)
k1, _, _ = T.rule3_count({"akt": {"D0": [0.1, 1], "U": [0.2, 1], "F": [-0.3, 0.3]},
                          "dkt": {"D0": [0.1, 1], "U": [0.2, 1], "F": [-0.5, 0.5]}}, PR, "m_sensitivity_points")
check((k, n, k1) == (1, 2, 2), "F15 rule 3 F inside (-m, +m) registered, (-1, +1) sensitivity")
check(T.leader_change(["a", "b", "c"], ["a", "c", "b"])["params"]["n"] == 1, "F15 rule 4 swap of 2nd and 3rd: one pair")
check(T.leader_change(["a", "b", "c"], ["b", "a", "c"])["key"] == "pairs_reversed", "F15 rule 4 no leader change without simultaneous intervals")
cells = {f"c{i}": {"point": 1.0, "learner": [0.1, 2], "item": [0.1, 2]} for i in range(25)}
check(T.rule7(cells)[0]["key"] == "all_positive", "F15 rule 7 all 25 positive")
cells["c0"] = {"point": 0.10, "learner": [0.02, 0.30], "item": [-0.40, -0.05]}
out = T.rule7(cells)
check(out[0]["key"] == "not_all_positive" and out[0]["params"]["conflict"] == 1 and out[1]["key"] == "conflict_of_direction",
      "F15 rule 7 +0.10 conflict of direction")
cells["c0"] = {"point": 0.10, "learner": [0.0, 0.30], "item": [0.01, 0.2]}
check(T.rule7(cells)[0]["key"] == "not_all_positive", "F15 rule 7 lower end exactly 0 never all-positive")
check([T.fidelity_mark(x, 0.800)[0] for x in (0.780, 0.810, 0.820)] == ["low", "within", "high"], "F15 rule 8 0.800")
out = T.rule8("dtransformer", "nips_task34", 0.7820, [("a", 0.7944), ("b", 0.7994)])
check([o["key"] for o in out] == ["fidelity_within", "fidelity_low", "fidelity_depends"]
      and abs(out[0]["params"]["diff"] + 1.24) < 1e-9 and abs(out[1]["params"]["diff"] + 1.74) < 1e-9,
      "F15 rule 8 two references 1.24 / 1.74 -> mark depends on the reference")
check([T.fidelity_mark(x, .8000)[0] for x in (.7840, .7860)] == ["low", "within"], "F15 rule 8 seeds .7840 / .7860")
check(T.fusion_auc_difference((0.8, 0.0), (0.7, 1.0)) == 1 and T.fusion_auc_difference((0.3, 0.9), (0.4, 0.0)) == -1,
      "F15 rule 8 first concept vs mean fusion +1 / -1")
fr = T.filtered_column(["a", "b"], ["b"], lambda ms: "holds" if ms == ["a"] else "does_not_hold")
check(fr["registered"] == "does_not_hold" and fr["count"] == "1/1", "F15 rule 8 filtered column 1/1, verdict kept")
h3 = {"cells": [{"status": "ok", "model": "m1", "benchmark": "b", "S-R": 100 * (.75 - .77), "R-G": 100 * (.77 - .76), "point": 3.0},
                {"status": "ok", "model": "m2", "benchmark": "b", "S-R": 100 * (.80 - .82), "R-G": 100 * (.82 - .79), "point": 5.0}],
      "counts": {"k": 2, "n": 2, "u": 0, "bounds": [1, 1]}}
o = T.rule10(h3, PR)[0]
check(o["params"]["k"] == 2 and [m["mark"] for m in o["params"]["marks"]] == ["non-positive total gap", "parts offset each other"],
      "F15 rule 10 .75/.77/.76 and .80/.82/.79 both count, both marked")
check(T.quantile_lower([1, 2, 3, 3, 3], 0.7) == 3 and T.quantile_lower([1, 2, 3, 3, 3, 4, 5, 6, 7, 8], 0.7) == 5,
      "F15 rule 14 full-period quantiles differ; a rule fixed at day 3 picks day 3")
check(T.policy_difference_fixture() == (50.0, 0), "F15 rule 17 +50 points with zero later records")
check(T.equivalence([-0.3, 0.3], PR) == {"registered": True, "sensitivity_1pt": True}
      and T.equivalence([-0.5, 0.9], PR) == {"registered": False, "sensitivity_1pt": True}
      and not T.equivalence([-0.37, 0.1], PR)["registered"], "F15 +-m registered (open), +-1 sensitivity")
d = T.version_disagreement("H4", {"registered": "holds", "v2": "does_not_hold", "evidence_label_disclosed_only": "x"})
check(d is not None and T.render(d) == "H4: the registered version holds; the v2 version does not hold.",
      "F15 versions disagree: the failing version is named")
check(T.version_disagreement("H4", {"registered": "holds", "v2": "holds"}) is None, "F15 versions agree: no sentence")
pres = T.rule14([], [{"benchmark": "x", "q": "70", "same_under_both_clocks": True}])
check([o["key"] for o in pres] == ["deployment_none", "presentation_not_verified"], "F15 rule 14 without 12.13 / 12.10-11 evidence")
for s in S5["sentences"]:
    T.render(s)
check(True, "F15 every selected sentence renders")
check(len({(s["item"], s["location"]) for s in S5["sentences"] if s["item"] == "H4"}) == 1, "F15 H4 sentences share one location")

# ---------------------------------------------------------------------------------------------- F16 adapters
raw = '{"assist2017": {"T": 1, "models": {"dkt": {"contrasts": {"std-pgu": {"folds": [0,1,2,3,4], "value": NaN, "ci": [NaN, NaN]}}}}}}'
ad = V.read_v22_run_a([json.loads(raw)])
check(ad["assist2017"]["dkt"]["contrasts"]["std-pgu"]["value"] is None, "F16 NaN -> null")
rd = V.read_v22_run_d({"nips_task34": {"pair_ci": {"pg": {"pairs": {"a|b": {}}}}}})
check(rd["pair_ci"] == {"a|b": {}} and rd["pair_ci_foldboot"] == {}, "F16 run D shape")
h5 = V.read_v22_h5_pooled({"benchmarks": {"assist2017": {"dkt": {"gap": 1.0}}}})
check(h5["assist2017"]["dkt"]["gap"] == 1.0, "F16 run E shape")
with tempfile.TemporaryDirectory() as td:
    p = Path(td) / "v.json"
    SC.dump_json(S5, p)
    check(json.loads(p.read_text(encoding="utf-8"))["macros"] == S5["macros"], "F16 S5 round trip")

# ---------------------------------------------------------------------------------------------- F17 tables and claims
import importlib.util  # noqa: E402


def load_mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = load_mod("gen_tables_v2", ROOT / "paper" / "gen_tables_v2.py")
VC = load_mod("verify_claims_v2", ROOT / "paper" / "verify_claims_v2.py")
shown = [G.fmt_points(x) for x in (0.004, 0.0, -0.004, 0.0004, -1e-7, 2.03525)]
check(shown[:3] == ["+0.004", "0", "\\textminus{}0.004"] and shown[3] == "+0.0004" and shown[4] == "\\textminus{}0.0000001"
      and shown[5] == "+2.04", "F17 display: +0.004, 0 and -0.004 distinguishable; tiny values keep their sign")
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    mac = G.generate(S5, td, ROOT / "registration" / "table_6_3.tsv")
    num = (td / "numbers_v2.tex").read_text(encoding="utf-8")
    check(all(SC.MACRO_RE.match(k) for k in mac) and len(set(mac)) == len(mac), "F17 macro names unique, letters only")
    check("\\label{tab:hyp}" in (td / "tables_v2.tex").read_text(encoding="utf-8"), "F17 Table 2 written")
    # changing a verdict changes no location
    g = good()
    g["run_a"]["all"]["junyi2015"]["akt"]["contrasts"]["std-gt"]["ci"] = [-1.0, 2.0]
    S5b = V.build_verdicts(g)
    check([r["location"] for r in S5b["completeness"]] == [r["location"] for r in S5["completeness"]]
          and [(s["item"], s["location"]) for s in S5b["sentences"] if s["key"] == "verdict"]
          == [(s["item"], s["location"]) for s in S5["sentences"] if s["key"] == "verdict"],
          "F17 a verdict that changes moves no item")
    tex = td / "main.tex"
    (td / "v.json").write_text(SC.dumps(S5), encoding="utf-8")
    tex.write_text("\\input{numbers_v2}\nH3 \\vHThreeVerdict{} with \\vHThreeK{} of \\vHThreeN{} pairs; see Section 6.2, "
                   "Table 3 and \\cref{tab:hyp}. In 2026 we used B = 2,000 draws and m = 0.37 points at 95\\%.\n",
                   encoding="utf-8")
    args = ["--tex", str(tex), "--numbers", str(td / "numbers_v2.tex"), "--verdicts", str(td / "v.json")]
    check(VC.main(args) == 0, "F17 macros, a year, section/table numbers and registered values pass")
    tex.write_text("The gap is 2.37 points (hand-typed).\n", encoding="utf-8")
    check(VC.main(args) == 1, "F17 a hand-typed number fails")
    tex.write_text("\\vHSevenVerdict\n", encoding="utf-8")
    check(VC.main(args) == 1, "F17 an undefined macro fails")
    tex.write_text("ok\n", encoding="utf-8")
    bad = copy.deepcopy(S5)
    bad["completeness"][3]["location"] = None
    bad["completeness"][3]["reason_not_run"] = None
    (td / "v.json").write_text(SC.dumps(bad), encoding="utf-8")
    check(VC.main(args) == 1, "F17 a completeness item without location or reason fails")

# ---------------------------------------------------------------------------------------------- F18 consistency_v24
import shutil      # noqa: E402
import subprocess  # noqa: E402


def cons(root, *extra):
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([sys.executable, "-I", str(ROOT / "checks" / "consistency_v24.py"), "--root", str(root),
                            "--out", str(Path(td) / "t.tsv"), "--skip-v22", *extra], capture_output=True, text=True)
        return r.returncode, (Path(td) / "t.tsv").read_text(encoding="utf-8") if (Path(td) / "t.tsv").exists() else ""


with tempfile.TemporaryDirectory() as td:
    d = Path(td) / "draft.tex"
    d.write_text("\\title{\\vTitle}\nm = 0.37 points; B = 2,000; at least 2,000 scored events.\n", encoding="utf-8")
    rc, tab = cons(ROOT, "--draft", str(d))
    check(rc == 0 and "D00" in tab, "F18 draft with the registered rules: zero conflicts, draft SHA-256 recorded")
    d.write_text("m = 0.5 points\n", encoding="utf-8")
    rc, tab = cons(ROOT, "--draft", str(d))
    check(rc == 1 and "D01\tdraft: equivalence bound m\tconflict" in tab, "F18 draft with a wrong threshold: conflict")
    d.write_text("\\title{Knowledge Tracing Is Broken}\n", encoding="utf-8")
    check(cons(ROOT, "--draft", str(d))[0] == 1, "F18 a title other than T1/T2: conflict")
    cp = Path(td) / "repo"
    for sub in ("analysis", "registration"):
        shutil.copytree(ROOT / sub, cp / sub, ignore=shutil.ignore_patterns("__pycache__", "cluster"))
    shutil.copy(ROOT / "ADDENDUM_v2_2.md", cp / "ADDENDUM_v2_2.md")
    y = cp / "analysis" / "registered_params.yaml"
    y.write_text(y.read_text(encoding="utf-8").replace("m_points: 0.37", "m_points: 0.5"), encoding="utf-8")
    rc, tab = cons(cp)
    check(rc == 1 and "P11\t" in tab and "conflict" in tab.split("P11\t")[1].split("\n")[0], "F18 a parameter changed without a registered text: conflict")
    y.write_text(y.read_text(encoding="utf-8").replace("m_points: 0.5", "m_points: 0.37"), encoding="utf-8")
    g3 = cp / "analysis" / "gt_analyze3.py"
    g3.write_text(g3.read_text(encoding="utf-8").replace('os.environ.get("H4_MIN", "10")', 'os.environ.get("H4_MIN", "12")'),
                  encoding="utf-8")
    rc, tab = cons(cp)
    check(rc == 1 and "K01\t" in tab and "\tconflict\t" in tab.split("K01\t")[1].split("\n")[0], "F18 a code constant changed: conflict")

check(T.PUBLISHED == tuple(L["published_implementations"]) and T.MAIN25_MODELS == tuple(L["main25_models"]),
      "F15 text_rules lists equal registered_params.yaml (eight published implementations l.136, 25-gap models l.736)")

# ---------------------------------------------------------------------------------------------- F20 rule 1 driver
g = good()
g["records"] = [x for x in g["records"] if x["stat_id"] != "v24.lead:median"]
for b in T.lead_benchmarks(T63):
    sc = {"windows_scope": "all"} if b == "nips_task34" else {}
    g["records"] += [rec("v24.lead:median", b, L["headline_models"], v, 2.0, [0.5, 3.0], B=2000, extra=sc, q=None)
                     for v in ("registered", "fold_paired") + (("shared_s",) if b != "assist2017" else ())]
g["records"].append(rec("v24.lead:median", "assist2017", L["headline_models"], "shared_s", 2.0, [-0.1, 3.0], B=2000, q=None))
g["lead_rule"] = lead_json({b: (False if b == "assist2017" else None if b == "nips_task34" else True) for b in T.lead_benchmarks(T63)},
                           sens={"assist2017": True, "nips_task34": None}, status={"nips_task34": "undefined"})
s1 = [s for s in V.build_verdicts(g)["sentences"] if s["rule"] == 1][0]
check(s1["params"]["k"] == 6 and s1["params"]["u"] == 1 and s1["params"]["votes"]["nips_task34"] == "missing"
      and s1["params"]["votes"]["assist2017"] == "no" and s1["key"] == "lead_first_week",
      "F20 rule 1 (A-13/C-7): all three versions must pass; NeurIPS needs the pre-closure record (u = 1); 6/8 lead")
sens = s1["params"]["sensitivity_original_and_fold_paired"]
check(sens["k"] == 7 and sens["u"] == 1 and s1["params"]["range"] == [6 / 8, 7 / 8],
      "F20 rule 1: original + fold-paired as the sensitivity (7/8); range [k/N, (k+u)/N]")

# ---------------------------------------------------------------------------------------------- F19 section 12 (package A)
for nm in ("same_minute", "pret_holdout", "timing", "nips34_retention", "as09_identity", "ext_units"):
    mod = load_mod(f"c12_{nm}", ROOT / "checks" / f"c12_{nm}.py")
    o, f = mod.selftest()
    check(o > 0 and not f, f"F19 c12_{nm} self-test ({o} checks; failed {f})")

# ---------------------------------------------------------------------------------------------- F21 package A fixes
# (independent review of H4 and the title, coordinator decisions of 2026-12-13 afternoon; decision log A-43 to A-52)
import hashlib  # noqa: E402
import os       # noqa: E402

TR = V.title_rule


def headline(g, ds):
    return [x for x in g["records"] if x["stat_id"] == "v24.headline_sg:median" and x["benchmark"] == ds]


def drop(g, stat, ds, models=None, version=None, seed=None):
    g["records"] = [x for x in g["records"] if not (x["stat_id"] == stat and x["benchmark"] == ds
                                                    and (models is None or x["models"] == models)
                                                    and (version is None or x["version"] == version)
                                                    and (seed is None or x["seed_set"] == seed))]


# B2: missing records stop (on a complete configuration, so that the stop is the one tested; N3 below)
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    cfg = write_cfg(td, good())
    (td / "c.json").write_text(json.dumps(dict(cfg, records=["r_empty.json"])), encoding="utf-8")
    (td / "r_empty.json").write_text(json.dumps({"schema": "S4F/1", "run_id": "x", "header": {}, "records": []}), encoding="utf-8")
    check(stops(lambda: V.load_inputs(td / "c.json"), "MISSING_REQUIRED"), "B2 load_inputs with no S4 records stops")
    rp = json.loads((td / rec_rel("V24_PAIRED")).read_text(encoding="utf-8"))
    r1 = [x for x in rp["records"] if x["stat_id"] == "v24.h4"][0]
    rp["records"].append(dict(r1, run_id="y"))                     # the same record_key twice, in a file the launcher signed
    put_output(td, rec_rel("V24_PAIRED"), rp, "V24_PAIRED", V.sha256_file(td / "manifest.json"))
    (td / "c.json").write_text(json.dumps(cfg), encoding="utf-8")
    check(stops(lambda: V.load_inputs(td / "c.json"), "SCHEMA"), "F1 the same record_key twice in the inputs stops")
g = good()
drop(g, "v24.headline_sg:median", "xes3g5m")
check(stops(lambda: V.build_verdicts(g), "MISSING_REQUIRED"), "B2 a benchmark without its headline record stops (not 'not evaluable')")
g = good()
g["records"] = []
check(stops(lambda: V.build_verdicts(g), "MISSING_REQUIRED"), "B2 no records at all stops (reviewer probe P1)")
g = good()
drop(g, "v24.h4", "nips_task34", ["cokt"], seed="s0")
r = run(g, "H4")
check(r["verdict"] == "holds" and r["versions"]["fold_paired_s0"] == "does_not_hold",
      "B2 a cell missing only in the s0 sensitivity version is a missing cell there, not a stop")
g = good()
drop(g, "v24.h4", "assist2017", seed="s0")
drop(g, "v24.h4", "nips_task34", seed="s0")
check("fold_paired_s0" not in run(g, "H4")["versions"], "B2 a sensitivity version without records is not reported")

# F1: one record per key and cut-off, no fallback, no dependence on order
for order in ("fail first", "pass first"):
    g = good()
    drop(g, "v24.headline_sg:median", "assist2017")
    a_ = rec("v24.headline_sg:median", "assist2017", L["headline_models"], "fold_paired", 2.0, [-0.5, 3.0])
    a_["run_id"] = "RERUN"
    b_ = rec("v24.headline_sg:median", "assist2017", L["headline_models"], "fold_paired", 2.0, [0.5, 3.0])
    g["records"] += [a_, b_] if order == "fail first" else [b_, a_]
    check(stops(lambda: V.build_verdicts(g), "SCHEMA"), f"F1 two AS2017 headline records ({order}) stop")
g = good()
drop(g, "v24.headline_sg:median", "assist2017")
g["records"].append(rec("v24.headline_sg:median", "assist2017", L["headline_models"], "fold_paired", 2.0, [0.5, 3.0], q="60"))
check(stops(lambda: V.build_verdicts(g), "MISSING_REQUIRED"), "F1 a q = 60 record is never used for q = 70 (no fallback)")
g["records"].append(rec("v24.headline_sg:median", "assist2017", L["headline_models"], "fold_paired", 2.0, [-0.5, 3.0]))
check(V.build_verdicts(g)["title"]["label"] == "T2", "F1 with q = 60 and q = 70 records the q = 70 one decides")
g = good()
for x in g["records"]:
    if x["stat_id"] == "v24.headline_sg:median":
        x["models"] = sorted(x["models"])
        x["record_key"] = SC.record_key(x)
t = V.build_verdicts(g)["title"]
check(t["label"] == "T1" and t["n_pass"] == 10, "F1 headline models listed in another order are the same statistic (probe P4)")

# F2: every v24.h4 statistic of rule 3 is read with seed set mixed
g = good()
for ss, ci_ in (("s0", [-5.0, -4.0]), ("mixed", [0.2, 1.8])):
    g["records"].append(rec("v24.h4:D0", "nips_task34", ["akt"], "fold_paired", 1.0, ci_, seed_set=ss))
pg = V.prepare(g)
check(T._rec(pg, "v24.h4", "nips_task34", ["akt"], "fold_paired")["seed_set"] == "mixed", "F2 text_rules reads v24.h4 with mixed (P6)")
d0 = [x for x in T.select_all(pg, V.build_verdicts(g)) if x["key"].startswith("h4_d0") and x["params"]["model"] == "akt"
      and x["params"]["benchmark"] == "nips_task34"]
check(len(d0) == 1 and d0[0]["key"] == "h4_d0_unseen", "F2 rule 3 D0 from the mixed record, not the s0 one of opposite sign")
pub = L["published_implementations"]
g["records"] += [rec("v24.h4:maxT32", "nips_task34", pub, "fold_paired", 4.0, None, extra={"meet_all_four_both": pub[:4]}),
                 rec("v24.h4:maxT32", "nips_task34", pub, "sensitivity", 0.0, None, extra={"meet_all_four_both": [],
                                                                                          "sensitivity": "one_point"})]
gen = [x for x in V.build_verdicts(g)["sentences"] if x["key"] in ("h4_general", "h4_named")]
check(len(gen) == 1 and gen[0]["key"] == "h4_general" and gen[0]["params"]["k"] == 4,
      "F2 rule 3 general sentence from the fold-paired max-T record (meet_all_four_both), never the +-1 sensitivity")

# F3: the NaN flag of the title (report only)
g = good()
drop(g, "v24.headline_sg:median", "assist2017")
g["records"].append(rec("v24.headline_sg:median", "assist2017", L["headline_models"], "fold_paired", 2.0, [0.1, 3.0], n_nan=50,
                        nan_bound={"low": [-0.3, 3.0], "high": [0.2, 3.1]}))
t = V.build_verdicts(g)["title"]
nu = t["nan_uncertain"]
check(t["label"] == "T1" and nu["flagged"] == ["assist2017"] and nu["uncertain"] and nu["label_low_fill"] == "T2"
      and nu["label_high_fill"] == "T1" and nu["benchmarks_uncertain"] == ["assist2017"],
      "F3 flagged AS2017 median whose lower end changes sign between fills: label kept (T1), reported as uncertain")
check(set(t["input"]["assist2017"]) == set(V.TITLE_KEYS), "F3 choose_title still receives only point, lower, evaluable")

# F4: both H4 readings when they disagree
g = good()
g["run_a"]["all"]["assist2017"]["akt"]["h4_seen"]["ci"] = [-0.1, 1.7]
S5x = V.build_verdicts(g)
h4 = S5x["hypotheses"]["H4"]
check(h4["verdict"] == "holds" and h4["versions"]["v2"] == "does_not_hold" and h4["versions"]["v2_pass"] == 21
      and h4["versions"]["v2_cells"] == 22, "F4 registered holds, v2 does not: both verdicts and v2 counts 21/22")
check(S5x["criteria_met"] == 6 and S5x["criteria_met_with_h4_v2"] == 5 and S5x["h4_versions_disagree"]
      and S5x["macros"]["\\vCriteriaMetWithHFourVTwo"] == "5", "F4 criteria met 6, and 5 with the v2 H4 verdict")
pc = [c for c in h4["versions"]["v2_per_cell"] if c["model"] == "akt" and c["benchmark"] == "assist2017"][0]
check(pc["point"] == 1.0 and pc["ci"] == [-0.1, 1.7] and len(h4["versions"]["v2_per_cell"]) == 22, "F4 per-cell v2 point and interval")

# F5 / A-3: the appendix-only label is not a version in the disagreement sentence (probe P12)
vv = {"registered": "does_not_hold", "v2": "holds", "fold_paired_s0": "does_not_hold",
      "undefined_as_not_evaluable": "not_evaluable", "evidence_label_disclosed_only": "mixed"}
d = T.version_disagreement("H4", vv)
check(d is not None and T.render(d) == "H4: the registered version does not hold; the v2 version holds."
      and "undefined_as_not_evaluable" not in d["params"]["versions"], "F5 P12 sentence names v2 only, grammatical")
check(T.version_disagreement("H4", {"registered": "does_not_hold", "undefined_as_not_evaluable": "not_evaluable",
                                    "fold_paired_s0": "not_evaluable"}) is None,
      "F5 does not hold vs not evaluable is no disagreement; appendix-only label ignored")
d = T.version_disagreement("H2", {"registered": "holds", "fold_paired": "does_not_hold", "balanced": "not_evaluable"})
check(T.render(d) == "H2: the registered version holds; the balanced and fold_paired versions do not hold.",
      "F5 two failing versions named, plural, in sorted order (D-64)")

# F6: h4_v2_version needs a finite value and the completeness check
g = good()
g["run_a"]["all"]["assist2017"]["akt"]["h4_seen"]["value"] = None
r = V.h4_v2_version(V.prepare(g))
check(r["verdict"] == "does_not_hold" and r["pass"] == 21
      and [c for c in r["per_cell"] if c["model"] == "akt" and c["benchmark"] == "assist2017"][0]["status"] == "not_evaluable",
      "F6 v2 cell with an undefined value and a finite interval is not evaluable (probe P11)")


g = good()
g["comp"] = StubComp({("sakt", "nips_task34", "G")})
r = V.h4_v2_version(V.prepare(g))
check(r["verdict"] == "does_not_hold" and [c for c in r["per_cell"] if c["model"] == "sakt" and c["benchmark"] == "nips_task34"][0]
      ["status"] == "missing", "F6 v2 version applies the V2_FREEZE completeness of decide_h4")

# F8: the title of the draft
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    G.generate(S5, td)
    (td / "v.json").write_text(SC.dumps(S5), encoding="utf-8")
    args = ["--tex", str(td / "m.tex"), "--numbers", str(td / "numbers_v2.tex"), "--verdicts", str(td / "v.json")]
    for body, want, nm in (("\\title{\\vTitle}\n", 0, "\\title{\\vTitle} passes"),
                           (f"\\title{{{TR.T1}}}\n", 0, "a literal title equal to verdicts.json (T1) passes"),
                           (f"\\title{{{TR.T2}}}\n", 1, "the other registered title (T2) when T1 was chosen fails"),
                           ("\\title{Knowledge Tracing Is Broken}\n", 1, "any other title fails")):
        (td / "m.tex").write_text(body, encoding="utf-8")
        check(VC.main(args) == want, f"F8 verify_claims_v2: {nm}")
    for body, extra, want, nm in (("\\title{\\vTitle}\n", [], 0, "\\vTitle agrees"),
                                  (f"\\title{{{TR.T1}}}\n", [], 1, "a literal title without verdicts.json conflicts"),
                                  (f"\\title{{{TR.T1}}}\n", ["--verdicts", str(td / "v.json")], 0, "literal = chosen title agrees"),
                                  (f"\\title{{{TR.T2}}}\n", ["--verdicts", str(td / "v.json")], 1, "literal T2, chosen T1: conflict")):
        (td / "m.tex").write_text(body, encoding="utf-8")
        rc, tab = cons(ROOT, "--draft", str(td / "m.tex"), *extra)
        check(rc == want and ("D08\t" in tab), f"F8 consistency_v24 D08: {nm}")

# F9: completeness of the headline models
g = good()
g["comp"] = StubComp({("dkt", "xes3g5m", "G")})
t = V.build_verdicts(g)["title"]
check(t["not_evaluable"] == ["xes3g5m"] and t["n_pass"] == 9 and t["input_records"]["xes3g5m"]["reason"] == "missing_cell",
      "F9 a headline model incomplete at V2_FREEZE makes its benchmark not evaluable")

# rule 1 (A-13 / C-7): h5_pool's registered votes, u, range and uncertain marks
def lead_inp(lower_as17=0.5, nb=None):
    g = good()
    g["records"] = [x for x in g["records"] if x["stat_id"] != "v24.lead:median"]
    g["records"] += lead_recs({("assist2017", "fold_paired"): lower_as17}, {("assist2017", "fold_paired"): nb} if nb else None)
    return g


def rule1_of(g):
    return [x for x in V.build_verdicts(g)["sentences"] if x["rule"] == 1][0]


Nb = sorted(T.lead_benchmarks(T63))
g = lead_inp()
g["lead_rule"] = lead_json({b: True for b in Nb})
s1 = rule1_of(g)
check(s1["params"]["k"] == 8 and s1["params"]["u"] == 0 and "h5_pool" in s1["params"]["source"], "R1 votes agree with h5_pool: 8/8")
g["lead_rule"] = lead_json({b: b != "assist2017" for b in Nb})
check(stops(lambda: rule1_of(g), "SCHEMA"), "R1 a registered vote that differs from h5_pool's stops")
g["lead_rule"] = {"benchmarks": {**lead_json({b: True for b in Nb})["benchmarks"], "ednet": {"votes_registered": True}}}
check(stops(lambda: rule1_of(g), "SCHEMA"), "R1 an h5_pool voting benchmark outside N stops")
g = lead_inp(nb={"low": [-0.2, 3.0], "high": [0.6, 3.1]})
g["lead_rule"] = lead_json({b: True for b in Nb}, unc=("assist2017",))
s1 = rule1_of(g)
check(s1["params"]["k"] == 8 and s1["params"]["uncertain"] == ["assist2017"], "R1 vote that differs between the fills is uncertain")
g["lead_rule"] = lead_json({b: True for b in Nb})
check(stops(lambda: rule1_of(g), "SCHEMA"), "R1 an uncertain mark that h5_pool does not have stops")
g = lead_inp(lower_as17=0.0)
drop(g, "v24.lead:median", "ednet")
drop(g, "v24.lead:median", "xes3g5m", version="shared_s")
g["lead_rule"] = lead_json({b: (False if b == "assist2017" else None if b == "xes3g5m" else True) for b in Nb},
                           sens={"assist2017": False, "xes3g5m": True})
s1 = rule1_of(g)
check((s1["params"]["k"], s1["params"]["u"], s1["params"]["N"]) == (6, 1, 8) and s1["params"]["votes"]["assist2017"] == "no"
      and s1["params"]["range"] == [6 / 8, 7 / 8], "R1 lower end exactly 0 does not vote; a missing version is in u")
check(s1["params"]["sensitivity_original_and_fold_paired"]["k"] == 7, "R1 sensitivity (original + fold-paired) ignores shared S")

# A-36: any movement of the end of the main text fails
PF = load_mod("page_fixture_v2", ROOT / "paper" / "page_fixture_v2.py")
b0 = {"end_page": 9, "end_y": 300 * 65536, "labels": {k: 3 for k in PF.LABELS}}
res = {"all hold": b0, **{n: dict(b0) for n, _, _ in PF.variants()}}
check(len(res) == 15 and PF.judge(res) == [], "A-36 identical positions in 15 compilations: no failure")
res["H6 does not hold"] = dict(b0, end_y=b0["end_y"] - int(57.4 * 65536))
check(len(PF.judge(res)) == 1 and "moves -57.4 pt" in PF.judge(res)[0], "A-36 the H6 shift of 57.4 pt is a failure")
res["H6 does not hold"] = dict(b0, end_y=b0["end_y"] + 1)
check(len(PF.judge(res)) == 1, "A-36 a shift of 1 sp fails")

# C-1: the H5 checks must be on record before H5 is read
g = good()
g["records_files"] = []
check(stops(lambda: run(g, "H5"), "MISSING_REQUIRED"), "C-1 no V24_H5 records file: stop before H5")
for k_, v_ in (("run_e_identity", {"status": "not_run"}), ("table63_assertion", None)):
    g = good()
    g["records_files"] = [copy.deepcopy(H5_FILE)]
    g["records_files"][0]["header"][k_] = v_
    check(stops(lambda: run(g, "H5"), "MISSING_REQUIRED"), f"C-1 header without a passing {k_}: stop")
g = good()
g["table_6_3_sha256"] = "0" * 64
check(stops(lambda: run(g, "H5"), "TABLE63"), "C-1 Table 6.3 asserted by the H5 run is not the one read: stop")

# item 19: the H3 sensitivity is the balanced version of section 6.5
g = good()
for c_ in V.h3_roster(V.prepare(g))[:3]:
    for ver in ("fold_paired", "balanced"):
        g["records"].append(rec("v24.h3d", c_[1], [c_[0]], ver, 2.0, [0.1, 3.9], seed_set="common"))
r = run(g, "H3")
check("balanced" in r["versions"] and "sensitivity" not in r["versions"] and "fold_equal_R" not in r["versions"],
      "item 19 H3 versions: fold_paired and balanced; no fold_equal_R lookup")
g["records"].append(rec("v24.dshare", "pooled", [], "fold_paired", 0.7, [0.55, 0.8]))
check(run(g, "H3")["versions"].get("robust_majority") is True, "item 19 the joint share record of package B (fold_paired, mixed)")

# A-24: the allowlist holds non-result numbers only and is frozen by its SHA-256
with tempfile.TemporaryDirectory() as td:
    td = Path(td)
    G.generate(S5, td)
    (td / "v.json").write_text(SC.dumps(S5), encoding="utf-8")
    (td / "m.tex").write_text("See page 14 and reference 37.\n", encoding="utf-8")
    base_args = ["--tex", str(td / "m.tex"), "--numbers", str(td / "numbers_v2.tex"), "--verdicts", str(td / "v.json")]
    for body, sha_ok, want, nm in (("14  # page: page of the protocol card\n37  # citation: reference number\n", True, 0,
                                    "page and citation numbers with the frozen SHA-256 pass"),
                                   ("14  # page: p\n37  # citation: c\n0.37  # page: looks like a page\n", True, 1,
                                    "a decimal (result-like) number is rejected"),
                                   ("14  # page: p\n-2  # registration_count: c\n37  # citation: c\n", True, 1,
                                    "a signed number is rejected"),
                                   ("14  # result: the gap\n37  # citation: c\n", True, 1, "an unknown category is rejected"),
                                   ("14\n37  # citation: c\n", True, 1, "a line without a category is rejected"),
                                   ("14  # page: p\n37  # citation: c\n", False, 1, "a changed (unfrozen) allowlist fails")):
        (td / "allow.txt").write_text(body, encoding="utf-8")
        sha = hashlib.sha256((td / "allow.txt").read_bytes()).hexdigest() if sha_ok else "f" * 64
        check(VC.main(base_args + ["--allow", str(td / "allow.txt"), "--allow-sha256", sha]) == want, f"A-24 {nm}")
    check(VC.main(base_args + ["--allow", str(td / "allow.txt")]) == 1, "A-24 an allowlist without --allow-sha256 fails")

# B4: title fixtures
g = good()
for b in L["benchmarks"]:
    for ver in ("registered", "fold_paired_v23stream"):
        g["records"].append(rec("v24.headline_sg:median", b, L["headline_models"], ver, -2.0, [-3.0, -0.5]))
t = V.build_verdicts(g)["title"]
check(t["label"] == "T1" and t["n_pass"] == 10, "B4 registered and v2.3c-stream records of opposite sign leave the title unchanged")
allp = {b: {"point": 1.0, "lower": 0.5, "evaluable": True} for b in TR.BENCHMARKS}
check(TR.choose_title({b: v for b, v in allp.items() if b != "assist2017"})["label"] == "T2", "B4 AS2017 key missing -> T2")
check(TR.choose_title({**allp, "assist2017": {"point": 1.0, "lower": float("nan"), "evaluable": True}})["label"] == "T2",
      "B4 AS2017 lower end NaN -> T2")
g = good()
not_eval_headline(g, ["assist2017"], "undefined_point")
t = V.build_verdicts(g)["title"]
check(t["label"] == "T2" and not t["condition_a"] and t["n_pass"] == 9, "B4 AS2017 record with an undefined lower end -> T2")

# H5 version names as package C writes them
g = good()
for m in L["h3_h4_h5_models"]:
    g["records"].append(rec("v24.h5", "assist2017", [m], "shared_items", 1.5, [0.2, 2.8], seed_set=V.seed_set(m), q=None, B=2000))
check(run(g, "H5")["versions"].get("shared_items") == "holds", "H5 learner x item version read under C's name shared_items")

# SECONDARY_T2 = the T2 rows of the work breakdown (coordinator's request)
t2 = V.read_tsv(ROOT / "registration" / "v24_t2_items.tsv")
check({int(r["item"]) for r in t2 if r["kind"] == "secondary"} == T.SECONDARY_T2
      and {int(r["item"]) for r in t2 if r["kind"] == "rule"} == T.RULES_T2,
      "T2 text_rules SECONDARY_T2 and RULES_T2 equal registration/v24_t2_items.tsv")
bd = os.environ.get("V24_BREAKDOWN")
if bd and Path(bd).exists():
    import re  # noqa: E402
    sec, rows_t2 = set(), {}
    for ln in Path(bd).read_text(encoding="utf-8").splitlines():
        m = re.match(r"^\| ([A-E]\d+[ab]?) \| T2 \|", ln)
        if not m:
            continue
        cols = ln.split("|")
        for grp in re.findall(r"§11\.(\d+(?:[、,]\s*\d+)*)", cols[4]):
            for x in re.split(r"[、,]\s*", grp):
                sec.add(int(x))
                rows_t2[int(x)] = m.group(1)
    want_rows = {int(r["item"]): r["breakdown_row"] for r in t2 if r["kind"] == "secondary"}
    check(sec == T.SECONDARY_T2 and rows_t2 == want_rows, "T2 equal to the T2 rows of the work breakdown (V24_BREAKDOWN), row by row")
S5t = V.build_verdicts(good())
row7 = [r for r in S5t["completeness"] if r["item"] == "secondary 7"][0]
row34 = [r for r in S5t["completeness"] if r["item"] == "secondary 34"][0]
check(row7["reason_not_run"] == "output not supplied" and row34["reason_not_run"].startswith("registered by description"),
      "T2 secondary 7 (T1) is not marked 'registered by description'; secondary 34 (T2 row C09) is")

# ---------------------------------------------------------------------------------------------- F22 coordinator 2026-12-13
# rule 10 per cell (l.449; B-18: no pooled combination registered)
def rg(g, m, ds, ci_, evaluable=True):
    g["records"].append(rec("v24.rule10:rg_unseen_minus_fam", ds, [m], "fold_paired", None if not evaluable else 1.0,
                            ci_ if evaluable else None, seed_set="common", evaluable=evaluable,
                            reason=None if evaluable else "missing_fold"))


def rg_sentences(g):
    return [x for x in V.build_verdicts(g)["sentences"] if x["key"] == "rg_unseen_cells"]


g = good()
check(rg_sentences(g) == [], "R10 no rule 10 records: no R-G sentence")
cells3 = V.h3_roster(V.prepare(g))[:4]
for (m, ds, _), ci_ in zip(cells3, ([0.2, 1.0], [0.0, 1.0], [-0.5, 0.4], None)):
    rg(g, m, ds, ci_, evaluable=ci_ is not None)
x = rg_sentences(g)
want = [f"{cells3[0][0]}|{cells3[0][1]}"]
check(len(x) == 1 and x[0]["fired"] and x[0]["params"]["k"] == 1 and x[0]["params"]["n"] == 3 and x[0]["params"]["passing"] == want,
      "R10 per cell: only the cell whose lower end is above zero is named; lower end exactly 0 does not pass; k/n = 1/3")
txt = T.render(x[0])
check(txt.startswith("In 1 of 3 H3 cells") and "not across cells" in txt and want[0] in txt,
      "R10 the sentence names the cells with k/n and is not a general claim")
g = good()
g["records"].append(rec("v24.rule10:rg_unseen_minus_fam", "pooled", [], "registered", 1.0, [0.2, 1.0]))
check(rg_sentences(g) == [], "R10 a pooled record is never read (no pooled combination is registered)")
g = good()
for m, ds, _ in cells3[:2]:
    rg(g, m, ds, [-0.4, 0.3])
x = rg_sentences(g)
check(len(x) == 1 and not x[0]["fired"] and x[0]["params"]["k"] == 0, "R10 no cell above zero: the sentence is not written")

# A-22 notes as signed off
rb = V.read_tsv(ROOT / "registration" / "read_before_registration.tsv")
h3n = [r for r in rb if r["hypothesis"] == "H3" and r["read"] == "yes" and r["model"] != "bestlrplus"]
h4n = [r for r in rb if r["hypothesis"] == "H4" and r["read"] == "yes"]
check(len(rb) == 194 and sum(r["read"] == "yes" for r in rb) == 67 and len(h3n) == 40
      and all(r["note"].startswith("inferred: the R draw read in v1 is not recorded") for r in h3n)
      and len(h4n) == 10 and all(r["note"].startswith("proxy read") and "never computed" in r["note"] for r in h4n),
      "A-22 194 cells, 67 read; the 40 H3 and 10 H4 notes of the sign-off")
with tempfile.TemporaryDirectory() as td:
    V.write_read_before(Path(td) / "rb.tsv")
    check((Path(td) / "rb.tsv").read_bytes() == (ROOT / "registration" / "read_before_registration.tsv").read_bytes(),
          "A-22 the registered TSV is what verdicts.read_before_rows writes")

# A-31 unit table as signed off
ut = (ROOT / "registration" / "c12" / "units_12.16_DRAFT.tsv").read_text(encoding="utf-8")
EU = load_mod("c12_ext_units_a31", ROOT / "checks" / "c12_ext_units.py")
urows = EU.read_units(ROOT / "registration" / "c12" / "units_12.16_DRAFT.tsv")
check(ut.startswith("# prepared by the coordinating agent on the author's behalf; reviewed against l.827"),
      "A-31 provenance header line")
check(len(urows) == 12 and all(all(r.get(k) for k in ("ref_row_start", "local_row_start", "ref_scorable_targets",
                                                       "local_scorable_targets")) for r in urows),
      "A-31 the row start and scorable-target items of l.827 are recorded for all 12 rows")
check(all("l.730" not in r["source"] and "l.746" in r["source"] and "author judgement (code reading)" in r["source"]
          and "split_datasets.py l." in r["source"] for r in urows),
      "A-31 local unit cited to l.746; code-derived values cite file:line as author judgement (code reading)")
with tempfile.TemporaryDirectory() as td:
    r_ = subprocess.run([sys.executable, "-I", str(ROOT / "checks" / "c12_ext_units.py"), "--units",
                         str(ROOT / "registration" / "c12" / "units_12.16_DRAFT.tsv"), "--out", str(Path(td) / "o.tsv")],
                        capture_output=True, text=True)
    check(r_.returncode == 0 and (Path(td) / "o.tsv").read_bytes() == (ROOT / "registration" / "c12" / "12.16.tsv").read_bytes(),
          "A-31 registration/c12/12.16.tsv is regenerated from the signed-off unit table (12 rows, mismatch)")

# ---------------------------------------------------------------------------------------------- N1-N8 (round-2 review)
# Each group runs on its own: a stop or an error in one group is a failed check, and the other groups still run
# (so that the fixtures can also be run against the code of before the fix and show which defects it has).
# N3 (D-52): a configuration without an input that a verdict or a rule needs stops before reading; a complete one loads
def n3_config():
    check(tuple(getattr(V, "REQUIRED_RECORD_RUNS", ())) == REQ_RUNS, "N3/R3-2 verdicts.REQUIRED_RECORD_RUNS names the seven records files")
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        g0 = good()
        cfg = write_cfg(td, g0)
        inp_, meta_ = V.load_inputs(td / "c.json")
        S5c = V.build_verdicts(inp_, meta_)
        check(all(S5c["hypotheses"][h]["verdict"] == "holds" for h in SC.HYPOTHESES) and S5c["title"]["label"] == "T1",
              "N3 a complete configuration (full manifest, launcher sidecars) loads and every hypothesis holds")
        ms = V.sha256_file(td / "manifest.json")

        def cfg_stop(mut, name, code="MISSING_REQUIRED", build=False):
            c = json.loads(json.dumps(cfg))
            mut(c)
            (td / "c2.json").write_text(json.dumps(c), encoding="utf-8")
            fn = (lambda: V.build_verdicts(*V.load_inputs(td / "c2.json"))) if build else (lambda: V.load_inputs(td / "c2.json"))
            check(stops(fn, code), name)
        cfg_stop(lambda c: c.pop("run_a"), "N3 run A not configured: stop")
        cfg_stop(lambda c: c["run_a"].pop("all"), "N3 run A all-seed not configured: stop")
        cfg_stop(lambda c: c["run_a"]["s0"].remove(a_rel("s0", "assist2017")), "N3 run A s0 without assist2017: stop")
        cfg_stop(lambda c: c["run_a"]["all"].remove(a_rel("all", "slepemapy")), "N3 run A all without slepemapy: stop")
        cfg_stop(lambda c: c.pop("run_e"), "N3 run E not configured: stop")
        cfg_stop(lambda c: c["run_e"].pop("s0"), "N3 run E s0 not configured: stop")
        cfg_stop(lambda c: c.pop("run_d"), "N3 run D not configured: stop")
        cfg_stop(lambda c: c.pop("run_d_all"), "N3 run D all-seed not configured: stop")
        cfg_stop(lambda c: c.pop("lead_rule"), "N3 lead_rule not configured: stop")
        cfg_stop(lambda c: c.pop("manifest"), "N3 manifest not configured: stop")
        for rid in REQ_RUNS:
            cfg_stop(lambda c, rid=rid: c["records"].remove(rec_rel(rid)), f"N3/R3-2 records of {rid} not listed: stop")
        cfg_stop(lambda c: c["records"].append(rec_rel("V24_PAIRED")), "N3 a records file listed twice: stop", "SCHEMA")
        lns = put_output(td / "lns", RUNS["V24_LEAD"]["outputs"][0], dict(g0["lead_rule"], suffixes={"s0": "_a", "all": "_b"}), "V24_LEAD", ms)
        cfg_stop(lambda c: c.update(lead_rule=str(td / "lns" / lns)), "N3 a lead summary without the shared-S runs: stop")
        # N4 (D-54): the same benchmark in two run A objects stops, whatever the order
        cfg_stop(lambda c: c["run_a"]["all"].append(a_rel("all", "assist2017")), "N4 run A benchmark twice in the configuration: stop", "SCHEMA")
        # R3-1 (D-61): every pair of roles swapped in the configuration stops; so do a missing sidecar, changed bytes, another
        # manifest, a file outside the run's registered outputs and an E18 file from another writer
        for nm, mut in (("run A s0 <-> all", lambda c: c["run_a"].update(s0=c["run_a"]["all"], all=c["run_a"]["s0"])),
                        ("run A one benchmark s0 <-> all", lambda c: (c["run_a"]["s0"].__setitem__(0, a_rel("all", L["benchmarks"][0])),
                                                                      c["run_a"]["all"].__setitem__(0, a_rel("s0", L["benchmarks"][0])))),
                        ("run E s0 <-> all", lambda c: c["run_e"].update(s0=c["run_e"]["all"], all=c["run_e"]["s0"])),
                        ("run D <-> run D all-seed", lambda c: c.update(run_d=c["run_d_all"], run_d_all=c["run_d"])),
                        ("lead_rule <-> run E s0", lambda c: c.update(lead_rule=c["run_e"]["s0"]))):
            cfg_stop(mut, f"R3-1 configuration roles swapped ({nm}): stop", "SCHEMA")
        es = put_output(td, RUNS["ES_s0_pool"]["outputs"][0], {"benchmarks": g0["run_e"]["s0"]}, "ES_s0_pool", ms)
        cfg_stop(lambda c: c["run_e"].update(s0=es), "R3-1 run E s0 given the shared-S pool (ES_s0_pool, h5s): stop", "SCHEMA")
        for f, nm, code in ((cfg["run_d"], "no sidecar", "MISSING_REQUIRED"),):
            hp = Path(str(td / f) + ".header.json"); keep = hp.read_bytes(); hp.unlink()
            check(stops(lambda: V.load_inputs(td / "c.json"), code), f"R3-1 run D output without the launcher sidecar: stop")
            hp.write_bytes(keep)
        q = td / cfg["run_d_all"]; keep = q.read_bytes(); q.write_bytes(keep + b" ")
        check(stops(lambda: V.load_inputs(td / "c.json"), "SCHEMA"), "R3-1 run D all-seed bytes differ from its sidecar: stop")
        q.write_bytes(keep)
        hp = Path(str(td / cfg["run_e"]["all"]) + ".header.json"); keep = hp.read_bytes()
        hp.write_text(json.dumps(dict(json.loads(keep), manifest_sha256="0" * 64)), encoding="utf-8")
        check(stops(lambda: V.load_inputs(td / "c.json"), "SCHEMA"), "R3-1 run E all from a run on another manifest: stop")
        hp.write_bytes(keep)
        mv = put_output(td, "elsewhere/run_d.json", json.loads((td / cfg["run_d"]).read_text(encoding="utf-8")), "D_h6", ms)
        cfg_stop(lambda c: c.update(run_d=mv), "R3-1 run D output outside the run's registered outputs: stop", "SCHEMA")
        e18 = json.loads((td / E18_REL).read_text(encoding="utf-8")); e18["header"] = {"script": "something else"}
        put_output(td / "e18x", E18_REL, e18, None, ms)
        cfg_stop(lambda c: c["records"].__setitem__(c["records"].index(E18_REL), str(td / "e18x" / E18_REL)),
                 "R3-2 an E18 records file from another writer: stop", "SCHEMA")
        check(len(meta_.get("input_identity", [])) == 20 + 2 + 2 + 6 + 1 + 1 + 1,
              "R3-1 meta.input_identity lists the run of every configured run output (33)")
    # the manifest has the cell complete, the run output lacks it (reviewer probe p_missing, case 3); then the same with the
    # cell incomplete in the manifest
    for nm, mut, man, want in (("cokt absent from run A ednet", lambda g: g["run_a"]["s0"]["ednet"].pop("cokt"), None, "stop"),
                               ("the cokt S-PG contrast absent on ednet",
                                lambda g: g["run_a"]["s0"]["ednet"]["cokt"]["contrasts"].pop("std-pgu"), None, "stop"),
                               ("the same contrast absent, cell incomplete at V2_FREEZE",
                                lambda g: g["run_a"]["s0"]["ednet"]["cokt"]["contrasts"].pop("std-pgu"),
                                full_manifest(skip={("ednet", "cokt", "PG", "70", 2)}), "missing")):
        with tempfile.TemporaryDirectory() as td:
            g = good()
            mut(g)
            write_cfg(td, g, manifest=man)
            if want == "stop":
                check(stops(lambda: V.build_verdicts(*V.load_inputs(Path(td) / "c.json")), "MISSING_REQUIRED"),
                      f"N3 manifest complete, {nm}: build_verdicts stops")
            else:
                S5m = V.build_verdicts(*V.load_inputs(Path(td) / "c.json"))
                h1c = [x for x in S5m["hypotheses"]["H1"]["missing_cells"] if x["model"] == "cokt"]
                check(len(h1c) == 1 and h1c[0]["benchmark"] == "ednet" and S5m["hypotheses"]["H1"]["verdict"] == "holds",
                      "N3 the same cell incomplete at V2_FREEZE in the manifest: a missing cell (4/5 still holds)")


# N3 rule 1: no lead summary, a benchmark of N absent from it, a missing fit that is complete in the manifest
def n3_rule1():
    g = good()
    g.pop("lead_rule")
    check(stops(lambda: V.build_verdicts(g), "MISSING_REQUIRED"), "N3 rule 1 without lead_rule_v24.json stops (probe: silent full-period lead)")
    g = good()
    g["lead_rule"]["benchmarks"].pop("xes3g5m")
    check(stops(lambda: V.build_verdicts(g), "MISSING_REQUIRED"), "N3 rule 1: a benchmark of N not in h5_pool's summary stops")
    g = good()
    drop(g, "v24.lead:median", "algebra2005")
    g["lead_rule"]["benchmarks"]["algebra2005"].update(votes_registered=None, votes_sensitivity_original_and_fold_paired=None,
                                                        status="missing_fit", missing=[{"model": "dkt", "q": "60", "reason": "missing_cell"}])
    g["manifest"] = full_manifest()
    check(stops(lambda: V.build_verdicts(g), "MISSING_REQUIRED"), "N3 rule 1: a fit h5_pool counts as missing but complete at V2_FREEZE stops")
    g["manifest"] = full_manifest(skip={("algebra2005", "dkt", "G", "60", 4)})
    s1 = [x for x in V.build_verdicts(g)["sentences"] if x["rule"] == 1][0]
    check(s1["params"]["u"] == 1 and s1["params"]["votes"]["algebra2005"] == "missing", "N3 rule 1: the same fit incomplete at V2_FREEZE is in u")


# N2 (D-53): versions defined on some cells only are reported cell by cell (l.246; section 6.3 common seeds)
def n2_versions():
    g = good()
    for ds in L["h4_benchmarks"]:
        for m in ("akt", "simplekt", "sparsekt", "qdkt"):
            g["records"].append(rec("v24.h4", ds, [m], "paired_seed", 1.0, [0.2, 1.8], seed_set="common"))
    S5n = V.build_verdicts(g)
    h4v = S5n["hypotheses"]["H4"]["versions"]
    check("paired_seed" not in h4v and len(h4v["paired_seed_cells"]) == 8 and not any(c["disagree"] for c in h4v["paired_seed_cells"])
          and not [s for s in S5n["sentences"] if s["key"] == "versions_disagree" and s["item"] == "H4"],
          "N2 H4 paired seeds on the 8 cells of l.246: cell by cell, no H4 verdict over 22 cells, no disagreement sentence")
    drop(g, "v24.h4", "nips_task34", ["akt"], version="paired_seed")
    g["records"].append(rec("v24.h4", "nips_task34", ["akt"], "paired_seed", 1.0, [-0.2, 1.8], seed_set="common"))
    h4v = V.build_verdicts(g)["hypotheses"]["H4"]["versions"]
    dc = [c for c in h4v["paired_seed_cells"] if c["disagree"]]
    check(len(dc) == 1 and dc[0]["model"] == "akt" and dc[0]["versions_passing"] == ["registered"],
          "N2 a cell whose paired-seed interval touches zero: that cell only, direction stated for the registered version")
    g = good()
    for m in ("akt", "simplekt", "sparsekt", "qdkt"):
        g["records"].append(rec("v24.h5", "assist2017", [m], "common_seed", 1.5, [0.2, 2.8], seed_set="common", q=None, B=2000))
    S5n = V.build_verdicts(g)
    h5v = S5n["hypotheses"]["H5"]["versions"]
    check("common_seed" not in h5v and [c["model"] for c in h5v["common_seed_cells"]] == ["akt", "simplekt", "sparsekt", "qdkt"]
          and all(c["version_passes"] for c in h5v["common_seed_cells"])
          and not [s for s in S5n["sentences"] if s["key"] == "versions_disagree" and s["item"] == "H5"],
          "N2 H5 common seeds for the original four: model by model, no 'not evaluable' H5 version, no disagreement sentence")


# N4 (D-54): read_v22_run_a never lets the later object win
def n4_run_a():
    objs_a = [{"assist2017": {"models": {"dkt": {"contrasts": {"std-pgu": contrast(2.0, [0.5, 3.5])}}}}},
              {"assist2017": {"models": {"dkt": {"contrasts": {"std-pgu": contrast(2.0, [-0.5, 3.5])}}}}}]
    check(stops(lambda: V.read_v22_run_a(objs_a), "SCHEMA") and stops(lambda: V.read_v22_run_a(objs_a[::-1]), "SCHEMA"),
          "N4 two run A objects for the same benchmark stop in either order (probe p_missing case 6)")


# N5 (D-58): rule 2 uses the evaluable flag of the title input (completeness at V2_FREEZE)
def n5_rule2():
    g = good()
    g["manifest"] = full_manifest(skip={("assist2017", "dkt", "G", "70", 3)})
    S5n = V.build_verdicts(g)
    r2k = [s["key"] for s in S5n["sentences"] if s["rule"] == 2]
    check(not S5n["title"]["condition_a"] and not S5n["title"]["input"]["assist2017"]["evaluable"] and "headline_directional" not in r2k
          and "headline_observed" in r2k, "N5 a headline cell incomplete at V2_FREEZE: title not evaluable and rule 2 not 'positive' (probe p_rule2)")
    g["records"] += [rec("v24.headline_sg:median", b, L["headline_models"], "registered", 1.0 + i, None)
                     for i, b in enumerate(L["benchmarks"])]
    s2 = [s for s in V.build_verdicts(g)["sentences"] if s["key"] == "headline_observed"][0]
    check(s2["params"]["range_leaves_out_incomplete"] == ["assist2017"] and s2["params"]["lo"] == 2.0,
          "N5 the observed range leaves out the benchmark with an incomplete headline cell")


# N6 (D-57): H6 fails before the census code exists; rule 17 exposure per benchmark
def n6_rule4_rule17():
    g = good()
    g["run_d"]["pair_ci"]["bestlrplus|qdkt"]["d_X_ci"] = [-0.1, 2.0]
    S5n = V.build_verdicts(g)
    r4 = [s for s in S5n["sentences"] if s["rule"] == 4]
    check(S5n["hypotheses"]["H6"]["verdict"] == "does_not_hold" and [s["key"] for s in r4] == ["h6_census_pending"]
          and "no census pair can be evaluated" not in T.render(r4[0]) and "secondary analysis 34" in T.render(r4[0]),
          "N6 H6 fails, census (T2) not yet run: the sentence says the census awaits its code (probe p_rule4)")
    check(T.rule4({"verdict": "does_not_hold", "counts": {"pairs": {}}}, {"flips": 0, "n_evaluable": 0})[0]["key"] == "h6_not_evaluable",
          "N6 a census record with no evaluable pair still gives 'not evaluable'")
    for b, after in (("assist2017", 0.0), ("nips_task34", 0.02)):
        x = rec("v24.e18:exposure", b, [], "registered", after, None, seed_set="s0",
                extra={"before": 0.7, "between": 0.28 - after, "at": 0.02, "after": after, "n_added": 100})
        g["records"].append(x)
    ex = [s for s in V.build_verdicts(g)["sentences"] if s["rule"] == 17 and s["key"] == "exposure"]
    check([s["params"]["benchmark"] for s in ex] == ["assist2017", "nips_task34"] and T.render(ex[0]).startswith("On assist2017, of the added"),
          "N6 rule 17 exposure sentence generated per benchmark from the per-benchmark E18 records")


# Items of the renderer's review (2026-12-13 evening; decision log D-64, D-65)
def r_render():
    import re as re_
    # 1. rule 8 on the command-line path: run F is a required input and its marks become sentences
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        g = good()
        write_cfg(td, g)
        S5r = V.build_verdicts(*V.load_inputs(td / "c.json"))
        r8 = sorted((s_["key"], s_["params"]["model"], s_["params"].get("source", "")[:8]) for s_ in S5r["sentences"] if s_["rule"] == 8)
        check([k for k, _, _ in r8] == ["fidelity_low", "fidelity_low", "fidelity_within"]
              and sum(1 for k, m, _ in r8 if m == "sparsekt") == 2,
              "R8 rule 8 from run F through load_inputs: sparseKT against both section 14 references (0.7997, 0.8043), AKT within")
        g["run_f"] = {"benchmarks": {"nips_task34": {"sparsekt": {"complete": True, "auc": 78.60, "reference": 79.97,
                                                                  "reference_source": "sparseKT arXiv 2407.17097v1"}}}}
        write_cfg(td, g)
        S5r = V.build_verdicts(*V.load_inputs(td / "c.json"))
        check(sorted(s_["key"] for s_ in S5r["sentences"] if s_["rule"] == 8) == ["fidelity_depends", "fidelity_low", "fidelity_within"],
              "R8 0.7860 against 0.7997 (within) and 0.8043 (low): the mark depends on the reference")
        c = json.loads((td / "c.json").read_text(encoding="utf-8")); c.pop("fidelity")
        (td / "c2.json").write_text(json.dumps(c), encoding="utf-8")
        check(stops(lambda: V.load_inputs(td / "c2.json"), "MISSING_REQUIRED"), "R8 run F not configured: stop")
    # 2. the disagreement sentence does not depend on the order of the versions (replay from the sorted S5 JSON)
    vv = {"registered": "holds", "v2": "does_not_hold", "balanced": "not_evaluable", "fold_paired": "does_not_hold"}
    d1 = T.render(T.version_disagreement("H2", vv))
    d2 = T.render(T.version_disagreement("H2", dict(reversed(list(vv.items())))))
    d3 = T.render(T.version_disagreement("H2", json.loads(SC.dumps(vv))))
    check(d1 == d2 == d3 == "H2: the registered version holds; the balanced, fold_paired and v2 versions do not hold.",
          "R2 version_disagreement: one string whatever the key order (S5 is written with sorted keys)")
    # 3. result-dependent pairs of templates have the same length apart from their parameters (l.423)
    bare = lambda k: re_.sub(r"\{[a-z_]+\}", "", T.TEMPLATES[k])          # noqa: E731
    pairs = (("headline_directional", "headline_observed"), ("headline_spg_directional", "headline_spg_observed"),
             ("headline_blr_directional", "headline_blr_observed"), ("lead_first_week", "lead_full_period"))
    check(all(len(bare(a_)) == len(bare(b_)) for a_, b_ in pairs), "R3 directional and observed templates of rule 2, and the two "
          "lead templates of rule 1, have the same length apart from their parameters")
    # 4. h4_contribution names the benchmark
    c1 = T.render(T.rule3_contribution("akt", [1, 2], [0.5, 1], "assist2017"))
    c2 = T.render(T.rule3_contribution("akt", [1, 2], [0.5, 1], "nips_task34"))
    check(c1 != c2 and "assist2017" in c1, "R4 h4_contribution: the same model on the two H4 benchmarks gives two different sentences")
    # 5. the census sentence names the registration's section
    check("(registration section 8.6)" in T.TEMPLATES["h6_census_pending"], "R5 h6_census_pending cites the registration section 8.6")
    # 6. rule 1 names the uncertain votes
    s1, par1 = T.rule1({"a": {v: {"point": 2.0, "lower": 0.5, "lower_low_fill": -0.1, "lower_high_fill": 0.6} for v in T.LEAD_REGISTERED},
                        "b": {v: (2.0, 0.5) for v in T.LEAD_REGISTERED}}, ["a", "b"], PR)
    check(par1["uncertain"] == ["a"] and "; uncertain votes: a." in T.render(s1),
          "R6 the lead sentence names the benchmarks whose vote differs between the fills (l.431)")
    s0, _ = T.rule1({"b": {v: (2.0, 0.5) for v in T.LEAD_REGISTERED}}, ["b"], PR)
    check(T.render(s0).endswith("; uncertain votes: none."), "R6 no uncertain vote: 'none'")
    # 7. rule 2, l.433: the summary with Best-LR+ and the back-off label
    S5b = V.build_verdicts(good())
    bl = [s_ for s_ in S5b["sentences"] if s_["key"] in ("headline_blr_directional", "headline_blr_observed")]
    check(len(bl) == 1 and bl[0]["key"] == "headline_blr_directional" and bl[0]["params"]["benchmarks"] == blr_design(T63)
          and "junyi2015" not in bl[0]["params"]["benchmarks"] and bl[0]["params"]["backoff"] == "",
          "R7 rule 2 summary with Best-LR+ on the named benchmark; range over the benchmarks with Best-LR+ by design; no back-off label")
    g = good()
    drop(g, "v24.headline_sg_blr:median", "assist2017")
    g["records"].append(rec("v24.headline_sg_blr:median", "assist2017", list(L["headline_models"]) + ["bestlrplus"], "fold_paired",
                            2.0, [0.0, 3.0]))
    check([s_["key"] for s_ in V.build_verdicts(g)["sentences"] if s_["key"] in ("headline_blr_directional", "headline_blr_observed")] == ["headline_blr_observed"],
          "R7 lower end exactly 0: the Best-LR+ summary is observed, not positive")
    g = good()
    drop(g, "v24.headline_sg_blr:median", "xes3g5m")
    check(stops(lambda: V.build_verdicts(g), "MISSING_REQUIRED"), "R7 a benchmark with Best-LR+ by design without its summary record: stop")
    g = good()
    g["comp"] = StubComp({("bestlrplus", "assist2017", "G")})
    check([s_["key"] for s_ in V.build_verdicts(g)["sentences"] if s_["key"] in ("headline_blr_directional", "headline_blr_observed")] == ["headline_blr_observed"],
          "R7 Best-LR+ incomplete at V2_FREEZE on the named benchmark: the summary is not called positive")
    # the short form for the abstract and the conclusion (D-70): one template, '--' when not evaluable, back-off label
    sh = [s_ for s_ in S5b["sentences"] if s_["key"] == "headline_blr_short"]
    check(len(sh) == 1 and sh[0]["params"]["point"] == 2.0 and sh[0]["params"]["lower"] == 0.5 and sh[0]["params"]["evaluable"]
          and T.render(sh[0]) == "(With Best-LR+ where it exists by design: 2.0 [0.5, 3.0].)",
          "R7 headline_blr_short, evaluable: the median and interval of the Best-LR+ summary")
    g = good()
    drop(g, "v24.headline_sg_blr:median", "assist2017")
    g["records"].append(rec("v24.headline_sg_blr:median", "assist2017", list(L["headline_models"]) + ["bestlrplus"], "fold_paired",
                            None, None, evaluable=False, reason="missing_cell"))
    sh2 = [s_ for s_ in V.build_verdicts(g)["sentences"] if s_["key"] == "headline_blr_short"]
    check(len(sh2) == 1 and T.render(sh2[0]) == "(With Best-LR+ where it exists by design: -- [--, --].)" and not sh2[0]["params"]["evaluable"],
          "R7 headline_blr_short, not evaluable: '--' in the same template")
    sq = T.rule2_blr_short({"evaluable": True, "point": 1.5, "ci": [0.2, 2.0]}, list(L["headline_models"]) + ["qdktb"])
    check(T.render(sq) == "(With Best-LR+ where it exists by design: 1.5 [0.2, 2.0], where qdktb uses this study's back-off.)",
          "R7 headline_blr_short with a roster that includes qdktb carries the back-off label")
    lab = T.rule2_blr("assist2017", None, {}, list(L["headline_models"]) + ["qdktb"])
    check(lab["params"]["backoff"] == T.BACKOFF_LABEL and "back-off" in T.render(lab),
          "R7 a roster that includes qdktb is labelled as using this study's back-off")


# Multi-family audit hits and the l.94 exemption of the smoke reads disclosed in section 16 (decision log D-66, D-68)
def r_audit():
    L94 = V.read_tsv(ROOT / "registration" / "l94_disclosed_smoke_reads.tsv")

    def hh(fam, t, m="dkt", ds="assist2017", arm="S", q="", fold="0", hid="h1", disc="disclosed"):
        return {"hit_id": hid, "channel": "x", "file": "x", "time": t, "benchmark": ds, "model": m, "arm": arm, "q": q,
                "fold": fold, "seed": "0", "family": fam, "pattern_id": "p", "disclosure": disc}
    check([r["exemption_id"] for r in L94] == ["S1", "S2", "S3", "S4", "S5"]
          and sorted((r["model"], r["benchmark"], r["arm"], r["q"]) for r in L94) ==
          [("cokt", "assist2009", "S", ""), ("dkt", "assist2017", "S", ""), ("dtransformer", "assist2017", "G", "70"),
           ("qdktb", "assist2017", "G", "70"), ("sakt", "assist2017", "S", "")]
          and all(r["fold"] == "0" and "l.909" in r["source"] for r in L94),
          "L94 the exemption table lists the five smoke reads of section 16 (l.909): four runs, fold 0, 2026-12-10 02:55-10:05 US Eastern")
    # multi-family hits are hits of each of their families (audit_reads.py writes 'H1,H3,H4,H5')
    g = good()
    g["audit_hits"] = [hh("H1,H3", "2026-12-10T19:00:00Z", fold="", hid="m1")]
    pg_ = V.prepare(g)
    check(V.evidence_label(pg_, "H1")[0] == "mixed" and V.evidence_label(pg_, "H3")[0] == "mixed"
          and len(V.qualifying_hits(pg_, "H3")) == 1 and V.qualifying_hits(pg_, "H6") == [],
          "D-66 a hit of families 'H1,H3' counts for H1 and for H3 (not for H6)")
    g = good()
    g["audit_hits"] = [hh("H3,H4,H5", "2026-12-13T20:00:00Z", m="cokt", ds="nips_task34", arm="G", q="70", fold="", hid="m2")]
    check(run(g, "H4")["unread_subset"]["denominator"] == 11,
          "D-66 a multi-family hit removes its cell from the H4 unread subset (12 -> 11 cells)")
    # the l.94 exemption: only hits that match a row of the table, field by field
    g = good()
    g["l94_exemptions"] = L94
    g["audit_hits"] = [hh("H1,H3,H4,H5", "2026-12-10T09:30:00Z", hid="smoke_dkt")]          # 04:30 US Eastern, DKT, AS2017 S, fold 0
    S5x = V.build_verdicts(g)
    hx = S5x["hypotheses"]
    check(hx["H4"]["evidence_label"] == "mixed" and hx["H5"]["evidence_label"] == "mixed" and hx["H2"]["evidence_label"] == "prospective"
          and hx["H6"]["evidence_label"] == "mixed",
          "L94 a smoke read in the table does not trigger l.94 (H2, H4, H5, H6 not exploratory); its own families are mixed")
    check(hx["H4"]["evidence_label_l94_strict"] == "exploratory" and hx["H2"]["evidence_label_l94_strict"] == "exploratory"
          and S5x["l94_smoke_exemption"]["differ"] == ["H2", "H4", "H5", "H6"]
          and S5x["l94_smoke_exemption"]["matched_hits"] == ["smoke_dkt:S1"],
          "L94 the literal reading (smoke reads also trigger l.94) is reported apart: H2, H4, H5, H6 exploratory")
    check(V.is_read(("dkt", "assist2017", "S+G", "70"), V.read_set(V.prepare(g), "H4")),
          "L94 the exempted smoke read is a read cell of its families (section 16)")
    for nm, h_ in (("another fold", hh("H1,H3,H4,H5", "2026-12-10T09:30:00Z", fold="1")),
                   ("outside the time window", hh("H1,H3,H4,H5", "2026-12-10T16:00:00Z")),
                   ("another model", hh("H1,H3,H4,H5", "2026-12-10T09:30:00Z", m="akt")),
                   ("no fold", hh("H1,H3,H4,H5", "2026-12-10T09:30:00Z", fold="")),
                   ("another cut-off", hh("H1,H3,H4,H5", "2026-12-10T09:30:00Z", m="qdktb", arm="G", q="50")),
                   ("an 'other' family read", hh("other", "2026-12-12T10:00:00Z", m="", ds="", arm="", fold=""))):
        g = good()
        g["l94_exemptions"] = L94
        g["audit_hits"] = [h_]
        check(V.evidence_label(V.prepare(g), "H4")[0] == "exploratory",
              f"L94 a pre-push hit not in the table ({nm}) still makes H4 exploratory")
    g = good()
    g["l94_exemptions"] = L94
    g["audit_hits"] = [hh("H1,H3,H4,H5", "2026-12-10T12:00:00Z", m="qdktb", arm="G", q="70", hid="smoke_qdktb")]
    check(V.evidence_label(V.prepare(g), "H4")[0] == "mixed", "L94 the qdktb smoke read (G, q = 0.7, fold 0) matches row S3")
    check(V.build_verdicts(good())["l94_smoke_exemption"]["matched_hits"] == [], "L94 no hits: nothing exempted, nothing differs")


def guarded(fn):
    try:
        fn()
    except BaseException as ex:          # noqa: B902 (SystemExit of a V24-STOP included)
        check(False, f"{fn.__name__} raised {type(ex).__name__}: {str(ex)[:160]}")


for fn_ in (n3_config, n3_rule1, n2_versions, n4_run_a, n5_rule2, n6_rule4_rule17, r_render, r_audit):
    guarded(fn_)

print(f"test_verdicts: {N_OK} checks passed, {len(FAIL)} failed")
sys.exit(1 if FAIL else 0)
