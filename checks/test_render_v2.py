"""Fixtures of analysis/render_v2.py (the LaTeX of the v2 results). Synthetic data only: the inputs are those of
checks/test_verdicts_e2e.py (run with --keep), extended with synthetic records of rules 3 and 10, run A S-PG cells of
the headline models, a run B outputs at q = 0.5 and 0.9 and release facts. No prediction, log or result of
the study is read.

python -I checks/test_render_v2.py [--emit DIR] [--gaps results_gaps.tex] [--work DIR]

1. Templates: registration/sentence_templates_v24.tsv has the four columns; every text_rules/verbatim row equals
   text_rules.TEMPLATES after removing the TeX markup; no neutral or format row uses a phrasing the rules forbid.
2. Rule sentences: for each template key, the parameter cases of its rule (text_rules functions on synthetic inputs)
   render to text that matches the template, with display names and the number formats of gen_tables_v2.
3. Whole chain on three synthetic readings: T1 (every hypothesis holds), T2 (the headline lower end of ASSISTments 2017
   below zero, five lead votes lost, the S-PG median below zero) and H6 failing. Every gap macro of results_gaps.tex is
   written (\\vCell through the cell macros of \\vTabGapRows), the title branches and sentence keys are those expected, every
   written file has LF line endings only.
4. Missing inputs stop the script (V24-STOP), and a verdicts.json that does not belong to its inputs stops it.
With --emit DIR the rendered files of the three readings are copied to DIR/<case>/ for checks/render_compile_v2.py.
"""
import argparse
import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT / "paper"))
import render_v2 as RV       # noqa: E402
import text_rules as TR      # noqa: E402
import v24_schema as SC      # noqa: E402
import verdicts as V         # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--emit", default=None)
ap.add_argument("--gaps", default=None, help="results_gaps.tex of the manuscript (cross-check of the gap list)")
ap.add_argument("--work", default=None)
a = ap.parse_args()
N_OK, FAIL = [0], []


def check(ok, name, detail=""):
    N_OK[0] += bool(ok)
    if not ok:
        FAIL.append(name)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   [{str(detail)[:400]}]" if detail and not ok else ""))


def stops(fn, code=None):
    try:
        fn()
    except SystemExit as e:
        return str(e).startswith("V24-STOP" + (f" {code}" if code else ""))
    return False


# the 71 gap macros of results_gaps.tex (2026-12-13, after the rendering changes: \\vSentCensus and \\vSentNegNew replace
# \\vCensus (kept for the appendix) and \\vNegNew in the main text; \\vTabGapRows and \\vTabRankRows hold the rows of Tables 3 and 4;
# \\vSentHeadlineBlr is the rule 2 summary with Best-LR+, D-65)
GAPS = ("LeadKey SentLead SentHeadlineSG SentHeadlineSPG SentHeadlineBlr SentHeadlineBlrShort SentHeadlineWeek SentHThreeRest SentHThreeRG SentHFourCount "
        "SentHFourGeneral SentHFourDirections SentHSix SentClustered SentDeployment SentPresentation SentProtocol "
        "SentExposure SentFidelity SentVersions SentXOne SentXTwo SentXFour SentXSix HOneSPGRange HOnePasses HTwoJunyi "
        "HTwoSlep HThreeKOne HThreeKThree HThreeUnreadK SentNegNew HFourAS HFourNIPS HFourUnreadK HFiveAS HFiveUnreadK "
        "HFiveOther HSixQdktS HSixQdktPG HSixQdktbS HSixQdktbPG Census SentCensus TitleUpperAssistSeventeen TitleUpperNips "
        "TitleUpperAssistNine TitleUpperEdnet TitleUpperAlgebraFive TitleUpperBridgeSix TitleUpperAssistTwelve "
        "TitleUpperXes TitleUpperJunyi TitleUpperSlepemapy Cell SecondReceipt ManifestPush FirstReading ManifestSha "
        "InvNew JunyiRow SlepRow Span CutNew JunyiFirst Dci BlrSettings SentClosure AuditHits TabGapRows TabRankRows").split()
GAPS = ["\\v" + g for g in GAPS]
assert len(GAPS) == 71 == len(set(GAPS))
if a.gaps:
    got = re.findall(r"\\providecommand\{(\\v[A-Za-z]+)\}", Path(a.gaps).read_text(encoding="utf-8"))
    check(sorted(got) == sorted(GAPS), "the gap list equals the \\providecommand list of results_gaps.tex",
          sorted(set(got) ^ set(GAPS)))

# ----------------------------------------------------------------------------------------------- 1. templates
T = RV.load_templates()


def plain(s):
    for x, y in (("$-$", "-"), ("$>$", ">"), ("$\\le$", "<="), ("--", "-"), ("$T$", "T"), ("~", " ")):
        s = s.replace(x, y)
    return s


bad = []
for k, r in T.items():
    if r["status"] in ("text_rules", "verbatim"):
        ref = TR.TEMPLATES.get(k.split(".")[0])
        want = "; ".join(ref.split("; ")[-2:]).rstrip(".") if k == "h3_count.rest" else ref
        if plain(r["template"]) != want:
            bad.append(k)
check(not bad, "every text_rules/verbatim template equals text_rules.TEMPLATES (TeX markup aside)", bad)
check(set(TR.TEMPLATES) - set(T) == {"verdict", "title"},
      "every text_rules key has a TeX template (verdict and title are typeset by gen_tables_v2 and main.tex)",
      set(TR.TEMPLATES) - set(T))
FORBIDDEN = ("overstate", "deployed model never", "close this gap", "closes this gap", "later records", "later training",
             "ageing", "aging", "no gap", "well-estimated", "well estimated", "better tracing", "significant", "robust",
             "leakage", "cold start", "cold-start", "the leader", "clearly", "strong", "substantial", "large ", "small ",
             "only", "mainly", "dramatic", "notabl", "remarkabl")
fb = [(k, w) for k, r in T.items() if r["status"] in ("neutral", "format") for w in FORBIDDEN if w in r["template"].lower()]
check(not fb, "no neutral or format template uses a forbidden phrasing or an unlicensed adjective", fb)
check(all(r["status"] in RV.TEMPLATE_STATUS and r["source"] for r in T.items() for r in [r[1]]),
      "every template row names its source and status")

# ----------------------------------------------------------------------------------------------- 2. rule sentences
R0 = RV.Renderer(T)


def matches(key, text):
    pat = re.escape(T[key]["template"])
    pat = re.sub(r"\\\{[a-zA-Z_]+\\\}", "(.*?)", pat)
    t = text[:1].lower() + text[1:]
    p0 = T[key]["template"]
    return re.fullmatch(pat, t) is not None or re.fullmatch(pat, text) is not None or \
        (p0[:1].isupper() and re.fullmatch(pat, text) is not None)


def case(entry, key=None, contains=()):
    txt = RV.render_entry(json.loads(SC.dumps(entry)), R0)
    k = key or entry["key"]
    ok = matches(k, txt) and all(c in txt for c in contains) and "_" not in txt and "None" not in txt
    check(ok, f"rule {entry['rule']} {k}: {txt[:110]}", txt)


PR = V.P.load_params()
L0 = PR["lists"]
# rule 1
par = {"lead": {"min_points": 1.0}}
e = {"b1": {v: {"point": 2.0, "lower": 0.5} for v in TR.LEAD_REGISTERED}, "b2": {v: {"point": 2.0, "lower": 0.5} for v in TR.LEAD_REGISTERED}}
case(TR.rule1(e, ["b1", "b2"], par)[0], contains=("2 of 2", "range 2/2 to 2/2"))
e["b2"]["fold_paired"]["lower"] = 0.0
case(TR.rule1(e, ["b1", "b2", "b3"], par)[0], contains=("1 of 3", "range 1/3 to 2/3"))
case(TR.rule1({}, [], par)[0])
# rule 2
rec = {"evaluable": True, "point": 1.234, "ci": [0.004, 2.5]}
s = TR.rule2("assist2017", rec, {"assist2017": 1.234, "ednet": -0.004}, {"evaluable": True, "point": 0.5, "ci": [0.1, 0.9], "extra": {"complete_models": 6}})
case(s[0], contains=("ASSISTments 2017", "+1.23", "+0.004", "\\textminus{}0.004 to +1.23"))
case(s[1], contains=("+0.50",))
s = TR.rule2("assist2017", {"evaluable": True, "point": 0.5, "ci": [0.0, 1.0]}, {"assist2017": 0.5},
             {"evaluable": True, "point": 0.5, "ci": [-0.1, 0.9], "extra": {"complete_models": 5}})
case(s[0], contains=("[0, +1.00]",))
case(s[1], contains=("(5 of 6 complete)",))
s = TR.rule2("assist2017", {"evaluable": False, "point": None, "ci": None}, {}, {"evaluable": False, "point": None, "ci": None, "extra": {}})
case(s[0], contains=("-- [--, --] (undetermined", "-- to --"))
case(s[1], contains=("(-- of 6 complete) is -- [--, --]",))
case(TR.rule2_blr("assist2017", {"evaluable": True, "point": 0.8, "ci": [0.1, 1.5]}, {"nips_task34": 0.8, "assist2017": 0.5},
                  list(L0["headline_models"]) + ["bestlrplus"]), contains=("and Best-LR+ (a local re-implementation) is +0.80",))
case(TR.rule2_blr("assist2017", {"evaluable": True, "point": 0.8, "ci": [-0.1, 1.5]}, {}, ["akt", "qdktb", "bestlrplus"]),
     contains=("where qdktb uses this study's back-off is +0.80", "-- to --"))
# rule 3
for kind in ("D0", "D100"):
    for ci in ([0.2, 1.0], [-1.0, -0.2], [-0.1, 0.3], [0.0, 0.4]):
        case(TR.rule3_direction("sparsekt", "nips_task34", {"point": sum(ci) / 2, "ci": ci}, kind), contains=("sparseKT on NeurIPS 2020 tasks 3--4",))
case(TR.S(3, "H4", "h4_count", {"k": 2, "n": 7}), contains=("2 of 8", "7 evaluable"))
case(TR.S(3, "H4", "h4_general", {"k": 5, "models": "akt, dkt, sakt, simplekt, sparsekt"}))
case(TR.S(3, "H4", "h4_named", {"models": "akt, qdkt, bestlrplus"}), contains=("AKT, base qDKT and Best-LR+",))
case(TR.S(3, "H4", "h4_named", {"models": "none"}), contains=("are none.",))
case(TR.rule3_contribution("bestlrplus", [0.1, 1.0], [0.2, 0.4], "nips_task34"), contains=("Best-LR+ on NeurIPS 2020 tasks 3--4: pairs",))
case(TR.rule3_contribution("dkt", [0.1, 1.0], [-0.2, 0.4], "assist2017"))
# rule 4
h6 = {"verdict": "holds", "counts": {"pairs": {"bestlrplus-qdkt": {"directional": True}, "bestlrplus-qdktb": {"directional": True}}},
      "versions": {"robust_to_fold_draw": {"bestlrplus-qdkt": True, "bestlrplus-qdktb": False}}}
s = TR.rule4(h6)
case(s[0], contains=("base qDKT and qdktb (a local back-off variant)",))
case(s[1], contains=("Best-LR+ $-$ qdktb",))
h6f = dict(h6, verdict="does_not_hold")
case(TR.rule4(h6f)[0])
case(TR.rule4(h6f, {"n_evaluable": 0})[0])
case(TR.rule4(h6f, {"flips": 2, "n_evaluable": 28})[0], contains=("2 published-model pairs",))
case(TR.leader_change(["a", "c", "b"], ["a", "b", "c"]), contains=("1 pair reversed",))
case(TR.leader_change(["a", "b"], ["b", "a"], simultaneous_leader=True))
case(TR.S(4, "H6", "census_descriptive", {"k": 3, "n": 28}))
# rule 7
case(TR.rule7({f"akt|b{i}": {"point": 1.0, "learner": [0.1, 2], "item": [0.2, 2]} for i in range(25)})[0])
s = TR.rule7({"akt|assist2017": {"point": 0.1, "learner": [0.02, 0.3], "item": [-0.4, -0.05]},
              "ours|ednet": {"point": None, "learner": None, "item": None}, "qdkt|assist2009": {"point": 1, "learner": [-1, 2], "item": [-1, 3]}})
case(s[0], contains=("0 have an interval on the other side of zero, 1 contain zero, 1 are missing, and 1 show",))
case(s[1], contains=("AKT on ASSISTments 2017: conflict",))
# rule 8 (fixtures of l.445)
for loc in (0.780, 0.810, 0.820):
    for x in TR.rule8("dkt", "assist2009", loc, [("pyKT", 0.800)]):
        case(x, contains=("DKT on ASSISTments 2009",))
for x in TR.rule8("sparsekt", "nips_task34", 0.7820, [("pyKT", 0.7944), ("sparseKT, SIGIR 2023 version of record", 0.7994)]):
    case(x)
# rule 10
s = TR.rule10_rg_unseen([{"cell": "akt|assist2017", "status": "ok", "ci": [0.1, 1]}, {"cell": "ours|ednet", "status": "ok", "ci": [-1, 1]},
                         {"cell": "dkt|slepemapy", "status": "missing", "ci": None}])
case(s, contains=("In 1 of 2 H3 cells", "(AKT on ASSISTments 2017)"))
txt = R0.fill("h3_count.rest", sg=50, grs=40)
check(matches("h3_count.rest", txt) and "G $\\le$ R $\\le$ S in 40" in txt, f"rule 10 h3_count.rest: {txt}")
# rule 14
s = TR.rule14([{"check": "12.13", "benchmark": "assist2017", "q": "70", "status": "pass"}],
              [{"benchmark": "assist2017", "q": "70", "same_under_both_clocks": True}, {"benchmark": "ednet", "q": "70"}])
case(s[0], contains=("1 of 2 benchmarks or windows (ASSISTments 2017 ($q=0.7$))",))
case(s[1])
case(TR.rule14([], [{"benchmark": "ednet", "q": "70"}])[0])
check(RV.render_entry({"rule": 14, "key": "presentation_not_verified", "params": {}}, R0) == "The presentation-time ranking is not verified.",
      "rule 14: the registered H6 note verbatim")
# rule 15 / 17 / versions
case(TR.rule15(1))
case(TR.rule15(0, 0.004, 3, 28), contains=("at most 0.004 points, 3 of 28 pairs",))
case(TR.rule17([{"benchmark": "xes3g5m", "before": 0.61234, "between": 0.2, "at": 0.0, "after": 0.18766}])[1],
     contains=("XES3G5M", "0.612 lie before $T$", "0.000 at the target"))
case(TR.version_disagreement("H1", {"registered": "holds", "fold_paired": "does_not_hold", "learners_only": "holds"}),
     contains=("H1: the registered version holds; the fold-paired version does not hold.",))
case(TR.version_disagreement("H5", {"registered": "does_not_hold", "shared_s": "holds", "renorm": "holds", "undefined_as_not_evaluable": "holds"}),
     contains=("the renormalised and shared-S versions hold",))
for k in ("presentation_verified", "versions_none"):
    check(matches(k, R0.sentence(k)), f"neutral {k}: {R0.sentence(k)}")
for k, p in (("pending_sentence", {"what": "The X"}), ("pending_phrase", {"item": "rule 5"}), ("pending_count", {"item": "x"}),
             ("fidelity_none", {"n": 17})):
    check(matches(k, R0.fill(k, **p)), f"neutral {k}: {R0.fill(k, **p)[:100]}")
check(stops(lambda: RV.render_entry({"rule": 1, "key": "no_such_key", "params": {}}, R0), "SCHEMA"), "an unknown sentence key stops")
check(stops(lambda: R0.fill("fmt.range", lo="1"), "SCHEMA"), "a template with a missing parameter stops")

# ----------------------------------------------------------------------------------------------- 3. whole chain
WD = Path(a.work) if a.work else Path(tempfile.mkdtemp(prefix="render_v2_"))
if WD.exists():
    shutil.rmtree(WD)
WD.mkdir(parents=True)
E2E = WD / "e2e"
r = subprocess.run([sys.executable, "-I", "-B", str(ROOT / "checks" / "test_verdicts_e2e.py"), "--keep", str(E2E)],
                   capture_output=True, text=True)
check(r.returncode == 0, "test_verdicts_e2e.py --keep: synthetic kit of the verdicts chain", r.stdout[-600:])
BASE = json.loads((E2E / "verdicts_config.json").read_text(encoding="utf-8"))
L = PR["lists"]
TPL = [x for x in json.loads(Path(BASE["records"][0]).read_text(encoding="utf-8"))["records"]
       if x["stat_id"] == "v24.h4" and x["version"] == "fold_paired" and x["seed_set"] == "mixed"][0]


def mkrec(run_id, **chg):
    x = copy.deepcopy(TPL)
    x.update(run_id=run_id, extra={}, **chg)
    x["record_key"] = SC.record_key(x)
    err = SC.validate_stat_record(x)
    assert not err, (x["record_key"], err)
    return x


def extra_records():
    """rules 3 and 10: records that the registered V24_PAIRED run writes with its h4 masks and --stats rule10 (the e2e
    kit runs paired_v24 without them)"""
    recs = []
    for ds in L["h4_benchmarks"]:
        for i, m in enumerate(L["published_implementations"]):
            ci = ([0.3, 1.1], [-1.2, -0.2], [-0.3, 0.5])[i % 3]
            recs.append(mkrec("V24_PAIRED", stat_id="v24.h4:D0", benchmark=ds, models=[m], mask="occ_0", contrast="U-F",
                              point=sum(ci) / 2, ci=ci))
            recs.append(mkrec("V24_PAIRED", stat_id="v24.h4:U", benchmark=ds, models=[m], mask="occ_0", point=1.0, ci=[0.4, 1.6]))
            ci = ([0.1, 0.9], [-0.6, 0.2], [-0.9, -0.1])[i % 3]
            recs.append(mkrec("V24_PAIRED", stat_id="v24.h4:D100", benchmark=ds, models=[m], mask="occ_10_99", contrast="D100",
                              point=sum(ci) / 2, ci=ci))
    for j, rr in enumerate(V.read_tsv(ROOT / "registration" / "h3_register.tsv")):
        ci = [0.05, 0.8] if j % 4 == 0 else [-0.4, 0.6]
        recs.append(mkrec("V24_PAIRED", stat_id="v24.rule10:rg_unseen_minus_fam", benchmark=rr["benchmark"],
                          models=[V.alias(rr["model"])], arms=["R", "G"], mask="occ_0", contrast="RG(occ_0)-RG(h4_10)",
                          seed_set="common", point=sum(ci) / 2, ci=ci))
    return recs


def write(p, obj):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")
    return str(p)


MSHA = V.sha256_file(BASE["manifest"])


def run_of(path, obj):
    """the registered run whose launcher sidecar an output carries (as checks/test_verdicts_e2e.py signs them)"""
    if path == BASE["run_d"]:
        return "D_h6"
    if path == BASE["lead_rule"]:
        return "V24_LEAD"
    for ss in ("s0", "all"):
        if path in BASE["run_a"][ss]:
            return f"A_{ss}_{[k for k in obj if isinstance(obj[k], dict) and 'models' in obj[k]][0]}"
    if path in BASE["records"]:
        return V.RECORD_LAUNCHER_RUN.get(obj.get("run_id"))
    raise KeyError(path)


def build_case(name, mutate=None):
    """the e2e configuration with the changed outputs copied under <case>/e2e at their kit paths and signed as the
    launcher signs them; mutate(get, cfg) changes outputs through get(original path). Returns the render configuration
    path and S5 (or the SystemExit of verdicts.py)"""
    cd = WD / name
    cfg = copy.deepcopy(BASE)
    objs = {}

    def get(p):
        if p not in objs:
            objs[p] = json.loads(Path(p).read_text(encoding="utf-8"))
        return objs[p]
    pr = [f for f in BASE["records"] if f.endswith("V24_PAIRED.json")][0]
    d = get(pr)
    have = {x["record_key"] for x in d["records"]}
    objs[pr] = SC.records_file(d["run_id"], d["records"] + [x for x in extra_records() if x["record_key"] not in have], d.get("header"))
    for f in BASE["run_a"]["s0"]:
        o = get(f)
        for ds, res in o.items():
            if ds in L["main_benchmarks"]:
                for i, m in enumerate(L["headline_models"]):
                    e = res["models"].setdefault(m, {"contrasts": {}})["contrasts"]
                    e.setdefault("std-pgu", {"value": 1.5 + 0.1 * i, "ci": [0.4, 2.6], "folds": [0, 1, 2, 3, 4]})
    if mutate:
        mutate(get, cfg)
    moved = {}
    for p, o in objs.items():
        dst = cd / "e2e" / Path(p).relative_to(E2E)
        write(dst, o)
        rid = run_of(p, o)
        if rid:
            Path(str(dst) + ".header.json").write_text(json.dumps({"run_id": rid, "output_sha256": V.sha256_file(dst),
                                                                    "manifest_sha256": MSHA}), encoding="utf-8")
        moved[p] = str(dst)
    cfg["records"] = [moved.get(f, f) for f in cfg["records"]]
    cfg["run_a"] = {ss: [moved.get(f, f) for f in fs] for ss, fs in cfg["run_a"].items()}
    for k in ("run_d", "lead_rule"):
        cfg[k] = moved.get(cfg[k], cfg[k])
    write(cd / "verdicts_config.json", cfg)
    try:
        inp, meta = V.load_inputs(cd / "verdicts_config.json")
        S5 = V.build_verdicts(inp, meta)
    except SystemExit as e:
        return None, e
    SC.dump_json(S5, cd / "verdicts.json")
    kit = cd / "kit" / "ours_results"

    def signed(rel, obj, rid):
        p = write(kit / rel, obj)
        Path(p + ".header.json").write_text(json.dumps({"run_id": rid, "output_sha256": V.sha256_file(p),
                                                        "manifest_sha256": MSHA}), encoding="utf-8")
        return p
    rc_runs = {"run_b": {}, "run_c_junyi": {}}
    for q in ("50", "90"):
        o = {ds: {"T": 1.0, "models": {m: {"contrasts": {"std-gt": {"value": (2.0 if q == "50" else -0.35) + 0.1 * i,
                                                                        "ci": [0.1, 3.0], "folds": [0, 1, 2, 3, 4]}}}
                                         for i, m in enumerate(L["main25_models"])}} for ds in L["main_benchmarks"]}
        rc_runs["run_b"][q] = signed(f"gt/gt_paired3_q{q}_v2_s0.json", o, f"B_s0_q{q}")
    for ss in ("s0", "all"):
        fa = {m: {RV.JUNYI_FIRST: {"gap": 1.0 + 0.25 * i, "gap_ci": [0.2 + 0.25 * i, 1.8 + 0.25 * i], "folds": [0, 1, 2, 3, 4],
                                   "n_events": 5000, "n_learners": 200, "passes_rule": i != 3}}
              for i, m in enumerate(L["h2_models"]) if V.seed_set(m) == ss}
        rc_runs["run_c_junyi"][ss] = signed(f"p1n/p1_rank_horizon_q70_v2_{ss}_junyi2015.json", {"junyi2015": {"first_attempt_v22": fa}},
                                            f"C_{ss}_junyi2015")
    write(cd / "facts.json", {"second_receipt": "2026-12-14 08:01:02", "manifest_push": {"time": "2026-12-14 07:59:00", "commit": "abc1234"},
                              "first_reading": "2026-12-14 09:00:00", "inv_new": {"n_dirs": 34, "all_pass": True},
                              "data_rows": {"junyi2015": {"time_source": "timestamps", "T": "2015-02-01", "scored_after_T": 123456, "unseen_share": 0.123},
                                            "slepemapy": {"time_source": "timestamps", "T": "2015-11-30", "scored_after_T": 98765, "unseen_share": 0.04}},
                              "span_months": [3, 14]})
    rc = {"verdicts_json": "verdicts.json", "verdicts_config": "verdicts_config.json", "facts": "facts.json",
          "table63": str(ROOT / "registration" / "table_6_3.tsv"), **rc_runs}
    write(cd / "render_config.json", rc)
    return cd / "render_config.json", S5


def mut_t2(get, cfg):
    """T2: the headline lower end of ASSISTments 2017 below zero; five benchmarks lose their fold-paired lead vote; the
    headline S-PG median below zero"""
    lose = ("assist2017", "nips_task34", "algebra2005", "assist2012", "xes3g5m")
    for f in cfg["records"]:
        d = get(f)
        for x in d["records"]:
            if x["stat_id"] == "v24.headline_sg:median" and x["benchmark"] == "assist2017" and x["version"] == "fold_paired":
                x["ci"] = [-0.4, x["ci"][1]]
            if x["stat_id"] == "v24.headline_spg:median" and x["benchmark"] == "assist2017":
                x["point"], x["ci"] = -0.2, [-0.9, 0.4]
            if x["stat_id"] == "v24.lead:median" and x["version"] == "fold_paired" and x["benchmark"] in lose:
                x["ci"] = [-0.2, x["ci"][1]]
    lr = get(cfg["lead_rule"])
    for b in lose:
        e = lr["benchmarks"][b]
        for k in [k for k in e if k.startswith("votes_registered") or k.startswith("votes_sensitivity")]:
            e[k] = False


def mut_h6(get, cfg):
    get(cfg["run_d"])["nips_task34"]["pair_ci"]["pg"]["pairs"]["bestlrplus|qdktb"].update(d_X=-0.5, d_X_ci=[-1.0, -0.1])


def lf_only(d):
    return all(b"\r" not in p.read_bytes() for p in Path(d).iterdir() if p.is_file())


RESULTS = {}
for name, mut in (("T1", None), ("T2", mut_t2), ("H6FAIL", mut_h6)):
    try:
        rcp, S5 = build_case(name, mut)
        if rcp is None:
            raise S5
        D = RV.load(rcp)
        R, gmac = RV.render(D, WD / name / "out")
        RESULTS[name] = (R, gmac, S5, D)
        check(True, f"{name}: rendered {len(R.mac)} macros ({len(gmac)} from gen_tables_v2)")
    except SystemExit as e:
        check(False, f"{name}: render", str(e))

if "T1" in RESULTS:
    R, gmac, S5, D = RESULTS["T1"]
    cells = [k for k in R.mac if k.startswith("\\vCellS")]
    covered = [g for g in GAPS if g in R.mac or (g == "\\vCell" and len(cells) == 90)]
    missing = [g for g in GAPS if g not in covered]
    check(not missing, f"T1: {len(covered)}/{len(GAPS)} gap macros written; not rendered: {missing}")
    check(not [k for k in R.mac if k in gmac], "no macro written twice (gen_tables_v2 and render_v2)")
    out = WD / "T1" / "out"
    num = (out / "numbers_v2.tex").read_text(encoding="utf-8")
    defined = re.findall(r"\\newcommand\{(\\v[A-Za-z]+)\}", num)
    check(len(defined) == len(set(defined)) == len(R.mac) + len(gmac), "numbers_v2.tex defines every macro once")
    rows3 = R.mac["\\vTabGapRows"]
    used = set(re.findall(r"\\v[A-Za-z]+", rows3 + R.mac["\\vTabRankRows"]))
    check(used <= set(defined), "every macro of the table rows is defined", used - set(defined))
    check(rows3.count("\\\\") == 17, "Table 3: 10 S-G rows, 5 S-PG rows and the two panel headings")
    check(lf_only(out), "T1: every written file has LF line endings only")
    check(S5["title"]["label"] == "T1" and "\\newcommand{\\vTitleLabel}{T1}" in num, "T1: title label T1 in numbers_v2.tex")
    check(R.mac["\\vLeadKey"] == "lead_first_week" and R.mac["\\vSentLead"].startswith("Lead: first-week gap first")
          and R.mac["\\vSentHeadlineWeek"].startswith("In the seven days")
          and "(positive: paired lower end is above 0)" in R.mac["\\vSentHeadlineWeek"], "T1: first-week lead and directional first-week sentence")
    check("is +3.00 [+3.00, +3.00] (positive: paired lower end is above 0)" in R.mac["\\vSentHeadlineSG"], "T1: rule 2 directional S-G", R.mac["\\vSentHeadlineSG"])
    check("Best-LR+ (a local re-implementation)" in R.mac["\\vSentHeadlineBlr"], "T1: rule 2 summary with Best-LR+ (D-65)", R.mac["\\vSentHeadlineBlr"])
    check(re.fullmatch(r"\(With Best-LR\+ where it exists by design: \S+ \[\S+, \S+\](, where qdktb uses this study's back-off)?\.\)", R.mac["\\vSentHeadlineBlrShort"]) is not None,
          "T1: short Best-LR+ summary for the abstract and the conclusion", R.mac["\\vSentHeadlineBlrShort"])
    check(R.mac["\\vSentHSix"].startswith("Best-LR+ (a local re-implementation) falls below base qDKT and qdktb"), "T1: rule 4 names both pairs")
    check(R.mac["\\vHSixQdktRule"] == "passes" and R.mac["\\vHSixQdktS"] == "\\textminus{}1.00 [\\textminus{}2.00, \\textminus{}0.20]",
          "T1: Table 4 cells and rule column", (R.mac["\\vHSixQdktRule"], R.mac["\\vHSixQdktS"]))
    check(R.mac["\\vHThreeKThree"].endswith(" of 40") and R.mac["\\vHThreeKOne"].endswith(" of 66"),
          "T1: H3 by R draws, 40 pairs with three draws and 66 with one", (R.mac["\\vHThreeKThree"], R.mac["\\vHThreeKOne"]))
    check("the mark depends on the reference" in R.mac["\\vSentFidelity"] and "within 1.5 AUC points" not in R.mac["\\vSentFidelity"],
          "T1: rule 8 marks (from verdicts.py, run F) in the main-text sentence, within-margin rows left to the appendix", R.mac["\\vSentFidelity"])
    check("within 1.5 AUC points" in R.mac["\\vSentFidelityAll"], "T1: every rule-8 sentence in \\vSentFidelityAll")
    check(R.mac["\\vSentProtocol"].startswith("Rule 15 (secondary analysis 33)") and "registered by description" in R.mac["\\vSentProtocol"],
          "T1: rule 15 without the T2 record renders the pending wording")
    check("registered by description" in R.mac["\\vSentCensus"] and R.mac["\\vSentNegNew"].startswith("Secondary analysis 27"), "T1: T2 counts pending")
    check(R.mac["\\vSPGMedianNips"] == "--" and R.mac["\\vSPGMedianAssistSeventeen"].startswith("+"),
          "T1: S-PG median only where the registered code writes it (ASSISTments 2017)")
    check(R.mac["\\vCutNew"] == "\\textminus{}0.35 to +2.40, with 30 of 50 gaps positive", "T1: run B at q = 0.5 and 0.9", R.mac["\\vCutNew"])
    check(R.mac["\\vJunyiFirst"] == "+1.00 [+0.20, +1.80] to +3.00 [+2.20, +3.80]", "T1: Junyi first attempts, lowest and highest "
          "gap with intervals, the cell below the 2,000/50 rule left out", R.mac["\\vJunyiFirst"])
    check(R.mac["\\vHOnePasses"] == "5, 5, 5, 5 and 5" and R.mac["\\vManifestSha"] == S5["meta"]["manifest_sha256"][:12], "T1: H1 passes, manifest")
    check(R.mac["\\vSentVersions"].startswith("For every hypothesis"), "T1: no version disagrees")
    neutral = [(k, v["value"]) for k, v in R.log.items() if v["templates"] and all(T[t]["status"] in ("neutral", "format") for t in v["templates"])]
    fbr = [(k, w) for k, v in neutral for w in FORBIDDEN if w in v.lower()]
    check(not fbr, "T1: no rendered neutral text uses a forbidden phrasing", fbr)
if "T2" in RESULTS:
    R, gmac, S5, D = RESULTS["T2"]
    num = (WD / "T2" / "out" / "numbers_v2.tex").read_text(encoding="utf-8")
    check(S5["title"]["label"] == "T2" and "\\newcommand{\\vTitleLabel}{T2}" in num and
          "Random Learner Splits versus Cut-off Training" in num, "T2: title label and title T2 in numbers_v2.tex")
    check(R.mac["\\vLeadKey"] == "lead_full_period" and R.mac["\\vSentLead"].startswith("Lead: full-period gap first") and "3 of 8" in R.mac["\\vSentLead"],
          "T2: full-period lead, 3 of 8 benchmarks", R.mac["\\vSentLead"])
    check("(undetermined: the lower end at most 0)" in R.mac["\\vSentHeadlineSG"] and "[\\textminus{}0.40," in R.mac["\\vSentHeadlineSG"],
          "T2: rule 2 observed S-G with its interval", R.mac["\\vSentHeadlineSG"])
    check("undetermined: the lower end at most 0" in R.mac["\\vSentHeadlineSPG"], "T2: rule 2 observed S-PG")
    check("undetermined: the lower end at most 0" in R.mac["\\vSentHeadlineWeek"], "T2: observed first-week sentence", R.mac["\\vSentHeadlineWeek"])
if "H6FAIL" in RESULTS:
    R, gmac, S5, D = RESULTS["H6FAIL"]
    check(R.mac["\\vSentHSix"].startswith("H6 does not hold; the number of published-model pairs that flip in the census"),
          "H6 failing: the registered census-pending sentence", R.mac["\\vSentHSix"])
    check(R.mac["\\vHSixQdktbRule"] == "does not pass" and R.mac["\\vHSixQdktRule"] == "passes", "H6 failing: rule column")

# ----------------------------------------------------------------------------------------------- 4. must stop
if "T1" in RESULTS:
    rcp = WD / "T1" / "render_config.json"
    rc0 = json.loads(rcp.read_text(encoding="utf-8"))

    def with_cfg(mut, name, code="MISSING_REQUIRED"):
        rc = copy.deepcopy(rc0)
        mut(rc)
        p = WD / "T1" / "rc_x.json"
        write(p, rc)
        check(stops(lambda: RV.render(RV.load(p), WD / "T1" / "out_x"), code), name)
    for k in ("verdicts_json", "verdicts_config", "facts"):
        with_cfg(lambda rc, k=k: rc.pop(k), f"render configuration without {k}: stop")
    with_cfg(lambda rc: rc.update(facts="no_such.json"), "a named input that does not exist: stop")
    with_cfg(lambda rc: rc["run_b"].pop("90"), "run B at q = 0.9 left out: stop")
    with_cfg(lambda rc: rc.pop("run_b"), "run B left out: stop")
    with_cfg(lambda rc: rc.pop("run_c_junyi"), "run C (first attempts on Junyi 2015) left out: stop")
    with_cfg(lambda rc: rc["run_c_junyi"].pop("all"), "run C all-seed left out: stop")
    with_cfg(lambda rc: rc.update(run_b={"50": rc["run_b"]["50"], "90": rc["run_b"]["50"]}), "run B q = 0.5 output given as q = 0.9: stop",
             "SCHEMA")
    hp = Path(rc0["run_b"]["50"] + ".header.json")
    keep = hp.read_bytes()
    hp.unlink()
    with_cfg(lambda rc: None, "run B output without its launcher header sidecar: stop")
    hp.write_bytes(keep)
    f = json.loads((WD / "T1" / "facts.json").read_text(encoding="utf-8"))
    for k in RV.FACT_KEYS:
        g = dict(f)
        g.pop(k)
        write(WD / "T1" / f"facts_{k}.json", g)
        with_cfg(lambda rc, k=k: rc.update(facts=f"facts_{k}.json"), f"facts without {k}: stop")
    g = copy.deepcopy(f)
    g["inv_new"]["all_pass"] = False
    write(WD / "T1" / "facts_inv.json", g)
    with_cfg(lambda rc: rc.update(facts="facts_inv.json"), "invariant checks on the new arms not all passing: stop")
    g = copy.deepcopy(f)
    g["data_rows"]["slepemapy"].pop("T")
    write(WD / "T1" / "facts_row.json", g)
    with_cfg(lambda rc: rc.update(facts="facts_row.json"), "a tab:data row without T: stop")
    # verdicts.json that does not belong to its inputs
    s5 = json.loads((WD / "T1" / "verdicts.json").read_text(encoding="utf-8"))
    t = copy.deepcopy(s5)
    t["meta"]["inputs"][0]["sha256"] = "0" * 64
    write(WD / "T1" / "verdicts_x.json", t)
    with_cfg(lambda rc: rc.update(verdicts_json="verdicts_x.json"), "verdicts.json read from other input bytes: stop", "SCHEMA")
    t = copy.deepcopy(s5)
    t["sentences"] = [x for x in t["sentences"] if x["rule"] != 3]
    write(WD / "T1" / "verdicts_y.json", t)
    with_cfg(lambda rc: rc.update(verdicts_json="verdicts_y.json"), "verdicts.json sentences not those of text_rules: stop", "SCHEMA")
    t = copy.deepcopy(s5)
    t["meta"]["script_sha256"] = "1" * 64
    write(WD / "T1" / "verdicts_z.json", t)
    with_cfg(lambda rc: rc.update(verdicts_json="verdicts_z.json"), "verdicts.json of another verdicts.py: stop", "SCHEMA")

    # inputs that the rules need, absent from the records: verdicts.py is rebuilt on the reduced outputs; the stop may
    # come from verdicts.py itself (an input it requires) or from render_v2.py (an input only the text needs)
    def drop_case(name, pred, who="render_v2"):
        def mut(get, cfg):
            for f in cfg["records"]:
                d = get(f)
                d["records"] = [x for x in d["records"] if not pred(x)]
        rcp, S5 = build_case(name, mut)
        if rcp is None:
            check(who == "verdicts" and str(S5).startswith("V24-STOP"), f"{name}: verdicts.py stops ({str(S5)[:90]})", str(S5))
            return
        check(who == "render_v2" and stops(lambda: RV.render(RV.load(rcp), WD / name / "out"), "MISSING_REQUIRED"),
              f"{name}: render_v2.py stops")
    drop_case("x_rule10", lambda x: x["stat_id"] == "v24.rule10:rg_unseen_minus_fam")
    drop_case("x_d0", lambda x: x["stat_id"] in ("v24.h4:D0", "v24.h4:D100", "v24.h4:U"))
    drop_case("x_cell", lambda x: x["stat_id"] == "v24.headline_sg" and x["benchmark"] == "ednet" and x["models"] == ["sakt"]
              and x["version"] == "fold_paired")
    drop_case("x_lead", lambda x: x["stat_id"] == "v24.lead:median" and x["benchmark"] == "slepemapy" and x["version"] == "registered",
              who="verdicts")
    drop_case("x_h5other", lambda x: x["stat_id"] == "v24.h5" and x["benchmark"] != "assist2017" and x["version"] == "registered")
    drop_case("x_spgmedian", lambda x: x["stat_id"] == "v24.headline_spg:median")
    drop_case("x_e18", lambda x: x["stat_id"] == "v24.e18:exposure", who="render_v2")

if a.emit:
    for name in RESULTS:
        dst = Path(a.emit) / name
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(WD / name / "out", dst)
    print(f"rendered files copied to {a.emit}")
print(f"test_render_v2: {N_OK[0]} checks passed, {len(FAIL)} failed  (work dir {WD})")
if not a.work:
    shutil.rmtree(WD, ignore_errors=True)
sys.exit(1 if FAIL else 0)
