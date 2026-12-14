"""Rendering of the registered v2 outputs into the LaTeX of the manuscript (Paper 1, v2). It decides nothing: every
verdict, count, selected sentence and interval comes from verdicts.json (S5, analysis/verdicts.py) or from the S4 records
and run outputs that verdicts.py read; every word comes from registration/sentence_templates_v24.tsv (key, template,
source, status). Display rules: points with paper/gen_tables_v2.fmt_points (section 6.11, l.385), shares with
gen_tables_v2.fmt_share, intervals as "point [lower, upper]", ranges as "lo to hi" (rule 2, an observed range).

python -I analysis/render_v2.py <render_config.json> <out_dir>

render_config.json (paths relative to the file):
  verdicts_json     verdicts.json written by analysis/verdicts.py
  verdicts_config   the configuration verdicts.py read; it is read again with verdicts.load_inputs, and the files and
                    SHA-256 it reads must equal meta.inputs of verdicts.json (otherwise V24-STOP SCHEMA)
  facts             release facts of the registration (second receipt, manifest push, first reading, invariant checks
                    on the new arms, the two new rows of tab:data, the post-cut-off span); see FACT_KEYS
  run_b             {"50": run B_s0_q50 output, "90": run B_s0_q90 output} (run A shape; \\vCutNew)
  run_c_junyi       {"s0": run C_s0_junyi2015 output, "all": run C_all_junyi2015 output} (FIRST_ATTEMPT=1, section 10.4;
                    \\vJunyiFirst)
  The run outputs (run_b, run_c_junyi) must carry the launcher's header sidecar, as verdicts.py requires of its
  own inputs (verdicts.check_identity).
  table63           optional, passed to gen_tables_v2 (appendix copy of Table 6.3)
Writes <out_dir>/numbers_v2.tex (the macros of gen_tables_v2.py, byte for byte, then every rendered macro),
tables_v2.tex (gen_tables_v2.py) and render_v2_log.json (each macro with its template keys and sources). The rows of
Tables 3 and 4 are the macros \\vTabGapRows and \\vTabRankRows of numbers_v2.tex. Any input it needs that is absent
stops the run (V24-STOP MISSING_REQUIRED); it never fills a value it cannot read.
"""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "paper"))
import gen_tables_v2 as GT      # noqa: E402
import text_rules as TR         # noqa: E402
import v24_schema as SC         # noqa: E402
import verdicts as V            # noqa: E402

TEMPLATES_TSV = ROOT / "registration" / "sentence_templates_v24.tsv"
TEMPLATE_COLUMNS = ("key", "template", "source", "status")
TEMPLATE_STATUS = ("verbatim", "text_rules", "neutral", "format")

# ----------------------------------------------------------------------------------------------- display names
BENCH_FULL = {"assist2017": "ASSISTments 2017", "nips_task34": "NeurIPS 2020 tasks 3--4", "assist2009": "ASSISTments 2009",
              "ednet": "EdNet", "algebra2005": "Algebra 2005", "bridge2algebra2006": "Bridge to Algebra 2006",
              "assist2012": "ASSISTments 2012", "xes3g5m": "XES3G5M", "junyi2015": "Junyi 2015", "slepemapy": "Slepemapy"}
# rows of Table 3 (tab:gapv2) in the order of main.tex, with its row labels
TAB3_SG_ROWS = (("assist2017", "AS2017"), ("nips_task34", "NIPS34"), ("assist2009", "AS2009"), ("ednet", "EdNet"),
                ("algebra2005", "Algebra05"), ("assist2012", "AS2012"), ("bridge2algebra2006", "Bridge06"),
                ("xes3g5m", "XES3G5M"), ("junyi2015", "Junyi15"), ("slepemapy", "Slepemapy"))
TAB3_SPG_ROWS = TAB3_SG_ROWS[:5]
TAB3_MODELS = ("dkt", "sakt", "akt", "simplekt", "sparsekt", "dtransformer")     # columns of Table 3
MODEL_NAME = {"ours": "the probe", "akt": "AKT", "simplekt": "simpleKT", "sparsekt": "sparseKT", "qdkt": "base qDKT",
              "dkt": "DKT", "sakt": "SAKT", "dtransformer": "DTransformer", "qdktb": "qdktb", "cokt": "the CoKT-style model",
              "bestlrplus": "Best-LR+"}
MODEL_MACRO = {m: m.capitalize() for m in MODEL_NAME}
VERSION_NAME = {"fold_paired": "fold-paired", "learners_only": "learners-only", "common_seed": "common-seed",
                "balanced": "balanced", "v2": "Addendum v2 interval", "fold_paired_s0": "seed-0 fold-paired",
                "fold_paired_v23stream": "v2.3c fold-stream", "shared_s": "shared-S", "shared_folds": "shared-fold",
                "renorm": "renormalised", "shared_items": "learner $\\times$ item", "wording_v2": "Addendum v2 wording",
                "shared_fold": "shared fold draw", "all_seed": "all-seed"}
H6_PAIR_MACRO = {"bestlrplus-qdkt": "Qdkt", "bestlrplus-qdktb": "Qdktb"}
# T2 items (registration/v24_t2_items.tsv; Addendum v2.4 section 7) and the X readings (Addendum v2.3; tier T2)
PENDING = {
    "\\vSentXOne": ("pending_sentence", {"what": "X1 (Addendum v2.3, section 3.5)"}),
    "\\vSentXTwo": ("pending_sentence", {"what": "X2 (Addendum v2.3, section 4.4)"}),
    "\\vSentXFour": ("pending_sentence", {"what": "X4 (Addendum v2.3, section 6.4)"}),
    "\\vSentXSix": ("pending_sentence", {"what": "X6 (Addendum v2.3, section 8.5)"}),
    "\\vNegNew": ("pending_count", {"item": "secondary analysis 27 (rule 13)"}),
    "\\vSentNegNew": ("pending_sentence", {"what": "Secondary analysis 27 (rule 13)"}),
    "\\vBlrSettings": ("pending_phrase", {"item": "secondary analysis 15"}),
    "\\vSentClosure": ("pending_phrase", {"item": "rule 5"}),
}
FACT_KEYS = ("second_receipt", "manifest_push", "first_reading", "inv_new", "data_rows", "span_months")
# the gap macros of the manuscript (results_gaps.tex) that this script does not write (none); \vCell is replaced by one
# macro per cell (\vCellSG<Bench><Model>, \vCellSPG<Bench><Model>) in \vTabGapRows
NOT_RENDERED = {}


def stop(code, msg):
    SC.stop(code, "render_v2: " + msg)


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ----------------------------------------------------------------------------------------------- templates
def load_templates(path=TEMPLATES_TSV):
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        if tuple(rd.fieldnames or ()) != TEMPLATE_COLUMNS:
            stop("SCHEMA", f"{path}: columns must be {TEMPLATE_COLUMNS}")
        out = {}
        for r in rd:
            if r["key"] in out or r["status"] not in TEMPLATE_STATUS:
                stop("SCHEMA", f"{path}: duplicate key or bad status in row {r['key']!r}")
            out[r["key"]] = r
    return out


class Renderer:
    def __init__(self, templates):
        self.T = templates
        self.mac, self.log = {}, {}

    def fill(self, key, **params):
        if key not in self.T:
            stop("SCHEMA", f"no template {key!r} in {TEMPLATES_TSV.name}")
        try:
            return self.T[key]["template"].format(**params)
        except (KeyError, IndexError) as e:
            stop("SCHEMA", f"template {key!r} needs parameter {e}")

    def sentence(self, key, **params):
        s = self.fill(key, **params)
        # a sentence that opens with a display name keeps its case ("sparseKT", "qdktb"); only "the probe" and "the
        # CoKT-style model" are capitalised
        return "The " + s[4:] if s.startswith("the ") else s

    def put(self, name, value, keys=(), sources=()):
        if not SC.MACRO_RE.match(name):
            stop("SCHEMA", f"macro name {name!r} does not match MACRO_RE")
        if name in self.mac:
            stop("SCHEMA", f"macro {name} rendered twice")
        if "\\_" not in value and "_" in value and name != "\\vLeadKey":
            stop("SCHEMA", f"{name}: raw underscore in {value!r} (a code name reached the text)")
        self.mac[name] = value
        self.log[name] = {"value": value, "templates": list(keys), "sources": list(sources)}


# ----------------------------------------------------------------------------------------------- formatting
def fp(x):
    """points (gen_tables_v2.fmt_points); None -> '--'"""
    return GT.fmt_points(x)


def fabs(x):
    return "--" if x is None else GT.fmt_points(abs(x)).lstrip("+")


def fint(n):
    return f"{int(n):,}".replace(",", "{,}")


def join_and(xs):
    xs = list(xs)
    if not xs:
        return "none"
    return xs[0] if len(xs) == 1 else ", ".join(xs[:-1]) + " and " + xs[-1]


def bname(b):
    if b not in BENCH_FULL:
        stop("SCHEMA", f"unknown benchmark {b!r}")
    return BENCH_FULL[b]


def mname(m):
    m = V.alias(m)
    if m not in MODEL_NAME:
        stop("SCHEMA", f"unknown model {m!r}")
    return MODEL_NAME[m]


def finite(x):
    return V.finite(x)


# ----------------------------------------------------------------------------------------------- inputs
def _comparable(e):
    """a sentence entry for the comparison with select_all: text_rules.version_disagreement joins the version names in
    the order of the S5 'versions' dict, which verdicts.json stores with sorted keys, so 'others' is compared as a set"""
    if e.get("key") != "versions_disagree":
        return e
    e = json.loads(json.dumps(e))
    o = e["params"]["others"]
    body, _, tail = o[len("the "):].rpartition(" version") if o.startswith("the ") else ("", "", o)
    e["params"]["others"] = [sorted(body.replace(" and ", ", ").split(", ")), tail]
    return e


def load(cfg_path):
    cfg_path = Path(cfg_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    base = cfg_path.resolve().parent

    def path(k, required=True):
        v = cfg.get(k)
        if not v:
            if required:
                stop("MISSING_REQUIRED", f"render configuration lacks {k!r}")
            return None
        p = Path(v) if Path(v).is_absolute() else base / v
        if not p.exists():
            stop("MISSING_REQUIRED", f"{k}: {p} does not exist")
        return p
    S5p, Vcfg, Fp = path("verdicts_json"), path("verdicts_config"), path("facts")
    S5 = json.loads(S5p.read_text(encoding="utf-8"))
    if S5.get("schema") != "S5/1":
        stop("SCHEMA", f"{S5p}: not an S5 file")
    inp, meta = V.load_inputs(Vcfg)
    m5 = S5.get("meta") or {}
    if m5.get("inputs") != meta["inputs"]:
        stop("SCHEMA", "the files that verdicts.py read (verdicts_config) are not those of verdicts.json meta.inputs "
                       "(paths or SHA-256 differ)")
    for k in ("script_sha256", "params_sha256", "manifest_sha256"):
        if m5.get(k) != meta[k]:
            stop("SCHEMA", f"verdicts.json meta.{k} {m5.get(k)} differs from the current {meta[k]}")
    inp = V.prepare(inp)
    # the sentences of verdicts.json must be those that text_rules selects from these inputs and this S5
    again = json.loads(SC.dumps(TR.select_all(inp, S5)))
    if [_comparable(x) for x in again] != [_comparable(x) for x in S5.get("sentences") or []]:
        stop("SCHEMA", "verdicts.json sentences differ from text_rules.select_all on the same inputs")
    facts = json.loads(Fp.read_text(encoding="utf-8"))
    miss = [k for k in FACT_KEYS if k not in facts]
    if miss:
        stop("MISSING_REQUIRED", f"facts lack {miss}")
    # run outputs that verdicts.py does not read: identified like verdicts' own inputs (verdicts.check_identity: the
    # launcher's header sidecar names the registered run, hashes to the file, comes from the manifest that verdicts.py
    # read, and the file is one of that run's registered outputs in registration/v24_runs.tsv)
    vcfg = json.loads(Vcfg.read_text(encoding="utf-8"))
    runs, _ = V.load_runs_table(vcfg, Vcfg.resolve().parent)
    man_sha, seen = meta["manifest_sha256"], []
    src = {"verdicts_json": {"path": str(S5p), "sha256": sha256(S5p)}, "facts": {"path": str(Fp), "sha256": sha256(Fp)}}

    def run_output(p, run_id, role):
        V.check_identity(p, run_id, role, runs, man_sha, seen)
        src[role] = {"path": str(p), "sha256": sha256(p), "run_id": run_id}
        return json.loads(p.read_text(encoding="utf-8"))
    runb = {}
    for q, f in (cfg.get("run_b") or {}).items():
        p = Path(f) if Path(f).is_absolute() else base / f
        if not p.exists():
            stop("MISSING_REQUIRED", f"run_b {q}: {p} does not exist")
        runb[V.q2(q)] = V.read_v22_run_a([run_output(p, f"B_s0_q{V.q2(q)}", f"run_b.{V.q2(q)}")])
    runc = {}
    for ss, f in (cfg.get("run_c_junyi") or {}).items():
        p = Path(f) if Path(f).is_absolute() else base / f
        if ss not in ("s0", "all") or not p.exists():
            stop("MISSING_REQUIRED", f"run_c_junyi {ss}: {p} does not exist or is not s0/all")
        runc[ss] = V.clean(run_output(p, f"C_{ss}_junyi2015", f"run_c_junyi.{ss}"))
    t63 = path("table63", required=False)
    return {"S5": S5, "inp": inp, "facts": facts, "run_b": runb, "run_c_junyi": runc,
            "table63": t63, "sources": src}


# ----------------------------------------------------------------------------------------------- sentences of S5
def sentences(S5, rule=None, keys=None):
    return [s for s in S5["sentences"] if (rule is None or s["rule"] == rule) and (keys is None or s["key"] in keys)]


def one(S5, rule, keys, what):
    ss = sentences(S5, rule, keys)
    if len(ss) != 1:
        stop("MISSING_REQUIRED", f"{what}: verdicts.json has {len(ss)} sentences of rule {rule} with keys {sorted(keys)}")
    return ss[0]


def pci(point, ci, R):
    if point is None:
        return "--"
    ci = ci or [None, None]
    return R.fill("fmt.point_ci", point=fp(point), lower=fp(ci[0]), upper=fp(ci[1]))


def rng(vals, R):
    v = [x for x in vals if finite(x)]
    return R.fill("fmt.range", lo=fp(min(v)), hi=fp(max(v))) if v else "--"


def render_entry(e, R):
    """one S5 sentence entry -> TeX, with display names and gen_tables_v2 number formats"""
    k, p = e["key"], e["params"]
    if k == "lead_none":
        return R.sentence(k)
    if k in ("lead_first_week", "lead_full_period"):
        unc = sorted(p.get("uncertain") or [])
        return R.sentence(k, k=p["k"], N=p["N"], kpu=p["kpu"], uncertain_names=join_and([bname(b) for b in unc]))
    pv = {"point": fp(p.get("point")), "lower": fp(p.get("lower")), "upper": fp(p.get("upper"))}
    if k in ("headline_directional", "headline_observed"):
        return R.sentence(k, named=bname(p["named"]), lo=fp(p.get("lo")), hi=fp(p.get("hi")), **pv)
    if k in ("headline_blr_directional", "headline_blr_observed"):
        return R.sentence(k, named=bname(p["named"]), lo=fp(p.get("lo")), hi=fp(p.get("hi")), backoff=p.get("backoff") or "", **pv)
    if k in ("headline_spg_directional", "headline_spg_observed"):
        return R.sentence(k, named=bname(p["named"]), models="--" if p.get("models") is None else str(p["models"]), **pv)
    if k.startswith("h4_d0_") or k.startswith("h4_d100_"):
        return R.sentence(k, model=mname(p["model"]), benchmark=bname(p["benchmark"]), point=fp(p.get("point")),
                          lower=fp(p.get("lower")), upper=fp(p.get("upper")))
    if k == "h4_count":
        return R.sentence(k, k=p["k"], n=p["n"])
    if k == "h4_general":
        return R.sentence(k, k=p["k"])
    if k == "h4_named":
        ms = [] if p["models"] in ("", "none") else p["models"].split(", ")
        return R.sentence(k, models=join_and([mname(m) for m in ms]))
    if k in ("h4_contribution", "h4_contribution_not_written"):
        return R.sentence(k, model=mname(p["model"]), benchmark=bname(p["benchmark"]))
    if k == "h6_pairs":
        return R.sentence(k, pairs=p["pairs"])
    if k in ("h6_census", "census_descriptive"):
        return R.sentence(k, k=p["k"], n=p.get("n"))
    if k in ("h6_not_evaluable", "h6_census_pending", "presentation_not_verified", "leader_changes", "all_positive",
             "deployment_none", "protocol_depends", "estimand"):
        return R.sentence(k)
    if k == "h6_fold_qualifier":
        a, b = p["pair"].split("-")
        return R.sentence(k, pair=R.fill("fmt.pair", model=mname(b)) if a == "bestlrplus" else stop("SCHEMA", p["pair"]))
    if k == "pairs_reversed":
        return R.sentence(k, n=p["n"], s=p["s"])
    if k == "not_all_positive":
        return R.sentence(k, other_side=p["other_side"], containing=p["containing"], missing=p["missing"],
                          conflict=p["conflict"])
    if k == "conflict_of_direction":
        m, b = p["cell"].split("|")
        return R.sentence(k, cell=R.fill("fmt.model_on_benchmark", model=mname(m), benchmark=bname(b)))
    if k in ("fidelity_low", "fidelity_high", "fidelity_within"):
        return R.sentence(k, model=mname(p["model"]), benchmark=bname(p["benchmark"]), diff=fp(p["diff"]),
                          source=GT.tex_escape(p["source"]))
    if k == "fidelity_depends":
        return R.sentence(k, model=mname(p["model"]), benchmark=bname(p["benchmark"]))
    if k == "rg_unseen_cells":
        cells = [R.fill("fmt.model_on_benchmark", model=mname(c.split("|")[0]), benchmark=bname(c.split("|")[1]))
                 for c in p.get("passing") or []]
        return R.sentence(k, k=p["k"], n=p["n"], cells="; ".join(cells) or "none")
    if k == "deployment":
        names = []
        for x in p["names"].split(", "):
            b, q = x.split(" q=")
            names.append(R.fill("fmt.deployment_name", benchmark=bname(b), q=f"{int(q) / 100:g}"))
        return R.sentence(k, k=p["k"], n=p["n"], names=", ".join(names))
    if k == "protocol_margins":
        return R.sentence(k, x=fabs(p.get("x")), k=p.get("k"), n=p.get("n"))
    if k == "exposure":
        sh = {x: GT.fmt_share(p.get(x)) for x in ("before", "between", "at", "after")}
        return R.sentence(k, benchmark=bname(p["benchmark"]), **sh)
    if k == "versions_disagree":
        return R.sentence(k, hyp=p["hyp"], verdict_word=p["verdict_word"], others=versions_others(p["others"]))
    stop("SCHEMA", f"no renderer for sentence key {k!r}")


def versions_others(s):
    """text_rules.version_disagreement 'others' ("the a, b and c versions do not hold") with display names"""
    for tail in (" versions do not hold", " version does not hold", " versions hold", " version holds"):
        if s.startswith("the ") and s.endswith(tail):
            body = s[len("the "):-len(tail)]
            names = body.replace(" and ", ", ").split(", ")
            if any(n not in VERSION_NAME for n in names):
                stop("SCHEMA", f"unknown version name in {s!r}")
            return "the " + join_and([VERSION_NAME[n] for n in names]) + tail
    stop("SCHEMA", f"cannot read the versions sentence {s!r}")


# ----------------------------------------------------------------------------------------------- the macros
def lead_voting(b):
    def voting(r):
        ex = r.get("extra") or {}
        return ex.get("votes_in_rule_1", True) is True and (b != "nips_task34" or ex.get("windows_scope") == "pre_closure")
    return voting


def rule_sentences(D, R):
    S5, inp = D["S5"], D["inp"]
    L = inp["params"]["lists"]
    idx = inp["rec_idx"]
    # rule 1
    s1 = one(S5, 1, {"lead_first_week", "lead_full_period", "lead_none"}, "rule 1")
    R.put("\\vLeadKey", s1["key"], [], ["S5 sentences rule 1"])
    R.put("\\vSentLead", render_entry(s1, R), [s1["key"]], ["S5 sentences rule 1"])
    # rule 2: S-G and S-PG
    sg = one(S5, 2, {"headline_directional", "headline_observed"}, "rule 2 S-G")
    R.put("\\vSentHeadlineSG", render_entry(sg, R), [sg["key"]], ["S5 sentences rule 2"])
    spg = one(S5, 2, {"headline_spg_directional", "headline_spg_observed"}, "rule 2 S-PG")
    R.put("\\vSentHeadlineSPG", render_entry(spg, R), [spg["key"]], ["S5 sentences rule 2"])
    blr = one(S5, 2, {"headline_blr_directional", "headline_blr_observed"}, "rule 2 with Best-LR+")
    R.put("\\vSentHeadlineBlr", render_entry(blr, R), [blr["key"]], ["S5 sentences rule 2 (Best-LR+ by design, D-65)"])
    # short form for the abstract and the conclusion (l.433 "reported as well"): the sentence text_rules selects with key
    # headline_blr_short when it writes one, otherwise the same parameters as the full Best-LR+ sentence
    bs = sentences(S5, 2, {"headline_blr_short"})
    pb = (bs[0] if bs else blr)["params"]
    R.put("\\vSentHeadlineBlrShort", R.fill("headline_blr_short", **{k: (pb.get(k) if isinstance(pb.get(k), str) else fp(pb.get(k)))
                                                                for k in ("point", "lower", "upper")}, backoff=pb.get("backoff") or ""), ["headline_blr_short"],
          ["S5 sentences rule 2" + ("" if bs else " (parameters of " + blr["key"] + ")")])
    # rule 2: first-week numbers (v24.lead:median of h5_pool.py --lead, the voting record of rule 1)
    named = L["named_benchmark"]
    Nb = sorted(TR.lead_benchmarks(inp.get("table_6_3") or []))
    pts, keys = [], []
    for b in Nb:
        r = V.find_record(idx, "v24.lead:median", b, list(L["headline_models"]), "registered", "mixed", q=None,
                          where=lead_voting(b))
        if r is None:
            stop("MISSING_REQUIRED", f"rule 2 first week: no v24.lead:median record (registered) for {b}")
        if r["evaluable"] and finite(r["point"]):
            pts.append(r["point"])
            keys.append(r["record_key"])
    lohi = {"lo": fp(min(pts)) if pts else "--", "hi": fp(max(pts)) if pts else "--"}
    wk = None
    if named in Nb:
        wk = V.find_record(idx, "v24.lead:median", named, list(L["headline_models"]), "fold_paired", "mixed", q=None,
                           where=lead_voting(named))
        if wk is None:
            stop("MISSING_REQUIRED", f"rule 2 first week: no v24.lead:median record (fold_paired) for {named}")
    ok = bool(wk and wk["evaluable"] and finite(wk["point"]) and V.ci_ok(wk["ci"]))
    key = "week_directional" if (ok and wk["point"] > 0 and wk["ci"][0] > 0) else "week_observed"
    txt = R.sentence(key, named=bname(named), point=fp(wk["point"]) if ok else "--", lower=fp(wk["ci"][0]) if ok else "--",
                     upper=fp(wk["ci"][1]) if ok else "--", **lohi)
    R.put("\\vSentHeadlineWeek", txt, [key], ([wk["record_key"]] if wk else []) + keys)
    # rule 10
    h3 = one(S5, 10, {"h3_count"}, "rule 10 h3_count")
    R.put("\\vSentHThreeRest", R.fill("h3_count.rest", sg=h3["params"]["sg"], grs=h3["params"]["grs"]), ["h3_count.rest"],
          ["S5 sentences rule 10"])
    rg = sentences(S5, 10, {"rg_unseen_cells"})
    if rg:
        R.put("\\vSentHThreeRG", render_entry(rg[0], R), ["rg_unseen_cells"], ["S5 sentences rule 10"])
    elif any(r["stat_id"] == "v24.rule10:rg_unseen_minus_fam" for r in inp["records"]):
        # select_all leaves the sentence out when no H3 cell has an evaluable record: k = n = 0
        R.put("\\vSentHThreeRG", R.sentence("rg_unseen_cells", k=0, n=0, cells="none"), ["rg_unseen_cells"],
              ["v24.rule10:rg_unseen_minus_fam records, none evaluable"])
    else:
        stop("MISSING_REQUIRED", "rule 10: no v24.rule10:rg_unseen_minus_fam record (V24_PAIRED --stats rule10)")
    # rule 3
    dirs = sentences(S5, 3, {"h4_d0_unseen", "h4_d0_familiar", "h4_d0_undetermined", "h4_d100_lower", "h4_d100_higher",
                             "h4_d100_undetermined", "h4_contribution", "h4_contribution_not_written"})
    if not any(s["key"].startswith("h4_d0_") for s in dirs):
        stop("MISSING_REQUIRED", "rule 3: verdicts.json has no D0 sentence (no v24.h4:D0 record)")
    R.put("\\vSentHFourDirections", " ".join(render_entry(s, R) for s in dirs), sorted({s["key"] for s in dirs}),
          ["S5 sentences rule 3"])
    c = one(S5, 3, {"h4_count"}, "rule 3 count")
    R.put("\\vSentHFourCount", render_entry(c, R), ["h4_count"], ["S5 sentences rule 3"])
    g = one(S5, 3, {"h4_general", "h4_named"}, "rule 3 general")
    R.put("\\vSentHFourGeneral", render_entry(g, R), [g["key"]], ["S5 sentences rule 3"])
    # rule 4
    s4 = sentences(S5, 4)
    if not s4:
        stop("MISSING_REQUIRED", "rule 4: no sentence in verdicts.json")
    R.put("\\vSentHSix", " ".join(render_entry(s, R) for s in s4), [s["key"] for s in s4], ["S5 sentences rule 4"])
    # rule 7
    s7 = sentences(S5, 7)
    if not s7:
        stop("MISSING_REQUIRED", "rule 7: no sentence in verdicts.json")
    R.put("\\vSentClustered", " ".join(render_entry(s, R) for s in s7), [s["key"] for s in s7], ["S5 sentences rule 7"])
    # rule 14
    dep = one(S5, 14, {"deployment", "deployment_none"}, "rule 14 deployment")
    R.put("\\vSentDeployment", render_entry(dep, R), [dep["key"]], ["S5 sentences rule 14"])
    pres = sentences(S5, 14, {"presentation_not_verified"})
    R.put("\\vSentPresentation", render_entry(pres[0], R) if pres else R.sentence("presentation_verified"),
          ["presentation_not_verified" if pres else "presentation_verified"], ["S5 sentences rule 14"])
    # rule 15 (secondary analysis 33 is T2: without its record the sentence is the registered pending wording)
    s15 = sentences(S5, 15)
    if s15:
        R.put("\\vSentProtocol", render_entry(s15[0], R), [s15[0]["key"]], ["S5 sentences rule 15"])
    else:
        R.put("\\vSentProtocol", R.sentence("pending_sentence", what="Rule 15 (secondary analysis 33)"),
              ["pending_sentence"], ["registration/v24_t2_items.tsv: secondary 33"])
    # rule 17
    ex = sentences(S5, 17, {"exposure"})
    if not ex:
        stop("MISSING_REQUIRED", "rule 17: no exposure sentence in verdicts.json (the E18 records, "
                                 "registration/e18/e18_exposure_records.json, are not among the records verdicts.py read)")
    R.put("\\vSentExposure", " ".join(render_entry(s, R) for s in ex), ["exposure"], ["S5 sentences rule 17"])
    # rule 8 (verdicts.py reads run F and the references of section 14, D-64)
    fid = sentences(S5, 8)
    src = "S5 sentences rule 8"
    if not fid:
        stop("MISSING_REQUIRED", "rule 8: verdicts.json has no fidelity sentence (run F)")
    marks = [s for s in fid if s["key"] in ("fidelity_low", "fidelity_high", "fidelity_depends")]
    n_cmp = len({(s["params"]["model"], s["params"]["benchmark"]) for s in fid})
    R.put("\\vSentFidelity", " ".join(render_entry(s, R) for s in marks) if marks else R.sentence("fidelity_none", n=n_cmp),
          sorted({s["key"] for s in marks}) or ["fidelity_none"], [src])
    R.put("\\vSentFidelityAll", " ".join(render_entry(s, R) for s in fid), sorted({s["key"] for s in fid}), [src])
    # versions that disagree (l.423)
    vd = sentences(S5, None, {"versions_disagree"})
    R.put("\\vSentVersions", " ".join(render_entry(s, R) for s in vd) if vd else R.sentence("versions_none"),
          ["versions_disagree" if vd else "versions_none"], ["S5 sentences versions_disagree"])
    # census (secondary analysis 34, T2)
    cen = V.find_record(idx, "v24.census", "pooled", list(L["published_implementations"]), "registered")
    if cen and cen["evaluable"] and (cen.get("extra") or {}).get("n_evaluable"):
        # the census record as text_rules.select_all reads it (rule 4): point = pairs that pass, extra.n_evaluable
        n, k = cen["extra"]["n_evaluable"], int(cen["point"])
        R.put("\\vCensus", R.fill("fmt.count_pairs", k=k, n=n), ["fmt.count_pairs"], [cen["record_key"]])
        R.put("\\vSentCensus", R.sentence("census_descriptive", k=k, n=n), ["census_descriptive"], [cen["record_key"]])
    else:
        R.put("\\vCensus", R.fill("pending_count", item="secondary analysis 34"), ["pending_count"],
              ["registration/v24_t2_items.tsv: secondary 34"])
        R.put("\\vSentCensus", R.sentence("pending_sentence", what="The census count (secondary analysis 34)"), ["pending_sentence"],
              ["registration/v24_t2_items.tsv: secondary 34"])
    # T2 items and X readings
    for name, (key, par) in PENDING.items():
        txt = R.sentence(key, **par) if key == "pending_sentence" else R.fill(key, **par)
        R.put(name, txt, [key], ["registration/v24_t2_items.tsv / Addendum v2.3 tier T2"])


def numbers(D, R):
    S5, inp = D["S5"], D["inp"]
    H = S5["hypotheses"]
    L = inp["params"]["lists"]
    idx = inp["rec_idx"]
    ok = lambda c: c["status"] == "ok" and finite(c.get("point"))      # noqa: E731
    # H1
    c1 = H["H1"]["cells"]
    R.put("\\vHOneSPGRange", rng([c["point"] for c in c1 if ok(c)], R), ["fmt.range"], ["S5 H1 cells"])
    per = H["H1"]["counts"]["per_model"]
    R.put("\\vHOnePasses", join_and([str(per[m]["passes"]) for m in L["h1_models"]]), [], ["S5 H1 counts.per_model"])
    # H2
    for b, nm in (("junyi2015", "\\vHTwoJunyi"), ("slepemapy", "\\vHTwoSlep")):
        R.put(nm, rng([c["point"] for c in H["H2"]["cells"] if c["benchmark"] == b and ok(c)], R), ["fmt.range"], ["S5 H2 cells"])
    # H3 by number of R draws, unread subset, D interval
    c3 = H["H3"]["cells"]
    for nd, nm in ((1, "\\vHThreeKOne"), (3, "\\vHThreeKThree")):
        g = [c for c in c3 if len(c.get("rdraws") or []) == nd]
        if not g:
            stop("MISSING_REQUIRED", f"H3: no pair with {nd} R draw(s) in verdicts.json")
        okc = [c for c in g if ok(c)]
        R.put(nm, R.fill("fmt.count", k=sum(1 for c in okc if c["point"] > 0), n=len(okc)), ["fmt.count"], ["S5 H3 cells"])
    us = H["H3"]["unread_subset"]
    R.put("\\vHThreeUnreadK", R.fill("fmt.unread_none") if isinstance(us, str) else R.fill("fmt.count", k=us["k"], n=us["n"]),
          ["fmt.count"], ["S5 H3 unread_subset"])
    dci = [c for c in c3 if ok(c) and V.ci_ok(c.get("ci"))]
    R.put("\\vDci", R.fill("fmt.count_pairs", k=sum(1 for c in dci if c["ci"][0] > 0), n=len(dci)), ["fmt.count_pairs"],
          ["S5 H3 cells (D interval of run A)"])
    # H4
    for b, nm in (("assist2017", "\\vHFourAS"), ("nips_task34", "\\vHFourNIPS")):
        R.put(nm, rng([c["point"] for c in H["H4"]["cells"] if c["benchmark"] == b and ok(c)], R), ["fmt.range"], ["S5 H4 cells"])
    for h, nm in (("H4", "\\vHFourUnreadK"), ("H5", "\\vHFiveUnreadK")):
        us = H[h]["unread_subset"]
        R.put(nm, R.fill("fmt.unread_none") if isinstance(us, str) else R.fill("fmt.count", k=us["pass"], n=us["denominator"]),
              ["fmt.count"], [f"S5 {h} unread_subset"])
    # H5
    R.put("\\vHFiveAS", rng([c["point"] for c in H["H5"]["cells"] if ok(c)], R), ["fmt.range"], ["S5 H5 cells"])
    t63 = inp.get("table_6_3") or []
    others = sorted({r["benchmark"] for r in t63 if r["eligible"] == "yes"} - {L["h5_benchmark"]})
    pts, keys = [], []
    for b in others:
        for m in L["h3_h4_h5_models"]:
            r = V.find_record(idx, "v24.h5", b, [m], "registered", V.seed_set(m), q=None)
            if r is not None and r["evaluable"] and finite(r["point"]):
                pts.append(r["point"])
                keys.append(r["record_key"])
    if others and not keys:
        stop("MISSING_REQUIRED", f"H5 other benchmarks {others}: no evaluable v24.h5 (registered) record")
    R.put("\\vHFiveOther", rng(pts, R), ["fmt.range"], keys)
    # H6
    pairs = H["H6"]["counts"]["pairs"]
    for pk, tag in H6_PAIR_MACRO.items():
        e = pairs.get(pk)
        if e is None:
            stop("MISSING_REQUIRED", f"H6: pair {pk} not in verdicts.json")
        R.put(f"\\vHSix{tag}S", pci(e.get("dS"), e.get("ci_S"), R), ["fmt.point_ci"], ["S5 H6 counts.pairs"])
        R.put(f"\\vHSix{tag}PG", pci(e.get("dPG"), e.get("ci_PG"), R), ["fmt.point_ci"], ["S5 H6 counts.pairs"])
        word = ("fmt.rule.passes" if e["directional"] else "fmt.rule.fails") if e["status"] == "ok" else \
            ("fmt.rule.missing" if e["status"] == "missing" else "fmt.rule.not_evaluable")
        R.put(f"\\vHSix{tag}Rule", R.fill(word), [word], ["S5 H6 counts.pairs"])
    # title: upper ends of the fold-paired headline medians (the records the title rule read)
    byk = {r["record_key"]: r for r in inp["records"]}
    t = S5["title"]
    for b, e in sorted(t["input_records"].items()):
        r = byk.get(e.get("record_key"))
        if r is None:
            stop("MISSING_REQUIRED", f"title: record {e.get('record_key')} of {b} not among the records")
        if r["point"] != t["input"][b]["point"]:
            stop("SCHEMA", f"title: record {r['record_key']} point differs from the title input")
        R.put(f"\\vTitleUpper{GT.BENCH_NAME[b]}", fp((r["ci"] or [None, None])[1]), [], [r["record_key"]])
    # audit hits of H1-H6 families (S12, read disclosures as verdicts counts them)
    # a hit can carry several families ("H1,H3,H4,H5", checks/audit_reads.py): compared as a set (decision log D-66)
    hits = [h for h in inp.get("audit_hits") or [] if V.hit_families(h) & set(SC.HYPOTHESES) and h["disclosure"] in V.READ_DISCLOSURES]
    R.put("\\vAuditHits", R.fill("fmt.audit_hits", k=len(hits), s="" if len(hits) == 1 else "s"), ["fmt.audit_hits"],
          ["audit_hits (verdicts configuration)"])


def table3(D, R):
    """per-model cells of Table 3: S-G from the per-model v24.headline_sg fold-paired records whose median is the
    median column (rule 2: the roster reproduces every median); S-PG from run A s0 std-pgu (seed 0); the S-PG median
    from v24.headline_spg:median where the registered code writes it (ASSISTments 2017), '--' elsewhere"""
    inp = D["inp"]
    idx, comp = inp["rec_idx"], inp.get("comp")
    L = inp["params"]["lists"]
    rows = ["\\multicolumn{8}{@{}l}{S$-$G} \\\\"]
    for b, lab in TAB3_SG_ROWS:
        cells = []
        for m in TAB3_MODELS:
            r = V.find_record(idx, "v24.headline_sg", b, [m], "fold_paired")
            if r is None:
                stop("MISSING_REQUIRED", f"Table 3: no v24.headline_sg fold_paired record for {m}|{b}")
            nm = f"\\vCellSG{GT.BENCH_NAME[b]}{MODEL_MACRO[m]}"
            R.put(nm, fp(r["point"]) if r["evaluable"] else "--", [], [r["record_key"]])
            cells.append(nm)
        bn = GT.BENCH_NAME[b]
        rows.append(f"{lab} & " + " & ".join(cells) + f" & \\vTitlePoint{bn}{{}} [\\vTitleLower{bn}, \\vTitleUpper{bn}] \\\\")
    rows.append("\\midrule\\multicolumn{8}{@{}l}{S$-$PG} \\\\")
    ra = (inp.get("run_a") or {}).get("s0") or {}
    for b, lab in TAB3_SPG_ROWS:
        cells = []
        for m in TAB3_MODELS:
            nm = f"\\vCellSPG{GT.BENCH_NAME[b]}{MODEL_MACRO[m]}"
            done = comp is None or all(comp.cell(m, b, arm)[0] for arm in ("S", "PG"))
            e = ((ra.get(b) or {}).get(m) or {}).get("contrasts", {}).get("std-pgu")
            if not done:
                R.put(nm, "--", [], [f"{m}|{b} S or PG incomplete at V2_FREEZE"])
            elif not e or sorted(e.get("folds") or []) != list(V.FOLDS):
                stop("MISSING_REQUIRED", f"Table 3: run A s0 has no five-fold std-pgu for {m}|{b}, complete at V2_FREEZE")
            else:
                R.put(nm, fp(e["value"]) if finite(e.get("value")) else "--", [], [f"run A s0 {b} {m} std-pgu"])
            cells.append(nm)
        r = V.find_record(idx, "v24.headline_spg:median", b, list(L["headline_models"]), "fold_paired")
        mn = f"\\vSPGMedian{GT.BENCH_NAME[b]}"
        if r is None and b == L["named_benchmark"]:
            stop("MISSING_REQUIRED", f"Table 3: no v24.headline_spg:median record for {b}")
        R.put(mn, pci(r["point"], r["ci"], R) if (r and r["evaluable"]) else "--", ["fmt.point_ci"],
              [r["record_key"]] if r else ["not written by the registered code (paired_v24: ASSISTments 2017 only)"])
        rows.append(f"{lab} & " + " & ".join(cells) + f" & {mn} \\\\")
    return "\n".join(rows) + "\n"


def table4(R):
    rows = []
    for pk, tag in H6_PAIR_MACRO.items():
        rows.append(f"{R.fill('fmt.pair', model=mname(pk.split('-')[1]))} & \\vHSix{tag}S & \\vHSix{tag}PG & \\vHSix{tag}Rule \\\\")
    return "\n".join(rows) + "\n"


def cut_new(D, R):
    """\\vCutNew: the 25 gaps (main25 models x main benchmarks, std-gt, run B seed 0) at q = 0.5 and 0.9"""
    inp, rb = D["inp"], D["run_b"]
    L = inp["params"]["lists"]
    comp = inp.get("comp")
    if sorted(rb) != ["50", "90"]:
        stop("MISSING_REQUIRED", f"run_b must name the outputs at q = 0.5 and 0.9 (got {sorted(rb)})")
    pts = []
    for q in ("50", "90"):
        for b in L["main_benchmarks"]:
            for m in L["main25_models"]:
                done = comp is None or (comp.cell(m, b, "S")[0] and comp.cell(m, b, "G", q)[0])
                if not done:
                    continue
                e = ((rb[q].get(b) or {}).get(m) or {}).get("contrasts", {}).get("std-gt")
                if not e or sorted(e.get("folds") or []) != list(V.FOLDS):
                    stop("MISSING_REQUIRED", f"run B q={q}: no five-fold std-gt for {m}|{b}, complete at V2_FREEZE")
                if finite(e.get("value")):
                    pts.append(e["value"])
    R.put("\\vCutNew", R.fill("fmt.cut_new", lo=fp(min(pts)) if pts else "--", hi=fp(max(pts)) if pts else "--",
                              k=sum(1 for x in pts if x > 0), n=len(pts)), ["fmt.cut_new"], ["run B q=0.5, 0.9 (std-gt)"])


JUNYI_FIRST = "first event of the learner on the item"     # p1_rank_horizon.py FIRST_ATTEMPT=1 (section 10.4)


def junyi_first(D, R):
    """\\vJunyiFirst: S-G on learner-level first attempts on Junyi 2015 (section 10.4) for the probe and every sequence
    model with S and G (the H2 roster), from run C (s0 for the new models, all for the probe and the original four,
    section 10.3), two-level interval of p1_rank_horizon.py; the lowest and highest gap with their intervals. A cell
    below 2,000 events or 50 learners is left out (secondary analysis 12: no statement rests on it)."""
    inp, rc = D["inp"], D["run_c_junyi"]
    if sorted(rc) != ["all", "s0"]:
        stop("MISSING_REQUIRED", f"run_c_junyi must name the s0 and all outputs (got {sorted(rc)})")
    comp = inp.get("comp")
    cells, keys = [], []
    for m in inp["params"]["lists"]["h2_models"]:
        if comp is not None and not all(comp.cell(m, "junyi2015", arm)[0] for arm in ("S", "G")):
            continue
        e = (((rc[V.seed_set(m)].get("junyi2015") or {}).get("first_attempt_v22") or {}).get(m) or {}).get(JUNYI_FIRST)
        if not e or sorted(e.get("folds") or []) != list(V.FOLDS):
            stop("MISSING_REQUIRED", f"run C ({V.seed_set(m)}) has no five-fold first-attempt gap for {m} on Junyi 2015, "
                                     f"complete at V2_FREEZE")
        if e.get("passes_rule") is False or not finite(e.get("gap")):
            continue
        cells.append(e)
        keys.append(f"run C {V.seed_set(m)} junyi2015 {m}")
    if cells:
        lo, hi = min(cells, key=lambda e: e["gap"]), max(cells, key=lambda e: e["gap"])
        txt = R.fill("fmt.range", lo=pci(lo["gap"], lo.get("gap_ci"), R), hi=pci(hi["gap"], hi.get("gap_ci"), R))
    else:
        txt = "--"
    R.put("\\vJunyiFirst", txt, ["fmt.range", "fmt.point_ci"], keys)


def facts_macros(D, R):
    f, S5 = D["facts"], D["S5"]
    R.put("\\vSecondReceipt", GT.tex_escape(f["second_receipt"]), [], ["facts.second_receipt"])
    mp = f["manifest_push"]
    R.put("\\vManifestPush", R.fill("fmt.manifest_push", time=GT.tex_escape(mp["time"]), commit=GT.tex_escape(mp["commit"])),
          ["fmt.manifest_push"], ["facts.manifest_push"])
    rl = ((D["inp"].get("read_log") or {}).get("first_v2_reading"))
    if rl is not None and rl != f["first_reading"]:
        stop("SCHEMA", f"first reading: read log {rl} differs from facts {f['first_reading']}")
    R.put("\\vFirstReading", GT.tex_escape(f["first_reading"]), [], ["facts.first_reading"])
    ms = S5["meta"]["manifest_sha256"]
    if f.get("manifest_sha256") not in (None, ms):
        stop("SCHEMA", "facts.manifest_sha256 differs from the manifest verdicts.py read")
    R.put("\\vManifestSha", ms[:12], [], ["verdicts.json meta.manifest_sha256 (12 characters, as gen_tables_v2)"])
    inv = f["inv_new"]
    if inv.get("all_pass") is not True:
        stop("MISSING_REQUIRED", "facts.inv_new: the invariant checks on the new arm directories do not all pass; the "
                                 "sentence of the protocol section states that they do")
    R.put("\\vInvNew", R.fill("fmt.inv_new", n=int(inv["n_dirs"])), ["fmt.inv_new"], ["facts.inv_new"])
    for b, nm in (("junyi2015", "\\vJunyiRow"), ("slepemapy", "\\vSlepRow")):
        r = (f["data_rows"] or {}).get(b)
        if not r or any(k not in r for k in ("time_source", "T", "scored_after_T", "unseen_share")):
            stop("MISSING_REQUIRED", f"facts.data_rows.{b} incomplete")
        R.put(nm, R.fill("fmt.data_row", time_source=GT.tex_escape(r["time_source"]), T=GT.tex_escape(r["T"]),
                         scored=fint(r["scored_after_T"]), unseen=f"{100 * r['unseen_share']:.0f}"), ["fmt.data_row"],
              [f"facts.data_rows.{b}"])
    lo, hi = f["span_months"]
    R.put("\\vSpan", R.sentence("fmt.span", lo=lo, hi=hi), ["fmt.span"], ["facts.span_months"])


def render(D, out_dir, templates=None):
    R = Renderer(templates or load_templates())
    rule_sentences(D, R)
    numbers(D, R)
    # the rows of Tables 3 and 4 as macros: \input cannot start a row of a tabular (\multicolumn needs \omit first),
    # a macro can; main.tex replaces the rows of tab:gapv2 by \vTabGapRows and those of tab:rankv2 by \vTabRankRows
    R.put("\\vTabGapRows", table3(D, R).strip(), [], ["the cell macros of Table 3"])
    R.put("\\vTabRankRows", table4(R).strip(), ["fmt.pair"], ["the H6 macros"])
    cut_new(D, R)
    junyi_first(D, R)
    facts_macros(D, R)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    gmac = GT.generate(D["S5"], out, D["table63"])
    clash = sorted(set(gmac) & set(R.mac))
    if clash:
        stop("SCHEMA", f"macros written both by gen_tables_v2.py and here: {clash}")
    head = (out / "numbers_v2.tex").read_text(encoding="utf-8")
    lines = [f"% rendered by analysis/render_v2.py (SHA-256 {sha256(__file__)}) from verdicts.json "
             f"{D['sources']['verdicts_json']['sha256']} with {TEMPLATES_TSV.name} {sha256(TEMPLATES_TSV)}; do not edit"]
    for k in sorted(R.mac):
        lines.append("\\newcommand{" + k + "}{" + R.mac[k] + "}")
    (out / "numbers_v2.tex").write_text(head + "\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    log = {"script_sha256": sha256(__file__), "templates_sha256": sha256(TEMPLATES_TSV), "inputs": D["sources"],
           "verdicts_inputs": D["S5"]["meta"]["inputs"], "macros": R.log, "not_rendered": NOT_RENDERED,
           "gen_tables_v2_macros": sorted(gmac)}
    SC.dump_json(log, out / "render_v2_log.json")
    return R, gmac


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    R, gmac = render(load(sys.argv[1]), sys.argv[2])
    print(f"render_v2: {len(R.mac)} macros rendered, {len(gmac)} from gen_tables_v2.py")
