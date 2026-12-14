"""Consistency check of Addendum v2.4 (Addendum v2.2, section 8.6 l.599; work item A08; decision log item 14).

Runs the registered checks/consistency_v22.py unchanged (its rows enter with the prefix 'v22:'), then adds:
  P01-P20  every value of analysis/registered_params.yaml against the table of section 8.7 and section 9.4 of the
           addendum (the parameter file may change only with a registered text);
  K01-K09  constants of the code of Addendum v2.4 (gt_analyze3.py, p1_rank_horizon.py, h5_pool.py, pykt_fidelity.py,
           title_rule.py) against registered_params.yaml;
  R01-R06  rosters and fixed lists of the parameter file against sections 4.1-4.6 of the addendum;
  C24      h5_pool.py applies the requirement matrix of Table 6.3 (pending in the v2.2 table until C01);
  N01      dates that earlier unpublished drafts used as caps or triggers (2026-12-15, 2026-12-18) appear in a given plan
           file only with an annotation that they are void (plan file optional);
  D01-D08  with --draft: the rules, thresholds, rosters and titles that the paper draft states, against the addendum;
           D08 (fix F8; l.391 "Any other title is a departure", l.595): the draft title is \\vTitle, or a literal title
           equal to the title of the given verdicts.json; without --verdicts only \\title{\\vTitle} agrees;
           only rules are compared, never a result number. The table records the draft's SHA-256 ("0 conflicts" holds
           for that draft only).
Status: agree / conflict / pending / superseded, as in consistency_v22.py. Exit status 1 if any conflict.

python -I checks/consistency_v24.py --root <repo> --out checks/consistency_v24_table.tsv [--draft main.tex [--verdicts verdicts.json]]
    [--plan FILE]
"""
import argparse
import csv
import hashlib
import io
import re
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--draft", default="")
ap.add_argument("--plan", default="")
ap.add_argument("--verdicts", default="", help="verdicts.json (S5): a literal draft title must equal its title (D08)")
ap.add_argument("--skip-v22", action="store_true", help="fixtures only: do not run consistency_v22.py")
a = ap.parse_args()
R = Path(a.root)
sys.path.insert(0, str(R / "analysis"))
import params as P   # noqa: E402

rows = []


def row(cid, item, status, evidence, fix=""):
    rows.append({"id": cid, "item": item, "status": status, "evidence": evidence, "fix": fix})


def text(p):
    return (R / p).read_text(encoding="utf-8", errors="replace") if (R / p).exists() else None


ADD = re.sub(r"<!--.*?-->", "", text("ADDENDUM_v2_2.md") or "", flags=re.S)
PR = P.load_params(R / "analysis" / "registered_params.yaml")

# ---------------------------------------------------------------------------------------------- v2.2 table
if not a.skip_v22:
    with __import__("tempfile").TemporaryDirectory() as td:
        cmd = [sys.executable, "-I", str(R / "checks" / "consistency_v22.py"), "--addendum", str(R / "ADDENDUM_v2_2.md"),
               "--v2", str(R / "ADDENDUM_v2.md"), "--v21", str(R / "ADDENDUM_v2_1.md"), "--code", str(R / "analysis"),
               "--reg", str(R / "registration"), "--v23", str(R / "ADDENDUM_v2_3.md"), "--v23b", str(R / "ADDENDUM_v2_3b.md"),
               "--v23c", str(R / "ADDENDUM_v2_3c.md"), "--no-lines", "--out", str(Path(td) / "t.tsv")]
        subprocess.run(cmd, capture_output=True, text=True)
        for r in csv.DictReader(io.StringIO((Path(td) / "t.tsv").read_text(encoding="utf-8")), delimiter="\t"):
            if r["id"] == "C24":
                continue                               # re-judged below on the v2.4 code
            row("v22:" + r["id"], r["item"], r["status"], r["evidence"], r["fix"])


# ---------------------------------------------------------------------------------------------- P: params vs 8.7 / 9.4
def table_row(label):
    m = re.search(r"^\| " + re.escape(label) + r"[^|]*\| (.*) \|$", ADD, flags=re.M)
    return m.group(1) if m else None


def fmt_int(v):
    return f"{int(v):,}"


SPEC = [
    ("P01", "Interval", ["95%", "percentile"], [PR["interval_level"] == 0.95, PR["interval_method"] == "percentile"]),
    ("P02", "B, registered two-level", [fmt_int(PR["B"]["two_level_h1_h4"])], [PR["B"]["fold_paired"] == PR["B"]["two_level_h1_h4"]]),
    ("P03", "B, learner × item", [fmt_int(PR["B"]["learner_item"])], []),
    ("P04", "B, H5, first-week", [fmt_int(PR["B"]["h5_lead_h6"])], []),
    ("P05", "B, run C", [fmt_int(PR["B"]["run_c_v21"])], []),
    ("P06", "B, Monte Carlo", [fmt_int(PR["B"]["mc_sensitivity"])], []),
    ("P07", "First-week window", [f"{PR['window']['days']} days", fmt_int(PR["window"]["min_events"]), f"{PR['window']['min_learners']} test learners"], []),
    ("P08", "Stratified cells", [fmt_int(PR["stratified_cell"]["min_events"]), f"{PR['stratified_cell']['min_learners']} learners"], []),
    ("P09", "H4 thresholds", [f"{PR['h4']['min']} occurrences", f"secondary {PR['h4']['secondary_min']}"], []),
    ("P10", "Lead threshold", [f"+{PR['lead']['min_points']:.1f} point"], [PR["lead"]["lower_above_points"] == 0.0]),
    ("P11", "Equivalence bound m", [f"{PR['m_points']} points ({PR['m_auc']} AUC)", f"±{PR['m_sensitivity_points']:.1f} point"], []),
    ("P12", "pyKT fidelity margin", [f"{PR['fidelity_margin_points']} points"], []),
    ("P13", "Cluster intervals", [f"at least {PR['cluster']['min']}", f"sensitivity at {PR['cluster']['sensitivity']}"], []),
    ("P14", "Class link", [f"at least {round(100 * PR['class_link_min'])}%"], []),
    ("P15", "NaN draws", [f"flagged above {round(100 * PR['nan']['flag_share'])}%"], []),
    ("P16", "Monte Carlo flag", ["0.025", "two standard errors"], [PR["mc"]["tail_target"] == 0.025, PR["mc"]["flag_se"] == 2.0]),
    ("P17", "Balance of LP, P and R", [f"[{PR['balance']['ratio_lo']}, {PR['balance']['ratio_hi']}]", f"at most {PR['balance']['ks_max']}"], []),
    ("P18", "Arithmetic identities", ["1e−8 AUC"], [PR["tol"]["identity"] == 1e-8]),
    ("P19", "Invariance checks", ["1e−6 in probability"], [PR["tol"]["invariance"] == 1e-6]),
    ("P20", "Closure boundary", ["2020-03-20 00:00 UTC", "later segment"], [PR["closure_utc"] == "2020-03-20T00:00:00Z",
                                                                             PR["closure_ms"] == 1584662400000]),
    ("P21", "A/A flag", [f"more than {round(100 * PR['aa_flag'])}%"], []),
    ("P22", "Freeze hard cap", ["2027-01-31 23:59 US Eastern"], [PR["freeze_cap"].startswith("2027-01-31 23:59")]),
]
for cid, label, needles, extra in SPEC:
    line = table_row(label)
    miss = [n for n in needles if line is None or n not in line]
    ok = line is not None and not miss and all(extra)
    row(cid, f"registered_params.yaml agrees with section 8.7 row '{label}'", "agree" if ok else "conflict",
        "found" if ok else f"row {'missing' if line is None else 'found'}; missing in the row: {miss}; extra checks {extra}")
for run, pat in (("A", r"\| A, one per benchmark \(ten\) \| `gt_analyze3.py <kit> 70 (\d+)`"),
                 ("C", r"\| C, one per benchmark \(ten\) \| `p1_rank_horizon.py <kit> 70 (\d+)`"),
                 ("D", r"\| D, H6 \| `p1_rank_horizon.py <kit> 70 (\d+)`"),
                 ("E", r"\| E, q = 50, 60, 70, 80, 90 \| `p1_rank_horizon.py <kit> <q> (\d+)`")):
    m = re.search(pat, ADD)
    ok = m is not None and int(m.group(1)) == PR["runs"][run]["argv_B"]
    row(f"P9.4{run}", f"run {run} bootstrap argument = {PR['runs'][run]['argv_B']} (section 9.4)", "agree" if ok else "conflict",
        "found" if ok else f"addendum {m.group(1) if m else 'not found'}")


# ---------------------------------------------------------------------------------------------- K: code constants
def const(path, rx):
    t = text(path)
    if t is None:
        return None
    m = re.search(rx, t, flags=re.M)
    return m.group(1) if m else None


KCHECKS = [
    ("K01", "analysis/gt_analyze3.py", r'^H4_MIN = int\(os.environ.get\("H4_MIN", "(\d+)"\)\)', PR["h4"]["min"], int),
    ("K02", "analysis/p1_rank_horizon.py", r"^H5_DAYS, MIN_EVENTS, MIN_LEARNERS = ([\d.]+), \d+, \d+", PR["window"]["days"], float),
    ("K03", "analysis/p1_rank_horizon.py", r"^H5_DAYS, MIN_EVENTS, MIN_LEARNERS = [\d.]+, (\d+), \d+", PR["window"]["min_events"], int),
    ("K04", "analysis/p1_rank_horizon.py", r"^H5_DAYS, MIN_EVENTS, MIN_LEARNERS = [\d.]+, \d+, (\d+)", PR["window"]["min_learners"], int),
    ("K05", "analysis/p1_rank_horizon.py", r'^CLOSURE_MS = float\(os.environ.get\("CLOSURE_MS", "(\d+)"\)\)', PR["closure_ms"], int),
    ("K06", "analysis/pykt_fidelity.py", r"^MARGIN = ([\d.]+)", PR["fidelity_margin_points"], float),
    ("K07", "analysis/title_rule.py", r"^MIN_PASS = (\d+)", PR["lists"]["title_min_pass"], int),
    ("K08", "analysis/h5_pool.py", r'"rule": \{"days": (\d+)', PR["window"]["days"], int),
    ("K09", "analysis/h5_pool.py", r'"min_events": (\d+)', PR["window"]["min_events"], int),
]
for cid, path, rx, reg, typ in KCHECKS:
    v = const(path, rx)
    st = "pending" if v is None else ("agree" if typ(v) == reg else "conflict")
    row(cid, f"{path}: constant = registered {reg!r}", st, f"code {v!r}" if v is not None else "pattern not found",
        "" if st != "pending" else "the owner inserts assert_agree or the constant")
tr = text("analysis/title_rule.py") or ""
row("K10", "title_rule.py titles and named benchmark = section 7", "agree" if all(
    s in tr for s in ('T1 = "Random Splits Overstate Knowledge Tracing"', 'NAMED = "assist2017"'))
    and "Random Splits Overstate Knowledge Tracing" in ADD else "conflict", "compared")


# ---------------------------------------------------------------------------------------------- R: rosters
def names(lst):
    n = {"ours": "the probe", "akt": "AKT", "simplekt": "simpleKT", "sparsekt": "sparseKT", "qdkt": "qDKT", "dkt": "DKT",
         "sakt": "SAKT", "dtransformer": "DTransformer", "qdktb": "qdktb", "cokt": "CoKT", "bestlrplus": "Best-LR+"}
    return [n[m] for m in lst]


R1 = [("R01", "H1 roster", names(PR["lists"]["h1_models"]), r"\| H1 \| each of ([^|]+) has an S−PG"),
      ("R02", "headline models", names(PR["lists"]["headline_models"]), r"The six headline models are ([^;.]+)"),
      ("R03", "H3/H4/H5 models", names(PR["lists"]["h3_h4_h5_models"]), r"In H3, H4 and H5 a \"model\" is ([^.]+)\.")]
for cid, item, want, rx in R1:
    m = re.search(rx, ADD)
    got = m.group(1) if m else ""
    miss = [w for w in want if w not in got]
    row(cid, f"{item} in registered_params.yaml = addendum", "agree" if m and not miss else "conflict",
        "found" if m and not miss else f"missing {miss}")
row("R04", "H5 required cut-offs = eligible windows of Table 6.3",
    "agree" if PR["lists"]["h5_required_cutoffs"] == sorted(
        str(int(round(float(r["q"]) * 100))) for r in csv.DictReader(open(R / "registration" / "table_6_3.tsv", encoding="utf-8"),
                                                                     delimiter="\t")
        if r["benchmark"] == "assist2017" and r["eligible"] == "yes") else "conflict", "compared")
row("R05", "H6 pairs = Best-LR+ minus base qDKT and qdktb",
    "agree" if PR["lists"]["h6_pairs"] == [["bestlrplus", "qdkt"], ["bestlrplus", "qdktb"]]
    and "Best-LR+ − base qDKT and Best-LR+ − qdktb" in ADD else "conflict", "compared")
row("R06", "m in registered_params.yaml = registration/equivalence_bound_m.txt",
    "agree" if re.search(rf"= {PR['m_points']}\b", text("registration/equivalence_bound_m.txt") or "") else "conflict", "compared")

# ---------------------------------------------------------------------------------------------- C24
h5 = text("analysis/h5_pool.py") or ""
c24 = "TABLE63" in h5 or "table_6_3" in h5
row("C24", "H5 completeness: requirement matrix over eligible cut-offs (Table 6.3)", "agree" if c24 else "pending",
    "h5_pool.py reads registration/table_6_3.tsv" if c24 else "h5_pool.py does not read Table 6.3",
    "" if c24 else "item C01 (package C)")

# ---------------------------------------------------------------------------------------------- N01 plan dates
if a.plan:
    bad = []
    for i, ln in enumerate(Path(a.plan).read_text(encoding="utf-8", errors="replace").splitlines(), 1):
        if re.search(r"(2026-)?12-1[58]\b", ln) and not re.search(r"作废|void|superseded|不适用|不再|声明无效", ln):
            bad.append(i)
    row("N01", "dates 12-15 / 12-18 of earlier drafts appear only with a void annotation (section 5.4)",
        "superseded" if bad else "agree", f"lines {bad[:20]}" if bad else "none", "annotate as void" if bad else "")


# ---------------------------------------------------------------------------------------------- D: draft
def nums(s):
    return {x.replace(",", "") for x in re.findall(r"\d[\d,]*(?:\.\d+)?", s)}


if a.draft:
    dr = Path(a.draft).read_text(encoding="utf-8", errors="replace")
    dr = re.sub(r"(?<!\\)%.*", "", dr)
    sha = hashlib.sha256(Path(a.draft).read_bytes()).hexdigest()
    row("D00", "draft compared", "agree", f"{Path(a.draft).name} SHA-256 {sha}")
    DCH = [
        ("D01", "equivalence bound m", r"\bm\s*=\s*\$?([\d.]+)", {str(PR["m_points"])}),
        ("D02", "first-week window events", r"(\d[\d,]*)\s+scored events", {str(PR["window"]["min_events"])}),
        ("D03", "first-week window learners", r"(\d+)\s+(?:test\s+)?learners", None),
        ("D04", "bootstrap draws", r"B\s*=\s*\$?(\d[\d,]*)", {str(v) for v in PR["B"].values()} | {"500"}),
        ("D05", "fidelity margin", r"([\d.]+)\s+(?:AUC\s+)?points? (?:below|of the published)", {str(PR["fidelity_margin_points"])}),
        ("D06", "H4 occurrence threshold", r"at least (\d+) (?:times|occurrences)", {str(PR["h4"]["min"]), str(PR["h4"]["secondary_min"])}),
        ("D07", "title rule minimum", r"at least (\d+) of the (?:10|ten) benchmarks", {str(PR["lists"]["title_min_pass"])}),
    ]
    for cid, item, rx, allowed in DCH:
        got = sorted({g.replace(",", "") for g in re.findall(rx, dr)})
        if allowed is None:
            row(cid, f"draft: {item}", "agree", f"values {got} (not compared; learner counts vary)")
            continue
        badv = [g for g in got if g not in allowed]
        row(cid, f"draft: {item}", "conflict" if badv else "agree", f"values {got}; registered {sorted(allowed)}",
            "correct the draft" if badv else "")
    tit = re.findall(r"\\title\s*(?:\[[^\]]*\])?\s*\{((?:[^{}]|\{[^{}]*\})*)\}", dr)
    s5t = None
    if a.verdicts:
        import json
        s5t = json.loads(Path(a.verdicts).read_text(encoding="utf-8")).get("title", {}).get("title")
    norm = lambda t: " ".join(t.replace("\\\\", " ").split())     # noqa: E731
    bad = [t for t in tit if t.strip() != "\\vTitle" and (s5t is None or norm(t) != norm(s5t))]
    row("D08", "draft title is \\vTitle or the title chosen in verdicts.json (section 7, l.391)",
        "conflict" if bad else "agree",
        f"titles {tit}; verdicts.json title {s5t!r}" + ("" if a.verdicts else " (no --verdicts: only \\vTitle agrees)"),
        "use \\title{\\vTitle}" if bad else "")

with open(a.out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, ["id", "item", "status", "evidence", "fix"], delimiter="\t", lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
from collections import Counter  # noqa: E402
c = Counter(r["status"] for r in rows)
print(f"checks: {len(rows)}; " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
for r in rows:
    if r["status"] in ("conflict", "pending"):
        print(f"{r['id']}\t{r['status']}\t{r['item']}\n\t{r['evidence']}")
sys.exit(1 if c.get("conflict") else 0)
