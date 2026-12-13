"""Consistency check of Addendum v2.2 (plan item P1R4-S3(2)): every threshold, roster and rule of the addendum against
Addenda v2 and v2.1, the design of Addendum v2.3, the constants of the analysis code in this commit and the registration
tables; optionally against the authors' plan and dated decisions and the staged cluster submission script.

Each check compares the value or wording that every source gives. Status:
  agree       every source that states the item agrees;
  conflict    the addendum, Addenda v2/v2.1 or the code in this commit disagree, or the addendum disagrees with a
              registration table; these must be zero before the push;
  superseded  a plan or draft passage that a later dated decision replaced (fix: annotate the passage);
  pending     a disagreement outside the pushed files (staged cluster scripts, code of Addendum v2.4, the English text of
              Addendum v2.3), with the step that removes it.
HTML comments of the addendum are removed before checking. Output: a TSV table (no input hashes, so that the table does
not change when its own SHA-256 is written into the addendum) and a summary on stdout.

python -I consistency_v22.py --addendum ADDENDUM_v2_2.md --v2 ADDENDUM_v2.md --v21 ADDENDUM_v2_1.md --code DIR --reg DIR
    [--v23 FILE] [--v23b FILE] [--v23c FILE] [--plan FILE] [--decisions FILE] [--staged-submit FILE] [--no-lines] --out TABLE.tsv
The committed table is made with --no-lines from the files pushed together: the addendum, v2, v2.1, the code, the
registration tables, and Addenda v2.3, v2.3b and v2.3c (section 9.6 of the addendum; plan P1R26-MC1).
Every pattern on Addenda v2.3, v2.3b and v2.3c accepts the stamped Chinese originals and their English public versions
(ADDENDUM_v2_3*.md, which state only the rules of Part A where the stamped Part B differs); added 2026-12-13.
"""
import argparse
import csv
import re
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
for k in ("addendum", "v2", "v21", "code", "reg", "out"):
    ap.add_argument("--" + k, required=True)
for k in ("v23", "v23b", "v23c", "plan", "decisions", "staged-submit"):
    ap.add_argument("--" + k, default="")
ap.add_argument("--no-lines", action="store_true", help="write 'found' instead of line numbers, so that the table does not change "
                "when lines are added to the addendum (for example its own SHA-256)")
a = ap.parse_args()


def L(i):
    return "found" if a.no_lines else f"l.{i}"


def load(p, strip_html=False):
    if not p:
        return None
    t = Path(p).read_text(encoding="utf-8", errors="replace")
    if strip_html:
        t = re.sub(r"<!--.*?-->", lambda m: "\n" * m.group(0).count("\n"), t, flags=re.S)
    return t


S = {"addendum": load(a.addendum, True), "v2": load(a.v2), "v21": load(a.v21), "v23": load(a.v23), "v23b": load(a.v23b),
     "v23c": load(a.v23c), "plan": load(a.plan), "decisions": load(a.decisions), "staged": load(getattr(a, "staged_submit"))}
CODE = {n: load(Path(a.code) / n) for n in ("gt_analyze3.py", "p1_rank_horizon.py", "h5_pool.py", "pykt_fidelity.py")}
V23_PART_A = bool(S["v23"]) and ("两部分不一致时，以甲部分为准" in S["v23"] or "Where the two parts differ, Part A prevails" in S["v23"])
REG = Path(a.reg)
rows = []


def where(text, rx):
    if text is None:
        return None
    for i, line in enumerate(text.splitlines(), 1):
        m = re.search(rx, line)
        if m:
            return i, m.group(0)[:120]
    return None


def row(cid, item, status, evidence, fix=""):
    rows.append({"id": cid, "item": item, "status": status, "evidence": evidence, "fix": fix})


def require(cid, item, need, forbid=(), supersede=(), pending=()):
    """need: (source, regex, label) that must match; forbid: (source, regex, label) that must not match (conflict);
    supersede: (source, regex, label, decision) whose match is a superseded plan/draft passage; pending: (source, regex, label, step)"""
    ev, status = [], "agree"
    for src, rx, lab in need:
        w = where(S.get(src) if src in S else CODE.get(src), rx)
        if (S.get(src) if src in S else CODE.get(src)) is None:
            ev.append(f"{lab}: source not given"); continue
        if w:
            ev.append(f"{lab} {L(w[0])}")
        else:
            ev.append(f"{lab}: NOT FOUND"); status = "conflict"
    for src, rx, lab in forbid:
        w = where(S.get(src) if src in S else CODE.get(src), rx)
        if w:
            ev.append(f"{lab} {L(w[0])}: {w[1]!r}"); status = "conflict"
    fixes = []
    for src, rx, lab, dec in supersede:
        w = where(S.get(src), rx)
        if w:
            ev.append(f"{lab} {L(w[0])}"); fixes.append(f"annotate {lab} as superseded by {dec}")
            if status == "agree":
                status = "superseded"
    for src, rx, lab, step in pending:
        w = where(S.get(src) if src in S else CODE.get(src), rx)
        if w:
            ev.append(f"{lab} {L(w[0])}: {w[1]!r}")
            if src == "v23" and V23_PART_A:     # the stamped v2.3 lets its Part A (the decisions) prevail over its Part B (the draft)
                fixes.append(f"within Addendum v2.3 the decisions (Part A) prevail over this draft passage; the English Addendum v2.3 must state Part A's rule ({step})")
                if status == "agree":
                    status = "superseded"
                continue
            fixes.append(step)
            if status in ("agree", "superseded"):
                status = "pending"
    row(cid, item, status, "; ".join(ev), "; ".join(fixes))


require("C01", "first-week window: 7 days, >= 2,000 scored events, >= 50 test learners",
        [("addendum", r"first seven days after the cut-off, \[T, T \+ 7 days\)", "v2.2 s6.3"),
         ("addendum", r"at least 2,000 scored events from at least 50 test learners", "v2.2 s6.3 rule"),
         ("addendum", r"\| First-week window \| 7 days, at least 2,000 scored events and 50 test learners \|", "v2.2 s8.7"),
         ("v2", r"first seven days after a cut-off", "v2 H5"), ("v2", r"at least 2,000 scored events from at least 50 test learners", "v2 H5 rule"),
         ("p1_rank_horizon.py", r"H5_DAYS, MIN_EVENTS, MIN_LEARNERS = 7\.0, 2000, 50", "code p1_rank_horizon.py")])
require("C02", "H4 mask: at least 10 occurrences; secondary 100",
        [("addendum", r"occurs at least ten times in the training rows", "v2.2 s6.2"),
         ("addendum", r"\| H4 thresholds \| 10 occurrences; secondary 100 \|", "v2.2 s8.7"),
         ("gt_analyze3.py", r'H4_MIN = int\(os\.environ\.get\("H4_MIN", "10"\)\)', "code gt_analyze3.py")])
require("C03a", "H6 learner bootstrap B = 2,000, same resample for S and PG",
        [("v2", r"learner bootstrap with B = 2,000, using the same resample under S and PG", "v2 H6"),
         ("addendum", r"percentile interval of a learner bootstrap, B = 2,000, the same learner resample for both arms", "v2.2 s6.4"),
         ("p1_rank_horizon.py", r'V22_B", "2000"', "code V22_B default")])
require("C03b", "clustered intervals B = 2,000",
        [("v21", r"each with B = 2,000", "v2.1 secondary 2"), ("addendum", r"Each of B = 2,000 learner × item draws", "v2.2 secondary 1"),
         ("gt_analyze3.py", r'CL_B", "2000"', "code CL_B default")])
require("C03c", "run C learner bootstrap B = 2,000",
        [("addendum", r"`p1_rank_horizon\.py <kit> 70 2000`", "v2.2 s9.4 run C"),
         ("addendum", r"\| B, run C, learner bootstrap of the version 2\.1 paths \| 2,000 \|", "v2.2 s8.7")],
        pending=[("staged", r"SCRIPT=rk Q=70 BB=500", "staged submission script, run C", "regenerate the staged submission script from section 9.4 (BB=2000 for run C) before the manifest step")])
require("C03d", "runs D and E keep B = 500 (decision U22)",
        [("addendum", r"\| D, H6 \| `p1_rank_horizon\.py <kit> 70 500`", "v2.2 s9.4 run D"),
         ("addendum", r"`p1_rank_horizon\.py <kit> <q> 500`, then `h5_pool\.py", "v2.2 s9.4 run E"),
         ("decisions", r"运行 D、E 保持 B=500", "decision U22")])
require("C03e", "two-level intervals of H1-H4 and D: B = 1,000",
        [("addendum", r"\| B, registered two-level intervals of H1–H4 and D.*\| 1,000 \|", "v2.2 s8.7"),
         ("addendum", r"`gt_analyze3\.py <kit> 70 1000`", "v2.2 s9.4 run A")])
require("C04", "pyKT fidelity margin 1.5 points",
        [("v21", r"more than 1\.5 points below the question-level AUC published by pyKT", "v2.1 secondary 3"),
         ("addendum", r"more than 1\.5 points below the published value", "v2.2 rule 8"),
         ("addendum", r"\| pyKT fidelity margin \| 1\.5 points \(0\.015 AUC\) \|", "v2.2 s8.7"),
         ("pykt_fidelity.py", r"MARGIN = 1\.5", "code pykt_fidelity.py")])
require("C05", "cluster intervals: interpreted from 10 contributing clusters, 30 as sensitivity (schools and classes)",
        [("addendum", r"at least ten identified contributing clusters", "v2.2 s6.7"),
         ("addendum", r"same rule is applied with a threshold of 30", "v2.2 s6.7 sensitivity"),
         ("addendum", r"ten contributing clusters, 30 as a sensitivity", "v2.2 rule 7"),
         ("addendum", r"\| Cluster intervals \| interpreted with at least 10 identified contributing clusters; sensitivity at 30 \|", "v2.2 s8.7"),
         ("decisions", r"学校和班级聚类都按 ≥10 解读、≥30 作敏感性", "decision U20"),
         ("v23", r"(?:其他聚类.*按 ≥10 作解释、≥30 作敏感性|Other clusters.*interpreted with at least 10 clusters and use at least 30 as a sensitivity)", "v2.3 draft s11.3")],
        supersede=[("plan", r"NIPS34 的班级使用独立的 30 班及链接规则", "plan P1R16-SC1 (classes 30)", "decision U20 of 2026-12-12 15:40"),
                   ("plan", r"NIPS34 班级按 P1R3-S16 的 30 班及链接规则核", "plan P1R4-S3(2)(b) (classes 30)", "decision U20 of 2026-12-12 15:40")])
require("C06", "class link: at least 99% of post-T scored events",
        [("addendum", r"With at least 99% of the post-T scored events linked", "v2.2 s6.7"),
         ("addendum", r"\| Class link \| at least 99% of post-T scored events \|", "v2.2 s8.7"),
         ("plan", r"至少 99% 连上 GroupId", "plan P1R3-S16")])
require("C07", "closure boundary 2020-03-20 00:00 UTC, boundary event in the later segment",
        [("addendum", r"\[T, 2020-03-20 00:00 UTC\) and \[2020-03-20 00:00 UTC, end of the records\]", "v2.2 rule 5"),
         ("addendum", r"an event exactly at the boundary belongs to the second segment", "v2.2 rule 5 boundary"),
         ("addendum", r"\| Closure boundary \| 2020-03-20 00:00 UTC; an event at the boundary is in the later segment \|", "v2.2 s8.7"),
         ("v2", r"split at 2020-03-20", "v2 reported alongside"),
         ("p1_rank_horizon.py", r'CLOSURE_MS", "1584662400000"', "code CLOSURE_MS (2020-03-20T00:00Z)")])
require("C08", "H5 roster: eleven models including CoKT and Best-LR+",
        [("addendum", r"the probe, AKT, simpleKT, sparseKT, qDKT, DKT, SAKT, DTransformer, qdktb, CoKT and Best-LR\+", "v2.2 s4.4"),
         ("v2", r"\| H5 \| every model with S and G available", "v2 table"),
         ("plan", r"探针、AKT、simpleKT、sparseKT、qDKT、DKT、SAKT、DTransformer、qdktb、CoKT 式、Best-LR\+", "plan P1R16-MC1")])
require("C09", "H1: DKT, SAKT, DTransformer, qdktb, CoKT; S-PG above zero on >= 4 of 5 main benchmarks",
        [("addendum", r"each of DKT, SAKT, DTransformer, qdktb and CoKT has an S−PG interval above zero on at least four of the five main benchmarks", "v2.2 s4.3"),
         ("v2", r"\| H1 \| DKT, SAKT, DTransformer, qdktb, CoKT \|", "v2 table")])
require("C10", "H2: nine models on Junyi 2015 and Slepemapy, S and G",
        [("addendum", r"S and G of the probe, AKT, simpleKT, sparseKT, qDKT, DKT, SAKT, DTransformer and qdktb on Junyi 2015 and Slepemapy", "v2.2 s5.1"),
         ("v2", r"\| H2 \| AKT, simpleKT, sparseKT, qDKT, DKT, SAKT, DTransformer, qdktb, the probe \|", "v2 table")])
require("C11", "cells not run by design: CoKT and Best-LR+ on Junyi 2015 and Slepemapy",
        [("addendum", r"CoKT and Best-LR\+ on Junyi 2015 and Slepemapy", "v2.2 s4.6"), ("v2", r"CoKT and Best-LR\+ on Junyi 2015 and Slepemapy", "v2 missing cells")])
require("C12", "H6: directional criterion, departure from the wording of v2 declared and both wordings kept",
        [("addendum", r"dS < 0 and the upper end of its interval is below zero, and dPG > 0 and the lower end of its interval is above zero", "v2.2 s4.5"),
         ("addendum", r"the H6 criterion is written with the direction of each interval", "v2.2 s2 departure"),
         ("v2", r"opposite signs and both intervals exclude zero", "v2 H6")])
require("C13", "freeze hard cap 2027-01-31 23:59 US Eastern, unconditional (stamped Addendum v2.3, decisions Q2(a) and U19)",
        [("addendum", r"V2_FREEZE is never later than 2027-01-31 23:59 US Eastern", "v2.2 s5.4"),
         ("addendum", r"never later than the hard cap of section 5\.4", "v2.2 s5.3"),
         ("addendum", r"\| Freeze hard cap \| 2027-01-31 23:59 US Eastern \(section 5\.4\) \|", "v2.2 s8.7"),
         ("decisions", r"冻结硬上限取 2027-01-31 23:59 美东", "decision U19"),
         ("v23", r"(?:到达上限时仍缺的格子，按 v2\.2 的缺格规则处理|Cells still missing at the cap are treated under the missing-cell rules of v2\.2)", "v2.3 s11.1 (cap, then the missing-cell rules of v2.2)")],
        forbid=[("addendum", r"no later than 2027-01-31", "v2.2 old wording 'no later than'"),
                ("addendum", r"This is the only way a calendar date can set V2_FREEZE", "v2.2 old wording (date only through the extension)"),
                ("addendum", r"set only through the extension rule", "v2.2 s8.7 old wording")],
        supersede=[("plan", r"P1R16-CC2 冻结清单的最终截止", "plan P1R16-CC2 (2026-12-18 23:59 hard cut-off)", "the user decision of 2026-12-12 and decision U19"),
                   ("plan", r"2026-12-18 23:59 美东硬截止", "plan DR9 (2026-12-18 23:59)", "the user decision of 2026-12-12 and decision U19"),
                   ("plan", r"硬截止照 P1R16-CC2 执行", "plan P1R17-CC1 (hard cut-off of P1R16-CC2)", "the user decision of 2026-12-12 and decision U19")],
        pending=[("v23", r"正式投稿截止日之前 X 天", "v2.3 draft s11.1 (hard cap 'X days')", "write 2027-01-31 23:59 US Eastern into v2.3 s11.1 and refer to v2.2 s5 (decision U19)")])
require("C14", "named cells hold the freeze: H1-H6, seed-0 reading-rule inputs, and X1-X6, X8 of Addendum v2.3",
        [("addendum", r"\| Experiments of Addendum v2\.3 \| the fits of sections 13\.5–13\.9", "v2.2 s5.1"),
         ("addendum", r"The fits of 13\.1, 13\.3 and 13\.5–13\.9 hold the freeze", "v2.2 s13"),
         ("decisions", r"X1–X6 和 X8 都列入 11\.1\(a\) 的触发条件", "decision Q2(b)"),
         ("decisions", r"种子 0 的读法输入.*都阻塞冻结", "decision U18")],
        forbid=[("addendum", r"the experiments of sections 13\.5–13\.9;", "v2.2 s5.2 old non-blocking list"),
                ("addendum", r"Fits of 13\.1–13\.4 that are named in section 5\.1 hold the freeze; the others", "v2.2 s13 old intro")],
        pending=[("v23", r"新实验不阻塞 V2_FREEZE", "v2.3 draft G8", "state in v2.3 that X1-X6 and X8 hold the freeze (decision Q2(b))"),
                 ("v23", r"本追加的 X1–X6 和 X8（X6、X8 的读法另见 11\.2）", "v2.3 draft s11.1 non-blocking list", "move X1-X6 and X8 to the trigger list of v2.3 s11.1 (decision Q2(b))")])
require("C15", "seeds 1-2 and LP do not hold the freeze",
        [("addendum", r"Seeds 1 and 2 of every model and arm \(the NeurIPS 2020 PG seeds of the per-seed H6 table included\); the LP and refold arms", "v2.2 s5.2")],
        supersede=[("plan", r"NIPS34 上 qDKT/qdktb 的 PG 种子）", "plan P1R4-S3(2)(c) (PG seeds as trigger inputs)", "the user decision of 2026-12-12 (seeds and LP do not block)")])
require("C16", "equivalence bound m = 0.37 points (pooled adjacent-rank differences of pyKT Table 8), +/-1 point a sensitivity only",
        [("addendum", r"m = 0\.37 points \(0\.0037 AUC\)", "v2.2 s7"),
         ("addendum", r"\| Equivalence bound m \| 0\.37 points \(0\.0037 AUC\), used by every registered reading of no difference or of a difference within a bound \(section 7\); ±1\.0 point is a sensitivity analysis only \|", "v2.2 s8.7"),
         ("decisions", r"把四个共有基准的相邻名次 AUC 差合并后取中位数", "decision U6")],
        forbid=[("addendum", r"m = \[FILL", "v2.2 unfilled m")])
require("C17", "lead rule: median >= +1 point with lower end above zero, in both versions",
        [("addendum", r"in both versions, the median is at least \+1 point and its 95% lower end is above zero", "v2.2 rule 1"),
         ("addendum", r"\| Lead threshold \| median at least \+1\.0 point and lower end above zero, in both versions \|", "v2.2 s8.7")])
require("C18", "salts p1x-rs-20261212-1/2/3 and p1x-esel-20261212 (decision Q4)",
        [("addendum", r"`p1x-rs-20261212-1`, `p1x-rs-20261212-2` and `p1x-rs-20261212-3`", "v2.2 s13.5"),
         ("addendum", r"`p1x-esel-20261212`", "v2.2 s13.8"),
         ("decisions", r"p1x-rs-20261212-1、p1x-rs-20261212-2、p1x-rs-20261212-3 和 p1x-esel-20261212", "decision Q4"),
         ("v23", r"p1x-rs-20261212-1", "v2.3 draft X1")],
        forbid=[("addendum", r"p1-nips34-resplit", "v2.2 old salts"), ("addendum", r"p1-early-selection-1", "v2.2 old salt")])
require("C19", "retuning grid of base qDKT and qdktb: emb {128, 300} x dropout {0.1, 0.2} x lr {3e-4, 1e-3}, c8 refitted",
        [("addendum", r"embedding size 128 or 300, dropout 0\.1 or 0\.2, learning rate 3e−4 or 1e−3", "v2.2 s13.1"),
         ("v23", r"(?:嵌入维数 \{128, 300\} × dropout \{0\.1, 0\.2\} × 学习率 \{0\.0003, 0\.001\}|embedding size \{128, 300\} × dropout \{0\.1, 0\.2\} × learning rate \{0\.0003, 0\.001\})", "v2.3 draft X6"),
         ("plan", r"嵌入维数 \{128,300\}、dropout \{0\.1,0\.2\}、学习率 \{0\.0003,0\.001\}", "plan P1R15-SC3"),
         ("decisions", r"13\.1 重调网格以 v2\.3 的 X6 为准", "decision U9")],
        forbid=[("addendum", r"embedding size 150 or 300", "v2.2 old grid")])
require("C20", "sparseKT small search: six candidates (lr {1e-4, 3e-4, 1e-3} x dropout {0.1, 0.25}), kept",
        [("addendum", r"The six configurations of Addendum v2\.3 \(X8\)", "v2.2 s13.3"),
         ("addendum", r"learning rate 1e−4, 3e−4 or 1e−3 × dropout 0\.1 \(the registered value\) or 0\.25", "v2.2 s13.3 grid"),
         ("decisions", r"纳入 X8，用 P1-22 的六候选网格", "decision Q8"),
         ("v23", r"(?:学习率 \{1e−4, 3e−4, 1e−3\} × dropout \{0\.1（登记默认）, 0\.25\}|learning rate \{1e−4, 3e−4, 1e−3\} × dropout \{0\.1 \(registered default\), 0\.25\})", "v2.3 draft X8")],
        forbid=[("addendum", r"\[CONFIRM: keep or drop", "v2.2 open keep/drop"), ("addendum", r"At most eight configurations on fold 0's S validation fold", "v2.2 old wording")])
require("C21", "numbering: Addendum v2.3 = new experiments pushed with v2.2; code before the manifest hash = Addendum v2.4",
        [("addendum", r"committed in Addendum v2\.4, which contains only that code and its hashes", "v2.2 s8.6"),
         ("addendum", r"Addendum v2\.3, pushed together with this file", "v2.2 s8.6 v2.3"),
         ("decisions", r"写进 v2\.3，与 v2\.2 一起推送", "decision Q2(c)")],
        forbid=[("addendum", r"committed in Addendum v2\.3, which contains only that code", "v2.2 old numbering")])
require("C22", "CoKT G at q = 0.5, 0.6, 0.8, 0.9 on ASSISTments 2017: completed on 2026-12-10 (decision Q1)",
        [("addendum", r"were queued on 2026-12-10 at 19:42 US Eastern as low-priority reserve tasks and had finished by 21:28", "v2.2 s4.4"),
         ("decisions", r"20 个格子在 12-10 已经完成", "decision Q1")],
        forbid=[("addendum", r"had not been queued; they are run", "v2.2 old status")])
require("C23", "outputs of the frozen v1 analysis (written 12:01-13:01) are not v2 outputs",
        [("addendum", r"The outputs of the frozen v1 analysis itself \(section 16\) are not v2 outputs", "v2.2 s1.1(b)")])
require("C24", "H5 completeness: requirement matrix over eligible cut-offs",
        [("addendum", r"A roster model is complete when every eligible cut-off is complete", "v2.2 s4.4")],
        pending=[("h5_pool.py", r'"complete": len\(have\) == len\(QS\)', "code h5_pool.py (all five cut-offs)", "change h5_pool.py to the requirement matrix in the code of Addendum v2.4 (section 8.6); until then its field is descriptive")])
require("C25", "historical prediction files: header before V2_FREEZE, finite values after the manifest hash (decision U21)",
        [("addendum", r"before V2_FREEZE only its header is checked against the expected number of targets", "v2.2 s4.2(d)"),
         ("decisions", r"历史文件在冻结前只查数组头", "decision U21")],
        supersede=[("plan", r"新规则仅让经认证的合格折触发提前完成", "plan P1R14-SC6 (only certified folds trigger)", "decision U21 of 2026-12-12")])
require("C26", "Best-LR+ selection read through the chosen field only (decision U17)",
        [("addendum", r"the `chosen` field \(setting, C, validation AUC\) of each Best-LR\+ `\*_summary\.json`, read by a committed script that prints that field and nothing else", "v2.2 s1.3(d)"),
         ("decisions", r"只打印 summary JSON 中 chosen 字段", "decision U17")])
require("C27", "blind key and label check reads rows 0, 1 and 3 only (decision U25); on real files only inside the registered runs, "
        "after the second receipt (s1.3(b), s9.1, s9.6; plan P1R26-MC1)",
        [("addendum", r"reads rows 0, 1 and 3 \(row, position, label\) and never row 2", "v2.2 s1.3(b)"),
         ("addendum", r"Before V2_FREEZE it is run on synthetic files only; on the real prediction files it runs inside each registered run", "v2.2 s1.3(b) timing"),
         ("addendum", r"Before its first statistic it runs the key and label check of section 1\.3\(b\) on the real files it reads", "v2.2 s9.1"),
         ("decisions", r"checks/blind_keys\.py 只读第 0、1、3 行", "decision U25")],
        forbid=[("addendum", r"The blind key and label check of section 1\.3 runs before V2_FREEZE", "v2.2 old s9.1 (real-key check before the freeze)"),
                ("addendum", r"A cell that fails is listed before V2_FREEZE and rerun", "v2.2 old s1.3(b) (pre-freeze rerun)")],
        supersede=[("v23", r"(?:U25：按计划 P1R4-S2、P1R8-MC1 执行盲态键/标签质检|U25: the blind key and label check is carried out as in plan items P1R4-S2 and P1R8-MC1)", "v2.3 decision U25 (timing of the real-key check)",
                    "v2.2 s9.6 (order of the checks in the joint push, dated 2026-12-13)"),
                   ("v23", r"(?:\(b\) 键和标签的质检，只读 row/pos/label 三列|\(b\) the key and label check, which reads only the row/pos/label columns)", "v2.3 G4(b) (key check as pre-manifest access)",
                    "v2.2 s9.6 (order of the checks in the joint push, dated 2026-12-13)")])
require("C28", "general H4 sentence: max-T one-sided simultaneous bounds on the shared draws (decision U23)",
        [("addendum", r"by the max-T method on the shared draws", "v2.2 rule 3"), ("decisions", r"共享抽样上的 max-T 单侧同时界", "decision U23")])
require("C29", "Monte Carlo sensitivity B = 20,000; NaN draws flagged above 1%",
        [("addendum", r"recomputed with B = 20,000 as a sensitivity analysis", "v2.2 s6.9"), ("addendum", r"\| B, Monte Carlo sensitivity \| 20,000 \|", "v2.2 s8.7"),
         ("addendum", r"A cell that drops more than 1% of its draws is flagged", "v2.2 s6.8"), ("plan", r"丢弃的 NaN 抽样超过 1% 就标出", "plan P1R4-S3(2)(h)")])
require("C30", "qdktb definition checked against the wrapper 1e6dc21e (decision U9)",
        [("addendum", r"`kt17_backoff\.py`, SHA-256 `1e6dc21e961d0a511ecfb57f1cdf77343f9b875dbc934d878a764c234cab4100`", "v2.2 s10.5"),
         ("v23", r"kt17_backoff\.py.{0,4}(?:（`1e6dc21e…`）|\(`1e6dc21e…`\))", "v2.3 draft")],
        forbid=[("addendum", r"\[CONFIRM: taken from the docstring", "v2.2 open qdktb check")])

require("C36", "H4 roster fixed at the eleven models of section 4.1 (plan P1R17-SC1)",
        [("addendum", r"S and G of the eleven H4 models on ASSISTments 2017 and NeurIPS 2020 tasks 3–4", "v2.2 s5.1"),
         ("addendum", r"In H3, H4 and H5 a \"model\" is the probe, one of the nine sequence models", "v2.2 s4.1"),
         ("plan", r"P1R17-SC1 固定 H4 的十一模型名单", "plan P1R17-SC1")])
_c125 = where(S["addendum"], r"12\.5 \*\*CoKT peers\.\*\*.*H5")
require("C37", "check of CoKT peer retrieval also at the H5 cut-offs of ASSISTments 2017 (plan P1R17-MC1, added 2026-12-12 16:29)",
        [("addendum", r"12\.5 \*\*CoKT peers\.\*\*", "v2.2 s12.5")],
        pending=[] if _c125 else [("plan", r"P1R17-MC1 核验 H5 各截点的 CoKT 同伴检索", "plan P1R17-MC1 (not in v2.2 s12.5)",
                                   "register the H5 cut-offs in the CoKT peer check, in v2.2 s12.5 before the push or in Addendum v2.4 before the manifest hash (section 8.6)")])

require("C38", "X4 (s13.8): presentation and feedback clocks of Addendum v2.3; fallback label names the feedback clock (v2.3c decision 1)",
        [("addendum", r"labelled a retrospective comparison on that feedback clock", "v2.2 s13.8"),
         ("v23c", r"(?:按反馈时钟（定义见 v2\.3 第 6\.1 节）的回顾性比较|a retrospective comparison on the feedback clock \(defined in section 6\.1 of v2\.3\))", "v2.3c decision 1")],
        forbid=[("addendum", r"retrospective comparison on the release clock", "v2.2 old fallback label")])
require("C39", "registered readings of no difference or within a bound use (-m, +m); the open interval (-1, +1) is a sensitivity only "
        "(s7, rule 3, s13.6, s13.9; v2.3 X3 and X5 and the v2.3c N10 note keep (-1, +1) as that sensitivity)",
        [("addendum", r"Every registered reading of no difference, of a difference within a bound or of robustness within a bound uses ±m", "v2.2 s7"),
         ("addendum", r"the whole interval of F lies in \(−m, \+m\) \(with \(−1, \+1\) points as a sensitivity\)", "v2.2 rule 3"),
         ("addendum", r"the 95% interval of their difference lies in \(−m, \+m\); the reading with \(−1, \+1\) points", "v2.2 s13.6"),
         ("addendum", r"whole 95% interval of the change lies in \(−m, \+m\); the reading with \(−1, \+1\) points", "v2.2 s13.9"),
         ("v23c", r"(?:按开区间 \(−1, \+1\) 判断|judged on the open interval \(−1, \+1\))", "v2.3c N10 note")],
        forbid=[("addendum", r"lies inside ±1 point", "v2.2 old closed wording"),
                ("addendum", r"\"differ by less than one point\" only if", "v2.2 old s13.6 registered reading"),
                ("addendum", r"robust to this filter within one point only if", "v2.2 old s13.9 registered reading"),
                ("addendum", r"familiar-target S−G interval is below 1 point", "v2.2 old rule 3 bound"),
                ("addendum", r"familiar-target S−G interval is below m \(with 1 point", "v2.2 old rule 3 one-sided bound (plan P1R26-SC1)")])
require("C40", "the manifest lists the test files and split records read by the registered runs and the v2.3 shadow kits (v2.3c decision 3)",
        [("addendum", r"the split metadata and the test files that the registered runs and the shadow kits of Addendum v2\.3 read", "v2.2 s9.2"),
         ("v23c", r"(?:还要列出各分析和影子 kit 读的划分文件|also lists the split files that each analysis and the shadow kits read)", "v2.3c decision 3")])
require("C41", "V2_FREEZE is the later of the completion of the named cells and the public push with its first receipt (v2.3 s11.1(b))",
        [("addendum", r"V2_FREEZE is the later of two times", "v2.2 s5.3"),
         ("addendum", r"pushed publicly and the first receipt of section 1\.6 \(step 2\) has been obtained", "v2.2 s5.3 condition (b)"),
         ("v23", r"(?:已经公开推送，并已取得第一份时间戳收据|has been pushed publicly and the first timestamp receipt has been obtained)", "v2.3 s11.1(b)")],
        forbid=[("addendum", r"V2_FREEZE is the time at which the last named cell becomes complete", "v2.2 old trigger without the push")])
require("C42", "one verified version; cells that cannot be verified stay in the registered verdicts and are listed as coverage gaps (s12)",
        [("addendum", r"\(b\) One verified version\.", "v2.2 s12 rule (b)"),
         ("addendum", r"Such a cell is not dropped from the registered verdicts, from the named results of the abstract or from the verified version", "v2.2 s12 rule (c)")],
        forbid=[("addendum", r"or cannot be verified for its version, is treated as missing in the verified version", "v2.2 old rule"),
                ("addendum", r"Cells that fail or lack a versioned credential are missing in the causal-retrieval version", "v2.2 old s12.5")])

require("C43", "inputs fixed at V2_FREEZE (membership and bytes); real keys checked only after the second receipt; no pre-freeze rerun "
        "after a real-key check (s5.6, s9.6; plan P1R26-MC1)",
        [("addendum", r"The membership and the bytes of every input are those at V2_FREEZE", "v2.2 s5.6"),
         ("addendum", r"A file A that is replaced at 10:05 by a file B with the same name enters the registered manifest as A", "v2.2 s5.6 fixture"),
         ("addendum", r"### 9\.6 Order of the checks in the joint push", "v2.2 s9.6"),
         ("addendum", r"No check of the keys of real prediction files is run before V2_FREEZE, and no cell is rerun before V2_FREEZE", "v2.2 s9.6 item 6")],
        forbid=[("addendum", r"enter the manifest with the bytes present when the manifest job runs", "v2.2 old s5.3 (bytes at the manifest job)"),
                ("addendum", r"listed before V2_FREEZE and rerun", "v2.2 old pre-freeze rerun"),
                ("addendum", r"The blind checks of section 1\.3 run, and the checks of section 12 are completed", "v2.2 old s1.6 step 3")])
require("C44", "main estimand: cut-off policy difference S-G on the same scored responses; may be positive with no record later than "
        "the predicted response (rule 17; plan P1R26-MC2)",
        [("addendum", r"the quantity is the cut-off policy difference", "v2.2 rule 17"),
         ("addendum", r"this difference can be positive even when every record that S adds precedes every predicted response", "v2.2 rule 17 counterexample"),
         ("addendum", r"The pre-T negative controls named are S−G and R−G only", "v2.2 rule 17 controls")],
        forbid=[("addendum", r"[Qq]uantif(y|ies|ying) this leakage", "v2.2 'quantify this leakage'")])
require("C45", "H3: the unseen-minus-familiar R-G comparison supports only a conditional sentence; no attribution to items first "
        "recorded after T (rule 10; plan P1R26-MC3)",
        [("addendum", r"supports only the sentence \"R−G is larger on target items that do not occur in the fold's G fitting rows\"", "v2.2 rule 10")],
        forbid=[("addendum", r"\"The later part comes mainly from items first seen after the cut-off\" is written only if", "v2.2 old rule 10 attribution")])
require("C46", "EdNet probe with pca0-7: 16 BLAS threads or a fixed-thread wrapper; affected pairs reported as a known numerical "
        "sensitivity (s17; plan XC-E1, P1R26-SC8)",
        [("addendum", r"uses 16 BLAS threads or a wrapper that fixes the thread count", "v2.2 s17"),
         ("addendum", r"reported in the appendix as a known numerical sensitivity", "v2.2 s17 reporting")])
require("C47", "placement: abstract or first section for the H3, H4 and H6 verdicts; two-line scope statement; wordings bound to "
        "the abstract or a paper section bind the statement wherever it appears (s7; plan XC-MC4)",
        [("addendum", r"\*\*Placement\.\*\*", "v2.2 s7 placement"),
         ("addendum", r"The registered verdicts of H3, H4 and H6 are reported in the abstract or in the first section of the main text", "v2.2 s7 H3/H4/H6"),
         ("addendum", r"statement of the assumptions and scope of the claim of at most two lines", "v2.2 s7 scope"),
         ("addendum", r"\(1\) the H2 subsection merged into the H1 subsection \(done in the skeleton\)", "v2.2 s7 cut 1")],
        forbid=[("addendum", r"written in the abstract and section 6\.4 only if", "v2.2 old rule 3 location"),
                ("addendum", r"The abstract and section 6\.6 name only", "v2.2 old rule 4 location"),
                ("addendum", r"The abstract, contributions, arm table, decomposition table and figure, section 6\.3", "v2.2 old rule 10 location")])
require("C48", "counting units of the freeze roster: 451 five-fold cells, 2,255 fold fits; multiple-hypothesis wording (plan P1R26-SC7, SC9)",
        [("addendum", r"a fold fit is one fold of a cell; fold fits are counted by distinct fold", "v2.2 s5.1 units")],
        forbid=[("addendum", r"each of the 2,255 named cells", "v2.2 old unit (fold fits called cells)"),
                ("addendum", r"Each hypothesis is an intersection–union test", "v2.2 old s6.10 wording")])

# ---- registration tables against the addendum
import io  # noqa: E402
t63 = list(csv.DictReader(open(REG / "table_6_3.tsv", encoding="utf-8"), delimiter="\t"))
names = {"assist2017": "ASSISTments 2017", "nips_task34": "NeurIPS 2020 tasks 3–4", "ednet": "EdNet", "algebra2005": "Algebra 2005",
         "bridge2algebra2006": "Bridge to Algebra 2006", "assist2012": "ASSISTments 2012", "xes3g5m": "XES3G5M", "junyi2015": "Junyi 2015",
         "slepemapy": "Slepemapy"}
bad = []
for r in t63:
    if r["benchmark"] not in names or not r.get("events"):
        continue
    rx = (re.escape(f"| {names[r['benchmark']]} | {r['q']} |") + r"[^|]*\| " + re.escape(f"{int(r['events']):,}") + r" \| "
          + re.escape(f"{int(r['learners']):,}") + r" \| " + re.escape(r["eligible"]) + r" \|")
    if not where(S["addendum"], rx):
        bad.append(f"{r['benchmark']} q={r['q']}")
row("C31", "Table 6.3 of the addendum equals registration/table_6_3.tsv (events, learners, eligibility)", "conflict" if bad else "agree",
    f"{len([r for r in t63 if r['benchmark'] in names and r.get('events')])} rows compared; differing: {', '.join(bad) or 'none'}")
elig17 = sorted(r["q"] for r in t63 if r["benchmark"] == "assist2017" and r["eligible"] == "yes")
need = ", ".join(elig17[:-1]) + " and " + elig17[-1] if len(elig17) > 1 else elig17[0]
require("C32", f"eligible ASSISTments 2017 cut-offs q = {need} (Table 6.3) wherever the addendum names them",
        [("addendum", re.escape(f"the eligible windows of ASSISTments 2017 are those at q = {need}"), "v2.2 s4.4"),
         ("addendum", re.escape(f"(q = {need} by Table 6.3)"), "v2.2 s5.1")])
h3 = list(csv.DictReader(open(REG / "h3_register.tsv", encoding="utf-8"), delimiter="\t"))
n3 = sum(1 for r in h3 if r["n_draws"] == "3")
require("C33", f"H3 roster: {len(h3)} pairs, {n3} with three R draws, {len(h3) - n3} with one (registration/h3_register.tsv)",
        [("addendum", rf"The roster therefore has {len(h3)} pairs", "v2.2 s4.6 pairs"), ("addendum", rf"\({n3} pairs\)", "v2.2 s4.6 three draws"),
         ("addendum", rf"\({len(h3) - n3} pairs\)", "v2.2 s4.6 one draw")])
_nc = list(csv.DictReader(open(REG / "named_cells.tsv", encoding="utf-8"), delimiter="\t"))
nc = len({(r["model"], r["benchmark"], r["arm"], r["seed"], r["fold"]) for r in _nc})
ncell = len({(r["model"], r["benchmark"], r["arm"], r["seed"]) for r in _nc})
require("C34", f"ledger of named cells: {ncell:,} five-fold cells, {nc:,} distinct fold fits (registration/named_cells.tsv)",
        [("addendum", re.escape(f"The {ncell:,} named five-fold cells of H1–H6 and of the first-week Best-LR+ input (seed 0) comprise {nc:,} fold fits"), "v2.2 s5.1"),
         ("addendum", re.escape(f"For each of the {nc:,} fold fits of the {ncell:,} named five-fold cells"), "v2.2 s12 inventory")])
mtxt = (REG / "equivalence_bound_m.txt").read_text(encoding="utf-8")
mval = re.search(r"m = median of the pooled differences = ([0-9.]+)", mtxt).group(1)
require("C35", f"m in the addendum equals registration/equivalence_bound_m.txt ({mval})", [("addendum", re.escape(f"m = {mval} points"), "v2.2 s7")])

# ---- open markers left in the addendum (not conflicts; listed for the coordinator)
for i, line in enumerate(S["addendum"].splitlines(), 1):
    for m in re.finditer(r"\[(FILL|CONFIRM)[^\]]*\]", line):
        row("OPEN", "open marker in the addendum", "open", f"{L(i)}: {m.group(0)[:110]}", "fill or confirm before the push")

with open(a.out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, ["id", "item", "status", "evidence", "fix"], delimiter="\t"); w.writeheader(); w.writerows(rows)
from collections import Counter  # noqa: E402
c = Counter(r["status"] for r in rows)
print(f"checks: {sum(1 for r in rows if r['id'] != 'OPEN')}; " + ", ".join(f"{k} {v}" for k, v in sorted(c.items())))
for r in rows:
    if r["status"] in ("conflict", "pending", "superseded"):
        print(f"{r['id']}\t{r['status']}\t{r['item']}\n\t{r['evidence']}\n\tfix: {r['fix']}")
sys.exit(1 if c.get("conflict") else 0)
