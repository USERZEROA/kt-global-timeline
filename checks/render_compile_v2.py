"""Compile check of the rendered v2 results (analysis/render_v2.py) in the manuscript. Synthetic rendered files only
(checks/test_render_v2.py --emit). Run on a compute node, not a login node.

python3 -I render_compile_v2.py <manuscript dir> <rendered sets dir> <work dir> [<page_fixture_v2.py dir>]

1. The manuscript as it is (placeholders of results_macros.tex and results_gaps.tex, no numbers_v2.tex) is compiled as
   main_anon and main_arxiv (pdflatex, bibtex, pdflatex x 3, as build.sbatch): the reference for the page breaks.
2. For each rendered set (T1, T2, H6FAIL): the same manuscript with the set's numbers_v2.tex and tables_v2.tex. main.tex
   takes the rows of Table 3 and Table 4 from \\vTabGapRows and \\vTabRankRows (a manuscript of before 2026-12-13 evening,
   with the rows written out, is patched to these two macros, each block found exactly once). Reported for both versions:
   LaTeX errors, undefined control sequences, "??" in the text of the main pages (pdftotext up to \\EndMainPage), the
   title on page 1, the page count, the end of the main text (\\EndMainPage, \\EndMainY) and the page of every main-text
   label, against the reference.
3. paper/page_fixture_v2.py on the T1 set (both versions): every verdict changed, the end of the main text and the
   labels must not move, and the main text has at most nine pages.
Exit 1 if any check fails.

Inputs of analysis/render_v2.py on the day of the first reading (render configuration; each run output must carry the
header sidecar that analysis/run_registered.py writes, and its sidecar must name the manifest that verdicts.py read):
  verdicts_json     written by analysis/verdicts.py from verdicts_config (registered step after the runs below)
  verdicts_config   the configuration verdicts.py read (registration/verdicts_config_v24.json filled in by the launcher;
                    it names run F, ours_results/p1n/pykt_fidelity.json, for rule 8)
  facts             JSON filled in at the push of the input-manifest hash (Addendum v2.2 section 1.6 steps 5-6,
                    NOTES_2026-12-13.md): second_receipt (RFC 3161 time of the second receipt), manifest_push {time,
                    commit}, first_reading (time of the first v2 reading in the read log; must equal
                    read_log.first_v2_reading when verdicts.py read one), inv_new {n_dirs, all_pass} (the invariant
                    checks of section 9.6 on the arm directories added for the extension), data_rows {junyi2015,
                    slepemapy: time_source, T, scored_after_T, unseen_share} (split metadata of tab:data), span_months
                    [lo, hi] (post-cut-off period over the ten benchmarks), optional manifest_sha256
  run_b             {"50": ours_results/gt/gt_paired3_q50_v2_s0.json (run B_s0_q50),
                     "90": ours_results/gt/gt_paired3_q90_v2_s0.json (run B_s0_q90)}  (analysis/gt_analyze3.py)
  run_c_junyi       {"s0": ours_results/p1n/p1_rank_horizon_q70_v2_s0_junyi2015.json (run C_s0_junyi2015),
                     "all": ours_results/p1n/p1_rank_horizon_q70_v2_all_junyi2015.json (run C_all_junyi2015)}
                    (analysis/p1_rank_horizon.py with FIRST_ATTEMPT=1, section 10.4)
  table63           registration/table_6_3.tsv (optional; appendix copy of Table 6.3)
"""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

TAB3_START = "\\multicolumn{8}{@{}l}{S$-$G} \\\\"
TAB3_END_BEFORE = "\\bottomrule\\end{tabular}\\end{table}"
TAB4_ROWS = ("Best-LR+ $-$ base qDKT & \\vHSixQdktS & \\vHSixQdktPG & \\PH{passes} \\\\",
             "Best-LR+ $-$ qdktb & \\vHSixQdktbS & \\vHSixQdktbPG & \\PH{passes} \\\\")
SET_FILES = ("numbers_v2.tex", "tables_v2.tex")
JOBS = ("main_anon", "main_arxiv")


def patch_main(text):
    """Table 3 rows -> \\vTabGapRows; Table 4 rows -> \\vTabRankRows (only for a manuscript that still writes them out)"""
    if "\\vTabGapRows" in text and "\\vTabRankRows" in text:
        return text
    i = text.find(TAB3_START)
    if i < 0 or text.find(TAB3_START, i + 1) >= 0:
        raise SystemExit("Table 3: the S-G panel heading is not found exactly once")
    j = text.find(TAB3_END_BEFORE, i)
    block = text[i:j]
    if block.count("\\GC") != 90 or "\\multicolumn{8}{@{}l}{S$-$PG}" not in block:
        raise SystemExit("Table 3: the block between the panel heading and \\bottomrule is not the 15-row table")
    text = text[:i] + "\\vTabGapRows\n" + text[j:]
    rows = "\n".join(TAB4_ROWS) + "\n"
    if text.count(rows) != 1:
        raise SystemExit("Table 4: the two pair rows are not found exactly once")
    return text.replace(rows, "\\vTabRankRows\n")


def run(cmd, cwd):
    return subprocess.run(cmd, cwd=str(cwd), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)


def build(d, job):
    for ext in ("aux", "bbl", "blg", "out", "log", "pdf"):
        p = d / f"{job}.{ext}"
        if p.exists():
            p.unlink()
    run(["pdflatex", "-interaction=nonstopmode", f"{job}.tex"], d)
    run(["bibtex", job], d)
    for _ in range(3):
        run(["pdflatex", "-interaction=nonstopmode", f"{job}.tex"], d)
    log = (d / f"{job}.log").read_text(encoding="latin-1") if (d / f"{job}.log").exists() else ""
    aux = (d / f"{job}.aux").read_text(encoding="latin-1") if (d / f"{job}.aux").exists() else ""
    pg = re.search(r"\\gdef ?\\EndMainPage ?\{(\d+)\}", aux)
    y = re.search(r"\\gdef ?\\EndMainY ?\{(-?\d+)\}", aux)
    labels = {m.group(1): int(m.group(2)) for m in re.finditer(r"\\newlabel\{([^}]*)\}\{\{[^}]*\}\{(\d+)\}", aux)}
    end = int(pg.group(1)) if pg else None
    pdf = (d / f"{job}.pdf").exists()
    txt = run(["pdftotext", "-f", "1", "-l", str(end), "-layout", f"{job}.pdf", "-"], d).stdout.decode("utf-8", "replace") if end and pdf else ""
    p1 = run(["pdftotext", "-f", "1", "-l", "1", f"{job}.pdf", "-"], d).stdout.decode("utf-8", "replace") if pdf else ""
    info = run(["pdfinfo", f"{job}.pdf"], d).stdout.decode("utf-8", "replace") if pdf else ""
    pages = re.search(r"Pages:\s+(\d+)", info)
    main_pages = None if end is None or not y else end - 1 + min(1.0, max(0.0, 1 - int(y.group(1)) / ((648 + 72) * 65536)))
    return {"errors": [l for l in log.splitlines() if l.startswith("!")][:20],
            "undefined_cs": len(re.findall(r"Undefined control sequence", log)),
            "end_page": end, "end_y": int(y.group(1)) if y else None, "main_pages": main_pages,
            "pages": int(pages.group(1)) if pages else None,
            "labels_main": {k: v for k, v in labels.items() if end and v <= end},
            "qq_main": txt.count("??"), "title_page1": " ".join(p1.split()[:20])}


def main():
    ms, sets, work = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    fx_dir = Path(sys.argv[4]) if len(sys.argv) > 4 else Path(__file__).resolve().parent
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    ign = shutil.ignore_patterns("build", "*.bak*", "*.aux", "*.log", "*.bbl", "*.blg", "*.out", "numbers_v2.tex",
                                 "tables_v2.tex", "main_anon.pdf", "main_arxiv.pdf")
    res, fails = {}, []
    base = work / "placeholders"
    shutil.copytree(ms, base, ignore=ign)
    (base / "main.tex").write_text(patch_main((base / "main.tex").read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
    res["placeholders"] = {j: build(base, j) for j in JOBS}
    for s in sorted(p.name for p in sets.iterdir() if p.is_dir()):
        d = work / s
        shutil.copytree(ms, d, ignore=ign)
        for f in SET_FILES:
            shutil.copy(sets / s / f, d / f)
        (d / "main.tex").write_text(patch_main((d / "main.tex").read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
        res[s] = {}
        for j in JOBS:
            r = build(d, j)
            res[s][j] = r
            b = res["placeholders"][j]
            if r["errors"] or r["undefined_cs"]:
                fails.append(f"{s}/{j}: LaTeX errors {r['errors'][:3]} / undefined control sequences {r['undefined_cs']}")
            if r["qq_main"]:
                fails.append(f"{s}/{j}: {r['qq_main']} '??' in the main text")
            if r["main_pages"] is None or r["main_pages"] > 9:
                fails.append(f"{s}/{j}: main text {r['main_pages']} pages (> 9)")
            if (r["end_page"], r["end_y"]) != (b["end_page"], b["end_y"]):
                dy = None if None in (r["end_y"], b["end_y"]) else (r["end_y"] - b["end_y"]) / 65536
                fails.append(f"{s}/{j}: end of main text page {r['end_page']} y {r['end_y']} vs placeholders page "
                             f"{b['end_page']} y {b['end_y']} (moves {dy} pt; positive = up)")
            moved = {k: (b["labels_main"].get(k), v) for k, v in r["labels_main"].items() if b["labels_main"].get(k) != v}
            moved.update({k: (v, None) for k, v in b["labels_main"].items() if k not in r["labels_main"]})
            if moved:
                fails.append(f"{s}/{j}: main-text labels change page {moved}")
    if (sets / "T1").is_dir():
        sys.path.insert(0, str(fx_dir))
        import page_fixture_v2 as PF
        for j in JOBS:
            fres, ffails, _ = PF.run(work / "T1", j)
            res[f"page_fixture_T1_{j}"] = {k: {"end_page": v["end_page"], "end_y": v["end_y"], "main_pages": PF.main_pages(v)}
                                           for k, v in fres.items()}
            fails += [f"page_fixture_v2 (T1, {j}): {x}" for x in ffails]
    res["failures"] = fails
    (work / "render_compile_v2.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    print(f"render_compile_v2: {len(fails)} failures")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
