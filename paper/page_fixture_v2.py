"""Page and placement fixture of Addendum v2.2, section 7 "Order of cuts" (l.425); work item A06.

Compiled with the official style, the main text has at most nine pages; changing the verdict of any H from "holds" to
"does not hold" or "not evaluable" changes neither the page count nor the location of any item; every H item is found at
its listed location (its subsection label) with its named appendix location present. Coordinator decision on A-36
(2026-12-13; l.395 "the space each item takes is the same whatever its result"): ANY movement of the end of the main
text, including a shift within the last page, is a failure. The skeleton's line 425 (the H6 verdict sentence, which
moved the end by 57.4 pt in the first page-fixture run) is rewritten at the writing stage as a fixed-length slot (decision A-38);
this fixture is rerun after that rewrite and its result then counts.

The skeleton (paper1/main_neurips_SKELETON_9p.tex, not public) writes the end of the main text to the .aux file with
\\markendmain (\\EndMainPage, \\EndMainY). For each variant this script writes a wrapper that overrides the six verdict
macros \\tbdH...Verdict at \\begin{document} and inputs the skeleton, compiles it twice with pdflatex (the
skeleton's .bbl is reused, so no bibtex run), and compares the end-of-main position and the pages of the placement
labels with those of the variant in which every hypothesis holds. Run in a scratch copy of the skeleton folder.

python3 -I page_fixture_v2.py <skeleton dir copy> [main_neurips_SKELETON_9p]
"""
import re
import shutil
import subprocess
import sys
from pathlib import Path

HYP = ("one", "two", "three", "four", "five", "six")
WORDS = ("holds", "does not hold", "not evaluable")
LABELS = ("tab:hyp", "sec:h1", "sec:h3", "sec:h4", "sec:h5", "sec:h6", "app:dev", "app:confirm", "app:protocol",
          "app:res-h1", "app:res-h2", "app:res-h3", "app:res-h4", "app:res-h5", "app:res-h6", "app:secondary")
MAX_MAIN_PAGES = 9
TEXTHEIGHT_SP = 648 * 65536            # version text height of the style (648 pt), for the fraction of the last page


def wrapper(main, verdicts):
    ov = "".join(f"\\renewcommand{{\\tbdH{h}Verdict}}{{\\PH{{{w}}}}}" for h, w in zip(HYP, verdicts))
    return f"\\AtBeginDocument{{{ov}}}\n\\input{{{main}}}\n"


def compile_variant(d, main, name, verdicts):
    (d / f"{name}.tex").write_text(wrapper(main, verdicts), encoding="utf-8")
    if (d / f"{main}.bbl").exists():
        shutil.copy(d / f"{main}.bbl", d / f"{name}.bbl")
    for _ in range(2):
        subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"], cwd=d,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    aux = (d / f"{name}.aux").read_text(encoding="latin-1")
    pg = re.search(r"\\gdef ?\\EndMainPage ?\{(\d+)\}", aux)
    y = re.search(r"\\gdef ?\\EndMainY ?\{(-?\d+)\}", aux)
    labels = {}
    for lab in LABELS:
        m = re.search(r"\\newlabel\{" + re.escape(lab) + r"\}\{\{[^}]*\}\{(\d+)\}", aux)
        labels[lab] = int(m.group(1)) if m else None
    return {"end_page": int(pg.group(1)) if pg else None, "end_y": int(y.group(1)) if y else None, "labels": labels}


def main_pages(r):
    """main-text pages as (end page - 1) + used fraction of the last page (pdflastypos counts from the page bottom)"""
    if r["end_page"] is None or r["end_y"] is None:
        return None
    return r["end_page"] - 1 + min(1.0, max(0.0, 1 - r["end_y"] / (TEXTHEIGHT_SP + 72 * 65536)))


def variants():
    """(name, verdicts): every H changed alone to each failing word, then all six changed together"""
    out = []
    for i in range(len(HYP)):
        for w in WORDS[1:]:
            v = ["holds"] * 6
            v[i] = w
            out.append((f"H{i + 1} {w}", f"fx_h{i + 1}_{w.replace(' ', '')}", v))
    for w in WORDS[1:]:
        out.append((f"all {w}", f"fx_all_{w.replace(' ', '')}", [w] * 6))
    return out


def judge(results):
    """failures of the fixture from the compiled positions ({name: {"end_page", "end_y", "labels"}}, with "all hold" the
    reference): more than nine main pages, a missing placement label, or any variant whose end page, end position
    (any movement, decision A-36) or label pages differ from the reference"""
    base = results["all hold"]
    if base["end_page"] is None or base["end_y"] is None:
        return ["the skeleton did not compile or wrote no \\EndMainPage"]
    fails = []
    if base["end_page"] > MAX_MAIN_PAGES:
        fails.append(f"main text ends on page {base['end_page']} (> {MAX_MAIN_PAGES})")
    missing = [k for k, v in base["labels"].items() if v is None]
    if missing:
        fails.append(f"placement labels missing: {missing}")
    for name, r in results.items():
        if name == "all hold":
            continue
        if r["end_page"] != base["end_page"]:
            fails.append(f"{name}: page count changes ({r['end_page']} vs {base['end_page']})")
        elif r["end_y"] != base["end_y"]:
            dy = None if r["end_y"] is None else (r["end_y"] - base["end_y"]) / 65536
            fails.append(f"{name}: end of main text moves {dy if dy is None else f'{dy:+.1f}'} pt on page {r['end_page']} "
                         f"(l.395: the same space whatever the result; decision A-36)")
        if r["labels"] != base["labels"]:
            diff = {k: (base["labels"].get(k), r["labels"].get(k)) for k in LABELS if base["labels"].get(k) != r["labels"].get(k)}
            fails.append(f"{name}: labels move {diff}")
    return fails


def run(d, main):
    d = Path(d)
    results = {"all hold": compile_variant(d, main, "fx_allhold", ["holds"] * 6)}
    if results["all hold"]["end_page"] is not None:
        for name, fname, v in variants():
            results[name] = compile_variant(d, main, fname, v)
    return results, judge(results), []


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    res, fails, warns = run(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "main_neurips_SKELETON_9p")
    for k, r in res.items():
        print(f"{k:22s} end page {r['end_page']} y {r['end_y']} main pages {main_pages(r)}")
    print(f"labels (page): {res['all hold']['labels']}")
    for w in warns:
        print("WARN", w)
    for f in fails:
        print("FAIL", f)
    print(f"page_fixture_v2: {len(res)} compilations, {len(fails)} failures")
    sys.exit(1 if fails else 0)
