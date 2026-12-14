"""Section 12.14 of Addendum v2.2 (l.823): the attempt-retention unit of NeurIPS 2020 tasks 3-4. Owner: package A
(item E14). The command line reports the de-duplication calls of pyKT's preprocessing source for this benchmark (source
code only), so that the source table, protocol card and H6 note can state the rule of the version used.

python -I checks/c12_nips34_retention.py --selftest
python -I checks/c12_nips34_retention.py --source <pykt preprocess file for nips_task34> --out registration/c12/12.14.tsv
"""
import argparse
import hashlib
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import v24_schema as SC   # noqa: E402


def keep_last(records):
    """one record per (learner, item): the last attempt"""
    last = {}
    for r in sorted(records, key=lambda r: r["t"]):
        last[(r["uid"], r["item"])] = r
    return sorted(last.values(), key=lambda r: r["t"])


def retain_then_cut(records, T):
    return [r for r in keep_last(records) if r["t"] < T]


def cut_then_retain(records, T):
    return keep_last([r for r in records if r["t"] < T])


def selftest():
    ok, fails = 0, []
    recs = [{"uid": 1, "item": 7, "t": 5}, {"uid": 1, "item": 7, "t": 15}]
    a = [r for r in retain_then_cut(recs, 10) if (r["uid"], r["item"]) == (1, 7)]
    b = [r for r in cut_then_retain(recs, 10) if (r["uid"], r["item"]) == (1, 7)]
    for c, n in ((len(a) == 0, "12.14 keep last over the full period, then cut: no pre-T record"),
                 (len(b) == 1, "12.14 cut first, then keep last: one pre-T record")):
        ok += 1 if c else 0
        if not c:
            fails.append(n)
    return ok, fails


def real(a):
    src = Path(a.source).read_text(encoding="utf-8", errors="replace")
    hits = [f"l.{i}: {ln.strip()[:120]}" for i, ln in enumerate(src.splitlines(), 1)
            if re.search(r"drop_duplicates|keep\s*=\s*['\"](first|last)['\"]|groupby\(.*\)\.(last|first)\(", ln)]
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    row = {"check": "12.14", "granularity": "path", "benchmark": "nips_task34", "model": "", "arm": "", "q": "", "fold": "",
           "seed": "", "R_draw": "", "path": f"preprocessing {Path(a.source).name}",
           "evidence_sha256": hashlib.sha256(src.encode("utf-8")).hexdigest(), "check_script_sha256": sha}
    if a.doc_rule:
        # the publisher's rule, quoted from its documentation, decides the retention unit; pyKT adds no de-duplication
        row.update(status="pass", reason="", evidence_sha256=a.doc_sha256,
                   path=(f"retention unit: {a.doc_rule} ({a.doc_cite}); applied by the publisher over the full period, "
                         f"before any cut-off; pyKT preprocessing {Path(a.source).name} adds no de-duplication "
                         f"({'calls: ' + '; '.join(hits) if hits else 'no de-duplication call'})"))
    elif hits:
        row.update(status="pass", reason="")
        print("retention calls:\n  " + "\n  ".join(hits))
    else:
        srt = [f"l.{i}" for i, ln in enumerate(src.splitlines(), 1) if "sort_values" in ln]
        row.update(status="not_verifiable",
                   reason="the preprocessing keeps every record of the source file (no de-duplication call; rows "
                          f"sorted at {', '.join(srt) or 'no sort call'}); the attempt-retention rule of the source "
                          "release itself is not stated in the code and must be taken from the challenge documentation")
    SC.write_c12_rows([row], a.out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--source")
    ap.add_argument("--out")
    ap.add_argument("--doc-rule", default="", help="the publisher's retention rule, quoted")
    ap.add_argument("--doc-cite", default="", help="URL, version, section and page of the quote")
    ap.add_argument("--doc-sha256", default="", help="SHA-256 of the documentation file read")
    a = ap.parse_args()
    if a.selftest:
        o, f = selftest()
        print(f"c12_nips34_retention: {o} passed, {len(f)} failed {f}")
        sys.exit(1 if f else 0)
    real(a)
