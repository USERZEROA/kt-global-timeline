"""Section 12.16 of Addendum v2.2 (l.827): units of the external references. Owner: package A (item E16).

For the concept-level models of the four reference benchmarks, the length unit of fitting and scoring, reset or sliding
windows, row starts and scoreable targets are recorded and marked matched, different or unrecorded. The command line
reads a units table written from the reference sources and the local code (one row per model and benchmark) and maps
matched -> pass, different -> mismatch (the histories differ; numerical closeness is not read as a matched history),
unrecorded -> not_verifiable. Section 12(b) does not apply 12.16 to any verdict cell.

python -I checks/c12_ext_units.py --selftest
python -I checks/c12_ext_units.py --units <units.tsv> --out registration/c12/12.16.tsv
  units.tsv: model, benchmark, ref_unit, local_unit, ref_window, local_window, ref_row_start, local_row_start,
             ref_scorable_targets, local_scorable_targets, source; lines starting with '#' before the header are comments
             (the provenance line of the table). The four columns of row starts and scorable targets are optional for
             old tables; a value 'unrecorded' (or empty) in any of them makes a row whose unit and window agree
             'unrecorded' rather than 'matched' (l.827 records all four items).
"""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis"))
import v24_schema as SC   # noqa: E402


def row_starts(concepts_per_question, L=200, unit="question"):
    """question index (1-based) at which each row starts when rows are cut every L positions without overlap, counting
    positions by question or by expanded concept"""
    starts, pos = [1], 0
    for qi, k in enumerate(concepts_per_question, 1):
        w = 1 if unit == "question" else k
        if pos + w > L and pos > 0:
            starts.append(qi)
            pos = 0
        pos += w
        if pos == L and qi < len(concepts_per_question):
            starts.append(qi + 1)
            pos = 0
    return sorted(set(starts))


ITEMS = (("ref_unit", "local_unit"), ("ref_window", "local_window"), ("ref_row_start", "local_row_start"),
         ("ref_scorable_targets", "local_scorable_targets"))


def _known(v):
    return bool(v) and v.strip().lower() != "unrecorded"


def mark(ref_unit, local_unit, ref_window, local_window, extra=None):
    """l.827: different if a recorded item differs; unrecorded if an item is not recorded and none differs; matched if
    every item is recorded and equal. extra: [(ref, local)] for the row start and scorable-target items."""
    pairs = [(ref_unit, local_unit), (ref_window, local_window)] + list(extra or [])
    if any(_known(a) and _known(b) and a != b for a, b in pairs):
        return "different"
    if not all(_known(a) and _known(b) for a, b in pairs):
        return "unrecorded"
    return "matched"


def read_units(path):
    """the units table without its leading '#' comment lines"""
    with open(path, encoding="utf-8", newline="") as fh:
        lines = [ln for ln in fh.read().splitlines() if not ln.startswith("#")]
    return list(csv.DictReader(lines, delimiter="\t"))


def selftest():
    ok, fails = 0, []
    cpq = [2] + [1] * 204
    for c, n in ((row_starts(cpq, unit="question")[:2] == [1, 201], "12.16 by question the second row starts at 201"),
                 (row_starts(cpq, unit="concept")[:2] == [1, 200], "12.16 by expanded concept it starts at 200"),
                 (mark("concept", "question", "reset", "reset") == "different", "12.16 different unit marked"),
                 (mark("", "question", "", "reset") == "unrecorded", "12.16 unrecorded"),
                 (mark("q", "q", "w", "w", [("unrecorded", "1, 201")]) == "unrecorded", "12.16 row start unrecorded"),
                 (mark("q", "q", "w", "w", [("1, 201", "1, 201"), ("2..n", "2..n")]) == "matched", "12.16 all four equal"),
                 (mark("c", "q", "w", "w", [("unrecorded", "x")]) == "different", "12.16 a differing item wins"),
                 (read_units_selftest(), "12.16 the provenance comment line is skipped")):
        ok += 1 if c else 0
        if not c:
            fails.append(n)
    return ok, fails


def read_units_selftest():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        f = Path(td) / "u.tsv"
        f.write_text("# prepared by x\nmodel\tbenchmark\nakt\tnips_task34\n", encoding="utf-8")
        return read_units(f) == [{"model": "akt", "benchmark": "nips_task34"}]


def real(a):
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    st = {"matched": "pass", "different": "mismatch", "unrecorded": "not_verifiable"}
    rows = []
    for r in read_units(a.units):
        mk = mark(r["ref_unit"], r["local_unit"], r["ref_window"], r["local_window"],
                  [(r.get(x), r.get(y)) for x, y in ITEMS[2:] if x in r or y in r])
        rows.append({"check": "12.16", "granularity": "path", "benchmark": r["benchmark"], "model": r["model"], "arm": "S",
                     "q": "", "fold": "", "seed": "", "R_draw": "", "path": f"reference {r['source']}",
                     "evidence_sha256": "", "check_script_sha256": sha, "status": st[mk],
                     "reason": "" if mk == "matched" else
                     f"{mk}: " + "; ".join(f"{x[4:]}: reference {r.get(x) or 'unrecorded'}, local {r.get(y) or 'unrecorded'}"
                                           for x, y in ITEMS if x in r)})
    SC.write_c12_rows(rows, a.out)
    print(f"{len(rows)} rows written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--units")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        o, f = selftest()
        print(f"c12_ext_units: {o} passed, {len(f)} failed {f}")
        sys.exit(1 if f else 0)
    real(a)
