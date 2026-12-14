"""Collection of the section 12 checks (Addendum v2.2, section 12(b)-(d); interface S11). Code of Addendum v2.4b, owner
package D. Each check script writes registration/c12/<check>.tsv in the columns of v24_schema.C12_COLUMNS; this script
merges them into registration/c12_results.tsv, derives one status per cell and check (v24_schema.aggregate_c12; a cell
has one status per check, decision log item 22), and gives the fold counts of section 12(d).

Check 12.10 (checks/c12_bestlr.py, Addendum v2.4a) writes the earlier five columns (check, fit_or_path, status, reason,
evidence_sha256). Each of its rows becomes one row of granularity 'path' with check '12.10', path = "<fit_or_path>
[<part>]", empty fit fields and check_script_sha256 = SHA-256 of the committed c12_bestlr.py. The NeurIPS 2020 tasks 3-4
parts (presentation time, smoothing prior, learner-ID coefficient) are then bound to the fits they concern: Best-LR+,
NeurIPS 2020 tasks 3-4, S and PG (q = 0.7), folds 0-4, seed 0 (section 12.10 and section 12(b): "12.10 and 12.11 for
presentation-time readings of H6"). By section 12(c) a proven code path covers the fits bound to that code version,
the binding being shown from scheduler and file metadata: a fit listed in --binding with the writer SHA-256 of the
tested kt25_bestlrplus.py gets the path status; any other fit gets 'not_verifiable' with the reason that its binding to
the tested version is not shown, whatever the path status (registered reading of 12(c)); the reason names the path
status as the sensitivity reading in which the path status covers every such fit. The ASSISTments 2009 part labels the
ranking row (adapted or ordinal) and stays a path row.

Section 12(d) fold counts for a named comparison: folds in which every applicable check of every fit of both arms
passed; folds with at least one mismatch; the other folds (some check not verifiable or not run).

python -I c12_collect.py merge --dir registration/c12 --out registration/c12_results.tsv --cells-out registration/c12_cells.tsv
                               [--bestlr-results c12_bestlr_results.tsv --bestlr-decision c12_bestlr_decision.json
                                --bestlr-script checks/c12_bestlr.py --binding fit_versions.tsv]
python -I c12_collect.py fold-counts --results registration/c12_results.tsv --comparison COMP.json
COMP.json: {"checks": ["12.1", ...], "fits": [{"benchmark", "model", "arm", "q", "seed", "R_draw"}, ...], "folds": [0..4]}
"""
import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "analysis"))
import v24d_common as C  # noqa: E402
import v24_schema as VS  # noqa: E402

SCRIPT_SHA = C.sha256_file(Path(__file__))
CELL_KEY = ("check", "benchmark", "model", "arm", "q", "seed", "R_draw")
BLR_FITS = [{"benchmark": "nips_task34", "model": "bestlrplus", "arm": "S", "q": "", "seed": "0", "R_draw": ""},
            {"benchmark": "nips_task34", "model": "bestlrplus", "arm": "PG", "q": "70", "seed": "0", "R_draw": ""}]


def read_rows(path, cols):
    with open(path, encoding="utf-8", newline="") as fh:
        rd = csv.DictReader(fh, delimiter="\t")
        if tuple(rd.fieldnames or ()) != tuple(cols):
            raise SystemExit(f"{path}: columns must be {cols}")
        return list(rd)


def legacy_bestlr(results, script_sha, decision=None, binding=None):
    rows = []
    for r in read_rows(results, VS.C12_LEGACY_COLUMNS):
        rows.append({"check": "12.10", "granularity": "path", "benchmark": "", "model": "", "arm": "", "q": "", "fold": "",
                     "seed": "", "R_draw": "", "path": f"{r['fit_or_path']} [{r['check']}]", "status": r["status"],
                     "reason": r["reason"], "evidence_sha256": r["evidence_sha256"], "check_script_sha256": script_sha})
    nips = [r for r in rows if "ASSISTments 2009" not in r["path"]]
    path_status = VS.aggregate_c12(r["status"] for r in nips) if nips else "not_verifiable"
    tested = (decision or {}).get("inputs", {}).get("source_sha256", {}).get("kt25_bestlrplus.py")
    bound = {}
    for b in (binding or []):
        bound[(b["benchmark"], b["model"], b["arm"], b["q"], str(b["fold"]), str(b["seed"]))] = b["writer_sha256"]
    for fit in BLR_FITS:
        for f in range(5):
            w = bound.get((fit["benchmark"], fit["model"], fit["arm"], fit["q"], str(f), fit["seed"]))
            ok = tested is not None and w == tested
            st = path_status if ok else "not_verifiable"
            why = ("" if st == "pass" else
                   (f"code path status {path_status}" if ok else
                    f"code path status {path_status}; the binding of this fit to the tested kt25_bestlrplus.py is not "
                    f"shown (section 12(c)); sensitivity without the binding: {path_status}"))
            rows.append({"check": "12.10", "granularity": "fold", **{k: fit[k] for k in ("benchmark", "model", "arm", "q",
                                                                                         "seed", "R_draw")},
                         "fold": str(f), "path": "bound from the 12.10 path rows", "status": st, "reason": why,
                         "evidence_sha256": C.sha256_bytes(json.dumps(sorted(r["evidence_sha256"] for r in nips)).encode()),
                         "check_script_sha256": script_sha})
    return rows


def cells(rows):
    g = defaultdict(list)
    for r in rows:
        if r["granularity"] == "fold":
            g[tuple(r[k] for k in CELL_KEY)].append(r["status"])
    return [{**dict(zip(CELL_KEY, k)), "folds": len(v), "status": VS.aggregate_c12(v)} for k, v in sorted(g.items())]


def merge(a):
    rows = []
    for p in sorted(Path(a.dir).glob("*.tsv")) if a.dir and Path(a.dir).is_dir() else []:
        if open(p, encoding="utf-8").read(1) == "#":    # metadata tables kept beside the results (e.g. cokt_versions.tsv)
            print(f"not a result table (comment header), skipped: {p.name}")
            continue
        rows += read_rows(p, VS.C12_COLUMNS)
    if a.bestlr_results:
        dec = json.loads(Path(a.bestlr_decision).read_text(encoding="utf-8")) if a.bestlr_decision else None
        bnd = list(csv.DictReader(open(a.binding, encoding="utf-8"), delimiter="\t")) if a.binding else None
        rows += legacy_bestlr(a.bestlr_results, C.sha256_file(a.bestlr_script), dec, bnd)
    VS.write_c12_rows(rows, a.out)
    cr = cells(rows)
    with open(a.cells_out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, list(CELL_KEY) + ["folds", "status"], delimiter="\t", lineterminator="\n")
        w.writeheader(); w.writerows(cr)
    n = defaultdict(int)
    for r in rows:
        n[r["status"]] += 1
    print(f"section 12 rows {len(rows)} {dict(n)}; cells {len(cr)}; results SHA-256 {C.sha256_file(a.out)}")
    return rows


def fold_counts(rows, comp):
    """section 12(d): (passed, mismatch, other) folds for a comparison's fits and applicable checks"""
    idx = defaultdict(list)
    for r in rows:
        if r["granularity"] == "fold":
            idx[(r["check"], r["benchmark"], r["model"], r["arm"], r["q"], r["seed"], r["R_draw"], r["fold"])].append(r["status"])
    out = {"passed": 0, "mismatch": 0, "other": 0, "per_fold": {}}
    for f in comp.get("folds", [0, 1, 2, 3, 4]):
        sts = []
        for fit in comp["fits"]:
            for ch in comp["checks"]:
                k = (ch, fit["benchmark"], fit["model"], fit["arm"], str(fit.get("q", "")), str(fit.get("seed", "0")),
                     fit.get("R_draw", ""), str(f))
                sts += idx.get(k, ["not_verifiable"])           # a check with no row for a fit is not verified
        st = "mismatch" if "mismatch" in sts else ("passed" if all(s in ("pass", "not_applicable") for s in sts) else "other")
        out[st] += 1
        out["per_fold"][str(f)] = st
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("merge"); p.add_argument("--dir", default=""); p.add_argument("--out", required=True)
    p.add_argument("--cells-out", required=True); p.add_argument("--bestlr-results", default="")
    p.add_argument("--bestlr-decision", default=""); p.add_argument("--bestlr-script", default="")
    p.add_argument("--binding", default="")
    p = sub.add_parser("fold-counts"); p.add_argument("--results", required=True); p.add_argument("--comparison", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "merge":
        merge(a)
    else:
        res = fold_counts(read_rows(a.results, VS.C12_COLUMNS), json.loads(Path(a.comparison).read_text(encoding="utf-8")))
        print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
