"""Blind key and label check of prediction files (Addendum v2.2, section 1.3(b); decision U25 of Addendum v2.3; order of
section 9.6). Code of Addendum v2.4b, item D03. Committed with its SHA-256 before it is first run.

What it reads. Each prediction file is mapped with np.load(mmap_mode="r"); only rows 0, 1 and 3 (row, position, label)
are copied out of the map, and row 2 (the prediction) is never indexed, so its bytes are never read into a Python
object. A file whose array is not (4, n) floating point in C order is a FAIL with the reason "layout": in Fortran order
rows 0, 1 and 3 cannot be taken without paging in row 2, so such a file is not opened further.

What it compares. (1) With the expected keys generated independently from the test file, the fold and the declared
scoring domain by checks/expected_keys.py (v2.4a): every expected key must occur exactly once with its label and no
other key may occur. (2) With the other models of the same cell: files scored on the same split file (same bytes),
kind and fold must hold the same multiset of (row, position, label). A file that agrees with the other models but not
with the expected keys fails: when every model misses the same key and duplicates another key with the same label,
the check fails (fixture of section 1.3(b)). A file passes when it matches the expected keys exactly; a cell fails when
any of its files fails or when its files disagree with one another.

What it prints. PASS or FAIL and counts of mismatches per cell (model, benchmark, arm, cut-off, seed, R draw) and per
file; never a key, a label or a score. The prediction files of this study carry no independent item identifier and no
target trajectory: they link back to items only through the test keys (row, position), and every report says so.

When it may run (gate of v24d_common). Before V2_FREEZE and until the second receipt is verified, only on a synthetic
kit (mode synthetic: SYNTHETIC_KIT.json at the kit root). On real files only inside a registered run, after the
manifest digest is public and the second receipt is verified (mode registered: the verification record of
verify_receipts.py, the manifest whose digest it verified, and a verification time not later than now). Every run,
refused or not, is recorded in the read log (S10).

Plan (JSON list), one item per prediction file:
  {"file": path, "entry_id": "m:..." or "", "split_csv": path, "kind": "test"|"test_window"|"valid", "fold": int,
   "domain": "all", "T": null, "cell": {"model", "benchmark", "arm", "q", "seed", "R"}}
The plan is written by run_registered.py from the manifest and the binding (plan_from_manifest), or by a fixture.

python -I blind_keys.py --mode synthetic|registered --kit K --plan PLAN.json --read-log LOG --out DIR
                        [--verify-record VR.json --manifest M.json] [--run-id ID]
"""
import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expected_keys as EK  # noqa: E402
import v24d_common as C  # noqa: E402

SCRIPT_SHA = C.sha256_file(Path(__file__))
NO_ITEM_ID = ("keys only: the file holds (row, position, score, label) and links back to items only through the "
              "test keys; it carries no independent item identifier or target trajectory")
FILE_COLS = ["file", "entry_id", "model", "benchmark", "arm", "q", "seed", "R", "kind", "fold", "group", "n_expected",
             "n_observed", "missing", "extra", "duplicated_keys", "label_mismatch", "nonintegral", "agrees_with_cell",
             "layout", "result"]
CELL_COLS = ["model", "benchmark", "arm", "q", "seed", "R", "files", "files_failed", "missing", "extra",
             "duplicated_keys", "label_mismatch", "nonintegral", "disagree_with_cell", "result"]


def read_rows_013(path):
    """(layout_reason or '', row, pos, label) from a memory map; row 2 is never indexed"""
    try:
        A = np.load(path, mmap_mode="r", allow_pickle=False)
    except Exception as e:                       # truncated or not an .npy file
        return f"unreadable ({type(e).__name__})", None, None, None
    if A.ndim != 2 or A.shape[0] != 4 or A.dtype.kind != "f":
        return f"layout {tuple(A.shape)} {A.dtype} is not (4, n) float", None, None, None
    if not A.flags.c_contiguous:
        return "layout: not C order (rows 0, 1, 3 cannot be read without row 2)", None, None, None
    r, p, y = np.array(A[0]), np.array(A[1]), np.array(A[3])
    del A
    return "", r, p, y


def check_file(path, exp):
    """counts of one file against its expected keys; no value is returned"""
    lay, r, p, y = read_rows_013(path)
    if lay:
        return {"layout": lay, "n_expected": int(len(exp["row"])), "n_observed": None, "missing": None, "extra": None,
                "duplicated_keys": None, "label_mismatch": None, "nonintegral": None, "pass": False, "triples": None}
    integral = np.isfinite(r) & np.isfinite(p) & np.isfinite(y) & (r == np.floor(r)) & (p == np.floor(p)) & \
        (r >= 0) & (p >= 0) & ((y == 0) | (y == 1))
    nonint = int((~integral).sum())
    ri, pi, yi = r[integral].astype(np.int64), p[integral].astype(np.int64), y[integral].astype(np.int64)
    res = EK.compare_keys(ri, pi, yi, exp)
    res["n_observed"] = int(len(r))
    res["nonintegral"] = nonint
    res["pass"] = bool(res["pass"] and nonint == 0 and len(r) == len(exp["row"]))
    res["layout"] = "C (4, n) float"
    order = np.lexsort((yi, pi, ri))
    trip = np.stack([ri[order], pi[order], yi[order]]).astype("<i8")
    res["triples"] = hashlib.sha256(trip.tobytes() + str(nonint).encode()).hexdigest()   # kept in memory only
    return res


def run_plan(plan, kit_root=None):
    """(file rows, cell rows); expected keys are generated once per (split file, kind, fold, domain, T)"""
    exp_cache, csv_sha = {}, {}
    rows = []
    for it in plan:
        csvp = str(it["split_csv"])
        if csvp not in csv_sha:
            csv_sha[csvp] = C.sha256_file(csvp)
        key = (csvp, it.get("kind", "test"), it.get("fold"), it.get("domain", "all"), it.get("T"))
        if key not in exp_cache:
            exp_cache[key] = EK.expected_keys(csvp, key[1], key[2] if key[1] == "valid" else None, key[3], key[4])
        res = check_file(it["file"], exp_cache[key])
        cell = it.get("cell", {})
        rows.append({"file": it.get("rel") or str(it["file"]), "entry_id": it.get("entry_id", ""),
                     **{k: str(cell.get(k, "")) for k in ("model", "benchmark", "arm", "q", "seed", "R")},
                     "kind": key[1], "fold": "" if key[2] is None else int(key[2]),
                     "group": f"{csv_sha[csvp][:16]}|{key[1]}|{key[2]}|{key[3]}", "_res": res})
    # agreement with the other models of the same cell (same split bytes, kind, fold, domain)
    by_group = defaultdict(list)
    for r in rows:
        by_group[r["group"]].append(r)
    for g, rs in by_group.items():
        cnt = Counter(r["_res"]["triples"] for r in rs if r["_res"]["triples"])
        modal = cnt.most_common(1)[0][0] if cnt else None
        tie = len(cnt) > 1 and cnt.most_common(2)[0][1] == cnt.most_common(2)[1][1]
        for r in rs:
            t = r["_res"]["triples"]
            r["agrees_with_cell"] = "only file" if len(rs) == 1 else (
                "no" if (t is None or t != modal or tie) else "yes")
    out_rows = []
    for r in rows:
        res = r.pop("_res")
        ok = res["pass"]        # a file that matches the expected keys is right; disagreement is counted per cell
        out_rows.append({**r, **{k: ("" if res.get(k) is None else res[k]) for k in
                                 ("n_expected", "n_observed", "missing", "extra", "duplicated_keys", "label_mismatch",
                                  "nonintegral")}, "layout": res["layout"], "result": "PASS" if ok else "FAIL"})
    cells = defaultdict(list)
    for r in out_rows:
        cells[tuple(r[k] for k in ("model", "benchmark", "arm", "q", "seed", "R"))].append(r)
    cell_rows = []
    for k, rs in sorted(cells.items()):
        s = lambda f: sum(int(x[f]) for x in rs if x[f] != "")   # noqa: E731
        nf = sum(x["result"] == "FAIL" for x in rs)
        nd = sum(x["agrees_with_cell"] == "no" for x in rs)
        cell_rows.append({**dict(zip(("model", "benchmark", "arm", "q", "seed", "R"), k)), "files": len(rs),
                          "files_failed": nf, "missing": s("missing"), "extra": s("extra"),
                          "duplicated_keys": s("duplicated_keys"), "label_mismatch": s("label_mismatch"),
                          "nonintegral": s("nonintegral"), "disagree_with_cell": sum(x["agrees_with_cell"] == "no" for x in rs),
                          "result": "FAIL" if (nf or nd) else "PASS"})
    return out_rows, cell_rows


def write_tsv(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, cols, delimiter="\t", lineterminator="\n", extrasaction="ignore")
        w.writeheader(); w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("synthetic", "registered"), required=True)
    ap.add_argument("--kit", required=True); ap.add_argument("--plan", required=True)
    ap.add_argument("--read-log", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--verify-record", default=""); ap.add_argument("--manifest", default="")
    ap.add_argument("--run-id", default="")
    a = ap.parse_args(argv)
    t0 = C.now_et()
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    for it in plan:
        p = Path(it["file"])
        it["file"] = str(p if p.is_absolute() else Path(a.kit) / p)
        it["rel"] = Path(it["file"]).resolve().relative_to(Path(a.kit).resolve()).as_posix() \
            if C.under(it["file"], a.kit) else str(it["file"])
        s = Path(it["split_csv"]); it["split_csv"] = str(s if s.is_absolute() else Path(a.kit) / s)
    run_id = a.run_id or f"blind_keys_{t0.strftime('%Y%m%d_%H%M%S')}"
    files_log = [{"file": it["rel"], "entry_id": it.get("entry_id", "")} for it in plan]
    log_kw = dict(t0=t0, script="checks/blind_keys.py", script_sha256=SCRIPT_SHA, run_id=run_id,
                  purpose="Addendum v2.2 section 1.3(b): key and label check (rows 0, 1, 3 only)",
                  entry_ids=[it["entry_id"] for it in plan if it.get("entry_id")])
    try:
        g = C.gate(a.mode, a.kit, [it["file"] for it in plan], a.verify_record or None,
                   C.sha256_file(a.manifest) if a.manifest else None)
    except C.GateRefused as e:
        C.read_log_entry(a.read_log, files=files_log, status=str(e), shown="nothing (refused before any file was opened)",
                         **log_kw)
        print(str(e))
        return 5
    status = "error"
    try:
        rows, cells = run_plan(plan)
        status = "ok"
    finally:
        if status != "ok":
            C.read_log_entry(a.read_log, files=files_log, status=status, shown="nothing", **log_kw)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    write_tsv(out / "blind_keys_files.tsv", FILE_COLS, rows)
    write_tsv(out / "blind_keys_cells.tsv", CELL_COLS, cells)
    summ = {"script_sha256": SCRIPT_SHA, "run_id": run_id, "gate": g, "files": len(rows),
            "files_failed": sum(r["result"] == "FAIL" for r in rows), "cells": len(cells),
            "cells_failed": sum(c["result"] == "FAIL" for c in cells), "item_identity": NO_ITEM_ID,
            "files_tsv_sha256": C.sha256_file(out / "blind_keys_files.tsv"),
            "cells_tsv_sha256": C.sha256_file(out / "blind_keys_cells.tsv")}
    (out / "blind_keys.json").write_text(json.dumps(summ, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for c in cells:
        print(f"{c['result']} cell {c['model']}|{c['benchmark']}|{c['arm']}|q{c['q']}|seed {c['seed']}|{c['R'] or '-'}: "
              f"files {c['files']}, failed {c['files_failed']}; missing {c['missing']}, extra {c['extra']}, "
              f"duplicated {c['duplicated_keys']}, label mismatches {c['label_mismatch']}, non-integral {c['nonintegral']}, "
              f"disagree with the cell {c['disagree_with_cell']}")
    print(f"{'PASS' if not summ['cells_failed'] else 'FAIL'}: {summ['cells'] - summ['cells_failed']}/{summ['cells']} cells, "
          f"{summ['files'] - summ['files_failed']}/{summ['files']} files. {NO_ITEM_ID}.")
    C.read_log_entry(a.read_log, files=files_log, status="ok",
                     shown="PASS/FAIL and mismatch counts per cell and file (blind_keys_files.tsv, blind_keys_cells.tsv)",
                     **log_kw)
    return 0 if not summ["cells_failed"] else 2


if __name__ == "__main__":
    sys.exit(main())
