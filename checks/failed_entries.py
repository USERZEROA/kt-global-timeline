"""Failed inputs for verdicts.py (request A-R6 of package A): every manifest entry that failed a validity check, and
every named cell resolved as failed, from the records of the checks only (no prediction is opened here). Code of
Addendum v2.4b, owner package D.

Stages (Addendum v2.2, sections 4.2(a), (d), 5.3, 9.6):
  write_attest     a prediction entry with attestation 'none' (written after the deployment without a passing
                   write-time attestation; the reason of the ledger's last failing line for that path, if any)
  finite_check     FAIL rows of checks/finite_check.py (finiteness after the manifest hash)
  blind_keys       FAIL rows of the key and label check before a registered run (prechecks.tsv of
                   analysis/run_registered.py, whose stage text names the check)
  resolved_failed  named cells that checks/freeze_time.py status resolved as failed after two retries (cell level,
                   no entry ID)
A failed fold makes its cell missing under section 4.2(c); verdicts.py marks the cell missing with the stage.

Outputs: failed_entries.tsv (columns FE_COLUMNS) and failed_entries.json {"schema": "FE/1", "manifest_sha256",
"entry_ids": sorted unique IDs, "cells_failed": [{"model", "benchmark", "arm", "q", "seed", "R_draw", "stage",
"reason"}], "sources": {file: sha256}}.

python -I failed_entries.py --manifest M.json --out DIR [--ledger L] [--finite finite_check.tsv ...]
                            [--prechecks prechecks.tsv ...] [--freeze-cells freeze_cells.tsv]
"""
import argparse
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent / "analysis"))
import v24d_common as C  # noqa: E402
import v24_io  # noqa: E402
import v24_schema as VS  # noqa: E402

FE_COLUMNS = ("entry_id", "path", "benchmark", "model_variant", "canonical_arm", "q", "fold", "seed", "R_draw", "stage",
              "reason", "source")


def read_tsv(p):
    return list(csv.DictReader(open(p, encoding="utf-8"), delimiter="\t"))


def build(a):
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    by_id = {e["entry_id"]: e for e in man["entries"]}
    rows, sources = [], {}

    def add(eid, stage, reason, src):
        e = by_id.get(eid)
        if e is None:
            raise SystemExit(f"{src}: entry {eid} is not in the manifest")
        r = e.get("role") or {}
        rows.append({"entry_id": eid, "path": e["path"], **{k: ("" if r.get(k) is None else r.get(k)) for k in VS.ROLE_FIELDS
                                                           if k != "model_variant"},
                     "model_variant": r.get("model_variant", ""), "stage": stage, "reason": reason, "source": Path(src).name})
    last_fail = {}
    if a.ledger and Path(a.ledger).is_file():
        sources[a.ledger] = C.sha256_file(a.ledger)
        for ln in open(a.ledger, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                if not r.get("pass"):
                    last_fail[r["file"]] = r.get("reason", "")
    for e in man["entries"]:
        if e["kind"] == "prediction" and e["attestation"] == "none":
            add(e["entry_id"], "write_attest", last_fail.get(e["path"]) or "no passing write-time attestation (section 5.3)",
                a.ledger or "manifest")
    for f in a.finite or []:
        sources[f] = C.sha256_file(f)
        for r in read_tsv(f):
            if r["result"] == "FAIL" and r["attestation"] != "none":
                add(r["entry_id"], "finite_check", r["reason"], f)
    for f in a.prechecks or []:
        sources[f] = C.sha256_file(f)
        for r in read_tsv(f):
            st = "finite_check" if r["stage"].startswith("finiteness") else "blind_keys"
            if st == "finite_check" and any(x["entry_id"] == r["entry_id"] and x["stage"] in ("finite_check", "write_attest")
                                            for x in rows):
                continue
            add(r["entry_id"], st, r["stage"], f)
    cells = []
    if a.freeze_cells and Path(a.freeze_cells).is_file():
        sources[a.freeze_cells] = C.sha256_file(a.freeze_cells)
        for r in read_tsv(a.freeze_cells):
            if r["state"].startswith("failed"):
                parts = r["cell"].split("|")
                if len(parts) != 4:
                    continue                          # Addendum v2.3 experiment fits are named by task, not by cell
                m, b, tag, seed = parts
                try:
                    arm, q, rd, _f = v24_io.canonical_from_tag(tag)
                except ValueError:
                    arm, q, rd = tag, None, None
                cells.append({"model": VS.MODEL_ALIASES.get(m, m), "benchmark": b, "arm": arm, "q": q or "", "seed": seed,
                              "R_draw": rd or "", "stage": "resolved_failed", "reason": r.get("open_reasons", "")})
    seen, uniq = set(), []
    for r in rows:
        k = (r["entry_id"], r["stage"])
        if k not in seen:
            seen.add(k); uniq.append(r)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "failed_entries.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, FE_COLUMNS, delimiter="\t", lineterminator="\n"); w.writeheader()
        w.writerows(sorted(uniq, key=lambda r: (r["entry_id"], r["stage"])))
    res = {"schema": "FE/1", "manifest_sha256": C.sha256_file(a.manifest),
           "entry_ids": sorted({r["entry_id"] for r in uniq}), "cells_failed": cells,
           "sources": {Path(k).name: v for k, v in sources.items()}}
    VS.dump_json(res, out / "failed_entries.json")
    print(f"failed entries {len(res['entry_ids'])} ({len(uniq)} rows); cells resolved as failed {len(cells)}")
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True); ap.add_argument("--out", required=True); ap.add_argument("--ledger", default="")
    ap.add_argument("--finite", nargs="*"); ap.add_argument("--prechecks", nargs="*"); ap.add_argument("--freeze-cells", default="")
    build(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
