"""Finiteness check of prediction files that carry no write-time attestation (Addendum v2.2, section 4.2(d); decision
U21). Code of Addendum v2.4b, item D04.

Section 4.2(d): "A file written before this rule has no attestation: before V2_FREEZE only its header is checked
against the expected number of targets (1.3(a)), and its values are checked for finiteness after the manifest hash,
before any statistic is computed. A fold that fails then is failed at that stage." This script is that check. It runs
on the snapshot, after the manifest digest is public and the second receipt is verified (gate 'registered' of
v24d_common), or on a synthetic kit (gate 'synthetic').

Which entries. Every prediction entry of the input manifest (S8) whose attestation is 'awaiting_validation' (written
before the push of Addendum v2.2) or 'not_verifiable_pre_deployment' (written after the push and before the attestation
was deployed; the coordinator's decision says there should be none). With --run-id and --binding, only the entries
bound to that run. Entries attested at write time ('ledger:<n>') are not read again. Entries with attestation 'none'
(written after the deployment without an attestation) are not read: they are reported as "no write-time attestation:
not complete under section 5.3".

What it does with a file. Reads its bytes once, checks the SHA-256 against the manifest (a different file fails with
"bytes differ from the manifest"), parses the array from the same bytes, checks the layout (4, n) float and that
every value is finite. Output per entry: PASS or FAIL and the reason; no value, count of values or statistic of a score
is computed or written. Each run is recorded in the read log.

python -I finite_check.py --mode synthetic|registered --snapshot SNAP --manifest M.json --read-log LOG --out DIR
                          [--verify-record VR.json] [--binding B.json --run-id RUN]
"""
import argparse
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v24d_common as C  # noqa: E402

SCRIPT_SHA = C.sha256_file(Path(__file__))
TO_CHECK = ("awaiting_validation", "not_verifiable_pre_deployment")
COLS = ["entry_id", "path", "attestation", "stage", "result", "reason"]
STAGE = "finiteness check after the manifest hash, before any statistic (section 4.2(d))"


def check_bytes(raw, sha_expected):
    if C.sha256_bytes(raw) != sha_expected:
        return False, "bytes differ from the manifest"
    try:
        A = np.load(io.BytesIO(raw), allow_pickle=False)
    except Exception as e:
        return False, f"unreadable ({type(e).__name__})"
    if A.ndim != 2 or A.shape[0] != 4 or A.dtype.kind != "f":
        return False, "layout is not (4, n) float"
    ok = bool(np.isfinite(A).all())
    del A
    return ok, "" if ok else "non-finite value"


def select(manifest, binding=None, run_id=None):
    ents = [e for e in manifest["entries"] if e["kind"] == "prediction"]
    if run_id:
        b = binding["runs"][run_id]
        want = set(b["expected_entries"])
        ents = [e for e in ents if e["entry_id"] in want]
    return ents


def run(snapshot, manifest, binding=None, run_id=None):
    rows = []
    for e in select(manifest, binding, run_id):
        att = e["attestation"]
        if att.startswith("ledger:"):
            continue
        if att == "none":
            rows.append({"entry_id": e["entry_id"], "path": e["path"], "attestation": att, "stage": STAGE,
                         "result": "FAIL", "reason": "no write-time attestation: not complete under section 5.3"})
            continue
        if att not in TO_CHECK:
            raise ValueError(f"unknown attestation {att!r}")
        p = Path(snapshot) / e["path"]
        if not p.is_file():
            rows.append({"entry_id": e["entry_id"], "path": e["path"], "attestation": att, "stage": STAGE,
                         "result": "FAIL", "reason": "missing in the snapshot"})
            continue
        ok, why = check_bytes(p.read_bytes(), e["sha256"])
        rows.append({"entry_id": e["entry_id"], "path": e["path"], "attestation": att, "stage": STAGE,
                     "result": "PASS" if ok else "FAIL", "reason": why})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("synthetic", "registered"), required=True)
    ap.add_argument("--snapshot", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--read-log", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--verify-record", default=""); ap.add_argument("--binding", default=""); ap.add_argument("--run-id", default="")
    a = ap.parse_args(argv)
    t0 = C.now_et()
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    binding = json.loads(Path(a.binding).read_text(encoding="utf-8")) if a.binding else None
    sel = [e for e in select(man, binding, a.run_id or None) if not e["attestation"].startswith("ledger:")]
    log_kw = dict(t0=t0, script="checks/finite_check.py", script_sha256=SCRIPT_SHA,
                  run_id=a.run_id or f"finite_check_{t0.strftime('%Y%m%d_%H%M%S')}",
                  files=[{"file": e["path"], "sha256": e["sha256"]} for e in sel],
                  purpose="Addendum v2.2 section 4.2(d): finiteness of files without a write-time attestation",
                  entry_ids=[e["entry_id"] for e in sel])
    try:
        C.gate(a.mode, a.snapshot, [Path(a.snapshot) / e["path"] for e in sel], a.verify_record or None,
               C.sha256_file(a.manifest))
    except C.GateRefused as e:
        C.read_log_entry(a.read_log, status=str(e), shown="nothing (refused before any file was opened)", **log_kw)
        print(str(e))
        return 5
    rows = run(a.snapshot, man, binding, a.run_id or None)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "finite_check.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLS, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    nf = sum(r["result"] == "FAIL" for r in rows)
    C.read_log_entry(a.read_log, status="ok", shown="PASS/FAIL per entry (finite_check.tsv)", **log_kw)
    print(f"{'PASS' if not nf else 'FAIL'}: {len(rows) - nf}/{len(rows)} entries pass the finiteness check; "
          f"failed {nf} (failed at this stage, section 4.2(d))")
    return 0 if not nf else 2


if __name__ == "__main__":
    sys.exit(main())
