"""Supplementary capture after V2_FREEZE for the outputs of a section 4.2(b) retry (coordinator decision of 2026-12-13 on
the X1 Best-LR+ gap; decision D-42). Package D, Addendum v2.4b. Metadata and bytes only: every listed file is copied,
hashed while copied (the copy's bytes are the hashed bytes), into a read-only folder next to the V2_FREEZE snapshot;
nothing is parsed or printed beyond names, sizes, times and SHA-256.

For each file: path (relative to the kit), size, modification time, SHA-256, the line of the write-time attestation
ledger that attests the same path and SHA-256 (D02), and status 'captured after V2_FREEZE (section 4.2(b) retry)'. A file
whose stat changes while it is copied, or that has no passing attestation, is listed with that status and not copied.
Only prediction files are taken (the summary JSON files of Best-LR+ hold test metrics and are sealed instead).
--as SRC=DST maps the location the retry wrote to (e.g. ours_results_postfreeze/) to the registered path the analysis
reads (ours_results/): the copy is stored at files/<registered path>, and the record keeps both. The record
(addendum_record.tsv), addendum.json (times, counts, record SHA-256, the V2_FREEZE record's SHA-256) and
supplement_manifest.json (schema S8sup/1: entries with the S8 fields at the registered path, attestation ledger:<n>,
source_path, and the supplement's own SHA-256 in the record) are made read-only. The supplement is not part of the
V2_FREEZE manifest: the launcher admits it only for the runs registered for it in registration/v24_supplements.tsv
(decision D-45).

python -I capture_addendum.py --kit KIT --freeze-record V2_FREEZE.json --ledger LEDGER --out DIR
       --glob 'ours_results_postfreeze/p1x/rs/gt_bestlr/*_test_fold*.npy' --as ours_results_postfreeze/=ours_results/
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
COLS = ("path", "source_path", "size", "mtime", "sha256", "status", "attestation")


def iso(t):
    return dt.datetime.fromtimestamp(t, ET).isoformat(timespec="seconds")


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def ledger_lines(path):
    out = {}
    if path and Path(path).exists():
        for n, line in enumerate(open(path, encoding="utf-8"), 1):
            line = line.strip()
            if line:
                r = json.loads(line)
                if r.get("pass"):
                    out.setdefault(r["file"], []).append((n, r.get("sha256")))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", required=True); ap.add_argument("--freeze-record", required=True)
    ap.add_argument("--ledger", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--glob", action="append", required=True); ap.add_argument("--as", dest="as_", default="")
    a = ap.parse_args(argv)
    kit, out = Path(a.kit), Path(a.out)
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"refused: {out} is not empty")
    fr = json.loads(Path(a.freeze_record).read_text(encoding="utf-8"))
    t0 = dt.datetime.now(tz=ET)
    led = ledger_lines(a.ledger)
    files = sorted({p for g in a.glob for p in kit.glob(g) if p.is_file() and p.suffix == ".npy"})
    rows = []
    src_pre, dst_pre = (a.as_.split("=", 1) + [""])[:2] if a.as_ else ("", "")
    for p in files:
        srel = p.relative_to(kit).as_posix()
        rel = dst_pre + srel[len(src_pre):] if src_pre and srel.startswith(src_pre) else srel
        st0 = os.stat(p)
        dst = out / "files" / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        h = hashlib.sha256()
        with open(p, "rb") as fi, open(dst, "wb") as fo:
            for b in iter(lambda: fi.read(1 << 22), b""):
                h.update(b); fo.write(b)
        st1 = os.stat(p); sha = h.hexdigest()
        att = [n for n, s in led.get(srel, []) if s == sha]
        if (st0.st_size, st0.st_mtime_ns) != (st1.st_size, st1.st_mtime_ns):
            dst.unlink(); status = "not captured: changed while copied"
        elif not att:
            dst.unlink(); status = "not captured: no passing write-time attestation of these bytes"
        else:
            os.chmod(dst, 0o444); os.utime(dst, ns=(st0.st_mtime_ns, st0.st_mtime_ns))
            status = "captured after V2_FREEZE (section 4.2(b) retry)"
        rows.append({"path": rel, "source_path": srel, "size": st0.st_size, "mtime": iso(st0.st_mtime), "sha256": sha, "status": status,
                     "attestation": f"ledger:{max(att)}" if att else ""})
    with open(out / "addendum_record.tsv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLS, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    ents = [{"entry_id": "sup:" + r["path"], "path": r["path"], "source_path": r["source_path"], "kind": "prediction",
             "sha256": r["sha256"], "size": r["size"], "mtime_at_freeze": dt.datetime.fromisoformat(r["mtime"]).timestamp(),
             "role": None, "writer_sha256": None, "attestation": r["attestation"], "score_digest_sha256": None,
             "submanifest": "supplement"} for r in rows if r["status"].startswith("captured")]
    (out / "supplement_manifest.json").write_text(json.dumps({"schema": "S8sup/1", "v2_freeze": fr.get("v2_freeze"),
                                                              "files_root": "files", "entries": ents}, indent=1, sort_keys=True) + "\n",
                                                  encoding="utf-8")
    t1 = dt.datetime.now(tz=ET)
    summ = {"schema": "CA/1", "v2_freeze": fr.get("v2_freeze"), "freeze_record_sha256": sha_file(a.freeze_record),
            "ledger_sha256": sha_file(a.ledger) if Path(a.ledger).exists() else None, "globs": a.glob,
            "start": t0.isoformat(timespec="seconds"), "end": t1.isoformat(timespec="seconds"),
            "files": len(rows), "captured": sum(r["status"].startswith("captured") for r in rows),
            "record_sha256": sha_file(out / "addendum_record.tsv"), "supplement_manifest_sha256": sha_file(out / "supplement_manifest.json"),
            "script_sha256": sha_file(Path(__file__))}
    (out / "addendum.json").write_text(json.dumps(summ, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    for f in (out / "addendum_record.tsv", out / "addendum.json", out / "supplement_manifest.json"):
        os.chmod(f, 0o444)
    print(json.dumps({k: summ[k] for k in ("files", "captured", "record_sha256")}, sort_keys=True))
    return 0 if summ["captured"] == len(rows) and rows else 1


if __name__ == "__main__":
    sys.exit(main())
