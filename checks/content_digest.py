"""Statistical content digest (Addendum v2.2, section 17 "Statistical content digest"). Code of Addendum v2.4b, item D11a.
Fixed before the first registered run.

Serialisation rule, version S17-content-digest/1:
  * analysis version (string) and the canonical identity of the frozen inputs: the input-manifest SHA-256 and the
    sorted list of (entry ID, canonical score digest) of the entries the analysis used;
  * one row per S4 record, sorted by record_key: record_key, point, ci lower end, ci upper end, n_valid, n_nan,
    evaluable, reason; then one row per verdict, sorted by hypothesis: hypothesis, verdict, and each version's verdict
    sorted by version name;
  * floats are written losslessly as float.hex() strings (so +0.004 and 0 and -0.004 points always differ); a missing
    value is the code "NA"; booleans are "T"/"F"; integers in decimal;
  * the whole is JSON with sorted keys, no spaces, UTF-8, and the digest is its SHA-256.
Every registered run keeps its own wall-clock times and the SHA-256 of its complete files apart from this digest; an
independent replay compares this digest, the result tables and the macros.

python -I content_digest.py --records R1.json [R2.json ...] [--verdicts verdicts.json] --manifest M.json
                            --inputs entry_ids.json --analysis-version V
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

VERSION = "S17-content-digest/1"
NA = "NA"


def enc(x):
    if x is None:
        return NA
    if isinstance(x, bool):
        return "T" if x else "F"
    if isinstance(x, int):
        return str(x)
    if isinstance(x, float):
        if not math.isfinite(x):
            raise ValueError("non-finite value in a statistic record (records hold null with a reason)")
        return float(x).hex()
    return str(x)


def canonical(records, verdicts, analysis_version, manifest_sha256, inputs):
    rows = []
    for r in sorted(records, key=lambda r: r["record_key"]):
        ci = r.get("ci") or [None, None]
        rows.append([r["record_key"], enc(r.get("point")), enc(ci[0]), enc(ci[1]), enc(r.get("n_valid")), enc(r.get("n_nan")),
                     enc(r.get("evaluable")), enc(r.get("reason"))])
    vrows = []
    for h in sorted((verdicts or {}).get("hypotheses", {})):
        v = verdicts["hypotheses"][h]
        vrows.append([h, enc(v.get("verdict"))] + [[k, enc(v["versions"][k])] for k in sorted(v.get("versions") or {})])
    body = {"version": VERSION, "analysis_version": analysis_version, "manifest_sha256": manifest_sha256,
            "inputs": sorted([str(a), str(b)] for a, b in inputs), "records": rows, "verdicts": vrows}
    return json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest(records, verdicts, analysis_version, manifest_sha256, inputs):
    return hashlib.sha256(canonical(records, verdicts, analysis_version, manifest_sha256, inputs)).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", nargs="+", required=True); ap.add_argument("--verdicts", default="")
    ap.add_argument("--manifest", required=True); ap.add_argument("--inputs", required=True)
    ap.add_argument("--analysis-version", required=True)
    a = ap.parse_args(argv)
    recs = []
    for p in a.records:
        recs += json.loads(Path(p).read_text(encoding="utf-8"))["records"]
    ver = json.loads(Path(a.verdicts).read_text(encoding="utf-8")) if a.verdicts else None
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    ids = set(json.loads(Path(a.inputs).read_text(encoding="utf-8")))
    inputs = [(e["entry_id"], e.get("score_digest_sha256") or e["sha256"]) for e in man["entries"] if e["entry_id"] in ids]
    msha = hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()
    print(digest(recs, ver, a.analysis_version, msha, inputs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
