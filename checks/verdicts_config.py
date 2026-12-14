"""The verdicts.py configuration of the first reading (decision D-52; coordinator request of 2026-12-13), written by code
from the run definitions, the V2_FREEZE manifest and the failure records, never by hand. Package D.

Layout: the registered runs are launched with analysis/run_registered.py under one work folder WORK (scripts/submit_v24.sh:
--work WORK/<run_id>); each output is WORK/<run_id>/view/<output path of registration/v24_runs.tsv>. The configuration is
written into WORK, with every path relative to WORK, so that verdicts.load_inputs (which resolves relative paths against
the configuration's folder) reads exactly the registered outputs:
  run_a       {"s0": the outputs of A_s0_<b>, "all": A_all_<b>}, for the ten benchmarks of registered_params.yaml, in its order
  run_e       {"s0": E_s0_pool, "all": E_all_pool}                         (h5_pooled_v2_h5_<s>.json)
  run_d       D_h6; run_d_all: D_h6_all
  records     the S4 records files (ours_results/v24/records/*.json) of V24_PAIRED, V24_H5_s0, V24_H5_all, V24_H5S_s0,
              V24_H5S_all and V24_LEAD, one each, and the E18 records of the repository
              (registration/e18/e18_exposure_records.json, copied into WORK/_inputs/ with its path; D-62)
  lead_rule   V24_LEAD ours_results/p1n/lead_rule_v24.json
  fidelity    run F ours_results/p1n/pykt_fidelity.json (D-64)
  runs        the run table, copied into WORK/_inputs/registration/ (verdicts checks every run output against its
              launcher header sidecar <file>.header.json: run ID of the role, output SHA-256, manifest SHA-256; D-61)
  l94_exemptions  registration/l94_disclosed_smoke_reads.tsv (D-68)
  c12         registration/c12_results.tsv (section 12, merged by checks/c12_collect.py; S11)
  audit_hits  audit_hits.tsv of checks/audit_reads.py scan (S12), with --audit-hits; required for the first reading
              (the template is written without it)
  manifest    the V2_FREEZE manifest (D09), copied into WORK/_inputs/ with its SHA-256 checked
  failed_entries  the entry IDs of checks/failed_entries.py (write-time attestation, finiteness and the key and label
              prechecks of every registered run: WORK/<run_id>/prechecks.tsv), the entries of the cells it lists as
              resolved failed, and the manifest entries of the cells that a run definition drops with H5_DROP_CELLS
              (section 9.6), each listed with its source in the side file
  h3_register, table_6_3, read_before   registration tables, copied into WORK/_inputs/ (hash-checked against the repo)
The output of a run named here must exist and its run status must be 'ok' (WORK/<run_id>/run_status.json), otherwise
nothing is written: a missing input is a stop, never a missing cell (N3).

python -I checks/verdicts_config.py --runs registration/v24_runs.tsv --repo R --work WORK --manifest M.json
                                    --failed-entries FE.json --audit-hits AUDIT/audit_hits.tsv
                                    [--allow-missing-runs] [--out WORK/verdicts_config.json]
--allow-missing-runs writes the template before the runs exist (the registered layout, for the RAM); the first reading
never uses it.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "analysis"))
import params as P  # noqa: E402

RECORD_RUNS = ("V24_PAIRED", "V24_H5_s0", "V24_H5_all", "V24_H5S_s0", "V24_H5S_all", "V24_LEAD")
TABLES = {"h3_register": "registration/h3_register.tsv", "table_6_3": "registration/table_6_3.tsv",
          "read_before": "registration/read_before_registration.tsv", "runs": "registration/v24_runs.tsv",
          "l94_exemptions": "registration/l94_disclosed_smoke_reads.tsv", "c12": "registration/c12_results.tsv"}
E18 = "registration/e18/e18_exposure_records.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def load_runs(path):
    return {r["run_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"), delimiter="\t")}


def output(runs, rid, pick):
    """the output of run rid whose path satisfies pick (exactly one)"""
    outs = [o for o in json.loads(runs[rid]["outputs"]) if pick(o)]
    if len(outs) != 1:
        raise SystemExit(f"stop: run {rid} has {len(outs)} outputs matching the configuration rule ({outs})")
    return f"{rid}/view/{outs[0]}"


def h5_drop_entries(runs, manifest):
    """manifest entries of the cells dropped by H5_DROP_CELLS='<benchmark>|<model>|<q>,...' in a run definition (section
    9.6): the G-arm prediction entries of that model, benchmark and cut-off (the window H5 reads at q)"""
    cells = set()
    for r in runs.values():
        spec = json.loads(r["env"] or "{}").get("H5_DROP_CELLS", "")
        for x in [c for c in spec.split(",") if c]:
            b, m, q = x.split("|")
            cells.add((b, m, q, r["run_id"]))
    out = []
    for e in manifest.get("entries", []):
        ro = e.get("role")
        if e.get("kind") != "prediction" or not ro or ro.get("canonical_arm") != "G":
            continue
        for b, m, q, rid in cells:
            if ro["benchmark"] == b and ro["model_variant"] == m and str(ro.get("q")) == str(q):
                out.append({"entry_id": e["entry_id"], "source": f"H5_DROP_CELLS of {rid}"})
    return out, sorted(cells)


def resolved_cell_entries(cells, manifest):
    """manifest entries (every fold) of the named cells that freeze_time.py resolved as failed (failed_entries.json
    cells_failed): a failed fold makes its cell missing (section 4.2(c))"""
    out = []
    for e in manifest.get("entries", []):
        ro = e.get("role")
        if e.get("kind") != "prediction" or not ro:
            continue
        for c in cells:
            if (ro["model_variant"], ro["benchmark"], ro["canonical_arm"], str(ro.get("q") or ""), str(ro.get("seed") or 0),
                    ro.get("R_draw") or "") == (c["model"], c["benchmark"], c["arm"], str(c.get("q") or ""),
                                                str(c.get("seed") or 0), c.get("R_draw") or ""):
                out.append({"entry_id": e["entry_id"], "source": f"resolved_failed {c['model']}|{c['benchmark']}|{c['arm']}"})
    return out


def make(a):
    runs = load_runs(a.runs)
    work = Path(a.work)
    bench = list(P.load_params(Path(a.repo) / "analysis" / "registered_params.yaml")["lists"]["benchmarks"])
    cfg = {"run_a": {ss: [output(runs, f"A_{ss}_{b}", lambda o: o.endswith(".json")) for b in bench] for ss in ("s0", "all")},
           "run_e": {ss: output(runs, f"E_{ss}_pool", lambda o: o.endswith(".json")) for ss in ("s0", "all")},
           "run_d": output(runs, "D_h6", lambda o: o.endswith(".json")),
           "run_d_all": output(runs, "D_h6_all", lambda o: o.endswith(".json")),
           "records": [output(runs, rid, lambda o: o.startswith("ours_results/v24/records/")) for rid in RECORD_RUNS],
           "lead_rule": output(runs, "V24_LEAD", lambda o: o == "ours_results/p1n/lead_rule_v24.json"),
           "fidelity": output(runs, "F", lambda o: o == "ours_results/p1n/pykt_fidelity.json")}
    paths = []
    for v in cfg.values():
        for x in (v.values() if isinstance(v, dict) else [v]):
            paths += x if isinstance(x, list) else [x]
    missing = []
    for rid in sorted({x.split("/", 1)[0] for x in paths}):
        st = work / rid / "run_status.json"
        if not (st.is_file() and json.loads(st.read_text(encoding="utf-8")).get("status") == "ok"):
            missing.append(rid)
    missing += [x for x in paths if not (work / x).is_file() and x.split("/", 1)[0] not in missing]
    missing += [x + ".header.json" for x in paths if (work / x).is_file() and not (work / (x + ".header.json")).is_file()]
    if missing and not a.allow_missing_runs:
        raise SystemExit(f"stop: {len(missing)} registered runs or outputs are not complete: {missing[:12]}")
    inp = work / "_inputs"; inp.mkdir(parents=True, exist_ok=True)
    srcs = {}
    man = json.loads(Path(a.manifest).read_text(encoding="utf-8"))
    for key, src, rel in [("manifest", Path(a.manifest), Path(a.manifest).name)] + \
            [(k, Path(a.repo) / v, v) for k, v in TABLES.items()] + [("e18", Path(a.repo) / E18, E18)]:
        dst = inp / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists() or sha(dst) != sha(src):
            shutil.copyfile(src, dst)
        if sha(dst) != sha(src):
            raise SystemExit(f"stop: copy of {src} differs")
        if key == "e18":
            cfg["records"].append(f"_inputs/{rel}")
        else:
            cfg[key] = f"_inputs/{rel}"
        srcs[key] = {"source": rel if key != "manifest" else "V2_FREEZE manifest (D09)", "sha256": sha(dst)}
    if a.audit_hits:
        dst = inp / "audit" / "audit_hits.tsv"; dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(a.audit_hits, dst)
        cfg["audit_hits"] = "_inputs/audit/audit_hits.tsv"
        srcs["audit_hits"] = {"source": "checks/audit_reads.py scan", "sha256": sha(dst)}
    elif not a.allow_missing_runs:
        raise SystemExit("stop: --audit-hits is required for the first reading (section 1.5 audit before the first reading)")
    fe = json.loads(Path(a.failed_entries).read_text(encoding="utf-8"))
    if fe.get("schema") != "FE/1" or fe.get("manifest_sha256") != srcs["manifest"]["sha256"]:
        raise SystemExit("stop: the failed-entries file does not belong to this manifest")
    drop, cells = h5_drop_entries(runs, man)
    resolved = resolved_cell_entries(fe.get("cells_failed") or [], man)
    ids = sorted(set(fe["entry_ids"]) | {d["entry_id"] for d in drop} | {d["entry_id"] for d in resolved})
    cfg["failed_entries"] = ids
    out = Path(a.out) if a.out else work / "verdicts_config.json"
    out.write_text(json.dumps(cfg, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    side = {"schema": "VC/1", "config_sha256": sha(out), "runs_sha256": sha(a.runs), "inputs": srcs,
            "failed_entries_file_sha256": sha(a.failed_entries), "failed_from_checks": len(fe["entry_ids"]),
            "h5_drop_cells": [list(c) for c in cells], "failed_from_h5_drop": drop, "failed_from_resolved_cells": resolved,
            "runs_not_complete": missing,
            "template": bool(missing)}
    (out.parent / (out.stem + "_sources.json")).write_text(json.dumps(side, indent=1, sort_keys=True) + "\n",
                                                           encoding="utf-8", newline="\n")
    print(json.dumps({"config": str(out), "sha256": side["config_sha256"], "failed_entries": len(ids),
                      "h5_drop_cells": len(cells), "runs_not_complete": len(missing)}))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True); ap.add_argument("--repo", required=True); ap.add_argument("--work", required=True)
    ap.add_argument("--manifest", required=True); ap.add_argument("--failed-entries", required=True)
    ap.add_argument("--allow-missing-runs", action="store_true"); ap.add_argument("--out", default="")
    ap.add_argument("--audit-hits", default="", help="audit_hits.tsv of checks/audit_reads.py scan")
    return make(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
