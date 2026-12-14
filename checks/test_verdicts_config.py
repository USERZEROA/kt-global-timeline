"""Fixture of checks/verdicts_config.py on synthetic data (decision D-52; coordinator request of 2026-12-13). Package D.

The synthetic outputs of checks/test_verdicts_e2e.py (--keep) are laid out as the registered runs leave them
(WORK/<run_id>/view/<output>, run_status.json ok); checks/failed_entries.py runs on the synthetic manifest (with one
failing precheck row); verdicts_config.py writes the configuration; verdicts.load_inputs reads it.
Checks:
  1. the configuration names run_a (s0, all; ten benchmarks each), run_e, run_d, run_d_all, run F, the seven records files
     (with E18), lead_rule, manifest, the run table, the l.94 exemption table and the registration tables, all as paths
     inside WORK, and load_inputs reads it without a stop (the launcher sidecars of every output checked, D-61);
  2. failed_entries equals the precheck failure plus the entries of an H5_DROP_CELLS cell of a run definition, both generated;
  3. a registered run without run status 'ok' (or a missing output or sidecar) stops the generator;
  4. a failed-entries file of another manifest stops the generator.

python -I checks/test_verdicts_config.py [--keep DIR]
"""
import argparse
import csv
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "checks"))
import verdicts as V  # noqa: E402
import verdicts_config as VC  # noqa: E402

RES = []


def check(name, cond, detail=""):
    RES.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail and not cond else ""), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--keep", default="")
    a = ap.parse_args(argv)
    WD = Path(a.keep) if a.keep else Path(tempfile.mkdtemp(prefix="v24_vcfg_"))
    if WD.exists():
        shutil.rmtree(WD)
    WD.mkdir(parents=True)
    try:
        e2e = WD / "e2e"
        r = subprocess.run([sys.executable, "-I", str(ROOT / "checks/test_verdicts_e2e.py"), "--keep", str(e2e), "--B", "50"],
                           capture_output=True, text=True)
        cfg0 = json.loads((e2e / "verdicts_config.json").read_text(encoding="utf-8"))
        runs = VC.load_runs(ROOT / "registration/v24_runs.tsv")
        work = WD / "work"
        # every output that the e2e configuration names, placed where the registered run leaves it
        src_of = {}
        for v in cfg0.values():
            for x in (v.values() if isinstance(v, dict) else [v]):
                for p in (x if isinstance(x, list) else [x]):
                    if isinstance(p, str) and "/ours_results/" in p.replace("\\", "/"):
                        src_of["ours_results/" + p.replace("\\", "/").split("/ours_results/", 1)[1]] = Path(p)
        # an S8-shaped copy of the synthetic manifest (attestation, path) and one failing precheck row
        man = json.loads(Path(cfg0["manifest"]).read_text(encoding="utf-8"))
        for e in man["entries"]:
            e.setdefault("attestation", "awaiting_validation"); e.setdefault("path", e["entry_id"][2:])
        mp = WD / "manifest_v2freeze.json"; mp.write_text(json.dumps(man), encoding="utf-8")
        msha = VC.sha(mp)
        placed = 0
        for rid, rr in runs.items():
            for o in json.loads(rr["outputs"]):
                if o in src_of:
                    d = work / rid / "view" / o; d.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(src_of[o], d); placed += 1
                    # the sidecar the launcher writes next to each output (run ID, output and manifest SHA-256; D-61)
                    Path(str(d) + ".header.json").write_text(json.dumps({"run_id": rid, "output_sha256": VC.sha(d),
                                                                         "manifest_sha256": msha}), encoding="utf-8")
                    (work / rid / "run_status.json").write_text(json.dumps({"run_id": rid, "status": "ok"}))
        bad = next(e["entry_id"] for e in man["entries"] if e["role"]["model_variant"] == "akt" and e["role"]["canonical_arm"] == "S")
        pre = work / "A_s0_assist2017" / "prechecks.tsv"; pre.parent.mkdir(parents=True, exist_ok=True)
        pre.write_text(f"entry_id\tstage\n{bad}\tkey or label check\n")
        fe = WD / "fe"
        subprocess.run([sys.executable, "-I", str(ROOT / "checks/failed_entries.py"), "--manifest", str(mp), "--out", str(fe),
                        "--prechecks", str(pre)], capture_output=True, text=True, check=True)
        # run definitions with one H5_DROP_CELLS cell (section 9.6)
        rt = WD / "v24_runs.tsv"
        rows = list(csv.DictReader(open(ROOT / "registration/v24_runs.tsv", encoding="utf-8"), delimiter="\t"))
        for row in rows:
            if row["run_id"] == "E_s0_pool":
                env = json.loads(row["env"] or "{}"); env["H5_DROP_CELLS"] = "assist2017|qdkt|60"; row["env"] = json.dumps(env)
        with open(rt, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, list(rows[0]), delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
        ah = WD / "audit_hits.tsv"
        ah.write_text("\t".join(__import__("v24_schema").AUDIT_COLUMNS) + "\n", encoding="utf-8")
        rc = VC.main(["--runs", str(rt), "--repo", str(ROOT), "--work", str(work), "--manifest", str(mp),
                      "--failed-entries", str(fe / "failed_entries.json"), "--audit-hits", str(ah)])
        cfg = json.loads((work / "verdicts_config.json").read_text(encoding="utf-8"))
        inside = all(not Path(p).is_absolute() and (work / p).is_file() for v in cfg.values() if v != cfg["failed_entries"]
                     for x in (v.values() if isinstance(v, dict) else [v]) for p in (x if isinstance(x, list) else [x]))
        try:
            inp, meta = V.load_inputs(work / "verdicts_config.json")
            loaded, why = True, ""
        except SystemExit as ex:
            loaded, why = False, str(ex)
        check("the configuration names every required input as a path inside WORK and load_inputs reads it",
              r.returncode == 0 and rc == 0 and placed >= 30 and inside and loaded and len(cfg["run_a"]["s0"]) == 10
              and len(cfg["records"]) == 7 and "fidelity" in cfg and "runs" in cfg and "c12" in cfg and "audit_hits" in cfg, f"e2e rc {r.returncode}; placed {placed}; inside {inside}; {why[-300:]}")
        drop = {e["entry_id"] for e in man["entries"] if e["role"]["model_variant"] == "qdkt" and e["role"]["benchmark"] == "assist2017"
                and e["role"]["canonical_arm"] == "G" and str(e["role"]["q"]) == "60"}
        check("failed_entries = the failing precheck entry + the G entries of the H5_DROP_CELLS cell, generated by code",
              set(cfg["failed_entries"]) == {bad} | drop and len(drop) == 5, f"{len(cfg['failed_entries'])} vs {1 + len(drop)}")
        st = work / "D_h6" / "run_status.json"; st.write_text(json.dumps({"run_id": "D_h6", "status": "stopped"}))
        try:
            VC.main(["--runs", str(rt), "--repo", str(ROOT), "--work", str(work), "--manifest", str(mp),
                     "--failed-entries", str(fe / "failed_entries.json"), "--audit-hits", str(ah), "--out", str(WD / "x.json")])
            stopped = False
        except SystemExit as ex:
            stopped = "not complete" in str(ex)
        st.write_text(json.dumps({"run_id": "D_h6", "status": "ok"}))
        check("a registered run that did not complete stops the generator", stopped and not (WD / "x.json").exists())
        sc = next(work.glob("D_h6_all/view/**/*.header.json")); keep = sc.read_bytes(); sc.unlink()
        try:
            VC.main(["--runs", str(rt), "--repo", str(ROOT), "--work", str(work), "--manifest", str(mp),
                     "--failed-entries", str(fe / "failed_entries.json"), "--audit-hits", str(ah), "--out", str(WD / "z.json")])
            stopped = False
        except SystemExit as ex:
            stopped = "header.json" in str(ex)
        sc.write_bytes(keep)
        check("an output without its launcher sidecar stops the generator", stopped and not (WD / "z.json").exists())
        fj = json.loads((fe / "failed_entries.json").read_text()); fj["manifest_sha256"] = "0" * 64
        (WD / "fe_other.json").write_text(json.dumps(fj))
        try:
            VC.main(["--runs", str(rt), "--repo", str(ROOT), "--work", str(work), "--manifest", str(mp),
                     "--failed-entries", str(WD / "fe_other.json"), "--audit-hits", str(ah), "--out", str(WD / "y.json")])
            stopped = False
        except SystemExit as ex:
            stopped = "another manifest" in str(ex) or "does not belong" in str(ex)
        check("a failed-entries file of another manifest stops the generator", stopped)
    finally:
        if not a.keep:
            shutil.rmtree(WD, ignore_errors=True)
    print(f"{sum(RES)} of {len(RES)} verdicts configuration checks pass")
    print("VERDICTS_CONFIG_" + ("PASS" if all(RES) else "FAIL"))
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
