"""End-to-end fixture of the manifest guard (item D06; Addendum v2.2 sections 9.1 step 4, 9.3 and 17): launcher
(analysis/run_registered.py) -> guard (analysis/cluster/v2_4/manifest_guard.py) -> registered script (the cluster copy
analysis/cluster/v2_4/gt_analyze3.py, run unchanged) on a synthetic kit (checks/fixtures_v24.make_kit). Synthetic data
only; the kit, its capture (checks/freeze_time.py capture, v2.4a), the manifest and the binding (checks/make_manifest.py)
are built in a work folder that is removed at the end unless --keep is given.

Checks:
  1. the launcher runs gt_analyze3 on the run view; the guard's read count equals the number of manifest entries bound
     to the run (and every bound entry is read); the output carries its header sidecar;
  2. the output of the guarded run is byte-identical to a direct run of the same script on the live synthetic kit
     without any V24_* switch (the guard changes no byte);
  3. a prediction file in the script's read path that is not in the manifest (an extra fold file placed in the view)
     -> V24-STOP HASH, exit 7, no header;
  4. one byte of a bound prediction file changed in the view (hash mismatch) -> V24-STOP HASH, exit 7, no header;
  5. a bound prediction file missing from the view (the script skips it silently) -> V24-STOP COUNT, exit 7;
  6. the copy of manifest_guard.py installed next to the cluster gt_analyze3 is byte-identical to analysis/manifest_guard.py.
Faults 3-5 are injected after the launcher has built the run view and before the script starts.

KT26_SIGNIFICANCE=<kit>/ours/kt26_significance.py python -I test_v24_guard_e2e.py --workdir DIR [--python EXE] [--B 50] [--keep]
(needs numba: run on the cluster)
"""
import argparse
import csv
import datetime as dt
import io
import json
import os
import shutil
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "analysis"))
import fixtures_v24 as FX  # noqa: E402
import make_manifest as MM  # noqa: E402
import registered_manifest as RM  # noqa: E402
import run_registered as RR  # noqa: E402
import v24d_common as C  # noqa: E402
import v24_schema as VS  # noqa: E402

RES = []
BENCH = "assist2017"


def check(name, cond, detail=""):
    RES.append((name, bool(cond)))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if (detail and not cond) else ""), flush=True)


def quiet(f, *a, **k):
    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            r = f(*a, **k)
        except SystemExit as e:
            r = e
    return r, buf.getvalue()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--workdir", required=True); ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--B", default="50"); ap.add_argument("--keep", action="store_true")
    a = ap.parse_args(argv)
    WD = Path(a.workdir).resolve()
    if WD.exists():
        shutil.rmtree(WD)
    WD.mkdir(parents=True)
    os.environ["NUMBA_CACHE_DIR"] = str(WD / "numba")
    try:
        # ---------------------------------------------------------------- synthetic kit, capture, manifest, binding
        kit = WD / "kit"
        FX.make_kit(kit, benchmarks=(BENCH,), models=("ours", "akt", "qdkt"), arms=("S", "G", "PG", "R"), seeds=(0,),
                    cutoffs=("70",), kinds={("akt", "S"): "perfect"})
        C.mark_synthetic(kit)
        dc = {f"{BENCH}{t}": {"dpath": f"../../ours_data/{BENCH}", "test_file_quelevel": "test_sequences_quelevel.csv",
                              "train_valid_file_quelevel": "train_valid_sequences_quelevel.csv"}
              for t in ("", "_gt70", "_pg70u", "_r70")}
        (kit / "pykt-toolkit" / "configs").mkdir(parents=True, exist_ok=True)
        (kit / "pykt-toolkit" / "configs" / "data_config.json").write_text(json.dumps(dc))
        for t in ("_gt70", "_pg70u", "_r70"):            # the probe reads the test file of ours_data/<benchmark>_<arm>, as in the kit
            d = kit / "ours_data" / f"{BENCH}{t}"; d.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(kit / "ours_data" / BENCH / "test_sequences_quelevel.csv", d / "test_sequences_quelevel.csv")
        old = dt.datetime(2026, 12, 12, 10, 0, tzinfo=C.ET).timestamp()
        for p in kit.rglob("*"):
            if p.is_file():
                os.utime(p, (old, old))
        inputs = sorted(p.relative_to(kit).as_posix() for p in kit.rglob("*.csv") if "ours_data" in p.parts or "pykt-toolkit" in p.parts)
        inputs += sorted(p.relative_to(kit).as_posix() for p in kit.rglob("gt_info.json"))
        inputs += ["pykt-toolkit/configs/data_config.json"]
        (WD / "inputs.txt").write_text("\n".join(inputs) + "\n")
        v2f = C.now_et() - dt.timedelta(minutes=1)
        fr = WD / "V2_FREEZE.json"; fr.write_text(json.dumps({"v2_freeze": C.iso(v2f)}))
        snap, cap = WD / "snap", WD / "cap"
        r = subprocess.run([sys.executable, "-I", str(HERE / "freeze_time.py"), "capture", "--kit", str(kit), "--freeze-record",
                            str(fr), "--snapshot", str(snap), "--inputs", str(WD / "inputs.txt"), "--out", str(cap)],
                           capture_output=True, text=True)
        check("capture of the synthetic kit (freeze_time.py capture, v2.4a)", r.returncode == 0, r.stderr[-500:] + r.stdout[-500:])
        for dp, _dn, fns in os.walk(snap):
            os.chmod(dp, 0o755)
            for fn in fns:
                os.chmod(Path(dp, fn), 0o644)
        C.mark_synthetic(snap)
        rules = WD / "rules.tsv"
        with open(rules, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(["run_id", "statistic", "selector"])
            w.writerow(["E2E", "all_v21_contrasts", json.dumps({"benchmark": [BENCH], "model_variant": ["ours", "akt", "qdkt"],
                                                                "seed": [0]})])
            for g in (f"ours_data/{BENCH}*/*", f"pykt-toolkit/data/{BENCH}*/*", "pykt-toolkit/configs/*"):   # read without the guard
                w.writerow(["E2E", "inputs", json.dumps({"kind": "*", "path_glob": g, "guard": False, "required": True})])
        man_dir = WD / "man"
        rr, out = quiet(MM.main, ["--snapshot", str(snap), "--capture", str(cap), "--freeze-record", str(fr), "--rules",
                                  str(rules), "--out", str(man_dir)])
        check("manifest and binding of the synthetic capture", rr == 0, out[-500:])
        mp, bp = man_dir / "manifest_v2freeze.json", man_dir / "binding.json"
        man = json.loads(mp.read_text()); bind = json.loads(bp.read_text())
        bound = bind["runs"]["E2E"]["expected_entries"]
        n_pred_kit = len([p for p in (kit / "ours_results").rglob("*_test_fold*.npy")])
        n_view = len(bind["runs"]["E2E"].get("view_entries", []))
        check("binding: run E2E is bound to every test-prediction entry of the kit, none missing; its other inputs are "
              "view entries (not counted by the guard)",
              len(bound) == n_pred_kit and not bind["runs"]["E2E"]["missing"] and n_view > 0, f"{len(bound)} vs {n_pred_kit}, view {n_view}")
        # ---------------------------------------------------------------- install root: the cluster copies
        inst = WD / "install"; (inst / "analysis").mkdir(parents=True); (inst / "registration").mkdir()
        cl = ROOT / "analysis" / "cluster" / "v2_4"
        shutil.copyfile(cl / "gt_analyze3.py", inst / "analysis" / "gt_analyze3.py")
        shutil.copyfile(cl / "manifest_guard.py", inst / "analysis" / "manifest_guard.py")
        sig = Path(os.environ["KT26_SIGNIFICANCE"])
        shutil.copyfile(sig, inst / "analysis" / "kt26_significance.py")
        check("the cluster copy of manifest_guard.py is byte-identical to analysis/manifest_guard.py",
              C.sha256_file(cl / "manifest_guard.py") == C.sha256_file(ROOT / "analysis" / "manifest_guard.py"))
        env_run = {"ONLY_DS": BENCH, "GT_SEEDS": "0", "OUT_SUFFIX": "_e2e"}
        out_rel = f"ours_results/gt/gt_paired3_q70_e2e.json"
        runs = inst / "registration" / "v24_runs.tsv"
        with open(runs, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(VS.RUN_COLUMNS)
            w.writerow(["E2E", "9.4", "analysis/gt_analyze3.py", json.dumps(["<kit>", "70", a.B]), json.dumps(env_run), "E2E",
                        json.dumps([out_rel]), "s0", "", "stop", "", "guard end-to-end fixture"])
        ram = WD / "ram.tsv"
        quiet(RM.main, ["build", "--repo", str(inst), "--out", str(ram)])

        def launch(tag, inject=None):
            orig = RR.build_view

            def bv(snapshot, view, entries, keep_ids, extra_root=None, view_ids=None):
                orig(snapshot, view, entries, keep_ids, extra_root, view_ids)
                if inject:
                    inject(view)
            RR.build_view = bv
            try:
                return quiet(RR.main, ["--install-root", str(inst), "--ram", str(ram), "--runs", str(runs), "--run-id", "E2E",
                                       "--manifest", str(mp), "--binding", str(bp), "--snapshot", str(snap), "--freeze-record",
                                       str(fr), "--read-log", str(WD / "read_log.jsonl"), "--work", str(WD / f"work_{tag}"),
                                       "--mode", "synthetic", "--python", a.python])
            finally:
                RR.build_view = orig

        def runlog(tag):
            p = WD / f"work_{tag}" / "run.log"
            return p.read_text(errors="replace") if p.exists() else ""
        # 1. positive run
        r1, o1 = launch("ok")
        gr = json.loads((WD / "work_ok" / "guard_report.json").read_text()) if (WD / "work_ok" / "guard_report.json").exists() else {}
        hdr = WD / "work_ok" / "view" / (out_rel + ".header.json")
        check("launcher -> guard -> gt_analyze3: the run completes with a header sidecar", r1 == 0 and hdr.exists(),
              o1[-400:] + runlog("ok")[-1500:])
        check("read count = manifest entries bound to the run (every bound entry read, nothing else)",
              gr.get("n_read") == gr.get("n_expected") == len(bound) and sorted(gr.get("entry_ids", [])) == sorted(bound),
              f"read {gr.get('n_read')} expected {gr.get('n_expected')} bound {len(bound)}")
        # 2. byte identity against a direct, unguarded run on the live kit
        env = {k: v for k, v in os.environ.items() if not k.startswith("V24_")}
        env.update(env_run); env["ASSERT_KEYS"] = "1"; env["FREEZE_BEFORE"] = RR.freeze_before(C.iso(v2f))
        d = subprocess.run([a.python, "-I", str(inst / "analysis" / "gt_analyze3.py"), str(kit), "70", a.B], env=env,
                           capture_output=True, text=True, cwd=str(WD))
        direct = kit / out_rel
        same = direct.exists() and (WD / "work_ok" / "view" / out_rel).exists() and \
            direct.read_bytes() == (WD / "work_ok" / "view" / out_rel).read_bytes()
        check("the guarded run's output is byte-identical to a direct run without the guard", d.returncode == 0 and same,
              d.stderr[-800:])
        # 3. a file read off the manifest
        e2 = {f: next(e for e in man["entries"] if e["path"].endswith(f"{BENCH}_pg70u_akt_none_test_fold{f}.npy")) for f in range(5)}

        def extra(view):                       # run A's older PG variant (arm 'pg'): in files() of gt_analyze3, not in the manifest
            for f, e in e2.items():
                src = view / e["path"]
                dst = src.with_name(f"{BENCH}_pg70_akt_none_test_fold{f}.npy")
                shutil.copyfile(src, dst); t = e["mtime_at_freeze"]; os.utime(dst, (t, t))
        r3, o3 = launch("offmanifest", extra)
        log3 = runlog("offmanifest")
        check("a prediction file read off the manifest is refused (V24-STOP HASH, exit 7, no header)",
              r3 == 7 and "V24-STOP HASH" in log3 and "not in the manifest" in log3
              and not (WD / "work_offmanifest" / "view" / (out_rel + ".header.json")).exists(), o3[-300:] + log3[-800:])
        # 4. hash mismatch
        e4 = next(e for e in man["entries"] if e["path"].endswith(f"{BENCH}_akt_none_test_fold2.npy"))

        def flip(view):
            p = view / e4["path"]; A = np.load(p); A[2, 0] = np.nextafter(A[2, 0], 2.0); np.save(p, A)
            t = e4["mtime_at_freeze"]; os.utime(p, (t, t))
        r4, o4 = launch("hash", flip)
        log4 = runlog("hash")
        check("one prediction byte of a bound file changed is refused (V24-STOP HASH, exit 7, no header)",
              r4 == 7 and "V24-STOP HASH" in log4 and "SHA-256 differs" in log4
              and not (WD / "work_hash" / "view" / (out_rel + ".header.json")).exists(), o4[-300:] + log4[-800:])
        # 5. a bound entry missing from the view
        e5 = next(e for e in man["entries"] if e["path"].endswith(f"{BENCH}_gt70_qdkt_none_test_fold3.npy"))
        r5, o5 = launch("count", lambda view: (view / e5["path"]).unlink())
        log5 = runlog("count")
        check("a bound entry not read (missing from the view, skipped by the script) stops the run (V24-STOP COUNT)",
              r5 == 7 and "V24-STOP COUNT" in log5, o5[-300:] + log5[-800:])
        rl = [json.loads(x) for x in (WD / "read_log.jsonl").read_text().splitlines() if x.strip()]
        check("every launch wrote its read-log lines (prechecks and run)", len(rl) == 8)
    finally:
        if not a.keep:
            shutil.rmtree(WD, ignore_errors=True)
    n = sum(ok for _n, ok in RES)
    print(f"{n} of {len(RES)} guard end-to-end checks pass")
    print("GUARD_E2E_" + ("PASS" if n == len(RES) else "FAIL"))
    return 0 if n == len(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
