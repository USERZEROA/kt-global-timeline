"""Fixture of the launcher's derived inputs (analysis/run_registered.py, decision D-31): runs that read the outputs of
earlier registered runs (E_*_pool after E_*_q*, V24_PAIRED after V24_FITDRAWS_*, V24_REG_H6 after V24_H6 and D_h6).
Synthetic kit and two small registered scripts; everything lives in a temporary folder removed at the end.

Checks: the upstream run writes run_status.json and a header per output (outputs given as a glob included); the
downstream run receives the upstream outputs in its view, each matching the upstream SHA-256, and records them in its
header; it is refused (exit 8, nothing run) when an upstream output was changed after its run, when its header was
changed, when an upstream run did not run or stopped, or when the upstream ran on another manifest.

python -I test_v24_launcher_derived.py
"""
import csv
import datetime as dt
import io
import json
import os
import shutil
import subprocess
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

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


def check(name, cond, detail=""):
    RES.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail and not cond else ""), flush=True)


def quiet(f, *a, **k):
    buf = io.StringIO()
    with redirect_stdout(buf):
        try:
            r = f(*a, **k)
        except SystemExit as e:
            r = e
    return r, buf.getvalue()


UP = '''import hashlib, io, json, os, sys
from pathlib import Path
sys.path.insert(0, os.environ["MG_DIR"])
import manifest_guard as MG
import numpy as np
kit = Path(sys.argv[1]); g = MG.from_env(); h = hashlib.sha256()
for f in range(5):
    p = kit / "ours_results/gt/plugin_pred" / f"fx_akt_none_test_fold{f}.npy"
    _e, raw = g.read_bytes(p, {"benchmark": "fx", "model_variant": "akt", "canonical_arm": "S", "fold": f, "seed": 0})
    h.update(np.load(io.BytesIO(raw)).tobytes())
g.finish()
o = kit / "ours_results/v24/up"; o.mkdir(parents=True, exist_ok=True)
(o / "up.json").write_text(json.dumps({"digest": h.hexdigest()}))
for k in range(2):
    np.save(o / f"draws_{k}.npy", np.arange(5.0) + k)
'''
DOWN = '''import hashlib, json, sys
from pathlib import Path
kit = Path(sys.argv[1]); d = kit / "ours_results/v24/up"
parts = [(d / "up.json").read_bytes()] + [(d / f"draws_{k}.npy").read_bytes() for k in range(2)]
o = kit / "ours_results/v24/down.json"; o.parent.mkdir(parents=True, exist_ok=True)
o.write_text(json.dumps({"inputs": [hashlib.sha256(b).hexdigest() for b in parts]}))
'''
DOWN_G = '''import hashlib, json, os, sys
from pathlib import Path
sys.path.insert(0, os.environ["MG_DIR"])
import manifest_guard as MG
kit = Path(sys.argv[1]); n = int(sys.argv[2]); g = MG.from_env(); d = kit / "ours_results/v24/up"
names = ["up.json", "draws_0.npy", "draws_1.npy"][:n]
parts = [g.read_bytes(d / x, None)[1] for x in names]
g.finish()
o = kit / "ours_results/v24/downg.json"; o.parent.mkdir(parents=True, exist_ok=True)
o.write_text(json.dumps({"inputs": [hashlib.sha256(b).hexdigest() for b in parts]}))
'''

TMP = Path(tempfile.mkdtemp(prefix="v24der_"))
try:
    kit = TMP / "kit"
    FX.make_kit(kit, models=("akt",), arms=("S",), cutoffs=("70",), n_learners=12, n_dev_learners=15)
    C.mark_synthetic(kit)
    (kit / "pykt-toolkit/configs").mkdir(parents=True, exist_ok=True)
    (kit / "pykt-toolkit/configs/data_config.json").write_text(json.dumps(
        {"fx": {"dpath": "../../ours_data/fx", "test_file_quelevel": "test_sequences_quelevel.csv",
                "train_valid_file_quelevel": "train_valid_sequences_quelevel.csv"}}))
    old = dt.datetime(2026, 12, 12, 10, 0, tzinfo=C.ET).timestamp()
    for p in kit.rglob("*"):
        if p.is_file():
            os.utime(p, (old, old))
    inputs = ["ours_data/fx/test_sequences_quelevel.csv", "ours_data/fx/train_valid_sequences_quelevel.csv",
              "pykt-toolkit/configs/data_config.json"]
    (TMP / "inputs.txt").write_text("\n".join(inputs) + "\n")
    fr = TMP / "V2_FREEZE.json"; fr.write_text(json.dumps({"v2_freeze": C.iso(C.now_et() - dt.timedelta(minutes=1))}))
    snap, cap = TMP / "snap", TMP / "cap"
    r = subprocess.run([sys.executable, "-I", str(HERE / "freeze_time.py"), "capture", "--kit", str(kit), "--freeze-record", str(fr),
                        "--snapshot", str(snap), "--inputs", str(TMP / "inputs.txt"), "--out", str(cap)], capture_output=True, text=True)
    for dp, _dn, fns in os.walk(snap):
        os.chmod(dp, 0o755)
        for fn in fns:
            os.chmod(Path(dp, fn), 0o644)
    C.mark_synthetic(snap)
    rules = TMP / "rules.tsv"
    with open(rules, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(["run_id", "statistic", "selector"])
        w.writerow(["UP", "s", json.dumps({"benchmark": ["fx"], "model_variant": ["akt"], "canonical_arm": ["S"], "seed": [0]})])
        w.writerow(["UP", "inputs", json.dumps({"kind": "*", "path_glob": "ours_data/fx/*", "guard": False})])
        w.writerow(["DOWN", "inputs", json.dumps({"kind": "*", "path_glob": "pykt-toolkit/configs/*", "guard": False})])
        for rid in ("DG3", "DG2"):
            w.writerow([rid, "derived", json.dumps({"kind": "derived", "path_glob": "ours_results/v24/up/*.json", "required": True})])
            w.writerow([rid, "derived", json.dumps({"kind": "derived", "path_glob": "ours_results/v24/up/draws_*.npy", "required": True})])
        w.writerow(["DGX", "derived", json.dumps({"kind": "derived", "path_glob": "ours_results/v24/up/missing_*.npz", "required": True})])
    man_dir = TMP / "man"
    quiet(MM.main, ["--snapshot", str(snap), "--capture", str(cap), "--freeze-record", str(fr), "--rules", str(rules), "--out", str(man_dir)])
    mp, bp = man_dir / "manifest_v2freeze.json", man_dir / "binding.json"
    check("synthetic capture, manifest and binding", r.returncode == 0 and mp.exists() and bp.exists(), r.stderr[-300:])
    inst = TMP / "install"; (inst / "analysis").mkdir(parents=True); (inst / "registration").mkdir()
    (inst / "analysis/up.py").write_text(UP); (inst / "analysis/down.py").write_text(DOWN); (inst / "analysis/downg.py").write_text(DOWN_G)
    shutil.copyfile(ROOT / "analysis/manifest_guard.py", inst / "analysis/manifest_guard.py")
    os.environ["MG_DIR"] = str(inst / "analysis")
    runs = inst / "registration/v24_runs.tsv"
    with open(runs, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(VS.RUN_COLUMNS)
        w.writerow(["UP", "9.4", "analysis/up.py", json.dumps(["<kit>"]), "{}", "UP",
                    json.dumps(["ours_results/v24/up/up.json", "ours_results/v24/up/draws_*.npy"]), "s0", "", "stop", "", "fixture"])
        w.writerow(["DOWN", "9.4", "analysis/down.py", json.dumps(["<kit>"]), "{}", "DOWN",
                    json.dumps(["ours_results/v24/down.json"]), "s0", "UP", "stop", "", "fixture"])
        for rid, n in (("DG3", "3"), ("DG2", "2"), ("DGX", "3")):
            w.writerow([rid, "9.4", "analysis/downg.py", json.dumps(["<kit>", n]), "{}", rid,
                        json.dumps(["ours_results/v24/downg.json"]), "s0", "UP", "stop", "", "fixture"])
    ram = TMP / "ram.tsv"
    quiet(RM.main, ["build", "--repo", str(inst), "--out", str(ram)])

    def launch(run_id, root, manifest=mp, binding=bp):
        return quiet(RR.main, ["--install-root", str(inst), "--ram", str(ram), "--runs", str(runs), "--run-id", run_id,
                               "--manifest", str(manifest), "--binding", str(binding), "--snapshot", str(snap),
                               "--freeze-record", str(fr), "--read-log", str(TMP / "rl.jsonl"), "--work", str(root / run_id),
                               "--mode", "synthetic"])
    A = TMP / "runsA"
    r0, o0 = launch("DOWN", A)
    check("a downstream run whose upstream did not run is refused (exit 8, nothing run)", r0 == 8 and not (A / "DOWN/run.log").exists(), o0[-300:])
    shutil.rmtree(A / "DOWN", ignore_errors=True)
    r1, o1 = launch("UP", A)
    st = json.loads((A / "UP/run_status.json").read_text()) if (A / "UP/run_status.json").exists() else {}
    check("upstream run: status ok; three outputs (one name and a glob of two), each with a header",
          r1 == 0 and st.get("status") == "ok" and len(st.get("outputs", [])) == 3
          and all((A / "UP/view" / (x["file"] + ".header.json")).is_file() for x in st["outputs"]), o1[-300:])
    r2, o2 = launch("DOWN", A)
    dj = json.loads((A / "DOWN/view/ours_results/v24/down.json").read_text()) if r2 == 0 else {}
    hdr = json.loads((A / "DOWN/view/ours_results/v24/down.json.header.json").read_text()) if r2 == 0 else {}
    ups = {x["file"]: x["sha256"] for x in st.get("outputs", [])}
    check("downstream run reads the upstream outputs byte for byte and records them in its header",
          r2 == 0 and dj.get("inputs") == [ups["ours_results/v24/up/up.json"], ups["ours_results/v24/up/draws_0.npy"],
                                           ups["ours_results/v24/up/draws_1.npy"]]
          and sorted(x["file"] for x in hdr.get("derived_inputs", [])) == sorted(ups), o2[-300:])
    r7, o7 = launch("DG3", A)
    gr = json.loads((A / "DG3/guard_report.json").read_text()) if (A / "DG3/guard_report.json").exists() else {}
    check("derived inputs named by the run's roster patterns are read through the guard and counted (3 of 3)",
          r7 == 0 and gr.get("n_read") == 3 and gr.get("n_expected") == 3
          and all(i.startswith("d:UP:") for i in gr.get("entry_ids", [])), o7[-300:])
    r8, o8 = launch("DG2", A)
    check("a carried derived input that the script does not read stops the run (V24-STOP COUNT)",
          r8 == 7 and "V24-STOP COUNT" in (A / "DG2/run.log").read_text(), o8[-300:])
    r9, o9 = launch("DGX", A)
    check("a required derived pattern without an upstream output refuses the run (exit 8)", r9 == 8 and "required derived" in o9, o9[-300:])
    B = TMP / "runsB"; shutil.copytree(A / "UP", B / "UP")
    (B / "UP/view/ours_results/v24/up/draws_1.npy").write_bytes(b"changed")
    r3, o3 = launch("DOWN", B)
    check("an upstream output changed after its run -> downstream refused (exit 8)", r3 == 8 and "differs" in o3, o3[-300:])
    Cc = TMP / "runsC"; shutil.copytree(A / "UP", Cc / "UP")
    hp = Cc / "UP/view/ours_results/v24/up/up.json.header.json"; h = json.loads(hp.read_text()); h["FREEZE_BEFORE"] = "x"
    hp.write_text(json.dumps(h))
    r4, o4 = launch("DOWN", Cc)
    check("an upstream header changed -> downstream refused", r4 == 8 and "header" in o4, o4[-300:])
    D = TMP / "runsD"; shutil.copytree(A / "UP", D / "UP")
    s_ = json.loads((D / "UP/run_status.json").read_text()); s_["status"] = "stopped (V24-STOP COUNT)"
    (D / "UP/run_status.json").write_text(json.dumps(s_))
    r5, o5 = launch("DOWN", D)
    check("an upstream run that stopped -> downstream refused", r5 == 8 and "did not complete" in o5, o5[-300:])
    E = TMP / "runsE"; shutil.copytree(A / "UP", E / "UP")
    s_ = json.loads((E / "UP/run_status.json").read_text()); s_["manifest_sha256"] = "0" * 64
    (E / "UP/run_status.json").write_text(json.dumps(s_))
    r6, o6 = launch("DOWN", E)
    check("an upstream run on another manifest -> downstream refused", r6 == 8 and "another manifest" in o6, o6[-300:])
finally:
    shutil.rmtree(TMP, ignore_errors=True)
print(f"{sum(RES)} of {len(RES)} derived-input fixtures pass")
print("DERIVED_FIXTURES_" + ("PASS" if all(RES) else "FAIL"))
sys.exit(0 if all(RES) else 1)
