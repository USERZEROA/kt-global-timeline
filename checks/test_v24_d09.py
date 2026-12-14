"""Fixture of the D09 manifest job as it will run on the V2_FREEZE capture (checks/d09_manifest_job.sbatch): the same
make_manifest.py command line on a synthetic kit laid out like the real one, with the extra inputs of
registration/v24_extra_inputs.tsv (decision D-20), the D05/E10 check records (kind 'derived', D-21) and the retuned
selection (roles of the files named by selection.json). Synthetic data only, in a temporary folder removed at the end.

python -I test_v24_d09.py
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

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "analysis"))
import fixtures_v24 as FX  # noqa: E402
import make_manifest as MM  # noqa: E402
import v24d_common as C  # noqa: E402
import v24_schema as VS  # noqa: E402

RES = []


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


TMP = Path(tempfile.mkdtemp(prefix="d09_"))
try:
    kit = TMP / "kit"
    FX.make_kit(kit, models=("akt", "qdkt"), arms=("S", "G"), cutoffs=("70",), n_learners=20, n_dev_learners=25, seeds=(0, 1))
    C.mark_synthetic(kit)
    old = dt.datetime(2026, 12, 12, 10, 0, tzinfo=C.ET).timestamp()
    # retuned runs: two configurations of akt on fx (S), selection names one of them
    tune = kit / "ours_results/p1n/tune/plugin_pred"; tune.mkdir(parents=True)
    src = kit / "ours_results/gt/plugin_pred"
    for tag in ("_tune_lr0.001_do0.1", "_tune_lr0.0003_do0.25"):
        for st in ("", "_s1"):
            for f in range(5):
                shutil.copyfile(src / f"fx_akt_none{st}_test_fold{f}.npy", tune / f"fx_akt_none{tag}{st}_test_fold{f}.npy")
    (kit / "ours_results/p1n/tune/selection.json").write_text(json.dumps({"fx|akt": {"tag": "_tune_lr0.0003_do0.25"}}))
    rec = kit / "p1n/v24a_runs/d05"; rec.mkdir(parents=True)
    (rec / "read_chosen.json").write_text("{}"); (rec / "branch_13_2.tsv").write_text("fold\tbranch\n")
    for p in kit.rglob("*"):
        if p.is_file():
            os.utime(p, (old, old))
    # live files that the capture does not take: writer scripts and the repository tables
    ours = kit / "ours"; ours.mkdir()
    for s in ("kt17_plugin.py", "kt17_tune.py"):
        (ours / s).write_text(f"# synthetic {s}\n"); os.utime(ours / s, (old, old))
    repo = TMP / "repo"; (repo / "registration").mkdir(parents=True)
    (repo / "registration/table_6_3.tsv").write_bytes(b"benchmark\tq\tweight\nfx\t70\t1\n")
    tsha = C.sha256_file(repo / "registration/table_6_3.tsv")
    inputs = sorted(p.relative_to(kit).as_posix() for p in kit.rglob("*.csv") if "ours_data" in p.parts or "pykt-toolkit" in p.parts)
    inputs += ["pykt-toolkit/data/fx_gt70/gt_info.json", "ours_results/p1n/tune/selection.json",
               "p1n/v24a_runs/d05/read_chosen.json", "p1n/v24a_runs/d05/branch_13_2.tsv"]
    (TMP / "inputs.txt").write_text("\n".join(inputs) + "\n")
    v2f = C.now_et() - dt.timedelta(minutes=2)
    fr = TMP / "V2_FREEZE.json"; fr.write_text(json.dumps({"v2_freeze": C.iso(v2f)}))
    capdir = TMP / "snapshot_V2FREEZE"
    r = subprocess.run([sys.executable, "-I", str(HERE / "freeze_time.py"), "capture", "--kit", str(kit), "--freeze-record", str(fr),
                        "--snapshot", str(capdir / "files"), "--inputs", str(TMP / "inputs.txt"), "--out", str(capdir)],
                       capture_output=True, text=True)
    check("capture (freeze_time.py, v2.4a) in the real layout: snapshot_V2FREEZE/files + capture_record.tsv", r.returncode == 0,
          r.stderr[-400:])
    # after the freeze: one script edited (flagged), one new optional file
    later = C.now_et().timestamp()
    (ours / "kt17_tune.py").write_text("# edited after the freeze\n"); os.utime(ours / "kt17_tune.py", (later, later))
    rules = TMP / "rules.tsv"
    with open(rules, "w", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(["run_id", "statistic", "selector"])
        w.writerow(["RT", "retuned", json.dumps({"benchmark": ["fx"], "model_variant": ["akt_rt"], "seed": [0, 1]})])
    writers = TMP / "writers.tsv"
    writers.write_text("regex\tscript\n^ours_results/gt/plugin_pred/[^/]+_(akt|qdkt)_none\tkt17_plugin.py\n"
                       "^ours_results/p1n/tune/plugin_pred/\tkt17_tune.py\n")

    def extras(rows):
        p = TMP / f"extras_{len(list(TMP.glob('extras_*')))}.tsv"
        with open(p, "w", newline="") as fh:
            fh.write("# comment line\n")
            w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(MM.EXTRA_COLUMNS); w.writerows(rows)
        return p
    base_rows = [["ours/kt17_plugin.py", "kit", "script", "yes", "", "D", "writer"],
                 ["ours/kt17_tune.py", "kit", "script", "yes", "", "D", "writer of the retuned runs"],
                 ["raw/nips/answer_metadata_task_3_4.csv", "kit", "split_meta", "no", "", "B", "class map source (path pending)"],
                 ["registration/table_6_3.tsv", "repo", "table", "yes", tsha, "D", "Table 6.3"]]

    def job(out, ex):
        return quiet(MM.main, ["--snapshot", str(capdir / "files"), "--capture", str(capdir), "--freeze-record", str(fr),
                               "--ledger", "", "--attest-deployed", C.iso(v2f - dt.timedelta(hours=1)), "--rules", str(rules),
                               "--writers", str(writers), "--extra-inputs", str(ex), "--kit", str(kit), "--repo", str(repo),
                               "--out", str(out)])
    out = TMP / "man"
    rr, txt = job(out, extras(base_rows))
    check("manifest job with extra inputs completes", rr == 0, txt[-600:])
    man = json.loads((out / "manifest_v2freeze.json").read_text())
    ent = {e["path"]: e for e in man["entries"]}
    rep = {r["file"]: r for r in man["extra_inputs"]}
    check("an extra input with modification time <= V2_FREEZE is entered, hashed while copied, read-only copy",
          "ours/kt17_plugin.py" in ent and ent["ours/kt17_plugin.py"]["sha256"] == C.sha256_file(ours / "kt17_plugin.py")
          and C.sha256_file(out / "extra_snapshot/ours/kt17_plugin.py") == ent["ours/kt17_plugin.py"]["sha256"]
          and (os.stat(out / "extra_snapshot/ours/kt17_plugin.py").st_mode & 0o222) == 0)
    check("an extra input modified after V2_FREEZE is flagged (timing to be verified), not entered",
          "ours/kt17_tune.py" not in ent and rep["ours/kt17_tune.py"]["status"].startswith("flagged")
          and any(t["path"] == "ours/kt17_tune.py" and "after V2_FREEZE" in t["reason"] for t in man["timing_to_be_verified"]))
    check("an optional extra input that does not exist is listed as missing",
          rep["raw/nips/answer_metadata_task_3_4.csv"]["status"] == "missing")
    check("a repository table with its registered SHA-256 is entered under _repo/",
          ent.get("_repo/registration/table_6_3.tsv", {}).get("sha256") == tsha and ent["_repo/registration/table_6_3.tsv"]["kind"] == "table")
    check("every entry, extras included, has exactly the S8 fields", all(set(e) == set(VS.MANIFEST_ENTRY_FIELDS) for e in man["entries"]))
    check("the D05/E10 check records are 'derived' entries (the job does not stop on them)",
          ent["p1n/v24a_runs/d05/read_chosen.json"]["kind"] == "derived" and ent["p1n/v24a_runs/d05/branch_13_2.tsv"]["kind"] == "derived")
    sel = [e for e in man["entries"] if e["path"].startswith("ours_results/p1n/tune/plugin_pred/") and e["role"]]
    check("retuned files named by the selection get the gt_analyze3 role (model variant akt_rt, seeds 0 and 1); others none",
          len(sel) == 10 and all("_tune_lr0.0003_do0.25" in e["path"] and e["role"]["model_variant"] == "akt_rt" for e in sel)
          and {e["role"]["seed"] for e in sel} == {0, 1})
    bind = json.loads((out / "binding.json").read_text())
    check("binding by role reaches exactly the selected retuned files", sorted(bind["runs"]["RT"]["expected_entries"]) ==
          sorted(e["entry_id"] for e in sel if e["path"].endswith(tuple(f"_test_fold{f}.npy" for f in range(5)))))
    w_ok = ent["ours_results/gt/plugin_pred/fx_akt_none_test_fold0.npy"]["writer_sha256"] == ent["ours/kt17_plugin.py"]["sha256"]
    check("writer SHA-256 comes from the entered extra script; a flagged writer leaves it unknown",
          w_ok and all(e["writer_sha256"] is None for e in sel) and man["unknown_writers"] >= len(sel))
    job_rec = json.loads((out / "manifest_job.json").read_text())
    check("the job record counts entered / flagged / missing extras and hashes the extra-input table",
          job_rec["counts"]["extra_entered"] == 2 and job_rec["counts"]["extra_flagged"] == 1 and job_rec["counts"]["extra_missing"] == 1
          and len(job_rec["inputs"]["extra_inputs_sha256"]) == 64)
    import run_registered as RR
    view = TMP / "view"
    RR.build_view(capdir / "files", view, man["entries"], set(), out / man["extra_snapshot"])
    check("the launcher's run view takes the extra inputs from extra_snapshot (no prediction bound here)",
          (view / "_repo/registration/table_6_3.tsv").read_bytes() == (repo / "registration/table_6_3.tsv").read_bytes()
          and (view / "ours/kt17_plugin.py").is_file() and not list(view.rglob("*.npy")))
    rr2, _ = job(TMP / "man2", extras(base_rows[:3] + [["registration/table_6_3.tsv", "repo", "table", "yes", "0" * 64, "D", "x"]]))
    check("a repository input whose bytes differ from the registered SHA-256 stops the job",
          isinstance(rr2, SystemExit) and not (TMP / "man2" / "manifest_v2freeze.json").exists())
    rr3, _ = job(TMP / "man3", extras(base_rows + [["ours/missing_writer.py", "kit", "script", "yes", "", "C", "x"]]))
    check("a required extra input that does not exist stops the job", isinstance(rr3, SystemExit)
          and not (TMP / "man3" / "manifest_v2freeze.json").exists())
    rr4, _ = job(TMP / "man4", extras(base_rows + [["ours_data/fx/test_sequences_quelevel.csv", "kit", "test_file", "yes", "", "C", "x"]]))
    check("an extra input that is already a captured entry stops the job (no double entry)", isinstance(rr4, SystemExit))
    with open(capdir / "capture_record.tsv", encoding="utf-8") as fh:
        hdr = fh.readline()
    check("(layout) the capture record has the columns the job reads", hdr.strip().split("\t")[:6] ==
          ["path", "size", "mtime", "sha256", "status", "version_source"])
finally:
    for dp, _dn, fns in os.walk(TMP):
        os.chmod(dp, 0o755)
        for fn in fns:
            try:
                os.chmod(Path(dp, fn), 0o644)
            except OSError:
                pass
    shutil.rmtree(TMP, ignore_errors=True)
n = sum(ok for _n, ok in RES)
print(f"{n} of {len(RES)} D09 job fixtures pass")
print("D09_FIXTURES_" + ("PASS" if n == len(RES) else "FAIL"))
sys.exit(0 if n == len(RES) else 1)
