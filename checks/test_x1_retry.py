"""Fixture of checks/x1_bestlr_retry.sbatch (the section 4.2(b) retry of the 30 X1 Best-LR+ fits; decisions D-40 to
D-42), of checks/capture_addendum.py on its outputs and of the direct-sbatch accounting of checks/freeze_time.py
(--direct-jobs, D-41). Synthetic data only: a synthetic kit gets copies of the kit's code (ours/*.py, with
kt25_bestlrplus.py 027f079e, and the v2.4a-2 install p1n/v24a2 with its receipt) and synthetic split files for the six
resalted datasets; nothing of the real kit's data or results is read. The batch script runs under bash with the
array index set, exactly as Slurm would start it (X1_* variables point it at the synthetic kit).

Checks:
  1. the 30 array indices give exactly the 30 registered commands of wq/staging_r1/p1x/x1/cpu_bestlr_submit.sh
     (dataset, fold, arguments), with the registered --export TS_SHIFT=3, 8 CPUs and 48G; only --out is redirected
     (ours_results/ -> ours_results_postfreeze/, D-42);
  2. index 0 (rs1 fold 0) runs kt25 through write_attest: exit 0, the test and validation predictions in the
     post-freeze folder, a passing ledger line for each with the written bytes' SHA-256, no line with auc/acc in the log;
  3. a split file that differs from the capture record refuses the task before it runs (exit 2, nothing written);
  4. a kt25 that is not 027f079e refuses the task (exit 2);
  5. an output folder that cannot be written: the task's exit status is not 0 (the command's, not masked) and no
     ledger line passes;
  6. the registered output root after V2_FREEZE is refused by write_attest (exit 4): the reason for the new path;
  7. capture_addendum.py takes the attested test prediction (--as to the registered path) with its ledger line;
  8. freeze_time.py --direct-jobs: the sacct line of a direct X1 job gives its fold fit (registered path, group
     'Addendum v2.3 experiment (direct sbatch)', need 1), missing at V2_FREEZE; a job with another wrapper is
     unresolved; a preparation job is ignored.

python -I test_x1_retry.py --real-kit KIT --workdir DIR [--keep]       (on the cluster, with the kit's environment)
"""
import argparse
import csv
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(ROOT / "analysis"))
import fixtures_v24 as FX  # noqa: E402
import freeze_time as FT  # noqa: E402

RES = []
SB = HERE / "x1_bestlr_retry.sbatch"
DSETS = ["nips_task34_rs1", "nips_task34_rs1_pg70u", "nips_task34_rs2", "nips_task34_rs2_pg70u", "nips_task34_rs3",
         "nips_task34_rs3_pg70u"]


def check(name, cond, detail=""):
    RES.append(bool(cond))
    print(f"{'PASS' if cond else 'FAIL'}  {name}" + (f"   [{detail}]" if detail and not cond else ""), flush=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-kit", required=True); ap.add_argument("--workdir", required=True)
    ap.add_argument("--keep", action="store_true")
    a = ap.parse_args(argv)
    RK, WD = Path(a.real_kit), Path(a.workdir).resolve()
    if WD.exists():
        shutil.rmtree(WD)
    WD.mkdir(parents=True)
    try:
        # 1. the 30 indices against the registered submit script (command lines only)
        txt = SB.read_text()
        sub = [ln for ln in (RK / "wq/staging_r1/p1x/x1/cpu_bestlr_submit.sh").read_text().splitlines() if ln.startswith("sbatch ")]
        reg = set()
        for ln in sub:
            t = ln.split(); w = t.index("ours_cpu.sbatch")
            opts = {x.split("=", 1)[0]: x.split("=", 1)[1] for x in t[1:w] if "=" in x}
            reg.add((tuple(t[w + 1:]), opts.get("--export"), opts.get("--cpus-per-task"), opts.get("--mem")))
        dsets = re.search(r"^DSETS=\(([^)]*)\)", txt, re.M).group(1).split()
        out_rel = re.search(r"^OUT_REL=(\S+)", txt, re.M).group(1)
        tmpl = re.search(r"-- \\\n\s+(kt25_bestlrplus\.py [^\n]+?) \\\n", txt).group(1).split()
        mine = set()
        for i in range(30):
            ds, f = dsets[i // 5], i % 5
            cmd = [x.replace("$DS", ds).replace("$F", str(f)).replace("../$OUT_REL", "../" + out_rel) for x in tmpl]
            cmd = [("../ours_results/" + c[len("../ours_results_postfreeze/"):]) if c.startswith("../ours_results_postfreeze/") else c for c in cmd]
            mine.add((tuple(cmd), "ALL,TS_SHIFT=3" if "TS_SHIFT=3" in txt else None,
                      re.search(r"--cpus-per-task=(\d+)", txt).group(1), re.search(r"--mem=(\S+)", txt).group(1)))
        check("the 30 array indices are exactly the 30 registered commands (TS_SHIFT=3, 8 CPUs, 48G; --out redirected to "
              "ours_results_postfreeze/ only)", len(sub) == 30 and reg == mine and dsets == DSETS
              and "--hold" not in txt.replace("no --hold", "") and "#SBATCH --partition=compsci" in txt,
              f"{len(sub)} registered; differ: {sorted(reg ^ mine)[:2]}")
        # synthetic kit: code copies and synthetic split files
        S = WD / "kit"
        FX.make_kit(S, benchmarks=("nips_task34_rs1",), n_learners=60, n_dev_learners=60, cutoffs=("70",), models=("ours",),
                    arms=("S",), seeds=(0,))
        (S / "ours_data/nips_task34_rs1/test_quelevel.csv").write_text("uid,questions\n1,1\n")   # not read by kt25, not captured
        for ds in DSETS[1:]:
            shutil.copytree(S / "ours_data/nips_task34_rs1", S / "ours_data" / ds)
        (S / "ours").mkdir(exist_ok=True)
        for p in sorted((RK / "ours").glob("*.py")):
            shutil.copyfile(p, S / "ours" / p.name)
        shutil.copytree(RK / "p1n/v24a2", S / "p1n/v24a2", ignore=shutil.ignore_patterns("*.out", "*.log", "__pycache__"))
        (S / "p1n/freeze").mkdir(parents=True, exist_ok=True)
        (S / "p1n/freeze/V2_FREEZE.json").write_text(json.dumps({"v2_freeze": "2026-12-13T09:52:38-05:00", "fixture": True}))
        capr = WD / "capture_record.tsv"
        with open(capr, "w", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", lineterminator="\n"); w.writerow(["path", "size", "mtime", "sha256"])
            for p in sorted(S.glob("ours_data/*/*_sequences_quelevel.csv")):      # as the capture: not test_quelevel.csv
                w.writerow([p.relative_to(S).as_posix(), p.stat().st_size, int(p.stat().st_mtime), sha(p)])
        ledger = S / "p1n/attest/blind_ledger.jsonl"; ledger.parent.mkdir(parents=True, exist_ok=True)
        env0 = dict(os.environ, X1_KIT=str(S), X1_CAPTURE_RECORD=str(capr), X1_LEDGER=str(ledger), X1_PY=sys.executable)

        def task(i, tag):
            e = dict(env0, SLURM_ARRAY_TASK_ID=str(i), SLURM_JOB_ID=f"fx{tag}")
            r = subprocess.run(["bash", str(SB)], env=e, capture_output=True, text=True, timeout=3000)
            (WD / f"task_{tag}.log").write_text(r.stdout + r.stderr)
            return r.returncode, r.stdout + r.stderr
        led = lambda: [json.loads(x) for x in ledger.read_text().splitlines() if x.strip()] if ledger.exists() else []  # noqa: E731
        out = S / "ours_results_postfreeze/p1x/rs/gt_bestlr"
        # 2. index 0
        rc, log = task(0, "ok")
        tst, val = out / "nips_task34_rs1_question_bestlrplus_test_fold0.npy", out / "nips_task34_rs1_question_bestlrplus_valid_fold0.npy"
        L = {x["file"]: x for x in led()}
        good = rc == 0 and tst.is_file() and val.is_file() and all(
            L.get(p.relative_to(S).as_posix(), {}).get("pass") and L[p.relative_to(S).as_posix()]["sha256"] == sha(p) for p in (tst, val))
        check("index 0: kt25 through write_attest, exit 0, test and validation predictions in ours_results_postfreeze/ "
              "with passing ledger lines of their bytes; no auc/acc line in the log",
              good and not re.search(r"auc|acc", log, re.I), f"rc {rc}; {log[-600:]}")
        # 3. a changed split file
        p = S / "ours_data/nips_task34_rs1_pg70u/test_sequences_quelevel.csv"; b = p.read_bytes()
        p.write_bytes(b + b"\n")
        rc, log = task(7, "changed")
        p.write_bytes(b)
        check("a split file that differs from the capture record refuses the task (exit 2, nothing written)",
              rc == 2 and "differs from the V2_FREEZE capture" in log and not list(out.glob("nips_task34_rs1_pg70u_*")), log[-300:])
        # 3b. a split file kt25 reads that is missing
        q = S / "ours_data/nips_task34_rs3/train_valid_sequences_quelevel.csv"; qb = q.read_bytes(); q.unlink()
        rc, log = task(20, "missing")
        q.write_bytes(qb)
        check("a split file kt25 reads that is missing refuses the task (exit 2); a csv kt25 does not read and the capture "
              "did not take (test_quelevel.csv) is not checked", rc == 2 and "is missing" in log, log[-300:])
        # 4. kt25 not 027f079e
        k = S / "ours/kt25_bestlrplus.py"; kb = k.read_bytes(); k.write_bytes(kb + b"\n")
        rc, log = task(1, "kt25")
        k.write_bytes(kb)
        check("a kt25_bestlrplus.py that is not 027f079e refuses the task (exit 2)", rc == 2 and "not 027f079e" in log, log[-300:])
        # 5. an output folder that cannot be written: the command's status is the job's
        n0 = len(led())
        os.chmod(out, stat.S_IRUSR | stat.S_IXUSR)
        rc, log = task(10, "ro")
        os.chmod(out, 0o755)
        new = led()[n0:]
        check("an output folder that cannot be written: exit status not 0 (the command's, not masked), no passing ledger line",
              rc not in (0, None) and not any(x.get("pass") for x in new) and not list(out.glob("nips_task34_rs2_*")),
              f"rc {rc}; {log[-400:]}")
        # 6. the registered root after V2_FREEZE
        r6 = subprocess.run([sys.executable, "-I", str(S / "p1n/v24a2/checks/write_attest.py"), "run", "--kit", str(S), "--ledger",
                             str(WD / "l6.jsonl"), "--name", "fx6", "--", "kt25_bestlrplus.py", "../ours_data", "nips_task34_rs3",
                             "--folds", "0", "--kinds", "test", "--out", "../ours_results/p1x/rs/gt_bestlr"],
                            cwd=str(S / "ours"), env=dict(os.environ, TS_SHIFT="3"), capture_output=True, text=True)
        check("after V2_FREEZE the registered output root is refused before the command starts (write_attest exit 4)",
              r6.returncode == 4 and not (S / "ours_results/p1x/rs/gt_bestlr").exists(), r6.stdout[-300:] + r6.stderr[-300:])
        # 7. capture_addendum on the attested test prediction
        ca = WD / "addendum"
        r7 = subprocess.run([sys.executable, "-I", str(HERE / "capture_addendum.py"), "--kit", str(S), "--freeze-record",
                             str(S / "p1n/freeze/V2_FREEZE.json"), "--ledger", str(ledger), "--out", str(ca), "--glob",
                             "ours_results_postfreeze/p1x/rs/gt_bestlr/*_test_fold*.npy", "--as", "ours_results_postfreeze/=ours_results/"],
                            capture_output=True, text=True)
        sm = json.loads((ca / "supplement_manifest.json").read_text()) if (ca / "supplement_manifest.json").exists() else {"entries": []}
        e7 = sm["entries"]
        n_led = next((i for i, x in enumerate(led(), 1) if x["file"] == tst.relative_to(S).as_posix() and x.get("pass")), None)
        check("capture_addendum: the attested test prediction at ours_results/p1x/rs/gt_bestlr/ with its SHA-256 and ledger "
              "line; read-only copy", r7.returncode == 0 and len(e7) == 1
              and e7[0]["path"] == "ours_results/p1x/rs/gt_bestlr/" + tst.name and e7[0]["sha256"] == sha(tst)
              and e7[0]["attestation"] == f"ledger:{n_led}" and not os.access(ca / "files" / e7[0]["path"], os.W_OK),
              r7.stdout[-300:] + r7.stderr[-300:])
        # 8. freeze_time --direct-jobs
        psv = WD / "sacct.psv"
        lines = ["JobID|JobName|Start|End|State|ExitCode|SubmitLine"]
        for ln in sub[:2]:
            nm = re.search(r"--job-name=(\S+)", ln).group(1)
            lines.append(f"1{len(lines)}|{nm}|2026-12-12T18:00:00|2026-12-12T18:08:00|COMPLETED|0:0|{ln}")
        lines.append("19|p1x_prep_rs|2026-12-12T17:00:00|2026-12-12T17:05:00|COMPLETED|0:0|sbatch --job-name=p1x_prep_rs prep_rs.sbatch")
        lines.append("20|p1x_odd|2026-12-12T17:00:00|2026-12-12T17:05:00|COMPLETED|0:0|sbatch --job-name=p1x_odd other.sbatch "
                     "kt25_bestlrplus.py ../ours_data nips_task34_rs1 --folds 4 --kinds test --out ../ours_results/p1x/rs/gt_bestlr")
        lines.append("21|v24D_x|2026-12-12T17:00:00|2026-12-12T17:05:00|COMPLETED|0:0|sbatch --job-name=v24D_x ours_cpu.sbatch "
                     "kt25_bestlrplus.py ../ours_data nips_task34_rs1 --folds 3 --kinds test --out ../ours_results/p1x/rs/gt_bestlr")
        psv.write_text("\n".join(lines) + "\n")
        fa = Namespace(kit=str(S), named_cells="", named_v23="", queue_root="", direct_jobs=str(psv), direct_names=r"^p1x_")
        fits, unres, _rows, _nt = FT.load_fold_fits(fa)
        want = {str(S / "ours" / "../ours_results/p1x/rs/gt_bestlr" / f"nips_task34_rs1_question_bestlrplus_test_fold{f}.npy") for f in (0, 1)}
        st = {k: FT.fold_status(v, S, {}, {}, set()) for k, v in fits.items()}
        check("freeze_time --direct-jobs: the two direct X1 jobs give their fold fits (registered path, direct-sbatch group, "
              "need 1), both missing; the job with another wrapper is unresolved; the preparation job and other names are ignored",
              {str(Path(k)) for k in fits} == {str(Path(w)) for w in want}
              and all(v["groups"] == {"Addendum v2.3 experiment (direct sbatch)"} and v["need"] == 1 for v in fits.values())
              and all(s[2] == "missing" for s in st.values())
              and [u["name"] for u in unres] == ["p1x_odd"], f"{list(fits)[:3]} {unres} {st}")
    finally:
        for dp, dn, _f in os.walk(WD):
            for d in dn:
                try:
                    os.chmod(Path(dp, d), 0o755)
                except OSError:
                    pass
        if not a.keep:
            shutil.rmtree(WD, ignore_errors=True)
    print(f"{sum(RES)} of {len(RES)} X1 retry checks pass")
    print("X1_RETRY_FIXTURE_" + ("PASS" if all(RES) else "FAIL"))
    return 0 if all(RES) else 1


if __name__ == "__main__":
    sys.exit(main())
