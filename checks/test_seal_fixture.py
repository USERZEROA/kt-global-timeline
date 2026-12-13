"""Fixture test of seal_v2_outputs.py on a synthetic tree (no real output is touched).

Every synthetic output file is made unreadable (mode 000) before 'list' and 'apply' run, so a script that opened one would
fail; renaming needs only directory permissions. Checks: which files are listed, moved, kept and deferred; the reasons
(cell rule, time rule); the review list; the reconciliation causes C1-C3; the SHA-256 guard of 'apply'; the dry run;
'showlog' and 'check24h'.

python -I test_seal_fixture.py <work dir>
"""
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_rules as V  # noqa: E402

root = Path(sys.argv[1]).resolve()
if root.exists():
    shutil.rmtree(root, ignore_errors=True)
kit, rec, sealed = root / "kit", root / "records", root / "sealed"
for d in (kit, rec):
    d.mkdir(parents=True)
BEFORE, AFTER = V.CUTOFF_EPOCH - 86400, V.CUTOFF_EPOCH + 3600
FILES = {  # path: (mtime, expected action or None if not listed)
    "ours_results/gt/plugin_pred/assist2017_gt70_akt_none_test_fold0.npy": (BEFORE, None),
    "ours_results/gt/plugin_pred/assist2017_gt70_akt_none_s1_test_fold0.npy": (AFTER, "stay"),
    "ours_results/gt/plugin_pred/assist2017_gt70_dkt_none_test_fold0.npy": (BEFORE, "stay"),
    "ours_results/gt/plugin_pred/assist2017_gt50_akt_none_test_fold0.npy": (BEFORE, "stay"),
    "ours_results/gt/plugin_pred/assist2017_lp70_akt_none_test_fold0.npy": (BEFORE, "stay"),
    "ours_results/gt/plugin_assist2017_gt70_dkt_none_f0.json": (BEFORE, "move"),
    "ours_results/gt/plugin_assist2017_gt70_akt_none_f0.json": (BEFORE, None),
    "ours_results/gt/plugin_junyi2015_akt_none_f0.json": (BEFORE, "move"),
    "ours_results/gt/audit_assist2017_cokt_f0.json": (BEFORE, "move"),
    "ours_results/gt_bestlr/assist2012_question_bestlrplus_summary_f0.json": (BEFORE, "move"),
    "ours_results/gt_bestlr/assist2017_question_bestlrplus_summary_f0.json": (BEFORE, None),
    "ours_results/gt_bestlr/assist2017_pg70u_question_bestlrplus_test_fold0.npy": (BEFORE, "stay"),
    "ours_results/strict/slepemapy_question_s_full_summary.json": (BEFORE, "move"),
    "ours_results/strict/assist2017_question_s_onekey_summary.json": (BEFORE, "review"),
    "ours_results/p1n/smoke/plugin_pred/assist2017_dkt_none_test_fold0.npy": (BEFORE, "move"),
    "ours_results/p1n/tune/plugin_assist2017_gt70_akt_none_tune_lr0.0001_do0.25_f0.json": (BEFORE, "move"),
    "logs/wq_p1n_seed_assist2017_dkt_s1_f0_1001.out": (BEFORE, "move"),
    "logs/wq_p1n_cov_assist2017_gt70_akt_f0_1002.out": (BEFORE, None),
    "logs/wq_p1n_h5_assist2017_gt50_cokt_f0_1003.out": (BEFORE, "deferred"),
    "logs/blr_assist2012_f0_1004_node1.out": (BEFORE, "move"),
    "logs/o_assist2017_full_1005_node2.out": (BEFORE, None),
    "logs/o_assist2017_full_1006_node2.out": (AFTER, "move"),
    "logs/unrelated_p5_1007_node3.out": (BEFORE, None),
    "ours_results/p1x/rs/gt/plugin_pred/nips_task34_rs1_qdkt_none_test_fold0.npy": (AFTER, "stay"),
    "ours_results/p1x/rs/gt/plugin_nips_task34_rs1_qdkt_none_f0.json": (AFTER, "move"),
    "ours_results/p1x/rs/gt_bestlr/nips_task34_rs1_question_bestlrplus_summary_f0.json": (AFTER, "move"),
    "ours_results/p1x/tuneq/valid_records/nips_task34_qdkt_tq_e128_d0.1_lr0.0003_f0.json": (AFTER, None),
    "logs/wq_p1x_rs1_qdkt_f0_1008.out": (AFTER, "move"),
    "logs/p1x_blr_rs1_f0_1009_node4.out": (AFTER, "deferred"),
}
for p, (mt, _) in FILES.items():
    f = kit / p; f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text("SYNTHETIC CONTENT test AUC 0.99 acc 0.99\n")
    os.utime(f, (mt, mt))
TASK_COLS = ["state", "cls", "prefix", "file", "jobid", "NAME", "script", "dataset", "model", "fold", "tag", "seed", "out",
             "flags", "gpus", "mem", "ram", "est", "env", "mtime"]
G = "/k/ours_results/gt"
tasks = [("done", "0029_p1n_seed_assist2017_dkt_s1_f0__1001", "1001", "p1n_seed_assist2017_dkt_s1_f0", "kt17_more.py", "assist2017", "dkt", "0", "_s1", G),
         ("done", "0029_p1n_cov_assist2017_gt70_akt_f0__1002", "1002", "p1n_cov_assist2017_gt70_akt_f0", "kt17_plugin.py", "assist2017_gt70", "akt", "0", "", G),
         ("running", "0099_p1n_h5_assist2017_gt50_cokt_f0__1003", "1003", "p1n_h5_assist2017_gt50_cokt_f0", "kt17_cokt.py", "assist2017_gt50", "cokt", "0", "", G)]
with open(rec / "tasks.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t"); w.writerow(TASK_COLS)
    for st, fn, jid, nm, sc, ds, mo, fo, tg, out in tasks:
        w.writerow([st, "pair", fn[:4], fn, jid, nm, sc, ds, mo, fo, tg, "", out, "", "", "", "", "", "", "0"])
with open(rec / "jobs.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t"); w.writerow(["jobid", "jobname", "submit", "start", "end", "state", "exit", "workdir", "submitline"])
    for jid, st in (("1001", "COMPLETED"), ("1002", "COMPLETED"), ("1003", "RUNNING"), ("1004", "COMPLETED"), ("1005", "COMPLETED"),
                    ("1006", "COMPLETED"), ("1007", "COMPLETED"), ("1008", "COMPLETED"), ("1009", "RUNNING")):
        w.writerow([jid, "x", "", "", "", st, "0:0", "", ""])
CELL_COLS = ["model", "base", "arm", "fold", "seed", "tag", "outkind", "source", "state", "prefix", "id", "jobid", "gpus", "flags"]
cells = [("bestlrplus", "assist2012", "std", 0, 0, "gt_bestlr", "batch", "COMPLETED", "1004"),
         *[("probe", "assist2017", "std", f, 0, "strict", "batch", "COMPLETED", "1005") for f in range(5)],
         *[("probe", "assist2017", "std", f, 0, "strict", "batch", "COMPLETED", "1006") for f in range(5)],
         ("dkt", "assist2017", "std", 0, 1, "gt", "queue", "done", "1001"),
         ("akt", "assist2017", "gt70", 0, 0, "gt", "queue", "done", "1002"),
         ("cokt", "assist2017", "gt50", 0, 0, "gt", "queue", "running", "1003"),
         ("dkt", "assist2017", "gt70", 0, 0, "gt", "queue", "done", "2001"),
         ("dkt", "assist2017", "gt70", 0, 0, "gt", "queue", "done", "2002"),     # C3: two completed runs, one file
         ("sakt", "assist2017", "std", 0, 0, "gt", "queue", "done", "2003")]     # C1: completed run, no file
with open(rec / "design_cells.tsv", "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t"); w.writerow(CELL_COLS)
    for mo, b, a, f, s, ok, src, st, jid in cells:
        w.writerow([mo, b, a, f, s, "", ok, src, st, "", "", jid, "", ""])
for p in FILES:
    os.chmod(kit / p, 0)
try:
    open(kit / "logs" / "blr_assist2012_f0_1004_node1.out").read()
    print("NOTE: running with permissions that can read mode-000 files; the no-open check is weaker")
except PermissionError:
    pass
S = [sys.executable, "-I", str(HERE / "seal_v2_outputs.py")]
out = root / "list"
r = subprocess.run(S + ["list", "--kit", str(kit), "--cells", str(rec / "design_cells.tsv"), "--tasks", str(rec / "tasks.tsv"),
                        "--jobs", str(rec / "jobs.tsv"), "--out", str(out)], capture_output=True, text=True)
print(r.stdout, r.stderr)
assert r.returncode == 0, "list failed"
rows = {x["path"]: x for x in csv.DictReader(open(out / "sealing_list.tsv"), delimiter="\t")}
review = {x["path"]: x for x in csv.DictReader(open(out / "review_unclassified.tsv"), delimiter="\t")}
fails = []
for p, (mt, exp) in FILES.items():
    got = rows.get(p, {}).get("action", "").split(" ")[0] or ("review" if p in review else None)
    if got != exp:
        fails.append(f"{p}: expected {exp}, got {got}")
reasons = {p: rows[p]["reason"] for p in rows}
if "time rule" not in reasons.get("ours_results/gt/plugin_pred/assist2017_gt70_akt_none_s1_test_fold0.npy", ""):
    fails.append("seed-1 file of a v1 cell written after the cut-off is not flagged by the time rule")
if "cell rule" not in reasons.get("ours_results/gt/plugin_pred/assist2017_gt50_akt_none_test_fold0.npy", ""):
    fails.append("q = 0.5 file is not flagged by the cell rule")
recon = list(csv.DictReader(open(out / "reconciliation.tsv"), delimiter="\t"))
causes = {(x["model"], x["benchmark"], x["arm"], x["fold"], x["seed"]): x["difference"][:2] for x in recon}
for k, c in ((("sakt", "assist2017", "std", "0", "0"), "C1"), (("akt", "assist2017", "gt50", "0", "0"), "C2"),
             (("dkt", "assist2017", "gt70", "0", "0"), "C3")):
    if causes.get(k) != c:
        fails.append(f"reconciliation {k}: expected {c}, got {causes.get(k)}")
r = subprocess.run(S + ["apply", "--kit", str(kit), "--list", str(out / "sealing_list.tsv"), "--sealed", str(sealed)], capture_output=True, text=True)
if sealed.exists() and any(sealed.rglob("*")):
    fails.append("dry run moved files")
r = subprocess.run(S + ["apply", "--kit", str(kit), "--list", str(out / "sealing_list.tsv"), "--sealed", str(sealed), "--yes"], capture_output=True, text=True)
print(r.stdout, r.stderr)
for p, (mt, exp) in FILES.items():
    in_sealed, in_kit = (sealed / p).exists(), (kit / p).exists()
    if exp == "move" and not (in_sealed and not in_kit):
        fails.append(f"{p}: not moved")
    if exp != "move" and (in_sealed or not in_kit):
        fails.append(f"{p}: moved but should stay")
tampered = root / "list2"; shutil.copytree(out, tampered)
with open(tampered / "sealing_list.tsv", "a") as fh:
    fh.write("ours_results/gt/plugin_pred/assist2017_gt70_akt_none_test_fold0.npy\t1\tx\tyes\tprediction\takt\tassist2017\tgt70\t0\t0\t\tx\tmove\t\n")
r = subprocess.run(S + ["apply", "--kit", str(kit), "--list", str(tampered / "sealing_list.tsv"), "--sealed", str(sealed), "--yes"], capture_output=True, text=True)
if r.returncode == 0 or not (kit / "ours_results/gt/plugin_pred/assist2017_gt70_akt_none_test_fold0.npy").exists():
    fails.append("apply accepted a list that differs from its recorded SHA-256")
log = root / "monitor.log"
log.write_text('epoch 1: valid AUC 0.7012\nTraceback (most recent call last):\n{"test": {"auc": 0.81, "acc": 0.7}}\nTEST ACC 0.71\nworker finished rc=0\n')
r = subprocess.run(S + ["showlog", str(log)], capture_output=True, text=True)
if r.stdout != "Traceback (most recent call last):\nworker finished rc=0\n":
    fails.append(f"showlog output {r.stdout!r}")
r = subprocess.run(S + ["check24h", str(log)], capture_output=True, text=True)
if "lines: 3" not in r.stdout:
    fails.append(f"check24h output {r.stdout!r}")
for p in FILES:
    for base in (kit, sealed):
        if (base / p).exists():
            os.chmod(base / p, 0o600)
print("FIXTURE", "PASS" if not fails else "FAIL", f"({len(FILES)} files, {len(fails)} failures)")
for f in fails:
    print("  ", f)
sys.exit(1 if fails else 0)
