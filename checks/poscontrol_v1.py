"""Positive control of the audit patterns (Addendum v2.2, section 1.5) on v1 logs only; prints hit counts only.

Unit: a job. v1 jobs: (a) batch jobs every command of which trains a cell of the frozen v1 analysis (v2_rules.v1_cell)
with a registered output path, completed, ended before 2026-12-10 12:00 US Eastern; all their log files (the node log and
the per-run logs of plug_pair.sbatch) last written before that time; (b) queue tasks of such cells, state done, whose
per-task log was last written before that time. No log of a v2 cell and no file written after the cut-off is opened.
The logs of the frozen v1 analysis itself were written after 12:00 (12:03-13:01) and are not scanned here; the analysis
patterns are tested on synthetic lines (audit_patterns.self_test).
A job passes when at least one of its logs has a test-AUC hit. For a job without one, the counts of the diagnostic family
OTHER_AUC_VALUE (a line with 'auc' and a value outside the validation phrases) show whether a print format is missed.

python -I poscontrol_v1.py <kit>  -> poscontrol_v1.tsv (job, group, counts per family; no value), poscontrol_v1.txt
"""
import csv
import glob
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_patterns as AP  # noqa: E402
import v2_rules as V  # noqa: E402

kit = Path(sys.argv[1]); logs = kit / "logs"
REG_OUT = {"gt", "strict", "gt_bestlr"}
REG_MODELS = V.ORIG_SEQ | {"bestlrplus"} | set(V.PROBE.values())
jobs = {r["jobid"]: r for r in csv.DictReader(open("jobs.tsv"), delimiter="\t")}
per_job = defaultdict(list)
for r in csv.DictReader(open("design_cells.tsv"), delimiter="\t"):
    if r["source"] == "batch":
        per_job[r["jobid"]].append(r)
units = []   # (group, unit id, [log paths])
for jid, rows in per_job.items():
    j = jobs.get(jid)
    if not j or not j["state"].startswith("COMPLETED") or not j["end"] or j["end"] >= "2026-12-10T12:00:00":
        continue
    if not all(r["outkind"] in REG_OUT and r["model"] in REG_MODELS and V.v1_cell(r["model"], r["base"], r["arm"]) for r in rows):
        continue
    m0 = rows[0]["model"]
    group = ("batch Best-LR+ (kt25_bestlrplus.py)" if m0 == "bestlrplus" else
             "batch probe (kt12b_generic.py -> kt14_pairs2.py)" if m0.startswith("probe") else "batch AKT/simpleKT/sparseKT/qDKT (kt17_plugin.py)")
    paths = [p for p in glob.glob(str(logs / f"*_{jid}_*.out")) if os.stat(p).st_mtime < V.CUTOFF_EPOCH]
    if paths:
        units.append((group, f"{j['jobname']}_{jid}", sorted(paths)))
for r in csv.DictReader(open("tasks.tsv"), delimiter="\t"):
    if r["script"] != "kt17_plugin.py" or r["state"] != "done" or not r["out"].rstrip("/").endswith("ours_results/gt") or not r["jobid"]:
        continue
    base, arm = V.split_ds(r["dataset"])
    if base is None or r["model"] not in V.ORIG_SEQ or not V.v1_cell(r["model"], base, arm):
        continue
    p = logs / f"wq_{r['NAME']}_{r['jobid']}.out"
    if p.exists() and os.stat(p).st_mtime < V.CUTOFF_EPOCH:
        units.append(("queue AKT/simpleKT/sparseKT/qDKT (kt17_plugin.py)", f"{r['NAME']}_{r['jobid']}", [str(p)]))
import re  # noqa: E402
ERR = re.compile(r"Traceback|Error|Killed|out of memory|OutOfMemory|CANCELLED|DUE TO TIME LIMIT", re.I)
rows_out, agg = [], defaultdict(Counter)
zero = defaultdict(list)
for g, uid, paths in sorted(units):
    tot = Counter()
    for p in paths:
        tot.update(AP.scan_file(p))
    rows_out.append({"group": g, "job": uid, "logs": len(paths), **{k.lower(): tot.get(k, 0) for k in ("TEST_AUC", "TEST_ACC", "TEST_WINDOW", "ANALYSIS", "OTHER_AUC_VALUE")}})
    agg[g]["jobs"] += 1; agg[g]["logs"] += len(paths)
    agg[g]["pass"] += tot["TEST_AUC"] > 0; agg[g]["acc"] += tot["TEST_ACC"] > 0
    if tot["TEST_AUC"] == 0:
        err = 0
        for p in paths:                 # count error lines (Traceback, Error, Killed, out of memory); nothing is printed
            with open(p, errors="replace") as fh:
                err += sum(1 for line in fh if ERR.search(line))
        zero[g].append((uid, len(paths), tot["OTHER_AUC_VALUE"], sum(os.stat(p).st_size for p in paths), err))
        agg[g]["zero_with_error"] += err > 0
with open("poscontrol_v1.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, ["group", "job", "logs", "test_auc", "test_acc", "test_window", "analysis", "other_auc_value"], delimiter="\t")
    w.writeheader(); w.writerows(rows_out)
with open("poscontrol_v1.txt", "w") as fh:
    print(f"self-test on synthetic lines of every producing script and of the analysis output: {'PASS' if AP.self_test() else 'FAIL'}", file=fh)
    print(f"v1 jobs scanned: {sum(a['jobs'] for a in agg.values())} ({sum(a['logs'] for a in agg.values())} log files); "
          f"jobs without a test-AUC hit: {sum(len(z) for z in zero.values())}", file=fh)
    for g, a in sorted(agg.items()):
        print(f"  {g}: jobs {a['jobs']} (logs {a['logs']}); with a test-AUC hit {a['pass']}; with a test-accuracy hit {a['acc']}; "
              f"without a test-AUC hit {len(zero[g])}, of which with an error line {a['zero_with_error']}", file=fh)
        for uid, nl, other, size, err in zero[g]:
            print(f"      no test-AUC hit: {uid} (logs {nl}, bytes {size}, lines with another AUC value {other}, error lines {err})", file=fh)
print(open("poscontrol_v1.txt").read())
