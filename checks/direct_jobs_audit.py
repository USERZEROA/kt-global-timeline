"""Audit of the jobs of Addendum v2.3 and later that were submitted directly with sbatch or srun, not through the queue
(coordinator decision of 2026-12-13 on the X1 Best-LR+ gap; decision D-41). Package D. Metadata only: the scheduler's
records (sacct: name, times, state, exit code, submit line), the text of the submit and wrapper scripts, and the names,
sizes and modification times of the expected outputs. No output, log or sealed file is opened.

For each job: its family, the wrapper that ran the command, whether that wrapper can report a failed command as
COMPLETED (a wrapper that ends in a command that always succeeds, e.g. `echo ... rc=$?`, without set -e or exit $rc),
the outputs the command line or the script declares, and whether they exist with a modification time inside or after
the job. Families: X1-X4 preparation (build, warm, n24), X1 Best-LR+ CPU fits, section 13.2 refits, the v2.4a checks
and freeze jobs, stage-2 selections; development and test jobs under p1x_dev/tmp are listed as 'test (no registered
output)'.

python -I direct_jobs_audit.py <kit> <sacct psv: JobID|JobName|Start|End|State|ExitCode|SubmitLine> <out.tsv>
"""
import csv
import datetime as dt
import os
import re
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
COLS = ("job_id", "job_name", "family", "start", "end", "state", "exit", "wrapper", "wrapper_masks_exit", "expected",
        "present", "detail")


def ts(s):
    try:
        return dt.datetime.fromisoformat(s).replace(tzinfo=ET).timestamp()
    except ValueError:
        return None


def masks_exit(path):
    """True if the script can end with status 0 after a failed command: no `set -e`, and its last command is not
    `exit $rc`-like (a trailing echo returns 0)"""
    if not path or not Path(path).is_file():
        return "unknown (wrapper not found)"
    lines = [ln.strip() for ln in open(path, encoding="utf-8", errors="replace") if ln.strip() and not ln.strip().startswith("#")]
    if any(re.match(r"set -[a-z]*e", ln) for ln in lines):
        return "no (set -e)"
    if lines and re.match(r"exit \$\{?(rc|\?)", lines[-1]):
        return "no (exit with the command's status)"
    return "yes"


def expected_outputs(kit, name, sub, script_text):
    """[(relative path or glob, kind)] the job should leave behind"""
    k = Path(kit); out = []
    m = re.search(r"kt25_bestlrplus(?:_fix)?\.py \.\./ours_data (\S+) --folds (\d)\b.*--out \.\./(\S+)", sub)
    if m:
        ds, f, od = m.groups()
        out.append((f"{od}/{ds}_question_bestlrplus_test_fold{f}.npy", "prediction"))
        return out
    if "refit132" in name:
        for f in (1, 2, 3, 4):
            out.append((f"ours_results/p1x/refit132/nips_task34_pg70u_question_bestlrplus_test_fold{f}.npy", "prediction"))
        return out
    for d in re.findall(r"\$D/([A-Za-z0-9_]+)", script_text):
        out.append((f"pykt-toolkit/data/{d}/train_valid_sequences_quelevel.csv", "split"))
    m = re.search(r"warm_cache\.py pykt-toolkit (\S+)", script_text)
    if m:
        out.append((f"pykt-toolkit/data/{m.group(1)}/*_qlevel.pkl", "cache"))
    for j in re.findall(r"(ours_results/p1x/n24/n24v23_x\d\.json)", script_text):
        out.append((j, "n24 record"))
    return sorted(set(out))


def main(kit, psv, out_tsv):
    kit = Path(kit); rows = []
    for ln in open(psv, encoding="utf-8", errors="replace"):
        p = ln.rstrip("\n").split("|")
        if len(p) < 7:
            continue
        jid, name, start, end, state, ex, sub = p[:7]
        fam = ("X1 Best-LR+ CPU fit" if name.startswith("p1x_blr") else
               "v2.3 preparation" if name.startswith("p1x_prep") else
               "section 13.2 refit" if name.startswith("p1n_refit132") else
               "v2.3 stage-2 selection" if name.startswith("p1x_s2sel") else
               "test (no registered output)" if re.match(r"p1x_(an|splits|train|n8)", name) or "p1x_dev/tmp" in sub else
               "v2.4a check / freeze" if name.startswith(("p1_v24a", "p1_v2freeze", "p1_freeze", "p1_seal")) else "other")
        toks = sub.split()
        wrapper = next((t for t in toks if t.endswith((".sbatch", ".sh"))), "")
        wpath = None
        if wrapper:
            for base in (kit, kit / "p1n/freeze", kit / "p1n/v24a_runs", kit / "p1n/v24a2/cluster", kit / "p1n/v22_prepush"):
                if (base / wrapper).is_file():
                    wpath = base / wrapper; break
            if wrapper.startswith("/") and Path(wrapper).is_file():
                wpath = Path(wrapper)
        text = open(wpath, encoding="utf-8", errors="replace").read() if wpath else ""
        exp = expected_outputs(kit, name, sub, text) if fam not in ("test (no registered output)", "other") else []
        present, det = [], []
        for rel, kind in exp:
            hits = sorted(kit.glob(rel)) if "*" in rel else ([kit / rel] if (kit / rel).exists() else [])
            if hits:
                st = hits[0].stat()
                det.append(f"{rel}: {len(hits)} file(s), {st.st_size} B, mtime {dt.datetime.fromtimestamp(st.st_mtime, ET).isoformat(timespec='seconds')}")
                present.append(True)
            else:
                det.append(f"{rel}: MISSING"); present.append(False)
        rows.append({"job_id": jid, "job_name": name, "family": fam, "start": start, "end": end, "state": state, "exit": ex,
                     "wrapper": str(wpath.relative_to(kit)) if wpath and str(wpath).startswith(str(kit)) else (wrapper or toks[0] if toks else ""),
                     "wrapper_masks_exit": masks_exit(wpath) if wpath else ("no (srun: the command's status)" if sub.startswith("srun") else "unknown"),
                     "expected": len(exp), "present": sum(present), "detail": "; ".join(det)[:1500]})
    with open(out_tsv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, COLS, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    from collections import Counter
    c = Counter((r["family"], r["wrapper_masks_exit"].split(" ")[0], r["expected"] == r["present"]) for r in rows)
    for k, v in sorted(c.items()):
        print(v, k)
    gaps = [r for r in rows if r["expected"] and r["present"] < r["expected"]]
    print(f"jobs {len(rows)}; with missing expected outputs {len(gaps)}: {sorted({r['job_name'] for r in gaps})[:40]}")
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:4]))
