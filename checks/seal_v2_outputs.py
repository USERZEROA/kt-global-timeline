"""Sealing of the v2 outputs of Paper 1 (Addendum v2.2, section 1.2). Prepared for the coordinator; never run on the real
outputs by its author. 'list' and 'apply' never open an output file: they use names, sizes and modification times only
(os.walk, os.stat, os.rename). 'apply' is a dry run unless --yes is given.

The five steps of section 1.2:
 1. File-name patterns of each kind of v2 output, taken from the source of the script that writes it: v2_rules.py
    (kt17_plugin.py, kt17_more.py, kt17_backoff.py, kt17_cokt.py, kt25_bestlrplus.py, kt14_pairs2.py; batch and queue logs).
 2. 'list' writes the sealing list from the cells of section 1.1(a) and the time rule of section 1.1(b), files written
    before 2026-12-10 12:00 US Eastern included: one line per file with size, modification time, kind, cell and reason,
    nothing about its content. Only the registered output paths, the output root of the experiments of Addendum v2.3
    (ours_results/p1x, every file of which is a v2 output) and the logs of Paper 1 cells and of those experiments
    (task and job names beginning with p1x_) are considered; files of other probe variants are written to
    review_unclassified.tsv and never moved. Validation-only records (valid_records/*.json) match no pattern and stay.
 3. 'apply' moves by name, without opening, every listed plugin_*.json, audit JSON, *_summary*.json, smoke-test output and
    log of a completed job into the sealed directory (same relative path). Logs of jobs still running are 'deferred':
    run 'list' again after the job has ended and apply the new list. Test-prediction files stay ('stay') and are not opened.
 4. 'list' writes reconciliation.tsv: for every cell, the files of each kind against the completed runs of that cell in
    the queue and scheduler records (design_cells.tsv), every difference with a cause code (C1-C3).
 5. 'showlog' prints a log only after removing every line that contains 'auc' or 'acc' (any case); 'check24h' counts,
    without printing them, the lines of monitoring output that still contain such a word and a decimal value.

Receipt: sealing_list.tsv with sealing_list.sha256, reconciliation.tsv, sealing_apply_log.txt (time of each move), the
check24h counts.

usage:
  python -I seal_v2_outputs.py list --kit K --cells design_cells.tsv --tasks tasks.tsv --jobs jobs.tsv --out DIR
                                    [--roots ours_results/gt,ours_results/strict,...] [--running JOBIDS_FILE]
  python -I seal_v2_outputs.py apply --kit K --list DIR/sealing_list.tsv --sealed SEALED_DIR [--yes]
  python -I seal_v2_outputs.py showlog FILE
  python -I seal_v2_outputs.py check24h FILE...
"""
import argparse
import csv
import datetime as dt
import hashlib
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import v2_rules as V  # noqa: E402

DEFAULT_ROOTS = ["ours_results/gt", "ours_results/strict", "ours_results/gt_bestlr", "ours_results/p1n/tune",
                 "ours_results/p1n/smoke", "ours_results/p1n/cokt_smoke", "ours_results/p1x", "logs"]
SMOKE_ROOTS = ("ours_results/p1n/smoke/", "ours_results/p1n/cokt_smoke/")
P1X_ROOT = "ours_results/p1x/"          # outputs of the experiments of Addendum v2.3 (all outside the frozen v1 analysis)
REG_MODELS = V.ORIG_SEQ | V.NEW | {"bestlrplus"} | set(V.PROBE.values())
REG_OUT = {"gt", "strict", "gt_bestlr", "p1n_tune"}
WRAPPERS = ("kt17_plugin.py", "kt17_more.py", "kt17_backoff.py", "kt17_cokt.py", "kt17_tune.py")
FILTER = re.compile(r"auc|acc", re.I)
SPLIT = re.compile(r"_(valid|test|test_window)_fold\d+\.npy$")


def iso(t):
    return dt.datetime.fromtimestamp(t, tz=V.CUTOFF.tzinfo).strftime("%Y-%m-%d %H:%M:%S %Z")


def load_records(cells_tsv, tasks_tsv, jobs_tsv):
    by_job, done = defaultdict(list), Counter()
    for r in csv.DictReader(open(cells_tsv), delimiter="\t"):
        if r["model"] not in REG_MODELS or r["outkind"] not in REG_OUT:
            continue
        cell = (r["model"], r["base"], r["arm"], r["fold"], r["seed"], r["outkind"] == "p1n_tune")
        if r["state"] in ("done", "COMPLETED"):
            done[cell] += 1
        if r["source"] == "batch":
            by_job[r["jobid"]].append(cell)
    by_name = {}
    for r in csv.DictReader(open(tasks_tsv), delimiter="\t"):
        out = r["out"].rstrip("/")
        if r["script"] in WRAPPERS and r["jobid"] and (out.endswith("ours_results/gt") or out.endswith("p1n/tune")
                                                       or out.endswith("p1n/smoke") or out.endswith("p1n/cokt_smoke")):
            base, arm = V.split_ds(r["dataset"])
            seed = V.seed_of(r["tag"]) if r["tag"] else (0 if r["seed"] in ("", "42") else int(r["seed"]))
            by_name[(r["NAME"], r["jobid"])] = (r["model"], base, arm, r["fold"], str(seed), r["script"] == "kt17_tune.py",
                                               "smoke" in out)
    jobstate = {r["jobid"]: r["state"].split(" ")[0] for r in csv.DictReader(open(jobs_tsv), delimiter="\t")}
    return by_job, done, by_name, jobstate


def classify(rel, st, by_job, by_name, jobstate, running):
    """(kind, cell, reason, action, note) from name and metadata; ('review', ...) for other probe variants; None otherwise"""
    p = Path(rel)
    if rel.startswith(SMOKE_ROOTS):
        return "smoke_output", ("smoke", "", "", "", "", False), "smoke test of a new model, cell rule 1.1(a)", "move", ""
    if rel.startswith("logs/"):
        for rx, grp in ((V.LOG_QUEUE, "name"), (V.LOG_BATCH, "job")):
            m = rx.match(p.name)
            if m and m.group(grp).startswith("p1x_"):          # a run of an experiment of Addendum v2.3
                jid = m.group("jobid")
                is_running = jid in running or jobstate.get(jid, "") in ("RUNNING", "PENDING", "REQUEUED", "SUSPENDED")
                return ("log", ("v2.3 experiment", "", "", "", "", False), "experiment of Addendum v2.3, cell rule 1.1(a)",
                        "deferred (job running)" if is_running else "move", m.group(grp))
        m = V.LOG_QUEUE.match(p.name)
        cells, jid, smoke = [], None, False
        if m and (m.group("name"), m.group("jobid")) in by_name:
            mo, b, a, f, s, rt, smoke = by_name[(m.group("name"), m.group("jobid"))]
            cells, jid = [(mo, b, a, f, s, rt)], m.group("jobid")
        else:
            m = V.LOG_BATCH.match(p.name)
            if m and m.group("jobid") in by_job:
                cells, jid = by_job[m.group("jobid")], m.group("jobid")
        if not cells:
            return None
        reasons = ["smoke test, cell rule 1.1(a)" if smoke else V.v2_reason(c[0], c[1], c[2], st.st_mtime, c[5]) for c in cells]
        if not any(reasons):
            return None
        is_running = jid in running or jobstate.get(jid, "") in ("RUNNING", "PENDING", "REQUEUED", "SUSPENDED")
        return ("log", cells[0], next(r for r in reasons if r), "deferred (job running)" if is_running else "move",
                f"{len(cells)} cells in this job" if len(cells) > 1 else "")
    for kind, rx, move in V.PATTERNS:
        m = rx.search(rel)
        if not m:
            continue
        gd = m.groupdict()
        base, arm = V.split_ds(gd["ds"])
        tag = gd.get("tag") or ""
        model = gd.get("model") or ("bestlrplus" if tag.startswith("bestlrplus") else V.PROBE.get(tag))
        fold = gd.get("fold") or gd.get("folds1") or gd.get("folds2") or ""
        retuned = rel.startswith("ours_results/p1n/tune/")
        cell = (model or "probe variant " + tag, base or gd["ds"], arm or "", fold, str(V.seed_of(tag)), retuned)
        if rel.startswith(P1X_ROOT):                    # every output of an experiment of Addendum v2.3 is a v2 output
            return kind, cell, "experiment of Addendum v2.3, cell rule 1.1(a)", ("move" if move else "stay (prediction file, not opened)"), ""
        if base is None:
            return None
        if model is None:
            return "review", cell, "probe variant outside sections 1.1 and 16", "review (not moved)", ""
        reason = V.v2_reason(model, base, arm, st.st_mtime, retuned)
        if not reason:
            return None
        return kind, cell, reason, ("move" if move else "stay (prediction file, not opened)"), ""
    return None


def cmd_list(a):
    kit = Path(a.kit)
    by_job, done, by_name, jobstate = load_records(a.cells, a.tasks, a.jobs)
    running = set(open(a.running).read().split()) if a.running else set()
    rows, review = [], []
    for root in a.roots.split(","):
        base = kit / root
        if not base.exists():
            continue
        for dirpath, _dirnames, filenames in os.walk(base):
            for fn in filenames:
                full = Path(dirpath) / fn
                rel = full.relative_to(kit).as_posix()
                st = full.stat()                                  # metadata only; the file is never opened
                c = classify(rel, st, by_job, by_name, jobstate, running)
                if c is None:
                    continue
                kind, cell, reason, action, note = c
                row = {"path": rel, "size": st.st_size, "mtime": iso(st.st_mtime),
                       "written_before_2026-12-10_12:00": "yes" if st.st_mtime < V.CUTOFF_EPOCH else "no",
                       "kind": kind, "model": cell[0], "benchmark": cell[1], "arm": cell[2], "fold": cell[3],
                       "seed": cell[4], "retuned": "yes" if cell[5] else "", "reason": reason, "action": action, "note": note}
                (review if kind == "review" else rows).append(row)
    rows.sort(key=lambda r: r["path"]); review.sort(key=lambda r: r["path"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    cols = ["path", "size", "mtime", "written_before_2026-12-10_12:00", "kind", "model", "benchmark", "arm", "fold", "seed",
            "retuned", "reason", "action", "note"]
    for name, rs in (("sealing_list.tsv", rows), ("review_unclassified.tsv", review)):
        with open(out / name, "w", newline="") as fh:
            w = csv.DictWriter(fh, cols, delimiter="\t"); w.writeheader(); w.writerows(rs)
    digest = hashlib.sha256(open(out / "sealing_list.tsv", "rb").read()).hexdigest()
    (out / "sealing_list.sha256").write_text(f"{digest}  sealing_list.tsv\n")
    per = defaultdict(Counter)
    for r in rows:
        if r["kind"] in ("smoke_output", "log") or r["reason"].startswith("experiment of Addendum v2.3"):
            continue
        key = (r["model"], r["benchmark"], r["arm"], r["fold"], r["seed"], r["retuned"] == "yes")
        sp = SPLIT.search(r["path"])
        per[key][r["kind"] + (":" + sp.group(1) if sp else "")] += 1
    keys = set(per) | {k for k in done if V.v2_reason(k[0], k[1], k[2], 0, k[5])}
    rec_rows = []
    for k in sorted(keys, key=lambda x: tuple(str(v) for v in x)):
        n_test = per[k].get("prediction:test", 0)
        n_done = done.get(k, 0)
        cause = ""
        if n_done and not n_test:
            cause = "C1 completed run in the records, no test-prediction file under the scanned roots"
        elif n_test and not n_done:
            cause = "C2 file without a completed run in the queue or scheduler records"
        elif n_done > n_test:
            cause = "C3 more completed runs than files (a rerun writes the same file name)"
        rec_rows.append({"model": k[0], "benchmark": k[1], "arm": k[2], "fold": k[3], "seed": k[4], "retuned": "yes" if k[5] else "",
                         "completed_runs_in_records": n_done, "files_by_kind": "; ".join(f"{kk} {v}" for kk, v in sorted(per[k].items())),
                         "difference": cause})
    rc = ["model", "benchmark", "arm", "fold", "seed", "retuned", "completed_runs_in_records", "files_by_kind", "difference"]
    with open(out / "reconciliation.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, rc, delimiter="\t"); w.writeheader(); w.writerows(rec_rows)
    c = Counter((r["kind"], r["action"].split(" ")[0]) for r in rows)
    print(f"sealing list: {len(rows)} files; SHA-256 {digest}; review_unclassified: {len(review)}")
    for (k, act), n in sorted(c.items()):
        print(f"  {k:14s} {act:9s} {n}")
    print(f"reconciliation: {len(rec_rows)} cells, {sum(1 for r in rec_rows if r['difference'])} with a difference: "
          + ", ".join(f"{cc} {n}" for cc, n in sorted(Counter(r['difference'][:2] for r in rec_rows if r['difference']).items())))


def cmd_apply(a):
    kit, sealed, lst = Path(a.kit), Path(a.sealed), Path(a.list)
    want = (lst.parent / "sealing_list.sha256").read_text().split()[0]
    have = hashlib.sha256(lst.read_bytes()).hexdigest()
    if want != have:
        raise SystemExit("the sealing list differs from its recorded SHA-256; nothing moved")
    rows = list(csv.DictReader(open(lst), delimiter="\t"))
    todo = [r for r in rows if r["action"] == "move"]
    if not a.yes:
        print(f"dry run: {len(todo)} files would be moved to {sealed} (list SHA-256 {have}); add --yes to move them")
        return
    moved = 0
    for r in todo:
        src, dst = kit / r["path"], sealed / r["path"]
        if not src.exists():
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        os.rename(src, dst)                                       # by name; the content is never read
        moved += 1
    stamp = dt.datetime.now(tz=V.CUTOFF.tzinfo).strftime("%Y-%m-%d %H:%M:%S %Z")
    with open(lst.parent / "sealing_apply_log.txt", "a") as fh:
        fh.write(f"{stamp}\tlist SHA-256 {have}\tmoved {moved} of {len(todo)} files into {sealed}\n")
    print(f"{stamp}: moved {moved} of {len(todo)} files into {sealed}")


def cmd_showlog(a):
    with open(a.file, errors="replace") as fh:
        for line in fh:
            if not FILTER.search(line):
                sys.stdout.write(line)


METRIC = re.compile(r"auc|acc", re.I)
VALUE = re.compile(r"\d\.\d")


def cmd_check24h(a):
    n_files = n_lines = 0
    for f in a.files:
        hit = 0
        with open(f, errors="replace") as fh:
            for line in fh:
                if METRIC.search(line) and VALUE.search(line):
                    hit += 1
        n_files += hit > 0; n_lines += hit
        print(f"{f}\t{hit}")
    print(f"files with an AUC or accuracy value: {n_files}; lines: {n_lines}")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("list"); p.add_argument("--kit", required=True); p.add_argument("--cells", required=True)
p.add_argument("--tasks", required=True); p.add_argument("--jobs", required=True); p.add_argument("--out", required=True)
p.add_argument("--roots", default=",".join(DEFAULT_ROOTS)); p.add_argument("--running", default="")
p = sub.add_parser("apply"); p.add_argument("--kit", required=True); p.add_argument("--list", required=True)
p.add_argument("--sealed", required=True); p.add_argument("--yes", action="store_true")
p = sub.add_parser("showlog"); p.add_argument("file")
p = sub.add_parser("check24h"); p.add_argument("files", nargs="+")
a = ap.parse_args()
{"list": cmd_list, "apply": cmd_apply, "showlog": cmd_showlog, "check24h": cmd_check24h}[a.cmd](a)
