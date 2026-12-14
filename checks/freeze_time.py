"""V2_FREEZE: its determination, the capture of the inputs at that time, and the redirection of later runs (Addendum
v2.2, sections 5.1-5.6 and 9.3; Addendum v2.3, section 11.1). Code of Addendum v2.4a.

Only structural metadata is used (section 5.3): scheduler and queue states, file existence, sizes and modification
times, array headers read with np.lib.format (the array is never loaded), the expected number of targets generated from
the split files (expected_keys.py), and the write-time attestations of the blind ledger (write_attest.py). The SHA-256
of a prediction file is computed to match it with its attestation and to record its version; no value is read or shown.

Named cells (section 5.1). The fold fits of registration/named_cells.tsv (H1-H6 and the first-week Best-LR+ input),
those of registration/named_cells_v23_experiments.tsv (Addendum v2.3; resolved through the command line of their queue
task file), the Best-LR+ PG refits that the check of section 13.2 calls for (read_chosen.py output) and the fits of
section 13.4 if check 12.10 requires them (c12_bestlr.py output). A fold fit is identified by its test-prediction path;
fold fits are counted by distinct path (a repeated job of the same fold counts once).

Completion (section 5.3). A fold fit is complete when its test-prediction file exists, its header is (4, n) float with
n equal to the expected number of targets of the split file it was scored on, no queue task or batch job that writes
the same file is running or waiting, and, if the file was modified at or after the push of Addendum v2.2
(2026-12-13 07:56:55 US Eastern), the ledger holds a passing attestation of the same path with the SHA-256 of the
present bytes. Its completion time is its modification time (before the push) or the time of that attestation. A fold
fit that is not complete and has at least three failed runs counted under section 4.2(b) (the run and two retries;
--failures) is resolved as failed at the time of its last failed run. A cell is complete when its five distinct folds
are complete; it is resolved when it is complete or one of its folds is resolved as failed.

Trigger (section 5.3, coordinator's decisions of 2026-12-13). Condition (a) holds when every named cell is resolved and
both read_chosen.py (section 13.2) and c12_bestlr.py (check 12.10) have run; its time is the latest of the cells'
completion or resolution times and the two run times. Condition (b) holds from the later of the push of Addendum v2.2
and the time of the first receipt (RFC 3161 token verified, OpenTimestamps proof submitted, commit record saved).
V2_FREEZE is the later of (a) and (b), never later than the hard cap 2027-01-31 23:59 US Eastern; at the cap every
unresolved cell is missing.

Capture (sections 5.6 and 9.3). At V2_FREEZE every required input and every prediction file under the registered output
roots with a modification time not later than V2_FREEZE is copied into a snapshot directory (same relative path),
hashed while it is copied, and made read-only. A file modified after V2_FREEZE, or during the copy, enters with its
version at V2_FREEZE if the contemporaneous version record ('record', run periodically before the freeze, with its
content store) holds that version; otherwise it is "timing to be verified". The later version is listed apart (name,
size, modification time, cause). The trigger, capture and their times are written to the capture record.

Later runs (section 5.5). After V2_FREEZE is recorded, write_attest.py run refuses any command whose outputs lie under
a registered root, and 'redirect' rewrites the --out of a queue task to the same relative path under
ours_results_postfreeze/.

Version of Addendum v2.4a-2 (two corrections found at the first run of 2026-12-13): (g1) a cell of section 13.2 requires
only its refitted folds, because the agreeing folds reuse the original PG file, which is a named cell of H6 already;
(g2) the rows of registration/named_cells_v23_experiments.tsv that name a second-stage template of X6 or X8 (@C@, @T@,
@F@ in the task name) are expanded into the queue tasks that match them, excluding names listed on their own; each
expanded task is required by its test-prediction file, and the run stops unless the expansion gives the designed
numbers of second-stage fold fits (16 for X6, 14 for X8; Addendum v2.3, sections 8.3 and 10.3).

python -I freeze_time.py status  --kit K --ledger L [--named-cells T] [--named-v23 T] [--queue-root wq] [--d05 J]
                                 [--e10 J] [--cond-b J] [--failures T] [--active-cmds F] [--now ISO] --out DIR
                                 [--commit-record F]
python -I freeze_time.py record  --kit K --version-record T [--store DIR] [--inputs F]
python -I freeze_time.py capture --kit K --freeze-record F --snapshot DIR [--inputs F] [--version-record T] [--store DIR]
python -I freeze_time.py redirect --kit K --task FILE [--freeze-record F] [--force]
"""
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shutil
import stat
import sys
from collections import defaultdict
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import expected_keys as EK  # noqa: E402
import write_attest as WA  # noqa: E402

ET = ZoneInfo("America/New_York")
PUSH_V22 = dt.datetime(2026, 12, 13, 7, 56, 55, tzinfo=ET)
HARD_CAP = dt.datetime(2027, 1, 31, 23, 59, tzinfo=ET)
REG_ROOTS = ("ours_results/strict", "ours_results/gt", "ours_results/gt_bestlr", "ours_results/p1n/tune", "ours_results/p1x")
POSTFREEZE = "ours_results_postfreeze"
PRED_RX = re.compile(r"_(valid|test|test_window)_fold\d+\.npy$")
SCRIPT_SHA = WA.sha256_file(Path(__file__))
REFIT_132_DIR = "ours_results/p1x/refit132"          # outputs of the Best-LR+ PG refits of section 13.2
NOTIME_134_DIR = "ours_results/p1x/notime134"        # outputs of the Best-LR+ fits of section 13.4
TEMPLATE_DESIGN = {"p1x_tuneq_": 16, "p1x_tunesp_": 14}   # second-stage fold fits of X6 and X8 (v2.3 sections 8.3, 10.3)


def iso(t):
    return t.isoformat(timespec="seconds") if t else None


def ts(epoch):
    return dt.datetime.fromtimestamp(epoch, tz=ET)


def parse_time(s):
    t = dt.datetime.fromisoformat(s)
    return t if t.tzinfo else t.replace(tzinfo=ET)


def under_registered_root(path, kit):
    try:
        rel = Path(path).resolve().relative_to(Path(kit).resolve()).as_posix()
    except ValueError:
        return False
    return any(rel == r or rel.startswith(r + "/") for r in REG_ROOTS)


def postfreeze_path(path, kit):
    rel = Path(path).resolve().relative_to(Path(kit).resolve()).as_posix()
    assert rel.startswith("ours_results/")
    return Path(kit) / POSTFREEZE / rel[len("ours_results/"):]


# ------------------------------------------------------------------ named fold fits
def pred_path(kit, model, bench, arm, fold, seed):
    suf = "" if arm == "std" else "_" + arm
    st = "" if str(seed) in ("0", "") else f"_s{seed}"
    R = Path(kit) / "ours_results"
    if model == "probe":
        return R / ("strict" if arm == "std" else "gt") / f"{bench}{suf}_question_s_full{st}_test_fold{fold}.npy"
    if model == "bestlrplus":
        return R / "gt_bestlr" / f"{bench}{suf}_question_bestlrplus{st}_test_fold{fold}.npy"
    return R / "gt" / "plugin_pred" / f"{bench}{suf}_{model}_none{st}_test_fold{fold}.npy"


def split_csv(kit, model, bench, arm):
    """the test file the writer scored: pyKT's data_config dpath for the sequence-model wrappers (they chdir to
    pykt-toolkit/examples), ours_data/<dataset> for the probe and Best-LR+ (scripts/03, 05)"""
    ds = bench + ("" if arm == "std" else "_" + arm)
    kit = Path(kit)
    if model not in ("probe", "bestlrplus"):
        cfg = kit / "pykt-toolkit" / "configs" / "data_config.json"
        if cfg.exists():
            dc = json.load(open(cfg)).get(ds)
            if dc:
                d = Path(dc["dpath"]); d = d if d.is_absolute() else kit / "pykt-toolkit" / "examples" / d
                return d / dc["test_file_quelevel"]
        return kit / "pykt-toolkit" / "data" / ds / "test_sequences_quelevel.csv"
    return kit / "ours_data" / ds / "test_sequences_quelevel.csv"


def find_task(queue_root, name):
    """(state, path) of the queue task file of NAME (file names <prefix>_<NAME>[__<jobid>]); latest state wins"""
    hits = []
    for st in ("running", "todo", "done", "failed"):
        for p in Path(queue_root).glob(f"{st}/*/*"):
            base = re.sub(r"__\d+$", "", p.name)
            if base.split("_", 1)[-1] == name:
                hits.append((st, p))
    for pref in ("running", "todo", "done", "failed"):
        for st, p in hits:
            if st == pref:
                return st, p
    return None, None


def queue_names(queue_root):
    names = set()
    for st in ("running", "todo", "done", "failed"):
        for p in Path(queue_root).glob(f"{st}/*/*"):
            names.add(re.sub(r"__\d+$", "", p.name).split("_", 1)[-1])
    return names


def template_rx(name):
    rx = re.escape(name)
    for k, v in (("@C@", r"c\d+"), ("@T@", r"t\d+"), ("@F@", r"\d+")):
        rx = rx.replace(re.escape(k), v)
    return re.compile(rx)


def task_cmd(p):
    for line in open(p, errors="replace"):
        if line.startswith("CMD="):
            return line[4:].strip().split()
    return None


def load_fold_fits(a):
    """{path: {...}}: one entry per distinct named fold fit"""
    kit = Path(a.kit)
    fits, unresolved, rows_read, notest = {}, [], 0, []

    def add(path, csvf, group, fold, cell, need=5):
        e = fits.setdefault(str(path), {"path": str(path), "split_csv": str(csvf), "groups": set(), "fold": int(fold),
                                        "cell": cell, "rows": 0, "need": need})
        e["groups"].add(group); e["rows"] += 1
    if a.named_cells:
        for r in csv.DictReader(open(a.named_cells), delimiter="\t"):
            rows_read += 1
            p = pred_path(kit, r["model"], r["benchmark"], r["arm"], r["fold"], r["seed"])
            add(p, split_csv(kit, r["model"], r["benchmark"], r["arm"]), r["groups"], r["fold"],
                (r["model"], r["benchmark"], r["arm"], r["seed"]))
    if a.named_v23:
        v23rows = list(csv.DictReader(open(a.named_v23), delimiter="\t"))
        rows_read += len(v23rows)
        listed = [re.search(r"(p1x_\S+)", r["records"]).group(1) if re.search(r"(p1x_\S+)", r["records"]) else None for r in v23rows]
        explicit = {n for n in listed if n and "@" not in n}
        templates = [n for n in listed if n and "@" in n]
        names = [n for n in listed if n is None or "@" not in n]
        if templates and a.queue_root:                    # (g2) second-stage templates of X6 and X8
            qn = queue_names(a.queue_root)
            got, owner = defaultdict(int), {}
            for t in templates:
                rx = template_rx(t)
                for n in sorted(qn):
                    if n in explicit or not rx.fullmatch(n):
                        continue
                    if n in owner:
                        raise SystemExit(f"stop: task {n} matches two templates ({owner[n]}, {t})")
                    owner[n] = t; names.append(n)
                    got[next((k for k in TEMPLATE_DESIGN if t.startswith(k)), t)] += 1
            for k, want in TEMPLATE_DESIGN.items():
                if any(t.startswith(k) for t in templates) and got.get(k, 0) != want:
                    raise SystemExit(f"stop: the templates {k}* expand to {got.get(k, 0)} queue tasks, the design has {want}")
        elif templates:
            unresolved += [{"name": t, "reason": "template without a queue root"} for t in templates]
        for name in names:
            st, tp = find_task(a.queue_root, name) if (name and a.queue_root) else (None, None)
            cmd = task_cmd(tp) if tp else None
            outs = []
            if cmd:
                try:
                    outs = [o for o in WA.fit_outputs(cmd, kit / "ours") if o[3] == "test"]
                except (SystemExit, KeyError, FileNotFoundError, IndexError) as e:
                    unresolved.append({"name": name, "reason": f"command not resolved ({type(e).__name__})"})
                    continue
            if not outs:
                if cmd is not None:      # smoke test or selection-only run: writes no test prediction, so no fold fit
                    notest.append(name)
                else:
                    unresolved.append({"name": name, "reason": "no queue task file"})
                continue
            for ident, p, csvf, _k, f in outs:   # experiments of Addendum v2.3: every listed fold fit is required on its own
                add(p, csvf, "Addendum v2.3 experiment", f, (ident["model"], ident["dataset"], name, str(ident["seed"]), f"fold {f}"),
                    need=1)
    if getattr(a, "direct_jobs", ""):                # (D-41) named experiments submitted directly with sbatch
        for f_ in direct_fold_fits(a, kit, unresolved):
            add(*f_[:4], f_[4], need=1)
    return fits, unresolved, rows_read, notest


def direct_fold_fits(a, kit, unresolved):
    """Fold fits of named experiments that were submitted directly with sbatch, not through the queue (decision D-41;
    the 30 X1 Best-LR+ fits were missed this way at V2_FREEZE). Input: the scheduler's records as JobID|JobName|Start|
    End|State|ExitCode|SubmitLine (sacct -P). A job whose name matches --direct-names (default ^p1x_) and whose submit
    line runs a known writer through ours_cpu.sbatch (which works in ours/) contributes the test predictions that
    write_attest.fit_outputs derives from that command line, with the TS_SHIFT of its --export. Each listed fold fit is
    required on its own, as the queue tasks of the experiments are. A job whose command cannot be resolved is unresolved
    and blocks condition (a)."""
    rx = re.compile(getattr(a, "direct_names", "") or r"^p1x_")
    out, seen = [], set()
    for line in open(a.direct_jobs, encoding="utf-8", errors="replace"):
        p_ = line.rstrip("\n").split("|")
        if len(p_) < 7 or not rx.search(p_[1]):
            continue
        name, sub = p_[1], p_[6]
        toks = sub.split()
        w = next((i for i, t in enumerate(toks) if t.endswith(".sbatch")), None)
        if w is None or w + 1 >= len(toks) or not toks[w + 1].endswith(".py"):
            continue                                     # preparation and other scripts: no test prediction of their own
        if os.path.basename(toks[w]) != "ours_cpu.sbatch":
            unresolved.append({"name": name, "reason": f"direct job with an unknown wrapper {toks[w]}"}); continue
        env = dict(x.split("=", 1) for x in ",".join(t.split("=", 1)[1] for t in toks if t.startswith("--export=")).split(",") if "=" in x)
        old = {k: os.environ.get(k) for k in ("TS_SHIFT", "NO_TS")}
        try:
            for k in old:
                if k in env:
                    os.environ[k] = env[k]
                else:
                    os.environ.pop(k, None)
            outs = [o for o in WA.fit_outputs(toks[w + 1:], kit / "ours") if o[3] == "test"]
        except (SystemExit, KeyError, FileNotFoundError, IndexError, ValueError) as e:
            unresolved.append({"name": name, "reason": f"direct job command not resolved ({type(e).__name__})"}); continue
        finally:
            for k, v in old.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        for ident, path, csvf, _k, f in outs:
            if str(path) in seen:
                continue
            seen.add(str(path))
            out.append((path, csvf, "Addendum v2.3 experiment (direct sbatch)", f,
                        (ident["model"], ident["dataset"], name, "0", f"fold {f}")))
    return out


def conditional_fits(a, kit):
    """fold fits of sections 13.2 and 13.4 that the two checks call for; and the run times of the checks"""
    out, notes = [], {}
    if a.d05 and Path(a.d05).exists():
        d = json.load(open(a.d05))
        notes["d05_time"] = d["time"]
        notes["d05_evaluated"] = d.get("evaluated")
        for r in d.get("refits_needed", []):
            p = kit / REFIT_132_DIR / f"{r['benchmark']}_{r['arm']}_question_bestlrplus_test_fold{r['fold']}.npy"
            out.append((p, split_csv(kit, "bestlrplus", r["benchmark"], r["arm"]), "13.2 PG refit", r["fold"],
                        ("bestlrplus", r["benchmark"], r["arm"] + " refit 13.2", "0"), len(d["refits_needed"])))   # (g1)
    if a.e10 and Path(a.e10).exists():
        d = json.load(open(a.e10))
        notes["e10_time"] = d["time"]
        notes["e10_13_4"] = d["section_13_4_named_cells"]
        if d["section_13_4_named_cells"]:
            for arm in ("std", "pg70u"):
                for f in range(5):
                    suf = "" if arm == "std" else "_" + arm
                    p = kit / NOTIME_134_DIR / f"nips_task34{suf}_question_bestlrplus_test_fold{f}.npy"
                    out.append((p, split_csv(kit, "bestlrplus", "nips_task34", arm), "13.4 Best-LR+ without timing features",
                                f, ("bestlrplus", "nips_task34", arm + " 13.4", "0"), 5))
    return out, notes


def load_ledger(path):
    led = defaultdict(list)
    if path and Path(path).exists():
        for line in open(path):
            line = line.strip()
            if line:
                r = json.loads(line)
                led[r["file"]].append(r)
    return led


def active_paths(a, kit):
    """test-prediction paths that a running or waiting queue task or batch job will write"""
    act = set()
    if a.queue_root:
        for st in ("running", "todo"):
            for p in Path(a.queue_root).glob(f"{st}/*/*"):
                cmd = task_cmd(p)
                if cmd:
                    try:
                        act |= {str(o[1]) for o in WA.fit_outputs(cmd, kit / "ours")}
                    except (SystemExit, KeyError, FileNotFoundError, IndexError):
                        pass
    if a.active_cmds and Path(a.active_cmds).exists():      # one command line per running or pending batch job
        for line in open(a.active_cmds):
            t = line.split()
            if t:
                try:
                    act |= {str(o[1]) for o in WA.fit_outputs(t, kit / "ours")}
                except (SystemExit, KeyError, FileNotFoundError, IndexError):
                    pass
    return act


def fold_status(e, kit, led, counts, active):
    p = Path(e["path"])
    rel = WA._rel(p, kit)
    if e["path"] in active:
        return False, None, "a task or job that writes this file is running or waiting"
    if not p.exists():
        return False, None, "missing"
    st = p.stat()
    try:
        shape, dtype = WA.read_header(p)
    except Exception as ex:
        return False, None, f"header unreadable ({type(ex).__name__})"
    if len(shape) != 2 or shape[0] != 4 or dtype.kind != "f":
        return False, None, f"header {shape} {dtype} is not (4, n) float"
    key = e["split_csv"]
    if key not in counts:
        counts[key] = EK.expected_count(key, "test") if Path(key).exists() else None
    if counts[key] is None:
        return False, None, "split file of the expected targets is missing"
    if shape[1] != counts[key]:
        return False, None, f"header n {shape[1]} differs from the expected {counts[key]} targets"
    mt = ts(st.st_mtime)
    if mt < PUSH_V22:
        return True, mt, "written before the push; header checked"
    recs = [r for r in led.get(rel, []) if r.get("pass")]
    if not recs:
        return False, None, "written after the push without a passing write-time attestation"
    h = WA.sha256_file(p)
    good = [r for r in recs if r.get("sha256") == h]
    if not good:
        return False, None, "attested bytes differ from the present file"
    return True, max(parse_time(r["time"]) for r in good), "attested at write time"


def cmd_status(a):
    kit = Path(a.kit)
    now = parse_time(a.now) if a.now else dt.datetime.now(tz=ET)
    fits, unresolved, rows_read, notest = load_fold_fits(a)
    cond, notes = conditional_fits(a, kit)
    for p, csvf, g, f, cell, need in cond:
        e = fits.setdefault(str(p), {"path": str(p), "split_csv": str(csvf), "groups": set(), "fold": int(f), "cell": cell, "rows": 0,
                                     "need": need})
        e["groups"].add(g); e["rows"] += 1
    led = load_ledger(a.ledger)
    failures = {}
    if a.failures and Path(a.failures).exists():
        for r in csv.DictReader(open(a.failures), delimiter="\t"):
            failures[str(Path(r["path"]) if Path(r["path"]).is_absolute() else kit / r["path"])] = (int(r["failed_runs"]), parse_time(r["last_failed"]))
    active = active_paths(a, kit)
    counts = {}
    cells = defaultdict(dict)
    for e in fits.values():
        ok, t, why = fold_status(e, kit, led, counts, active)
        fr = failures.get(e["path"])
        resolved_failed = (not ok) and fr is not None and fr[0] >= 3
        e.update({"complete": ok, "time": t, "reason": why, "resolved_failed": resolved_failed,
                  "fail_time": fr[1] if resolved_failed else None})
        cells[e["cell"]][e["fold"]] = e
    cell_rows = []
    for cell, folds in sorted(cells.items(), key=lambda x: tuple(map(str, x[0]))):
        n_ok = sum(1 for e in folds.values() if e["complete"])
        failed = [e for e in folds.values() if e["resolved_failed"]]
        need = max(e["need"] for e in folds.values())
        complete = n_ok == need and len(folds) == need
        resolved = complete or bool(failed)
        t = (max(e["time"] for e in folds.values()) if complete else
             (max(e["fail_time"] for e in failed) if failed else None))
        groups = sorted(set().union(*[e["groups"] for e in folds.values()]))
        cell_rows.append({"cell": "|".join(map(str, cell)), "groups": ",".join(groups), "distinct_folds": len(folds),
                          "complete_folds": n_ok, "complete": complete, "resolved": resolved,
                          "state": "complete" if complete else ("failed after two retries (missing)" if failed else "open"),
                          "time": iso(t), "open_reasons": "; ".join(sorted({f"f{e['fold']}: {e['reason']}" for e in folds.values()
                                                                             if not e["complete"]}))})
    open_cells = [r for r in cell_rows if not r["resolved"]]
    d05_t = parse_time(notes["d05_time"]) if "d05_time" in notes else None
    e10_t = parse_time(notes["e10_time"]) if "e10_time" in notes else None
    a_ok = not open_cells and not unresolved and d05_t is not None and e10_t is not None
    a_time = None
    if a_ok:
        a_time = max([parse_time(r["time"]) for r in cell_rows if r["time"]] + [d05_t, e10_t])
    b_ok, b_time, b_note = False, None, "no record of condition (b)"
    if a.cond_b and Path(a.cond_b).exists():
        b = json.load(open(a.cond_b))
        need = ("push_time", "rfc3161_time", "rfc3161_verified", "ots_submitted", "commit_record_saved")
        if all(k in b for k in need) and b["rfc3161_verified"] and b["ots_submitted"] and b["commit_record_saved"]:
            b_ok = True; b_time = max(parse_time(b["push_time"]), parse_time(b["rfc3161_time"])); b_note = "push and first receipt"
        else:
            b_note = "first receipt incomplete"
    frozen, v2, how = False, None, ""
    if a_ok and b_ok:
        v2 = min(max(a_time, b_time), HARD_CAP); frozen = v2 <= now
        how = "later of (a) and (b)" if v2 < HARD_CAP else "hard cap"
    elif now >= HARD_CAP:
        frozen, v2, how = True, HARD_CAP, "hard cap reached; unresolved cells are missing"
    res = {"script_sha256": SCRIPT_SHA, "determined_at": iso(dt.datetime.now(tz=ET)), "now": iso(now),
           "named_rows_read": rows_read, "distinct_fold_fits": len(fits), "cells": len(cell_rows),
           "complete_cells": sum(r["complete"] for r in cell_rows), "open_cells": len(open_cells),
           "unresolved_v23_tasks": unresolved, "v23_tasks_without_test_prediction": notest, "checks": {"read_chosen_13_2": notes.get("d05_time"),
                                                          "c12_bestlr_12_10": notes.get("e10_time"),
                                                          "section_13_4_named": notes.get("e10_13_4")},
           "condition_a": {"holds": a_ok, "time": iso(a_time)}, "condition_b": {"holds": b_ok, "time": iso(b_time), "note": b_note},
           "hard_cap": iso(HARD_CAP), "frozen": frozen, "v2_freeze": iso(v2), "rule": how,
           "ledger_sha256": WA.sha256_file(a.ledger) if a.ledger and Path(a.ledger).exists() else None,
           "inputs_sha256": {k: WA.sha256_file(v) for k, v in (("named_cells", a.named_cells), ("named_v23", a.named_v23),
                                                               ("d05", a.d05), ("e10", a.e10), ("cond_b", a.cond_b))
                             if v and Path(v).exists()}}
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    with open(out / "freeze_cells.tsv", "w", newline="") as fh:
        cols = ["cell", "groups", "distinct_folds", "complete_folds", "complete", "resolved", "state", "time", "open_reasons"]
        w = csv.DictWriter(fh, cols, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(cell_rows)
    (out / "freeze_status.json").write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    if frozen and a.commit_record:
        rec = Path(a.commit_record)
        if rec.exists():
            old = json.load(open(rec))
            if old.get("v2_freeze") != iso(v2):
                raise SystemExit(f"a different V2_FREEZE is already recorded in {rec}: {old.get('v2_freeze')}")
        else:
            rec.parent.mkdir(parents=True, exist_ok=True)
            body = dict(res); body["status_sha256"] = WA.sha256_file(out / "freeze_status.json")
            body["cells_sha256"] = WA.sha256_file(out / "freeze_cells.tsv")
            rec.write_text(json.dumps(body, indent=1, sort_keys=True) + "\n")
            os.chmod(rec, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    print(f"fold fits {len(fits)} (distinct), cells {len(cell_rows)}: complete {res['complete_cells']}, open {len(open_cells)}; "
          f"unresolved v2.3 tasks {len(unresolved)}; (a) {a_ok} {iso(a_time)}; (b) {b_ok} {iso(b_time)}; "
          f"V2_FREEZE {'reached at ' + iso(v2) if frozen else 'not reached'}{' (' + how + ')' if how else ''}")
    return res


# ------------------------------------------------------------------ version record and capture
def candidates(kit, inputs):
    kit = Path(kit)
    files = set()
    for r in REG_ROOTS:
        for dp, _dn, fns in os.walk(kit / r):
            for fn in fns:
                if PRED_RX.search(fn):
                    files.add(Path(dp, fn).relative_to(kit).as_posix())
    if inputs and Path(inputs).exists():
        for line in open(inputs):
            line = line.strip()
            if line and not line.startswith("#"):
                files.add(line)
    return sorted(files)


def copy_hash(src, dst):
    h = hashlib.sha256(); n = 0
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        for b in iter(lambda: fi.read(1 << 22), b""):
            h.update(b); fo.write(b); n += len(b)
        fo.flush(); os.fsync(fo.fileno())
    return h.hexdigest(), n


def load_versions(path):
    v = defaultdict(list)
    if path and Path(path).exists():
        for r in csv.DictReader(open(path), delimiter="\t"):
            v[r["path"]].append(r)
    return v


def cmd_record(a):
    kit = Path(a.kit)
    vers = load_versions(a.version_record)
    seen = {(p, r["size"], r["mtime_ns"]) for p, rs in vers.items() for r in rs}
    new = []
    for rel in candidates(kit, a.inputs):
        p = kit / rel
        if not p.exists():
            continue
        st = p.stat()
        if (rel, str(st.st_size), str(st.st_mtime_ns)) in seen:
            continue
        if a.store:
            tmp = Path(a.store) / "tmp" / hashlib.sha1(rel.encode()).hexdigest()
            h, _n = copy_hash(p, tmp)
            dst = Path(a.store) / h[:2] / h
            if dst.exists():
                tmp.unlink()
            else:
                dst.parent.mkdir(parents=True, exist_ok=True); os.replace(tmp, dst); os.chmod(dst, stat.S_IRUSR | stat.S_IRGRP)
        else:
            h = WA.sha256_file(p)
        st2 = p.stat()
        if (st2.st_size, st2.st_mtime_ns) != (st.st_size, st.st_mtime_ns):
            continue                                    # changed while it was read: recorded at the next pass
        new.append({"path": rel, "size": st.st_size, "mtime_ns": st.st_mtime_ns, "mtime": iso(ts(st.st_mtime)), "sha256": h,
                    "observed_at": iso(dt.datetime.now(tz=ET)), "stored": "yes" if a.store else "no"})
    exists = Path(a.version_record).exists()
    with open(a.version_record, "a", newline="") as fh:
        w = csv.DictWriter(fh, ["path", "size", "mtime_ns", "mtime", "sha256", "observed_at", "stored"], delimiter="\t",
                           lineterminator="\n")
        if not exists:
            w.writeheader()
        w.writerows(new)
    print(f"version record: {len(new)} new versions")


def cmd_capture(a):
    kit = Path(a.kit)
    fr = json.load(open(a.freeze_record))
    v2 = parse_time(fr["v2_freeze"])
    snap = Path(a.snapshot)
    if snap.exists() and any(snap.iterdir()):
        raise SystemExit(f"snapshot directory {snap} is not empty")
    snap.mkdir(parents=True, exist_ok=True)
    vers = load_versions(a.version_record)
    req = set()
    if a.inputs and Path(a.inputs).exists():
        req = {ln.strip() for ln in open(a.inputs) if ln.strip() and not ln.startswith("#")}
    a.inputs_required = lambda rel: rel in req
    t0 = dt.datetime.now(tz=ET)
    rows, later = [], []
    for rel in candidates(kit, a.inputs):
        p = kit / rel
        if not p.exists():
            rows.append({"path": rel, "status": "missing at capture"}); continue
        st = p.stat()
        mt = ts(st.st_mtime)
        prior = sorted((r for r in vers.get(rel, []) if parse_time(r["mtime"]) <= v2 and parse_time(r["observed_at"]) >= parse_time(r["mtime"])),
                       key=lambda r: int(r["mtime_ns"]))
        if mt <= v2:
            h, n = copy_hash(p, snap / rel)
            st2 = p.stat()
            if (st2.st_size, st2.st_mtime_ns) == (st.st_size, st.st_mtime_ns) and n == st.st_size:
                rows.append({"path": rel, "size": n, "mtime": iso(mt), "sha256": h, "status": "captured",
                             "version_source": "file at capture, not modified after V2_FREEZE"})
                continue
            (snap / rel).unlink()
            later.append({"path": rel, "size": st2.st_size, "mtime": iso(ts(st2.st_mtime)), "cause": "modified during capture"})
        else:
            later.append({"path": rel, "size": st.st_size, "mtime": iso(mt), "cause": "modified after V2_FREEZE"})
        # the version at V2_FREEZE, from the contemporaneous version record
        if prior and prior[-1]["stored"] == "yes" and a.store and (Path(a.store) / prior[-1]["sha256"][:2] / prior[-1]["sha256"]).exists():
            v = prior[-1]
            h, n = copy_hash(Path(a.store) / v["sha256"][:2] / v["sha256"], snap / rel)
            assert h == v["sha256"]
            rows.append({"path": rel, "size": n, "mtime": v["mtime"], "sha256": h, "status": "captured",
                         "version_source": f"version record (observed {v['observed_at']})"})
        elif vers and not vers.get(rel) and mt > v2 and not a.inputs_required(rel):
            rows.append({"path": rel, "size": "", "mtime": "", "sha256": "", "status": "not entered: written after V2_FREEZE",
                         "version_source": "the version record holds no earlier version"})
        else:
            rows.append({"path": rel, "size": "", "mtime": "", "sha256": "", "status": "timing to be verified",
                         "version_source": "no contemporaneous version record of the bytes at V2_FREEZE"})
    for dp, dn, fns in os.walk(snap, topdown=False):
        for fn in fns:
            os.chmod(Path(dp, fn), stat.S_IRUSR | stat.S_IRGRP)
        os.chmod(dp, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP)
    t1 = dt.datetime.now(tz=ET)
    outd = Path(a.out or snap.parent); outd.mkdir(parents=True, exist_ok=True)
    cols = ["path", "size", "mtime", "sha256", "status", "version_source"]
    with open(outd / "capture_record.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, cols, delimiter="\t", lineterminator="\n", extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    with open(outd / "capture_later_versions.tsv", "w", newline="") as fh:
        w = csv.DictWriter(fh, ["path", "size", "mtime", "cause"], delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(later)
    summ = {"v2_freeze": iso(v2), "capture_start": iso(t0), "capture_end": iso(t1), "script_sha256": SCRIPT_SHA,
            "freeze_record_sha256": WA.sha256_file(a.freeze_record), "files": len(rows),
            "captured": sum(r["status"] == "captured" for r in rows),
            "timing_to_be_verified": sum(r["status"] == "timing to be verified" for r in rows),
            "missing": sum(r["status"] == "missing at capture" for r in rows), "later_versions": len(later),
            "not_entered_written_after": sum(r["status"].startswith("not entered") for r in rows),
            "capture_record_sha256": WA.sha256_file(outd / "capture_record.tsv")}
    (outd / "capture.json").write_text(json.dumps(summ, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summ, sort_keys=True))
    return summ


def cmd_redirect(a):
    kit = Path(a.kit)
    fr = Path(a.freeze_record) if a.freeze_record else WA.default_freeze_record(kit)
    if not fr.exists() and not a.force:
        raise SystemExit("no V2_FREEZE record: nothing to redirect")
    lines = open(a.task).read().splitlines()
    out, changed = [], 0
    for line in lines:
        if line.startswith("CMD="):
            t = line[4:].split()
            if "--out" in t:
                i = t.index("--out") + 1
                o = Path(t[i]); o = o if o.is_absolute() else (kit / "ours" / o)
                if under_registered_root(o, kit):
                    t[i] = str(postfreeze_path(o.resolve(), kit)); changed += 1
            else:
                raise SystemExit("task has no --out: its outputs cannot be redirected; not released")
            line = "CMD=" + " ".join(t)
        out.append(line)
    if changed:
        shutil.copy2(a.task, str(a.task) + ".before_postfreeze_redirect")
        Path(a.task).write_text("\n".join(out) + "\n")
    print(f"redirected {changed} output path(s) in {a.task}")
    return changed


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("status")
    p.add_argument("--kit", required=True); p.add_argument("--ledger", default="")
    p.add_argument("--named-cells", default=""); p.add_argument("--named-v23", default=""); p.add_argument("--queue-root", default="")
    p.add_argument("--d05", default=""); p.add_argument("--e10", default=""); p.add_argument("--cond-b", default="")
    p.add_argument("--failures", default=""); p.add_argument("--active-cmds", default=""); p.add_argument("--now", default="")
    p.add_argument("--out", required=True); p.add_argument("--commit-record", default="")
    p.add_argument("--direct-jobs", default=""); p.add_argument("--direct-names", default="")
    p = sub.add_parser("record")
    p.add_argument("--kit", required=True); p.add_argument("--version-record", required=True); p.add_argument("--store", default="")
    p.add_argument("--inputs", default="")
    p = sub.add_parser("capture")
    p.add_argument("--kit", required=True); p.add_argument("--freeze-record", required=True); p.add_argument("--snapshot", required=True)
    p.add_argument("--inputs", default=""); p.add_argument("--version-record", default=""); p.add_argument("--store", default="")
    p.add_argument("--out", default="")
    p = sub.add_parser("redirect")
    p.add_argument("--kit", required=True); p.add_argument("--task", required=True); p.add_argument("--freeze-record", default="")
    p.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    {"status": cmd_status, "record": cmd_record, "capture": cmd_capture, "redirect": cmd_redirect}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
