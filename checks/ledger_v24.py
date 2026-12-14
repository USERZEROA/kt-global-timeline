"""Final ledger of named cells and the training table (Addendum v2.2, sections 5.1 and 4.2(b), (e)). Code of
Addendum v2.4b, item D12; a new version of the U12 part of checks/h3_register_and_ledger.py, which stays unchanged.

Built from metadata only: the registered named-cell lists (registration/named_cells.tsv and
named_cells_v23_experiments.tsv), the design records of every run (design_cells.tsv of checks/records_design.py: model,
base, arm, fold, seed, source, state, prefix, id, jobid, gpus), the scheduler export (jobs.tsv of
checks/records_inventory.py: jobid, start, end, state, exit), an optional card table (jobid -> card type) and the cell
states at V2_FREEZE written by checks/freeze_time.py status (freeze_cells.tsv). No prediction, log or result is opened.
Error lines of failed runs, for cells still missing at V2_FREEZE, come from a table the coordinator extracts with the
filter of section 1.2 step 5; any line that still contains 'auc' or 'acc' (any case) is dropped here as well.

Outputs:
  named_cells_final.tsv  one line per fold fit (counted by distinct fold: a repeated job of the same fold counts once):
                         groups, model, benchmark, arm, fold, seed, queue prefixes, card type of the completing run,
                         state, runs, retries, reassignments, hardware changes, fold complete at V2_FREEZE, and
                         whether the whole cell meets section 5.3 (a separate column; a completed run is not a
                         complete cell)
  training_table.tsv     every run of a named fold fit in time order: kind 'first', 'retry' (after a failure; counts
                         toward the two retries of Addendum v2), 'reassignment' (after out-of-memory, preemption or a
                         node failure; not a retry, section 4.2(b)) or 'repeat' (after a completed run); hardware change
                         when the card type differs from the previous run's
  missing_cells_errors.tsv  for cells not complete at V2_FREEZE: the error lines of their failed runs, no output value

python -I ledger_v24.py --named registration/named_cells.tsv --design design_cells.tsv --jobs jobs.tsv
                        --freeze-cells freeze_cells.tsv --out DIR [--cards cards.tsv] [--errors errors.tsv]
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v24d_common as C  # noqa: E402

SCRIPT_SHA = C.sha256_file(Path(__file__))
REASSIGN = ("OUT_OF_MEMORY", "PREEMPTED", "NODE_FAIL")
FAILED = ("FAILED", "CANCELLED", "TIMEOUT") + REASSIGN
METRIC = re.compile(r"auc|acc", re.I)


def norm_state(s):
    s = (s or "").split()[0].upper() if s else ""
    return {"DONE": "COMPLETED", "COMPLETED": "COMPLETED", "RUNNING": "RUNNING", "TODO": "PENDING", "QUEUED": "PENDING"}.get(s, s)


def read(path):
    return list(csv.DictReader(open(path, encoding="utf-8"), delimiter="\t")) if path and Path(path).is_file() else []


def build(a):
    jobs = {r["jobid"]: r for r in read(a.jobs)}
    cards = {r["jobid"]: r["card"] for r in read(a.cards)}
    runs = defaultdict(list)
    for r in read(a.design):
        k = (r["model"], r["base"], r["arm"], str(r["fold"]), str(r["seed"]))
        j = jobs.get(r.get("jobid", ""), {})
        st = norm_state(r["state"]) if r["source"] != "batch" or not j else norm_state(j.get("state"))
        runs[k].append({"source": r["source"], "id": r.get("id", ""), "jobid": r.get("jobid", ""), "prefix": r.get("prefix", ""),
                        "card": cards.get(r.get("jobid", ""), "") or r.get("gpus", ""), "state": st,
                        "start": j.get("start", ""), "end": j.get("end", "")})
    fz = {}
    for r in read(a.freeze_cells):
        open_folds = {m.group(1) for m in re.finditer(r"f(\d): ", r.get("open_reasons", ""))}
        fz[r["cell"]] = (r["complete"] in ("True", "true", "1"), open_folds)
    named = read(a.named)
    fits = {}
    for r in named:
        k = (r["model"], r["benchmark"], r["arm"], str(r["fold"]), str(r["seed"]))
        fits.setdefault(k, set()).update(g for g in r["groups"].split(",") if g)
    lines, train, missing_cells = [], [], set()
    for k in sorted(fits):
        rs = sorted(runs.get(k, []), key=lambda x: (x["start"] or "~", x["jobid"], x["id"]))
        prev, n_retry, n_re, n_hw = None, 0, 0, 0
        for i, x in enumerate(rs):
            kind = "first" if prev is None else (
                "reassignment" if prev["state"] in REASSIGN else ("retry" if prev["state"] in FAILED else "repeat"))
            hw = prev is not None and x["card"] != prev["card"]
            n_retry += kind == "retry"; n_re += kind == "reassignment"; n_hw += hw
            train.append({"model": k[0], "benchmark": k[1], "arm": k[2], "fold": k[3], "seed": k[4], "run": i + 1,
                          "source": x["source"], "task_or_job": x["id"] or x["jobid"], "jobid": x["jobid"],
                          "prefix": x["prefix"], "card": x["card"], "state": x["state"], "start": x["start"],
                          "end": x["end"], "kind": kind, "hardware_change": "yes" if hw else "no"})
            prev = x
        cell = "|".join((k[0], k[1], k[2], k[4]))
        cc, open_folds = fz.get(cell, (False, None))
        fold_ok = cc or (open_folds is not None and k[3] not in open_folds)
        done = [x for x in rs if x["state"] == "COMPLETED"]
        state = "completed" if done else ("running" if any(x["state"] == "RUNNING" for x in rs) else
                                          ("queued" if any(x["state"] == "PENDING" for x in rs) else
                                           ("failed" if rs else "no run")))
        lines.append({"groups": ",".join(sorted(fits[k])), "model": k[0], "benchmark": k[1], "arm": k[2], "fold": k[3],
                      "seed": k[4], "queue_prefixes": ",".join(sorted({x["prefix"] for x in rs if x["prefix"]})),
                      "card": (done[-1]["card"] if done else ""), "state": state, "runs": len(rs), "retries": n_retry,
                      "reassignments": n_re, "hardware_changes": n_hw,
                      "fold_complete_at_freeze": "yes" if fold_ok else ("no" if cell in fz else "unknown"),
                      "cell_meets_5_3": "yes" if cc else ("no" if cell in fz else "unknown")})
        if not cc:
            missing_cells.add(cell)
    errs = []
    for r in read(a.errors):
        cell = "|".join((r["model"], r["benchmark"], r["arm"], str(r["seed"])))
        if cell in missing_cells and not METRIC.search(r["line"]):
            errs.append({"cell": cell, "fold": r["fold"], "run": r["run"], "line": r["line"]})
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name, rows, cols in (("named_cells_final.tsv", lines, list(lines[0]) if lines else ["groups"]),
                             ("training_table.tsv", train, list(train[0]) if train else ["model"]),
                             ("missing_cells_errors.tsv", errs, ["cell", "fold", "run", "line"])):
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, cols, delimiter="\t", lineterminator="\n"); w.writeheader(); w.writerows(rows)
    n_cells = len({(k[0], k[1], k[2], k[4]) for k in fits})
    print(f"named fold fits {len(fits)} (distinct) in {n_cells} cells; cells meeting section 5.3 "
          f"{sum(1 for c in {'|'.join((k[0], k[1], k[2], k[4])) for k in fits} if fz.get(c, (False,))[0])}; runs {len(train)}; "
          f"retries {sum(t['kind'] == 'retry' for t in train)}; reassignments {sum(t['kind'] == 'reassignment' for t in train)}")
    return lines, train, errs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--named", required=True); ap.add_argument("--design", required=True); ap.add_argument("--jobs", required=True)
    ap.add_argument("--freeze-cells", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--cards", default=""); ap.add_argument("--errors", default="")
    build(ap.parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
