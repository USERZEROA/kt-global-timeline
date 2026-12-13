"""U11 (H3 roster and R-draw register, section 4.6) and U12 (ledger of named cells, section 5.1) of Addendum v2.2.

Built only from design records: queue task names, command lines and queue states (tasks.tsv -> design_cells.tsv) and
scheduler job names, submit lines, states and allocated card types (jobs.tsv, sacct export). Split metadata is used only
to confirm which R-draw directories exist (pykt-toolkit/data/<ds>_r70{,b,c}/). The eligible cut-offs of H5 come from
table63.tsv (test files only). No prediction, log or result file is opened; no file of ours_results/ is listed.

python -I register.py <kit>  -> h3_register.tsv, named_cells.tsv, named_cells_summary.txt
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

kit = Path(sys.argv[1])
MAIN5 = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet"]
V1_8 = MAIN5 + ["assist2012", "bridge2algebra2006", "xes3g5m"]
ALL10 = V1_8 + ["junyi2015", "slepemapy"]
ORIG = ["probe", "akt", "simplekt", "sparsekt", "qdkt"]
NEW = ["dkt", "sakt", "dtransformer", "qdktb", "cokt"]
H_MODELS = ORIG + NEW + ["bestlrplus"]
REG_OUT = {"bestlrplus": {"std": "gt_bestlr", "*": "gt_bestlr"}, "probe": {"std": "strict", "*": "gt"}}


def regout(m, arm):
    d = REG_OUT.get(m, {"std": "gt", "*": "gt"})
    return d.get(arm, d["*"])


# card type of each scheduler job (allocated generic resource)
gres = {}
for line in open("sacct_X_20261201.psv", errors="ignore"):
    f = line.rstrip("\n").split("|")
    if len(f) >= 10:
        m = re.search(r"gres/gpu:([A-Za-z0-9_]+)=", f[9])
        gres[f[0]] = m.group(1) if m else ("cpu" if f[9] else "")

rec = defaultdict(list)    # (model, base, arm, fold, seed) -> design records of registered output paths
for r in csv.DictReader(open("design_cells.tsv"), delimiter="\t"):
    if r["model"] not in H_MODELS:
        continue
    if r["outkind"] != regout(r["model"], r["arm"]):
        continue
    st = r["state"]
    norm = {"done": "completed", "COMPLETED": "completed", "running": "running", "RUNNING": "running", "todo": "queued",
            "PENDING": "queued"}.get(st, "not completed (" + st + ")")
    where = (f'queue {r["prefix"]} {re.sub(r"^[0-9]{4}_|__[0-9]+$", "", r["id"])}' if r["source"] == "queue"
             else f'batch job {r["id"]}')
    rec[(r["model"], r["base"], r["arm"], int(r["fold"]), int(r["seed"]))].append(
        {"where": where, "state": norm, "card": gres.get(r["jobid"], "") or (r["gpus"] and "eligible:" + r["gpus"]) or ""})

# ---------------------------------------------------------------- U11: H3 roster and specified R draws
NOT_BY_DESIGN = {("cokt", "junyi2015"), ("cokt", "slepemapy"), ("bestlrplus", "junyi2015"), ("bestlrplus", "slepemapy")}
h3 = []
for m in H_MODELS:
    for b in ALL10:
        if (m, b) in NOT_BY_DESIGN:
            continue
        draws_rec = [a for a in ("r70", "r70b", "r70c") if any(rec.get((m, b, a, f, 0)) for f in range(5))]
        draws_dir = [a for a in ("r70", "r70b", "r70c") if (kit / "pykt-toolkit" / "data" / f"{b}_{a}" / "train_valid_sequences_quelevel.csv").exists()]
        # design rule of the queue scripts: p1_queue_missing.py (items P1-01, P1-02, P1-09) gives r70, r70b, r70c to the
        # probe and the four original sequence models on the eight v1 benchmarks and r70 alone on Junyi 2015 and Slepemapy;
        # queue_more_models.sh, p1n_queue_cokt.sh and the Best-LR+ batch submissions give r70 alone to the new models and Best-LR+
        rule = ["r70", "r70b", "r70c"] if (m in ORIG and b in V1_8) else ["r70"]
        flag = []
        if sorted(draws_rec) != sorted(rule):
            flag.append(f"records {draws_rec} differ from the design rule {rule}")
        if not set(rule) <= set(draws_dir):
            flag.append("an R draw directory is missing")
        cov = {}
        for a in ["std", "gt70"] + rule:
            folds_done = [f for f in range(5) if any(x["state"] == "completed" for x in rec.get((m, b, a, f, 0), []))]
            folds_any = [f for f in range(5) if rec.get((m, b, a, f, 0))]
            cov[a] = f"{len(folds_done)}/5 completed records" + ("" if len(folds_any) == 5 else f"; {5 - len(folds_any)} fold(s) without any record")
            if len(folds_any) < 5:
                flag.append(f"{a}: fold without a design record")
        h3.append({"model": m, "benchmark": b, "specified_R_draws": ",".join(rule), "n_draws": len(rule),
                   "design_record_draws": ",".join(draws_rec), "S": cov["std"], "G": cov["gt70"],
                   "R": "; ".join(f"{a}: {cov[a]}" for a in rule), "flags": "; ".join(flag) or "none"})
with open("h3_register.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(h3[0].keys()), delimiter="\t"); w.writeheader(); w.writerows(h3)

# ---------------------------------------------------------------- U12: named cells
elig_as17 = [r["q"] for r in csv.DictReader(open("table63.tsv"), delimiter="\t") if r["benchmark"] == "assist2017" and r["eligible"] == "yes"]
elig_nips = [r["q"] for r in csv.DictReader(open("table63.tsv"), delimiter="\t") if r["benchmark"] == "nips_task34" and r["eligible"] == "yes"]
qarm = lambda q: "gt" + q.replace("0.", "") + "0"
cells = defaultdict(set)    # (model, base, arm, fold) -> groups
for m in NEW:
    for b in MAIN5:
        for a in ("std", "pg70u"):
            for f in range(5):
                cells[(m, b, a, f)].add("H1")
for m in ORIG + ["dkt", "sakt", "dtransformer", "qdktb"]:
    for b in ("junyi2015", "slepemapy"):
        for a in ("std", "gt70"):
            for f in range(5):
                cells[(m, b, a, f)].add("H2")
for r in h3:
    for a in ["std", "gt70"] + r["specified_R_draws"].split(","):
        for f in range(5):
            cells[(r["model"], r["benchmark"], a, f)].add("H3")
for m in H_MODELS:
    for b in ("assist2017", "nips_task34"):
        for a in ("std", "gt70"):
            for f in range(5):
                cells[(m, b, a, f)].add("H4")
    for a in ["std"] + [qarm(q) for q in elig_as17]:
        for f in range(5):
            cells[(m, "assist2017", a, f)].add("H5")
for m in ("bestlrplus", "qdkt", "qdktb"):
    for a in ("std", "pg70u"):
        for f in range(5):
            cells[(m, "nips_task34", a, f)].add("H6")
for q in elig_nips:
    for f in range(5):
        cells[("bestlrplus", "nips_task34", qarm(q), f)].add("reading-rule input (first-week pairs)")
xrows = []      # experiments of Addendum v2.3 (queue task names p1x_*): name and queue state only
for t in csv.DictReader(open("tasks.tsv"), delimiter="\t"):
    if t["NAME"].startswith("p1x_"):
        xrows.append({"groups": "Addendum v2.3 experiment", "model": t["model"], "benchmark": t["dataset"], "arm": "", "fold": t["fold"],
                      "seed": 0, "state": {"done": "completed", "running": "running", "todo": "queued"}.get(t["state"], t["state"]),
                      "records": f'queue {t["prefix"]} {t["NAME"]} [{t["state"]}]'})
rows = []
for (m, b, a, f), g in sorted(cells.items()):
    rs = rec.get((m, b, a, f, 0), [])
    st = "completed" if any(x["state"] == "completed" for x in rs) else (
        "running" if any(x["state"] == "running" for x in rs) else ("queued" if any(x["state"] == "queued" for x in rs) else (
            "no completed record" if rs else "no design record")))
    rows.append({"groups": ",".join(sorted(g)), "model": m, "benchmark": b, "arm": a, "fold": f, "seed": 0, "state": st,
                 "records": " | ".join(f'{x["where"]} [{x["state"]}; {x["card"]}]' for x in rs)})
with open("named_cells.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0].keys()), delimiter="\t"); w.writeheader(); w.writerows(rows)
with open("named_cells_v23_experiments.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, list(rows[0].keys()), delimiter="\t"); w.writeheader(); w.writerows(xrows)
xc = defaultdict(lambda: defaultdict(int))
for r in xrows:
    xc[r["records"].split()[2].split("_")[1]][r["state"]] += 1
cnt = defaultdict(lambda: defaultdict(int))
for r in rows:
    for g in r["groups"].split(","):
        cnt[g][r["state"]] += 1
    cnt["ALL"][r["state"]] += 1
with open("named_cells_summary.txt", "w") as fh:
    print(f"eligible ASSISTments 2017 cut-offs (Table 6.3): {elig_as17}; NeurIPS 2020 tasks 3-4: {elig_nips}", file=fh)
    print(f"H3 roster pairs: {len(h3)}; with three specified R draws: {sum(r['n_draws'] == 3 for r in h3)}; with one: "
          f"{sum(r['n_draws'] == 1 for r in h3)}; flagged: {sum(r['flags'] != 'none' for r in h3)}", file=fh)
    for r in h3:
        if r["flags"] != "none":
            print("  flag:", r["model"], r["benchmark"], r["flags"], file=fh)
    for g in sorted(cnt):
        print(f"{g}: " + ", ".join(f"{k} {v}" for k, v in sorted(cnt[g].items())), file=fh)
    print(f"Addendum v2.3 experiment tasks in the queue: {len(xrows)}; by name group: "
          + "; ".join(f"{k}: " + ", ".join(f"{s} {n}" for s, n in sorted(v.items())) for k, v in sorted(xc.items())), file=fh)
    print("cells without a completed record:", file=fh)
    for r in rows:
        if r["state"] != "completed":
            print("  ", r["groups"], r["model"], r["benchmark"], r["arm"], r["fold"], r["state"], r["records"][:200], file=fh)
print(open("named_cells_summary.txt").read())
