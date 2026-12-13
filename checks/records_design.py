"""Cell-level design table of Paper 1 from queue task files and scheduler submit lines (metadata only).

One row per (source record, cell): model, benchmark, arm, fold, seed, output kind, state, queue prefix or job id.
Sources: tasks.tsv (queue tasks; state = queue directory) and jobs.tsv (batch jobs; state = scheduler state).
No prediction, log or result file is opened. Writes design_cells.tsv.

python -I design.py
"""
import csv
import re
from collections import Counter

BASES = ["assist2017", "algebra2005", "assist2009", "nips_task34", "ednet", "assist2012", "bridge2algebra2006",
         "xes3g5m", "junyi2015", "slepemapy"]
PROBE_TAGS = {"s_full": "probe", "pop_only": "probe_pop_only", "marginal": "probe_marginal"}


def split_ds(ds):
    ds = ds.replace("assist2009_asof", "assist2009")
    for b in sorted(BASES, key=len, reverse=True):
        if ds == b:
            return b, "std"
        if ds.startswith(b + "_"):
            return b, ds[len(b) + 1:]
    return None, None


def seed_of(tag, seed):
    m = re.search(r"_s(\d)$", tag or "")
    if m:
        return int(m.group(1))
    if seed and seed not in ("42", ""):
        return int(seed)
    return 0


def outkind(out):
    o = (out or "").rstrip("/")
    for k in ("ours_results/gt_bestlr", "ours_results/gt", "ours_results/strict", "ours_results/plugin", "p1n/tune"):
        if o.endswith(k):
            return k.split("/")[-1] if k != "p1n/tune" else "p1n_tune"
    return "other:" + o[-40:]


rows = []
for t in csv.DictReader(open("tasks.tsv"), delimiter="\t"):
    if t["script"] not in ("kt17_plugin.py", "kt17_more.py", "kt17_backoff.py", "kt17_cokt.py", "kt17_tune.py"):
        continue
    base, arm = split_ds(t["dataset"])
    if base is None:
        continue
    try:
        fold = int(t["fold"])
    except ValueError:
        continue
    rows.append({"model": t["model"], "base": base, "arm": arm, "fold": fold, "seed": seed_of(t["tag"], t["seed"]),
                 "tag": t["tag"], "outkind": outkind(t["out"]), "source": "queue", "state": t["state"],
                 "prefix": t["prefix"], "id": t["file"], "jobid": t["jobid"], "gpus": t["gpus"], "flags": t["flags"]})

CMD = re.compile(r"(kt17_plugin\.py|kt25_bestlrplus\.py|kt12b_generic\.py)\s+(.*?)(?=\s(?:kt17_plugin|kt25_bestlrplus|kt12b_generic)\.py\s|$)")
for j in csv.DictReader(open("jobs.tsv"), delimiter="\t"):
    sl = j["submitline"]
    exp = re.search(r"--export=(\S+)", sl)
    envs = dict(kv.split("=", 1) for kv in exp.group(1).split(",") if "=" in kv) if exp else {}
    for m in CMD.finditer(sl):
        script, rest = m.group(1), m.group(2).split()
        if len(rest) < 2:
            continue
        ds = rest[1]
        base, arm = split_ds(ds)
        if base is None:
            continue
        out = rest[rest.index("--out") + 1] if "--out" in rest and rest.index("--out") + 1 < len(rest) else ""
        tag = rest[rest.index("--tag") + 1] if "--tag" in rest and rest.index("--tag") + 1 < len(rest) else ""
        if script == "kt25_bestlrplus.py":
            model = "bestlrplus"
            folds = [int(x) for x in rest[rest.index("--folds") + 1].split(",")] if "--folds" in rest else list(range(5))
        elif script == "kt12b_generic.py":
            model = PROBE_TAGS.get(tag, "probe_other:" + tag)
            folds = [int(x) for x in envs["FOLDS"].split(":")] if envs.get("FOLDS", "").replace(":", "").isdigit() else list(range(5))
        else:
            model = rest[2] if len(rest) > 2 else ""
            ints = [x for i, x in enumerate(rest[3:], 3) if x.isdigit() and not rest[i - 1].startswith("--")]
            folds = [int(ints[0])] if ints else []
        for f in folds:
            rows.append({"model": model, "base": base, "arm": arm, "fold": f, "seed": seed_of(tag, ""), "tag": tag,
                         "outkind": outkind(out), "source": "batch", "state": j["state"].split(" ")[0],
                         "prefix": "", "id": j["jobname"], "jobid": j["jobid"], "gpus": "", "flags": ""})
cols = ["model", "base", "arm", "fold", "seed", "tag", "outkind", "source", "state", "prefix", "id", "jobid", "gpus", "flags"]
with open("design_cells.tsv", "w", newline="") as fh:
    w = csv.DictWriter(fh, cols, delimiter="\t"); w.writeheader(); w.writerows(rows)
c = Counter((r["model"], r["outkind"], r["source"]) for r in rows)
for k, v in sorted(c.items()):
    print(v, *k, sep="\t")
